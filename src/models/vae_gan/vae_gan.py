"""Convolutional VAE-GAN: M1 Conv VAE + Hinge-loss Discriminator.

Data contract (ICD): images (N, 64, 64, 3), NHWC, float32 in [-1, 1].
No pretrained network is used in any loss term; the discriminator is trained
strictly from scratch, while the encoder and decoder can be warm-started from
the frozen Milestone 1 VAE checkpoint (e.g. vae_z256.weights.h5).

Loss terms (per image, then averaged over the batch):

  1. Discriminator (Hinge loss):
       L_D = E[max(0, 1 - D(x))] + E[max(0, 1 + D(x_fake))]
     When use_prior_samples=True, fake images are split 50/50 between
     reconstructions x_hat = Dec(z) and prior samples x_p = Dec(z_p).

  2. VAE / Generator:
       L_VAE-GAN = recon_weight * L_recon
                 + beta * L_KL
                 + feat_weight * L_feat
                 + adv_weight * L_G
     where:
       L_recon : sum of squared errors over all 64*64*3 = 12,288 pixel values
                 (exact same Gaussian likelihood scaling as M1 VAE; ~643 on VAL).
       L_KL    : KL(q(z|x) || N(0, I)), summed over latent_dim (~179 on VAL).
       L_feat  : optional L2 feature-matching loss on D's intermediate conv map.
       L_G     : Hinge adversarial loss -E[D(x_fake)] (order O(1)).

Note on scaling: because L_recon and L_KL are SUMS per image (~822 total for
vae_z256) whereas L_G is a MEAN of O(1) logits, adv_weight needs to be on the
order of ~10..50 (not 0.01) to exert a meaningful sharpening signal.

Interface compatibility:
  Exposes the same encode(), decode(), sample(), call(), encoder, decoder, and
  VAL metrics (recon, kl, neg_elbo, mse_01) as src.models.vae.vae.VAE, plus
  load_m1_vae_weights() and save_vae_weights() for seamless M1/M2 interop.
"""
import tensorflow as tf
from tensorflow import keras

from ..vae.decoder import build_decoder
from ..vae.encoder import build_encoder
from ..vae.vae import VAE, reparameterize, vae_loss_terms
from .discriminator import (
    build_discriminator,
    feature_matching_l1_sum,
    feature_matching_loss,
    hinge_discriminator_loss,
    hinge_generator_loss,
)


def _clip_grads(grads, clip_norm):
    """Apply global-norm gradient clipping when clip_norm is a positive float."""
    if clip_norm is None or clip_norm <= 0:
        return grads
    clipped, _ = tf.clip_by_global_norm(grads, float(clip_norm))
    return clipped


class VAEGAN(keras.Model):
    """Joint VAE + Hinge-loss Discriminator model with alternating updates."""

    def __init__(
        self,
        latent_dim=256,
        beta=1.0,
        recon_weight=1.0,
        adv_weight=20.0,
        feat_weight=0.0,
        use_prior_samples=True,
        disc_filters=(64, 128, 256, 512),
        use_spectral_norm=True,
        disc_dropout=0.0,
        disc_steps_per_vae_step=1,
        grad_clip_norm=5.0,
        recon_loss_type="l2",
        feat_loss_mode="l2_mean",
        encoder=None,
        decoder=None,
        discriminator=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.latent_dim = int(latent_dim)
        self.use_prior_samples = bool(use_prior_samples)
        self.disc_steps_per_vae_step = max(1, int(disc_steps_per_vae_step))
        self.grad_clip_norm = grad_clip_norm
        self.recon_loss_type = str(recon_loss_type)
        self.feat_loss_mode = str(feat_loss_mode)

        self.encoder = encoder or build_encoder(self.latent_dim)
        self.decoder = decoder or build_decoder(self.latent_dim)
        self.discriminator = discriminator or build_discriminator(
            filters=tuple(disc_filters),
            use_spectral_norm=use_spectral_norm,
            dropout=disc_dropout,
            return_features=True,
        )

        # Mutable scalar weights so callbacks can schedule warm-up per epoch
        self.beta = tf.Variable(beta, trainable=False, dtype=tf.float32, name="beta")
        self.recon_weight = tf.Variable(
            recon_weight, trainable=False, dtype=tf.float32, name="recon_weight"
        )
        self.adv_weight = tf.Variable(
            adv_weight, trainable=False, dtype=tf.float32, name="adv_weight"
        )
        self.feat_weight = tf.Variable(
            feat_weight, trainable=False, dtype=tf.float32, name="feat_weight"
        )

        # Two separate optimizers (set in compile())
        self.vae_optimizer = None
        self.disc_optimizer = None

        # M1-compatible trackers
        self.loss_tracker = keras.metrics.Mean(name="loss")
        self.recon_tracker = keras.metrics.Mean(name="recon")
        self.kl_tracker = keras.metrics.Mean(name="kl")
        self.neg_elbo_tracker = keras.metrics.Mean(name="neg_elbo")
        self.mse01_tracker = keras.metrics.Mean(name="mse_01")

        # M2 GAN trackers (helpful for spotting D dominance or collapse)
        self.d_loss_tracker = keras.metrics.Mean(name="d_loss")
        self.g_adv_tracker = keras.metrics.Mean(name="g_adv")
        self.feat_loss_tracker = keras.metrics.Mean(name="feat_loss")
        self.d_real_tracker = keras.metrics.Mean(name="d_real_score")
        self.d_fake_tracker = keras.metrics.Mean(name="d_fake_score")

    # ---- interface shared with VAE (used by Members 1, 3, and eval scripts) ----
    def encode(self, x):
        """Returns (mean, log_var). Use `mean` for probes and latent analysis."""
        return self.encoder(x)

    def decode(self, z):
        """Decode latent vectors z -> images in [-1, 1]."""
        return self.decoder(z)

    def sample(self, n):
        """Generate n images from the standard normal prior N(0, I)."""
        return self.decoder(tf.random.normal((n, self.latent_dim)))

    def call(self, x, training=False):
        """Forward pass through encoder -> reparameterize -> decoder."""
        mean, log_var = self.encoder(x, training=training)
        z = reparameterize(mean, log_var)
        x_hat = self.decoder(z, training=training)
        return x_hat, mean, log_var

    # ---- M1 / M2 checkpoint interoperability ----------------------------------
    def _build_all_submodels(self):
        """Run one dummy pass so encoder, decoder, and discriminator weights exist."""
        dummy = tf.zeros((1, 64, 64, 3), dtype=tf.float32)
        x_hat, _, _ = self(dummy, training=False)
        self.discriminator(x_hat, training=False)

    def load_m1_vae_weights(self, weights_path):
        """Warm-start encoder & decoder from a Milestone 1 VAE .weights.h5 file.

        Uses a temporary VAE wrapper sharing self.encoder and self.decoder so
        Keras matches the exact M1 checkpoint structure without failing on the
        newly added discriminator weights.
        """
        self._build_all_submodels()
        vae_view = VAE(
            latent_dim=self.latent_dim,
            beta=float(self.beta.numpy()),
            encoder=self.encoder,
            decoder=self.decoder,
        )
        vae_view(tf.zeros((1, 64, 64, 3), dtype=tf.float32), training=False)
        vae_view.load_weights(weights_path)

    def load_m1_encoder_weights(self, encoder_weights_path):
        """Warm-start ONLY the encoder from a Milestone 1 *_encoder.weights.h5 file."""
        self._build_all_submodels()
        self.encoder.load_weights(encoder_weights_path)

    def save_vae_weights(self, weights_path):
        """Save encoder + decoder in the exact M1 VAE .weights.h5 format.

        Allows Member 1 (generation), Member 3 (comparison), and
        scripts/eval_checkpoint.py to load the VAE-GAN's VAE directly into VAE.
        """
        self._build_all_submodels()
        vae_view = VAE(
            latent_dim=self.latent_dim,
            beta=float(self.beta.numpy()),
            encoder=self.encoder,
            decoder=self.decoder,
        )
        vae_view(tf.zeros((1, 64, 64, 3), dtype=tf.float32), training=False)
        vae_view.save_weights(weights_path)

    def save_encoder_weights(self, weights_path):
        """Save encoder-only weights for Member 3's probes and latent analysis."""
        self._build_all_submodels()
        self.encoder.save_weights(weights_path)

    # ---- compilation & metrics ------------------------------------------------
    def compile(
        self,
        vae_optimizer=None,
        disc_optimizer=None,
        optimizer=None,
        **kwargs,
    ):
        """Configure the two Adam optimizers (one for VAE, one for Discriminator).

        Also accepts a single `optimizer` argument so generic evaluation helpers
        (such as model.compile(optimizer="adam") before model.evaluate()) work.
        """
        super().compile(**kwargs)
        if vae_optimizer is None:
            vae_optimizer = (
                keras.optimizers.get(optimizer)
                if optimizer is not None
                else keras.optimizers.Adam(learning_rate=2e-4, beta_1=0.5, beta_2=0.999)
            )
        if disc_optimizer is None:
            disc_optimizer = keras.optimizers.Adam(
                learning_rate=2e-4, beta_1=0.5, beta_2=0.999
            )
        self.vae_optimizer = vae_optimizer
        self.disc_optimizer = disc_optimizer

    @property
    def metrics(self):
        return [
            self.loss_tracker,
            self.recon_tracker,
            self.kl_tracker,
            self.neg_elbo_tracker,
            self.mse01_tracker,
            self.d_loss_tracker,
            self.g_adv_tracker,
            self.feat_loss_tracker,
            self.d_real_tracker,
            self.d_fake_tracker,
        ]

    @staticmethod
    def _images(data):
        """Accept raw image tensors x or (x, y) tuples from a labelled dataset."""
        return data[0] if isinstance(data, (tuple, list)) else data

    def _update_metrics(
        self, x, x_hat, recon, kl, vae_loss, d_loss, g_adv, feat_loss, d_real, d_fake
    ):
        self.loss_tracker.update_state(vae_loss)
        self.recon_tracker.update_state(recon)
        self.kl_tracker.update_state(kl)
        self.neg_elbo_tracker.update_state(recon + kl)  # always beta = 1
        # [-1, 1] -> [0, 1] divides pixel error by 2, so squared error by 4
        self.mse01_tracker.update_state(tf.reduce_mean(tf.square(x - x_hat)) / 4.0)
        self.d_loss_tracker.update_state(d_loss)
        self.g_adv_tracker.update_state(g_adv)
        self.feat_loss_tracker.update_state(feat_loss)
        self.d_real_tracker.update_state(tf.reduce_mean(d_real))
        self.d_fake_tracker.update_state(tf.reduce_mean(d_fake))

    def _compute_recon_opt(self, x, x_hat, recon_l2):
        """Compute the optimization reconstruction loss while keeping L2 SSE for logging."""
        if self.recon_loss_type == "l2":
            return recon_l2
        l1_sum = tf.reduce_mean(tf.reduce_sum(tf.abs(x - x_hat), axis=(1, 2, 3)))
        if self.recon_loss_type == "l1":
            return 0.25 * l1_sum
        if self.recon_loss_type == "l1_l2":
            return 0.5 * recon_l2 + 0.15 * l1_sum
        raise ValueError(f"Unknown recon_loss_type: {self.recon_loss_type}")

    def _compute_feat_loss(self, real_feat, recon_feat):
        if self.feat_loss_mode == "l1_sum":
            return feature_matching_l1_sum(real_feat, recon_feat)
        return feature_matching_loss(real_feat, recon_feat)

    # ---- two-step alternating training & validation ---------------------------
    def train_step(self, data):
        x = self._images(data)
        batch_size = tf.shape(x)[0]

        # ---- Step 1: Update Discriminator (Hinge loss) ----
        d_loss = tf.constant(0.0, dtype=tf.float32)
        d_real = tf.zeros((batch_size, 1), dtype=tf.float32)
        d_recon = tf.zeros((batch_size, 1), dtype=tf.float32)

        for _ in range(self.disc_steps_per_vae_step):
            x_hat_det, _, _ = self(x, training=False)
            x_hat_det = tf.stop_gradient(x_hat_det)
            if self.use_prior_samples:
                z_prior = tf.random.normal((batch_size, self.latent_dim))
                x_prior_det = tf.stop_gradient(self.decoder(z_prior, training=False))
            else:
                x_prior_det = None

            with tf.GradientTape() as d_tape:
                d_real, _ = self.discriminator(x, training=True)
                d_recon, _ = self.discriminator(x_hat_det, training=True)
                if x_prior_det is not None:
                    d_prior, _ = self.discriminator(x_prior_det, training=True)
                else:
                    d_prior = None
                d_loss = hinge_discriminator_loss(d_real, d_recon, d_prior)

            d_vars = self.discriminator.trainable_variables
            d_grads = d_tape.gradient(d_loss, d_vars)
            d_grads = _clip_grads(d_grads, self.grad_clip_norm)
            self.disc_optimizer.apply_gradients(zip(d_grads, d_vars))

        # ---- Step 2: Update VAE (Encoder + Decoder) ----
        _, real_feat = self.discriminator(x, training=False)

        with tf.GradientTape() as g_tape:
            x_hat, mean, log_var = self(x, training=True)
            recon, kl = vae_loss_terms(x, x_hat, mean, log_var)
            recon_opt = self._compute_recon_opt(x, x_hat, recon)

            d_recon_g, recon_feat = self.discriminator(x_hat, training=False)
            if self.use_prior_samples:
                z_prior_g = tf.random.normal((batch_size, self.latent_dim))
                x_prior_g = self.decoder(z_prior_g, training=True)
                d_prior_g, _ = self.discriminator(x_prior_g, training=False)
            else:
                d_prior_g = None

            g_adv = hinge_generator_loss(d_recon_g, d_prior_g)
            feat_loss = self._compute_feat_loss(real_feat, recon_feat)

            vae_loss = (
                self.recon_weight * recon_opt
                + self.beta * kl
                + self.feat_weight * feat_loss
                + self.adv_weight * g_adv
            )

        vae_vars = self.encoder.trainable_variables + self.decoder.trainable_variables
        g_grads = g_tape.gradient(vae_loss, vae_vars)
        g_grads = _clip_grads(g_grads, self.grad_clip_norm)
        self.vae_optimizer.apply_gradients(zip(g_grads, vae_vars))

        self._update_metrics(
            x, x_hat, recon, kl, vae_loss, d_loss, g_adv, feat_loss, d_real, d_recon
        )
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        x = self._images(data)
        batch_size = tf.shape(x)[0]

        x_hat, mean, log_var = self(x, training=False)
        recon, kl = vae_loss_terms(x, x_hat, mean, log_var)
        recon_opt = self._compute_recon_opt(x, x_hat, recon)

        d_real, real_feat = self.discriminator(x, training=False)
        d_recon, recon_feat = self.discriminator(x_hat, training=False)

        if self.use_prior_samples:
            z_prior = tf.random.normal((batch_size, self.latent_dim))
            x_prior = self.decoder(z_prior, training=False)
            d_prior, _ = self.discriminator(x_prior, training=False)
        else:
            d_prior = None

        d_loss = hinge_discriminator_loss(d_real, d_recon, d_prior)
        g_adv = hinge_generator_loss(d_recon, d_prior)
        feat_loss = self._compute_feat_loss(real_feat, recon_feat)
        vae_loss = (
            self.recon_weight * recon_opt
            + self.beta * kl
            + self.feat_weight * feat_loss
            + self.adv_weight * g_adv
        )

        self._update_metrics(
            x, x_hat, recon, kl, vae_loss, d_loss, g_adv, feat_loss, d_real, d_recon
        )
        return {m.name: m.result() for m in self.metrics}
