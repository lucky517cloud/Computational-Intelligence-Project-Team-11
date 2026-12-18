"""Convolutional VAE: encoder + reparameterisation + decoder + loss.

Data contract (ICD): images (N, 64, 64, 3), NHWC, float32 in [-1, 1].

Loss (per image, then averaged over the batch):

    L = recon + beta * KL

  recon : sum over all pixels of (x - x_hat)^2.
          This is a Gaussian likelihood with fixed variance sigma^2 = 0.5
          (up to an additive constant), so it is a proper likelihood and the
          negative ELBO is  recon + KL  (beta = 1).
  KL    : KL(q(z|x) || N(0, I)) = -0.5 * sum_j (1 + log_var - mean^2 - exp(log_var)),
          summed over latent dimensions.

Both terms are SUMS per image (not means), so beta = 1 is the true ELBO and
the two terms stay in balance. beta and the KL warm-up are NOT baked into the
model: beta is a tf.Variable that the training script can change each epoch.

Reported metrics (on VAL):
  recon, kl, neg_elbo (always beta = 1), loss (uses current beta),
  mse_01 (per-pixel MSE with images mapped to [0, 1], as needed for Table 2.3).
"""
import tensorflow as tf
from tensorflow import keras

from .encoder import build_encoder
from .decoder import build_decoder


def reparameterize(mean, log_var):
    """z = mean + sigma * eps, eps ~ N(0, I). Gradients flow through mean and log_var."""
    eps = tf.random.normal(tf.shape(mean))
    return mean + tf.exp(0.5 * log_var) * eps


def vae_loss_terms(x, x_hat, mean, log_var):
    """Per-image reconstruction and KL, averaged over the batch."""
    recon = tf.reduce_sum(tf.square(x - x_hat), axis=[1, 2, 3])
    kl = -0.5 * tf.reduce_sum(1.0 + log_var - tf.square(mean) - tf.exp(log_var), axis=1)
    return tf.reduce_mean(recon), tf.reduce_mean(kl)


class VAE(keras.Model):
    def __init__(self, latent_dim=128, beta=1.0, encoder=None, decoder=None, **kwargs):
        super().__init__(**kwargs)
        self.latent_dim = latent_dim
        self.encoder = encoder or build_encoder(latent_dim)
        self.decoder = decoder or build_decoder(latent_dim)
        # Changeable during training (KL warm-up): vae.beta.assign(value)
        self.beta = tf.Variable(beta, trainable=False, dtype=tf.float32, name="beta")

        self.loss_tracker = keras.metrics.Mean(name="loss")
        self.recon_tracker = keras.metrics.Mean(name="recon")
        self.kl_tracker = keras.metrics.Mean(name="kl")
        self.neg_elbo_tracker = keras.metrics.Mean(name="neg_elbo")
        self.mse01_tracker = keras.metrics.Mean(name="mse_01")

    # ---- interface used by other modules --------------------------------
    def encode(self, x):
        """Returns (mean, log_var). Use `mean` for probes and latent analysis."""
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def sample(self, n):
        """Generate n images from the prior N(0, I)."""
        return self.decoder(tf.random.normal((n, self.latent_dim)))

    # ---- forward pass ---------------------------------------------------
    def call(self, x, training=False):
        mean, log_var = self.encoder(x, training=training)
        z = reparameterize(mean, log_var)
        x_hat = self.decoder(z, training=training)
        return x_hat, mean, log_var

    # ---- training / validation -----------------------------------------
    @property
    def metrics(self):
        return [self.loss_tracker, self.recon_tracker, self.kl_tracker,
                self.neg_elbo_tracker, self.mse01_tracker]

    @staticmethod
    def _images(data):
        # Accept x, or (x, y) tuples from a labelled dataset
        return data[0] if isinstance(data, (tuple, list)) else data

    def _update_metrics(self, x, x_hat, recon, kl, loss):
        self.loss_tracker.update_state(loss)
        self.recon_tracker.update_state(recon)
        self.kl_tracker.update_state(kl)
        self.neg_elbo_tracker.update_state(recon + kl)  # beta = 1
        # [-1, 1] -> [0, 1] divides the error by 2, so squared error by 4
        self.mse01_tracker.update_state(tf.reduce_mean(tf.square(x - x_hat)) / 4.0)

    def train_step(self, data):
        x = self._images(data)
        with tf.GradientTape() as tape:
            x_hat, mean, log_var = self(x, training=True)
            recon, kl = vae_loss_terms(x, x_hat, mean, log_var)
            loss = recon + self.beta * kl
        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        self._update_metrics(x, x_hat, recon, kl, loss)
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        x = self._images(data)
        x_hat, mean, log_var = self(x, training=False)
        recon, kl = vae_loss_terms(x, x_hat, mean, log_var)
        loss = recon + self.beta * kl
        self._update_metrics(x, x_hat, recon, kl, loss)
        return {m.name: m.result() for m in self.metrics}
