"""VAE-GAN discriminator and Hinge adversarial loss terms.

Data contract (ICD): images (N, 64, 64, 3), NHWC, float32 in [-1, 1].
Trained strictly from scratch (no pretrained weights).

Architecture:
  Four stride-2 Conv2D blocks (64 -> 32 -> 16 -> 8 -> 4) with LeakyReLU(0.2)
  and Spectral Normalization (optional, enabled by default for GAN stability),
  ending in a single linear logit (no sigmoid, as required by Hinge loss).

Also returns an intermediate feature map (block 3, 8x8xC) so the VAE-GAN can
optionally add a discriminator feature-matching loss without introducing any
pretrained network.
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def _maybe_spectral_norm(layer, enabled=True):
    """Wrap a Conv2D or Dense layer with Keras SpectralNormalization if enabled."""
    if not enabled:
        return layer
    if not hasattr(layers, "SpectralNormalization"):
        raise RuntimeError(
            "SpectralNormalization requires TensorFlow/Keras >= 2.13 "
            "(available on Google Colab)."
        )
    return layers.SpectralNormalization(layer, name=f"sn_{layer.name}")


def build_discriminator(
    filters=(64, 128, 256, 512),
    use_spectral_norm=True,
    dropout=0.0,
    feature_block_idx=2,
    return_features=True,
    name="discriminator",
):
    """Build a 64x64x3 convolutional discriminator for Hinge-loss VAE-GAN.

    Args:
        filters: Tuple/list of channel counts for each stride-2 Conv2D block.
                 Four blocks downsample 64 -> 32 -> 16 -> 8 -> 4.
        use_spectral_norm: Apply Spectral Normalization to every Conv2D/Dense
                           layer (recommended with Hinge loss; omit BatchNorm).
        dropout: Optional spatial/feature dropout rate in [0, 1) after each
                 block if the discriminator overpowers the decoder.
        feature_block_idx: 0-based conv block index whose post-activation map is
                           returned as intermediate features (default 2 -> 8x8).
        return_features: If True, model outputs [logit, features]; else logit.
        name: Keras model name.

    Returns:
        keras.Model mapping (N, 64, 64, 3) -> logit (N, 1) or
        [logit (N, 1), features (N, H, W, C)].
    """
    inputs = keras.Input(shape=(64, 64, 3), name="disc_image")
    x = inputs
    feat_out = None

    for i, f in enumerate(filters):
        conv = layers.Conv2D(
            f,
            kernel_size=4,
            strides=2,
            padding="same",
            name=f"d_conv{i + 1}",
        )
        x = _maybe_spectral_norm(conv, enabled=use_spectral_norm)(x)
        # Positional slope (0.2) works in both Keras 2 and Keras 3
        x = layers.LeakyReLU(0.2, name=f"d_lrelu{i + 1}")(x)
        if dropout and dropout > 0.0:
            x = layers.Dropout(dropout, name=f"d_drop{i + 1}")(x)
        if i == feature_block_idx:
            feat_out = x

    if feat_out is None:
        feat_out = x

    x = layers.Flatten(name="d_flatten")(x)
    head = layers.Dense(1, name="d_logit")
    logit = _maybe_spectral_norm(head, enabled=use_spectral_norm)(x)

    if return_features:
        return keras.Model(inputs, [logit, feat_out], name=name)
    return keras.Model(inputs, logit, name=name)


def hinge_discriminator_loss(d_real, d_recon, d_prior=None):
    """Hinge loss for the discriminator.

    Pushes real images to score >= +1 and fake images to score <= -1:
        L_D = E[max(0, 1 - D(x_real))] + E[max(0, 1 + D(x_fake))]

    When both reconstructions (x_hat) and prior samples (x_prior) are provided,
    the fake half is averaged 50/50 between them so real and fake stay balanced.
    """
    real_loss = tf.reduce_mean(tf.nn.relu(1.0 - d_real))
    recon_loss = tf.reduce_mean(tf.nn.relu(1.0 + d_recon))
    if d_prior is not None:
        prior_loss = tf.reduce_mean(tf.nn.relu(1.0 + d_prior))
        fake_loss = 0.5 * (recon_loss + prior_loss)
    else:
        fake_loss = recon_loss
    return real_loss + fake_loss


def hinge_generator_loss(d_recon, d_prior=None):
    """Hinge adversarial loss for the VAE decoder/generator.

    Pushes the discriminator to assign high (real-like) scores to fake images:
        L_G = -E[D(x_fake)]
    """
    recon_adv = -tf.reduce_mean(d_recon)
    if d_prior is not None:
        prior_adv = -tf.reduce_mean(d_prior)
        return 0.5 * (recon_adv + prior_adv)
    return recon_adv


def feature_matching_loss(real_feat, recon_feat):
    """Optional L2 feature-matching loss on the discriminator's own hidden layer.

    Uses only the project's own from-scratch discriminator (no pretrained net).
    Stops gradients on real_feat so the VAE matches real features without
    shifting the real reference during the VAE step.
    """
    return tf.reduce_mean(tf.square(tf.stop_gradient(real_feat) - recon_feat))


def feature_matching_l1_sum(real_feat, recon_feat):
    """Per-image L1 sum feature-matching loss on the discriminator's 8x8 hidden map.

    Matches the per-image SUM scaling of recon and KL losses so feat_weight ~ 0.25-1.0
    provides meaningful from-scratch perceptual texture pressure without pretrained nets.
    """
    per_image = tf.reduce_sum(
        tf.abs(tf.stop_gradient(real_feat) - recon_feat), axis=(1, 2, 3)
    )
    return tf.reduce_mean(per_image)

