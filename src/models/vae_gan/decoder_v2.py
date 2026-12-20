"""Upgraded checkerboard-free residual UpSampling2D decoder for Milestone 2 VAE-GAN (Trial #8).

Why this file exists (documented in docs/changes_m2.md):
  Milestone 1's decoder (src/models/vae/decoder.py) uses four Conv2DTranspose(k=3, s=2)
  layers with no normalization or refinement convolutions. Across Trials 1-6 we found
  that kernel_size=3 with stride=2 produces unavoidable RGB checkerboard artifacts
  whenever adv_weight >= 20, capping adversarial sharpening.

  To keep Milestone 1's vae_z256 checkpoint 100% untouched and loadable, this upgraded
  decoder lives in its own module and exposes the exact same data contract:
      Input : z of shape (N, latent_dim)
      Output: images of shape (N, 64, 64, 3), NHWC, float32 in [-1, 1] (tanh)

Usage for Member 1 (drop-in replacement returning a standard VAE object):
    from src.models.vae_gan.decoder_v2 import load_vaegan_v2_vae
    vae = load_vaegan_v2_vae("/path/to/vaegan_v2_upsample.weights.h5", latent_dim=256)
    # Works identically with vae.encoder, vae.decoder, vae.encode, vae.decode, vae.sample
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from ..vae.vae import VAE


def _res_upsample_block(x, filters, stage_idx):
    """Bilinear 2x upsample + two 3x3 GroupNorm+LeakyReLU convs + 1x1 residual skip."""
    up = layers.UpSampling2D(
        size=(2, 2), interpolation="bilinear", name=f"up{stage_idx}"
    )(x)

    h = layers.Conv2D(
        filters, 3, padding="same", use_bias=False, name=f"up{stage_idx}_conv1"
    )(up)
    h = layers.GroupNormalization(groups=8, name=f"up{stage_idx}_gn1")(h)
    h = layers.LeakyReLU(0.2, name=f"up{stage_idx}_lrelu1")(h)

    h = layers.Conv2D(
        filters, 3, padding="same", use_bias=False, name=f"up{stage_idx}_conv2"
    )(h)
    h = layers.GroupNormalization(groups=8, name=f"up{stage_idx}_gn2")(h)

    skip = layers.Conv2D(
        filters, 1, padding="same", use_bias=False, name=f"up{stage_idx}_skip"
    )(up)
    out = layers.Add(name=f"up{stage_idx}_add")([h, skip])
    return layers.LeakyReLU(0.2, name=f"up{stage_idx}_out_lrelu")(out)


def build_upsample_decoder(latent_dim=256, filters=(256, 128, 64, 32), name="decoder"):
    """Build a 64x64x3 residual UpSampling2D + Conv2D decoder (zero Conv2DTranspose).

    Trained strictly from scratch. Uses GroupNormalization (groups=8) instead of
    BatchNormalization so inference statistics never drift on prior samples z ~ N(0, I).
    """
    inputs = keras.Input(shape=(latent_dim,), name="z")
    x = layers.Dense(4 * 4 * filters[0], name="dense")(inputs)
    x = layers.LeakyReLU(0.2, name="dense_lrelu")(x)
    x = layers.Reshape((4, 4, filters[0]), name="reshape")(x)

    # Four 2x stages: 4 -> 8 -> 16 -> 32 -> 64
    for idx, f in enumerate(filters, start=1):
        x = _res_upsample_block(x, f, stage_idx=idx)

    # Final 64x64 RGB refinement head
    x = layers.Conv2D(32, 3, padding="same", name="head_conv")(x)
    x = layers.LeakyReLU(0.2, name="head_lrelu")(x)
    outputs = layers.Conv2D(
        3, 3, padding="same", activation="tanh", name="output"
    )(x)
    return keras.Model(inputs, outputs, name=name)


def load_vaegan_v2_vae(weights_path, latent_dim=256):
    """Load a saved v2 VAE-GAN generator checkpoint into a standard VAE wrapper.

    Returns a src.models.vae.vae.VAE instance whose encoder is M1's exact architecture
    and whose decoder is build_upsample_decoder(latent_dim).
    """
    vae = VAE(
        latent_dim=latent_dim,
        decoder=build_upsample_decoder(latent_dim=latent_dim),
    )
    _ = vae(tf.zeros((1, 64, 64, 3), dtype=tf.float32), training=False)
    vae.load_weights(weights_path)
    return vae
