"""Prior sampling and sample grids for the VAE and the VAE-GAN (Member 1, Milestone 2).

Prior sampling: draw z ~ N(0, I), decode. The noise is drawn from a fixed seed, so the VAE and the
VAE-GAN are decoded from the SAME z and their grids can be compared side by side.
The first 2,048 rows of a 10,000-row draw equal a 2,048-row draw with the same seed (the same noise
the FID monitor and Member 2's candidate table use).
"""
import numpy as np


def to_uint8(images):
    """Decoder output in [-1, 1] -> uint8 pixels 0..255 (what the FID/KID pipeline and the banks store)."""
    return np.clip(np.rint((np.asarray(images) + 1.0) * 127.5), 0, 255).astype(np.uint8)


def prior_noise(n, latent_dim, seed=0):
    return np.random.default_rng(seed).standard_normal((n, latent_dim)).astype(np.float32)


def decode(decoder, z, batch_size=256):
    out = [np.asarray(decoder(z[i:i + batch_size], training=False)) for i in range(0, len(z), batch_size)]
    return np.concatenate(out).astype(np.float32)


def prior_images(model, n=10000, seed=0, batch_size=256):
    """n uint8 images (n, 64, 64, 3) decoded from the fixed prior noise."""
    z = prior_noise(n, model.decoder.input_shape[-1], seed)
    return to_uint8(decode(model.decoder, z, batch_size))


def grid_8x8(images_uint8, path, n=64, nrow=8):
    """Save the first n images as one picture (nrow per row). Required figure: at least 64 prior samples."""
    from PIL import Image
    x = np.asarray(images_uint8)[:n]
    rows = len(x) // nrow
    x = x[:rows * nrow].reshape(rows, nrow, 64, 64, 3)
    Image.fromarray(x.transpose(0, 2, 1, 3, 4).reshape(rows * 64, nrow * 64, 3)).save(path)
    return path
