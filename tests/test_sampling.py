"""Run:  python -m pytest tests/test_sampling.py -v   (needs TensorFlow only because the package imports the VAE)"""
import numpy as np
import pytest

from src.generation.sampling import decode, grid_8x8, prior_images, prior_noise, to_uint8


def test_to_uint8_maps_the_decoder_range_to_pixels():
    x = np.array([-1.0, 0.0, 1.0, -3.0, 3.0])          # values outside [-1, 1] are clipped
    assert to_uint8(x).tolist() == [0, 128, 255, 0, 255]


def test_prior_noise_is_fixed_and_prefix_stable():
    # the first 2,048 rows of a 10,000-row draw are the noise the FID monitor uses (same seed)
    a, b = prior_noise(10000, 8, seed=0), prior_noise(2048, 8, seed=0)
    assert np.array_equal(a[:2048], b)
    assert not np.array_equal(prior_noise(16, 8, seed=1), prior_noise(16, 8, seed=0))


def test_decode_runs_in_batches_and_keeps_order():
    calls = []

    def fake_decoder(z, training=False):
        calls.append(len(z))
        return np.tile(z[:, :1, None, None], (1, 64, 64, 3))

    z = np.arange(10, dtype=np.float32).reshape(10, 1)
    out = decode(fake_decoder, z, batch_size=4)
    assert calls == [4, 4, 2] and out.shape == (10, 64, 64, 3)
    assert out[:, 0, 0, 0].tolist() == list(range(10))


def test_grid_8x8_has_the_expected_size(tmp_path):
    imgs = np.random.default_rng(0).integers(0, 256, (64, 64, 64, 3), dtype=np.uint8)
    from PIL import Image
    path = grid_8x8(imgs, tmp_path / "g.png")
    assert Image.open(path).size == (8 * 64, 8 * 64)
