"""Run:  python -m pytest tests/test_make_synth_banks.py -v   (no TensorFlow needed)"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "experiments"))
import make_synth_banks as m

D = 16
RNG = np.random.default_rng(0)
CENTERS = RNG.normal(0, 3, (10, D))


def fake_means(n_per_class):
    z = np.concatenate([CENTERS[c] + RNG.normal(0, 0.5, (n_per_class, D)) for c in range(10)])
    return z, np.repeat(np.arange(10), n_per_class)


def decode(z):   # fake decoder: tanh of the first dims tiled to an image
    return np.tanh(z[:, :3][:, None, None, :] * np.ones((1, 64, 64, 1), np.float32))


def test_works_with_fewer_images_than_dimensions():     # 10% case: 8 images per class < ... dims
    z, y = fake_means(8)
    g = m.fit_class_gaussians(z[:, :], y)
    assert len(g) == 10 and all(np.linalg.eigvalsh(s).min() > 0 for _, s in g)


def test_bank_format_balance_and_prefixes():
    z, y = fake_means(40)
    imgs, lab = m.sample_bank(m.fit_class_gaussians(z, y), 30, decode, seed=1)
    assert imgs.shape == (300, 64, 64, 3) and imgs.dtype == np.uint8 and lab.dtype == np.int64
    assert np.array_equal(np.bincount(lab), [30] * 10)
    for k in (10, 50, 120):                              # any prefix multiple of 10 is balanced
        assert np.array_equal(np.bincount(lab[:k], minlength=10), [k // 10] * 10)


def test_same_seed_same_bank_and_classes_follow_their_gaussian():
    z, y = fake_means(40)
    g = m.fit_class_gaussians(z, y)
    a, la = m.sample_bank(g, 20, decode, seed=3)
    b, lb = m.sample_bank(g, 20, decode, seed=3)
    assert np.array_equal(a, b) and np.array_equal(la, lb)
    # class-conditional means of the sampled latents stay near each class centre
    rng = np.random.default_rng(3)
    s = rng.multivariate_normal(*g[4], size=200, method="eigh")
    assert np.linalg.norm(s.mean(0) - CENTERS[4]) < 1.0
