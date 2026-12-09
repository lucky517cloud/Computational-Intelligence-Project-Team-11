"""Tests for src/evaluation/fid_kid.py. The metric maths needs only NumPy/SciPy; the
feature-extractor test needs TensorFlow and uses random weights (no download).
Run from the repo root:   python -m pytest tests/test_fid_kid.py -v
"""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "evaluation"))
import fid_kid  # noqa: E402
from fid_kid import (frechet_distance, fid_from_features, kid_from_features,  # noqa: E402
                     to_uint8)


def test_frechet_distance_closed_form_for_diagonal_gaussians():
    # For diagonal covariances the formula reduces to |dmu|^2 + sum (sqrt(s1) - sqrt(s2))^2.
    mu1, mu2 = np.array([0.0, 0.0]), np.array([3.0, 4.0])
    s1, s2 = np.diag([4.0, 1.0]), np.diag([1.0, 9.0])
    expected = 25.0 + (2 - 1) ** 2 + (1 - 3) ** 2          # = 30
    assert np.isclose(frechet_distance(mu1, s1, mu2, s2), expected)


def test_identical_feature_sets_have_zero_fid():
    f = np.random.default_rng(0).normal(size=(300, 16))
    assert abs(fid_from_features(f, f)) < 1e-6


def test_fid_grows_when_the_distributions_move_apart():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(2000, 16))
    near, far = a[::-1] + 0.1, rng.normal(size=(2000, 16)) + 2.0
    assert fid_from_features(a, far) > fid_from_features(a, near) > 0


def test_fid_is_biased_upwards_for_small_sample_sizes():
    # Both sets come from the SAME distribution, so the true FID is 0.
    rng = np.random.default_rng(2)

    def mean_fid(n):
        return np.mean([fid_from_features(rng.normal(size=(n, 32)), rng.normal(size=(n, 32)))
                        for _ in range(5)])

    assert mean_fid(100) > mean_fid(400) > mean_fid(2000) > 0


def test_kid_is_near_zero_for_the_same_distribution_and_larger_otherwise():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(600, 32)), rng.normal(size=(600, 32))
    same, _ = kid_from_features(a, b, num_subsets=20, subset_size=300)
    diff, _ = kid_from_features(a, b + 1.0, num_subsets=20, subset_size=300)
    assert abs(same) < 0.01 < diff


def test_kid_is_unbiased_so_it_can_be_slightly_negative_or_positive_but_small_at_small_n():
    rng = np.random.default_rng(4)
    vals = [kid_from_features(rng.normal(size=(60, 16)), rng.normal(size=(60, 16)),
                              num_subsets=5, subset_size=60, seed=s)[0] for s in range(10)]
    assert abs(np.mean(vals)) < 0.02


def test_to_uint8_ranges():
    assert to_uint8(np.array([-1.0, 0.0, 1.0]), "[-1,1]").tolist() == [0, 128, 255]
    assert to_uint8(np.array([0.0, 1.0]), "[0,1]").tolist() == [0, 255]
    with pytest.raises(ValueError):
        to_uint8(np.zeros(2), "bad")


def test_inception_feature_shape_with_random_weights():
    pytest.importorskip("tensorflow")
    imgs = np.random.default_rng(5).integers(0, 256, (3, 64, 64, 3), dtype=np.uint8)
    f = fid_kid.inception_features(imgs, "uint8", batch_size=2, weights=None)   # no download
    assert f.shape == (3, 2048) and np.isfinite(f).all()
