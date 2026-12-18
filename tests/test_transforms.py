"""Tests for src/data/transforms.py (no real data needed)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data"))
from transforms import (Augmenter, AugmentConfig, compute_channel_stats,  # noqa: E402
                        get_transform, identity, standardize)


@pytest.fixture()
def img():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)


def test_shape_and_dtype_are_preserved(img):
    out = Augmenter()(img)
    assert out.shape == img.shape and out.dtype == img.dtype


def test_float_range_is_preserved():
    x = np.random.default_rng(1).uniform(-1, 1, (64, 64, 3)).astype(np.float32)
    out = Augmenter()(x)
    assert out.dtype == np.float32
    assert out.min() >= x.min() and out.max() <= x.max()    # only moves existing pixels


def test_same_seed_gives_same_result(img):
    a = Augmenter(AugmentConfig(seed=3)).augment_batch(np.stack([img] * 5))
    b = Augmenter(AugmentConfig(seed=3)).augment_batch(np.stack([img] * 5))
    assert np.array_equal(a, b)


def test_different_seed_gives_different_result(img):
    a = Augmenter(AugmentConfig(seed=1)).augment_batch(np.stack([img] * 8))
    b = Augmenter(AugmentConfig(seed=2)).augment_batch(np.stack([img] * 8))
    assert not np.array_equal(a, b)


def test_no_flip_no_pad_is_identity(img):
    out = Augmenter(AugmentConfig(flip_prob=0.0, pad=0))(img)
    assert np.array_equal(out, img)


def test_flip_always_mirrors(img):
    out = Augmenter(AugmentConfig(flip_prob=1.0, pad=0))(img)
    assert np.array_equal(out, img[:, ::-1])


def test_shift_is_a_crop_of_the_padded_image(img):
    cfg = AugmentConfig(flip_prob=0.0, pad=4, seed=5)
    out = Augmenter(cfg)(img)
    padded = np.pad(img, ((4, 4), (4, 4), (0, 0)), mode="reflect")
    found = any(np.array_equal(out, padded[t:t + 64, l:l + 64])
                for t in range(9) for l in range(9))
    assert found


def test_input_image_is_not_modified(img):
    before = img.copy()
    Augmenter()(img)
    assert np.array_equal(img, before)


def test_get_transform_train_vs_eval(img):
    assert get_transform(train=False) is identity
    assert isinstance(get_transform(train=True), Augmenter)
    assert np.array_equal(get_transform(train=False)(img), img)


def test_rejects_non_image_shape():
    with pytest.raises(ValueError):
        Augmenter()(np.zeros((64, 64)))


def test_standardize_uses_train_statistics():
    rng = np.random.default_rng(2)
    train = rng.uniform(0, 1, (50, 8, 8, 3)).astype(np.float32)
    mean, std = compute_channel_stats(train)
    z = standardize(train, mean, std)
    assert np.allclose(z.mean(axis=(0, 1, 2)), 0, atol=1e-4)
    assert np.allclose(z.std(axis=(0, 1, 2)), 1, atol=1e-3)
    other = rng.uniform(0, 1, (10, 8, 8, 3)).astype(np.float32)   # VAL-like data: same mean/std applied
    assert np.allclose(standardize(other, mean, std), (other - mean) / (std + 1e-8), atol=1e-6)
