"""Unit tests for Milestone 2 Step 5 synthetic mixing and augmentation runner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data.synthetic_mix import build_mixed_arrays, load_synthetic_npz
from src.experiments.run_augmentation import build_classifier_from_config


def _make_dummy_dataset(tmp_path: Path) -> tuple[Path, Path, Path]:
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, size=(100, 64, 64, 3), dtype=np.uint8)
    labels = np.repeat(np.arange(10, dtype=np.int32), 10)
    npz_path = tmp_path / "subset_64.npz"
    np.savez(npz_path, images=images, labels=labels)

    # 3 real samples per class = 30 total
    real_10pct_idx = np.concatenate([np.arange(c * 10, c * 10 + 3) for c in range(10)])
    real_csv = tmp_path / "labelled10pct_indices.csv"
    real_csv.write_text("index,label\n" + "\n".join(f"{i},{labels[i]}" for i in real_10pct_idx) + "\n")

    test_idx = np.arange(90, 100)
    test_csv = tmp_path / "test_indices.csv"
    test_csv.write_text("index,label\n" + "\n".join(f"{i},{labels[i]}" for i in test_idx) + "\n")
    return npz_path, real_csv, test_csv


def test_load_synthetic_npz_normalizes_uint8_and_float01(tmp_path: Path) -> None:
    imgs_u8 = np.zeros((20, 64, 64, 3), dtype=np.uint8)
    imgs_u8[0] = 255
    lbls = np.repeat(np.arange(10, dtype=np.int32), 2)
    p_u8 = tmp_path / "synth_u8.npz"
    np.savez(p_u8, images=imgs_u8, labels=lbls)

    x, y = load_synthetic_npz(p_u8)
    assert x.dtype == np.float32
    assert np.isclose(x[0].max(), 1.0)
    assert np.isclose(x[1].min(), -1.0)
    assert y.shape == (20,)


def test_build_mixed_arrays_balanced_and_deterministic(tmp_path: Path) -> None:
    npz_path, real_csv, _ = _make_dummy_dataset(tmp_path)
    synth_imgs = np.ones((50, 64, 64, 3), dtype=np.float32) * 0.5
    synth_lbls = np.repeat(np.arange(10, dtype=np.int32), 5)
    synth_path = tmp_path / "synth.npz"
    np.savez(synth_path, samples=synth_imgs, targets=synth_lbls)

    x1, y1, meta1 = build_mixed_arrays(
        real_npz_path=npz_path,
        real_10pct_csv=real_csv,
        synthetic_npz_path=synth_path,
        mix_ratio=1.0,
        seed=42,
    )
    x2, y2, _ = build_mixed_arrays(
        real_npz_path=npz_path,
        real_10pct_csv=real_csv,
        synthetic_npz_path=synth_path,
        mix_ratio=1.0,
        seed=42,
    )
    assert meta1["num_real"] == 30
    assert meta1["num_synthetic"] == 30
    assert meta1["num_total"] == 60
    assert np.array_equal(x1, x2)
    assert np.array_equal(y1, y2)
    for cls in range(10):
        assert int(np.sum(y1 == cls)) == 6


def test_build_mixed_arrays_blocks_test_split(tmp_path: Path) -> None:
    npz_path, _, test_csv = _make_dummy_dataset(tmp_path)
    with pytest.raises(ValueError, match="TEST split"):
        build_mixed_arrays(real_npz_path=npz_path, real_10pct_csv=test_csv, mix_ratio=0.0)


def test_build_classifier_from_config_all_three_families() -> None:
    for cfg in (
        {"parent_run": "effnet_t08_lr3e-3_nose", "model": {"input_shape": [64, 64, 3], "num_classes": 10}},
        {"parent_run": "resnet_t02_lr1e-3", "model": {"input_shape": [64, 64, 3], "num_classes": 10}},
        {"parent_run": "vit_t04_patch4", "model": {"input_shape": [64, 64, 3], "num_classes": 10}},
    ):
        model, trainable, total = build_classifier_from_config(cfg)
        assert trainable > 0 and total >= trainable
        out = model(np.zeros((2, 64, 64, 3), dtype=np.float32), training=False)
        assert out.shape == (2, 10)
