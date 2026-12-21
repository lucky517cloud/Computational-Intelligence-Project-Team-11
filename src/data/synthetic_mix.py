"""Synthetic + 10% real data mixing pipeline for Milestone 2 Step 5 (Member 4 - Aya Mohamed Hasan).

Loads the fixed 10% labelled real training split (`labelled10pct_indices.csv`) in [-1, 1]
and mixes class-conditional synthetic images from Member 1's `.npz` archives (VAE-GAN or DDPM)
in balanced per-class proportions without ever touching the TEST split.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from src.data.classifier_data import load_split_arrays

IMAGE_KEY_CANDIDATES = ("images", "x", "samples", "data")
LABEL_KEY_CANDIDATES = ("labels", "y", "targets")


def _normalize_to_minus1_1(images: np.ndarray) -> np.ndarray:
    """Convert uint8 [0, 255], float [0, 1], or float [-1, 1] images to float32 [-1, 1]."""
    arr = np.asarray(images)
    if arr.ndim != 4 or arr.shape[1:] != (64, 64, 3):
        raise ValueError(f"Expected synthetic images shape (N, 64, 64, 3), got {arr.shape}")

    if arr.dtype == np.uint8:
        out = arr.astype(np.float32) / 127.5 - 1.0
    else:
        arr_f = arr.astype(np.float32)
        vmin, vmax = float(np.nanmin(arr_f)), float(np.nanmax(arr_f))
        if not np.isfinite(vmin) or not np.isfinite(vmax):
            raise ValueError("Synthetic image array contains NaN or Inf values.")
        if vmax > 1.5:
            out = arr_f / 127.5 - 1.0
        elif vmin >= -1e-4:
            out = arr_f * 2.0 - 1.0
        else:
            out = arr_f
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def load_synthetic_npz(
    synthetic_npz_path: str | Path,
    *,
    num_classes: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Load and validate class-conditional synthetic (images, labels) in [-1, 1]."""
    path = Path(synthetic_npz_path)
    if not path.is_file():
        raise FileNotFoundError(f"Synthetic archive not found: {path}")

    with np.load(path, allow_pickle=False) as archive:
        keys = set(archive.files)
        img_key = next((k for k in IMAGE_KEY_CANDIDATES if k in keys), None)
        lbl_key = next((k for k in LABEL_KEY_CANDIDATES if k in keys), None)
        if img_key is None or lbl_key is None:
            raise KeyError(
                f"Synthetic archive {path} must contain image key in {IMAGE_KEY_CANDIDATES} "
                f"and label key in {LABEL_KEY_CANDIDATES}; found keys={sorted(keys)}."
            )
        images = _normalize_to_minus1_1(archive[img_key])
        labels = np.asarray(archive[lbl_key]).reshape(-1).astype(np.int32)

    if len(images) != len(labels):
        raise ValueError(f"Mismatched synthetic images ({len(images)}) and labels ({len(labels)}).")
    if len(images) == 0:
        raise ValueError("Synthetic archive is empty.")
    if int(labels.min()) < 0 or int(labels.max()) >= num_classes:
        raise ValueError(f"Synthetic labels must be in [0, {num_classes - 1}], got [{labels.min()}, {labels.max()}].")
    return images, labels


def build_mixed_arrays(
    *,
    real_npz_path: str | Path,
    real_10pct_csv: str | Path,
    synthetic_npz_path: str | Path | None = None,
    mix_ratio: float = 1.0,
    seed: int = 42,
    num_classes: int = 10,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Combine 10% real training images with balanced per-class synthetic samples.

    `mix_ratio` specifies how many synthetic images to add per real image in each class:
    - `0.0`: 10% real baseline only (no synthetic images)
    - `1.0`: 1 synthetic image per real image (~1,100 real + ~1,100 synthetic)
    - `2.0`: 2 synthetic images per real image (~1,100 real + ~2,200 synthetic)
    """
    if mix_ratio < 0.0:
        raise ValueError(f"mix_ratio must be >= 0.0, got {mix_ratio}")

    x_real, y_real = load_split_arrays(real_npz_path, real_10pct_csv, allow_test=False)
    num_real = int(len(x_real))

    if mix_ratio == 0.0 or synthetic_npz_path is None:
        meta = {
            "num_real": num_real,
            "num_synthetic": 0,
            "num_total": num_real,
            "mix_ratio": 0.0,
            "synthetic_npz_path": None,
        }
        return x_real, y_real, meta

    x_synth_all, y_synth_all = load_synthetic_npz(synthetic_npz_path, num_classes=num_classes)
    rng = np.random.default_rng(seed)

    selected_x: list[np.ndarray] = [x_real]
    selected_y: list[np.ndarray] = [y_real]
    total_synth = 0

    for cls in range(num_classes):
        real_count_cls = int(np.sum(y_real == cls))
        target_synth_cls = int(round(real_count_cls * mix_ratio))
        if target_synth_cls <= 0:
            continue
        cls_indices = np.flatnonzero(y_synth_all == cls)
        if len(cls_indices) == 0:
            raise ValueError(f"Synthetic archive has 0 samples for class {cls}.")
        replace = len(cls_indices) < target_synth_cls
        chosen = rng.choice(cls_indices, size=target_synth_cls, replace=replace)
        selected_x.append(x_synth_all[chosen])
        selected_y.append(y_synth_all[chosen])
        total_synth += target_synth_cls

    x_mixed = np.concatenate(selected_x, axis=0).astype(np.float32)
    y_mixed = np.concatenate(selected_y, axis=0).astype(np.int32)
    perm = rng.permutation(len(x_mixed))
    x_mixed = x_mixed[perm]
    y_mixed = y_mixed[perm]

    meta = {
        "num_real": num_real,
        "num_synthetic": int(total_synth),
        "num_total": int(len(x_mixed)),
        "mix_ratio": float(mix_ratio),
        "synthetic_npz_path": str(synthetic_npz_path),
    }
    return x_mixed, y_mixed, meta


def make_mixed_tf_datasets(
    *,
    real_npz_path: str | Path,
    real_10pct_csv: str | Path,
    val_csv: str | Path,
    synthetic_npz_path: str | Path | None = None,
    mix_ratio: float = 1.0,
    batch_size: int = 128,
    seed: int = 42,
    num_classes: int = 10,
) -> tuple[tf.data.Dataset, tf.data.Dataset, dict[str, Any]]:
    """Build (train_ds, val_ds, mix_metadata) for Milestone 2 Step 5 training."""
    x_train, y_train, meta = build_mixed_arrays(
        real_npz_path=real_npz_path,
        real_10pct_csv=real_10pct_csv,
        synthetic_npz_path=synthetic_npz_path,
        mix_ratio=mix_ratio,
        seed=seed,
        num_classes=num_classes,
    )
    x_val, y_val = load_split_arrays(real_npz_path, val_csv, allow_test=False)
    meta["num_val"] = int(len(x_val))

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(buffer_size=len(x_train), seed=seed, reshuffle_each_iteration=True)
        .batch(batch_size, drop_remainder=False)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((x_val, y_val))
        .batch(batch_size, drop_remainder=False)
        .prefetch(tf.data.AUTOTUNE)
    )
    return train_ds, val_ds, meta
