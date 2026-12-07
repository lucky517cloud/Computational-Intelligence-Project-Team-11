"""Classifier data loader wrapper wired to Member 1's `src/data/dataset.py` (Member 4 - Aya Mohamed Hasan).

Delegates split loading, [-1, 1] range scaling, and TEST-split blocking directly
to `src.data.dataset.load_split` (ICD Section 5.5).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf

from src.data.dataset import find_splits_dir, load_split


def resolve_split_csv(csv_path: str | Path) -> Path:
    """Resolve split CSV path, falling back to `find_splits_dir()` if needed."""
    candidate = Path(csv_path)
    if candidate.exists():
        return candidate
    splits_dir = find_splits_dir()
    fallback = splits_dir / candidate.name
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Split CSV not found at {str(candidate)!r} or {str(fallback)!r}")


def load_split_arrays(
    npz_path: str | Path,
    csv_path: str | Path,
    *,
    allow_test: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Load preprocessed (images, labels) arrays in [-1, 1] via Member 1's `load_split`."""
    resolved_csv = resolve_split_csv(csv_path)
    try:
        images, labels = load_split(
            npz_path=npz_path,
            indices_csv=resolved_csv,
            value_range="[-1,1]",
            final_eval=allow_test,
        )
    except ValueError as exc:
        if "TEST split requested" in str(exc):
            raise ValueError(
                "Protocol violation blocked: TEST split cannot be loaded during training, "
                "hyperparameter tuning, or model selection. Pass allow_test=True only for final evaluation."
            ) from exc
        raise

    if images.ndim != 4 or images.shape[1:] != (64, 64, 3):
        raise ValueError(f"Expected images shape (N, 64, 64, 3), got {images.shape}")

    return images.astype(np.float32), labels.astype(np.int32)


def make_tf_datasets(
    *,
    npz_path: str | Path,
    train_csv: str | Path,
    val_csv: str | Path,
    batch_size: int = 128,
    seed: int = 0,
) -> tuple[tf.data.Dataset, tf.data.Dataset, int, int]:
    """Build deterministic (train_ds, val_ds, num_train, num_val) for Trainer."""
    x_train, y_train = load_split_arrays(npz_path, train_csv, allow_test=False)
    x_val, y_val = load_split_arrays(npz_path, val_csv, allow_test=False)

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
    return train_ds, val_ds, len(x_train), len(x_val)
