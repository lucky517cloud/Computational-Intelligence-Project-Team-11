"""Load a split (TRAIN / VAL) of the project dataset for the analysis code.

The dataset file (data/processed/subset_64.npz) stores
    x: (N, 64, 64, 3) uint8 in 0..255     (uint8 keeps the file under 200 MB)
    y: (N,) int labels 0..9
and the split CSV files (data/splits/*.csv) have the columns
    index,file,label,split
where `index` is the row of x / y.

The uint8 -> float32 conversion below is the SAME formula Member 2 uses in
src/experiments/run_vae.py (x / 127.5 - 1), so the encoder sees the same
images it was trained on.

Temporary helper: replace it with Member 1's src/data/dataset.py when that
file exists.
"""
import csv

import numpy as np


def to_minus1_1(images):
    """uint8 0..255 -> float32 in [-1, 1] (ICD data contract)."""
    if images.dtype == np.uint8:
        return images.astype("float32") / 127.5 - 1.0
    return images.astype("float32")


def read_split_csv(csv_path, allow_test=False):
    """Return (indices, labels) from a split CSV. TEST is blocked by default."""
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "index" not in rows[0]:
        raise ValueError(f"{csv_path}: expected a header with an 'index' column")
    splits = {r.get("split", "").strip().lower() for r in rows}
    if "test" in splits and not allow_test:
        raise ValueError("TEST indices must not be used for analysis or any decision "
                         "(protocol rule). Pass allow_test=True only for the final evaluation.")
    indices = np.array([int(r["index"]) for r in rows], dtype=np.int64)
    labels = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    return indices, labels


def load_split(npz_path, csv_path, images_key="x", labels_key="y", allow_test=False):
    """Load one split. Returns images float32 (N, 64, 64, 3) in [-1, 1] and labels (N,)."""
    indices, csv_labels = read_split_csv(csv_path, allow_test=allow_test)
    with np.load(npz_path) as data:
        x, y = data[images_key], data[labels_key]
    if not (y[indices] == csv_labels).all():
        raise ValueError("labels in the CSV do not match the labels in the NPZ")
    return to_minus1_1(x[indices]), y[indices]
