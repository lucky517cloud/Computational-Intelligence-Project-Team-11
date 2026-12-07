"""Data loader of the T42 project: read subset_64.npz and one split, in the range a model needs.

ICD (section 5.5) says the data loader must: load the arrays, load the split
indices, select the matching images and labels, keep every image tied to its
label, and keep TEST data out of training. This file does exactly that.

subset_64.npz (written by build_subset.py) holds
    x   (N, 64, 64, 3)  uint8, RGB, NHWC
    y   (N,)            integers 0..9 (card order, ICD section 5.2)
The same file is on the team's Google Drive. Pixels are stored as uint8
(0..255) to stay under the 200 MB limit of the brief. The ICD value range
[-1, 1] is applied HERE, when loading:

    "[-1,1]"  -> -1..1   (default, the ICD contract)
    "[0,1]"   ->  0..1   (needed for the Table 2.3 reconstruction MSE)
    "uint8"   ->  0..255 (as stored)
"""
from pathlib import Path

import numpy as np
import pandas as pd

VALUE_RANGES = ("uint8", "[0,1]", "[-1,1]")
DEFAULT_RANGE = "[-1,1]"            # ICD section 3: "Image Value Range [-1, 1]"
SPLIT_FOLDERS = ("data/splits", "results/splits")   # where the index CSVs may live


def read_arrays(npz_path):
    """Return a dict with 'images' and 'labels' (and 'wnids', 'filenames' if present).

    The team file uses the keys x / y; images / labels is accepted too.
    """
    data = np.load(npz_path)
    keys = set(data.files)
    out = {"images": data["images" if "images" in keys else "x"],
           "labels": data["labels" if "labels" in keys else "y"]}
    for k in ("wnids", "filenames"):
        if k in keys:
            out[k] = data[k]
    return out


def find_splits_dir(root=None):
    """Return the first folder (data/splits or results/splits) that holds train_indices.csv."""
    root = Path(root) if root else Path(__file__).resolve().parents[2]   # repo root
    for folder in SPLIT_FOLDERS:
        if (root / folder / "train_indices.csv").exists():
            return root / folder
    raise FileNotFoundError(f"train_indices.csv not found in {SPLIT_FOLDERS} under {root}")


def load_split(npz_path, indices_csv, value_range=DEFAULT_RANGE, final_eval=False):
    """Return (images, labels) of ONE split.

    images: (N, 64, 64, 3); uint8 for "uint8", float32 otherwise.
    labels: (N,) integers 0..9.
    final_eval: must be True to load the TEST split. This blocks TEST from being
        loaded by accident during training or tuning (ICD section 5.5).
    """
    if value_range not in VALUE_RANGES:
        raise ValueError(f"value_range must be one of {VALUE_RANGES}, got {value_range!r}")

    idx = pd.read_csv(indices_csv)
    is_test = Path(indices_csv).name.startswith("test") or (
        "split" in idx.columns and (idx["split"] == "test").any())
    if is_test and not final_eval:
        raise ValueError("TEST split requested: pass final_eval=True only for the final "
                         "evaluation, never for training or any decision.")

    arrays = read_arrays(npz_path)
    positions = idx["index"].to_numpy()                 # row numbers inside the big array
    x, y = arrays["images"][positions], arrays["labels"][positions]
    if "label" in idx.columns and not np.array_equal(idx["label"].to_numpy(), y):
        raise ValueError("labels in the index file do not match the array: wrong files?")

    if value_range == "uint8":
        return x, y
    x = x.astype(np.float32) / 255.0                    # 0..255 -> 0..1
    if value_range == "[-1,1]":
        x = x * 2.0 - 1.0                               # 0..1 -> -1..1
    return x, y


def to_01(x):
    """Map a [-1,1] array/tensor back to [0,1]"""
    return (x + 1.0) / 2.0
