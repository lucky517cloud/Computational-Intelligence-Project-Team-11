"""The file subset_64.npz stores uint8 pixels (0..255) on purpose: it keeps the
file small (< 200 MB) and keeps the published SHA-256 valid. Each model picks
its own range 
"""
import numpy as np
import pandas as pd

VALUE_RANGES = ("uint8", "[0,1]", "[-1,1]")


def load_split(npz_path, indices_csv, value_range="[-1,1]"):
    """Return (images, labels) of one split.

    images: shape (N, 64, 64, 3). dtype uint8 for "uint8", else float32.
    labels: shape (N,), integers 0..9 (card order).
    """
    if value_range not in VALUE_RANGES:
        raise ValueError(f"value_range must be one of {VALUE_RANGES}, got {value_range!r}")

    data = np.load(npz_path)
    positions = pd.read_csv(indices_csv)["index"].to_numpy()  # row numbers in the big array
    x, y = data["x"][positions], data["y"][positions]

    if value_range == "uint8":
        return x, y
    x = x.astype(np.float32) / 255.0          # 0..255 -> 0..1
    if value_range == "[-1,1]":
        x = x * 2.0 - 1.0                     # 0..1 -> -1..1
    return x, y


def to_01(x):
    """Map a [-1,1] array/tensor back to [0,1]"""
    return (x + 1.0) / 2.0
