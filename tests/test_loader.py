"""Tests for src/data/loader.py using a tiny fake dataset (no real data needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data"))
from loader import load_split, to_01  # noqa: E402


@pytest.fixture()
def tiny(tmp_path):
    x = np.zeros((4, 64, 64, 3), dtype=np.uint8)
    x[0], x[1], x[2], x[3] = 0, 255, 128, 64          # known pixel values
    y = np.array([0, 1, 2, 3])
    np.savez_compressed(tmp_path / "d.npz", x=x, y=y)
    pd.DataFrame({"index": [1, 3]}).to_csv(tmp_path / "split.csv", index=False)  # rows 1 and 3
    return tmp_path


def test_uint8_keeps_stored_values(tiny):
    x, y = load_split(tiny / "d.npz", tiny / "split.csv", "uint8")
    assert x.dtype == np.uint8 and x.shape == (2, 64, 64, 3)
    assert list(y) == [1, 3]                       # only the rows listed in the CSV
    assert x[0].max() == 255 and x[1].max() == 64


def test_zero_one_range(tiny):
    x, _ = load_split(tiny / "d.npz", tiny / "split.csv", "[0,1]")
    assert x.dtype == np.float32
    assert x.min() >= 0.0 and x.max() <= 1.0
    assert np.isclose(x[0].max(), 1.0)             # 255 -> 1.0


def test_minus_one_one_range(tiny):
    x, _ = load_split(tiny / "d.npz", tiny / "split.csv", "[-1,1]")
    assert x.min() >= -1.0 and x.max() <= 1.0
    assert np.isclose(x[0].max(), 1.0)             # 255 -> +1
    assert np.isclose(x[1].max(), 64 / 255 * 2 - 1)


def test_to_01_inverts_minus_one_one(tiny):
    a, _ = load_split(tiny / "d.npz", tiny / "split.csv", "[0,1]")
    b, _ = load_split(tiny / "d.npz", tiny / "split.csv", "[-1,1]")
    assert np.allclose(to_01(b), a, atol=1e-6)


def test_bad_range_name_raises(tiny):
    with pytest.raises(ValueError):
        load_split(tiny / "d.npz", tiny / "split.csv", "0-255")
