"""Tests for src/data/dataset.py using a tiny fake dataset (no real data needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data"))
from dataset import load_split, read_arrays, to_01  # noqa: E402


def _make(tmp_path, keys=("x", "y")):   # x / y = layout of the team file subset_64.npz
    x = np.zeros((4, 64, 64, 3), dtype=np.uint8)
    x[0], x[1], x[2], x[3] = 0, 255, 128, 64          # known pixel values
    y = np.array([0, 1, 2, 3])
    extra = {"wnids": np.array(["a", "b", "c", "d"]), "filenames": np.array(["f0", "f1", "f2", "f3"])}
    kw = {keys[0]: x, keys[1]: y}
    if keys[0] == "images":
        kw.update(extra)
    np.savez_compressed(tmp_path / "d.npz", **kw)
    pd.DataFrame({"index": [1, 3], "label": [1, 3], "split": ["train", "train"]}).to_csv(
        tmp_path / "train_indices.csv", index=False)
    pd.DataFrame({"index": [0, 2], "label": [0, 2], "split": ["test", "test"]}).to_csv(
        tmp_path / "test_indices.csv", index=False)
    return tmp_path


@pytest.fixture()
def tiny(tmp_path):
    return _make(tmp_path)


def test_default_range_is_minus_one_one(tiny):
    x, y = load_split(tiny / "d.npz", tiny / "train_indices.csv")   # ICD default
    assert x.dtype == np.float32 and x.shape == (2, 64, 64, 3)
    assert x.min() >= -1.0 and x.max() <= 1.0
    assert list(y) == [1, 3]                       # only the rows listed in the CSV
    assert np.isclose(x[0].max(), 1.0)             # 255 -> +1
    assert np.isclose(x[1].max(), 64 / 255 * 2 - 1)


def test_uint8_keeps_stored_values(tiny):
    x, _ = load_split(tiny / "d.npz", tiny / "train_indices.csv", "uint8")
    assert x.dtype == np.uint8 and x[0].max() == 255 and x[1].max() == 64


def test_zero_one_range(tiny):
    x, _ = load_split(tiny / "d.npz", tiny / "train_indices.csv", "[0,1]")
    assert x.min() >= 0.0 and x.max() <= 1.0 and np.isclose(x[0].max(), 1.0)


def test_to_01_inverts_minus_one_one(tiny):
    a, _ = load_split(tiny / "d.npz", tiny / "train_indices.csv", "[0,1]")
    b, _ = load_split(tiny / "d.npz", tiny / "train_indices.csv", "[-1,1]")
    assert np.allclose(to_01(b), a, atol=1e-6)


def test_bad_range_name_raises(tiny):
    with pytest.raises(ValueError):
        load_split(tiny / "d.npz", tiny / "train_indices.csv", "0-255")


def test_test_split_is_blocked_unless_final_eval(tiny):
    with pytest.raises(ValueError):
        load_split(tiny / "d.npz", tiny / "test_indices.csv")
    x, y = load_split(tiny / "d.npz", tiny / "test_indices.csv", final_eval=True)
    assert list(y) == [0, 2]


def test_mismatched_labels_are_detected(tiny):
    pd.DataFrame({"index": [1, 3], "label": [9, 9], "split": ["train", "train"]}).to_csv(
        tiny / "bad_indices.csv", index=False)
    with pytest.raises(ValueError):
        load_split(tiny / "d.npz", tiny / "bad_indices.csv")


def test_icd_style_keys_and_metadata_are_also_read(tmp_path):
    _make(tmp_path, keys=("images", "labels"))
    a = read_arrays(tmp_path / "d.npz")
    assert set(a) == {"images", "labels", "wnids", "filenames"}
    assert len(a["images"]) == len(a["labels"]) == len(a["wnids"]) == len(a["filenames"])


def test_team_file_layout_x_y(tiny):
    a = read_arrays(tiny / "d.npz")
    assert set(a) == {"images", "labels"} and a["images"].shape == (4, 64, 64, 3)
