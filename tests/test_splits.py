"""Sanity checks on the committed split index files (results/splits/*.csv).

Run from the repo root:   python -m pytest tests/ -v
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data"))
from dataset import find_splits_dir  # noqa: E402

SPLITS = find_splits_dir(Path(__file__).resolve().parents[1])   # data/splits or results/splits


@pytest.fixture(scope="module")
def all_rows():
    return pd.concat([pd.read_csv(SPLITS / f"{s}_indices.csv")
                      for s in ["train", "val", "test"]])


def test_no_image_in_two_splits(all_rows):
    # Every file name appears exactly once across TRAIN, VAL and TEST.
    assert all_rows["file"].is_unique


def test_indices_are_unique_and_contiguous(all_rows):
    # The "index" column is the row number inside subset_64.npz: 0..N-1, no gaps.
    assert sorted(all_rows["index"]) == list(range(len(all_rows)))


def test_labels_are_0_to_9(all_rows):
    assert set(all_rows["label"]) == set(range(10))


def test_test_has_50_per_class(all_rows):
    counts = all_rows[all_rows.split == "test"].groupby("label").size()
    assert (counts == 50).all(), counts


def test_val_is_about_10_percent_of_each_class(all_rows):
    tv = all_rows[all_rows.split != "test"]                 # TRAIN + VAL only
    ratio = (tv[tv.split == "val"].groupby("label").size()
             / tv.groupby("label").size())
    assert ((ratio > 0.09) & (ratio < 0.11)).all(), ratio


def test_test_images_come_from_official_val_folder(all_rows):
    assert all_rows[all_rows.split == "test"]["file"].str.startswith("val/").all()
    assert not all_rows[all_rows.split != "test"]["file"].str.startswith("val/").any()


def test_labelled_10pct_is_inside_train_and_stratified():
    sub = pd.read_csv(SPLITS / "labelled10pct_indices.csv")
    train = pd.read_csv(SPLITS / "train_indices.csv")
    assert set(sub["index"]) <= set(train["index"])         # labels come only from TRAIN
    per_class = sub.groupby("label").size()
    expected = train.groupby("label").size() * 0.1
    assert ((per_class - expected).abs() <= 1).all()         # ~10 % of every class
