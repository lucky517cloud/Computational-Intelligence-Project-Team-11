"""Tests for src/experiments/check_fid_kid.py (smoke) and src/tools/arch_reference.py.
Need TensorFlow (skipped otherwise). Run from the repo root."""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tensorflow")
pytest.importorskip("scipy")
ROOT = Path(__file__).resolve().parents[1]
for sub in ("experiments", "tools", "models/classifiers"):
    sys.path.insert(0, str(ROOT / "src" / sub))
import arch_reference        # noqa: E402
import check_fid_kid         # noqa: E402


def test_fid_check_smoke_writes_a_csv(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, (80, 64, 64, 3), dtype=np.uint8)
    np.savez_compressed(tmp_path / "d.npz", x=x, y=np.arange(80) % 10)
    (tmp_path / "s").mkdir()
    pd.DataFrame({"index": range(80), "file": range(80), "label": np.arange(80) % 10,
                  "split": "train"}).to_csv(tmp_path / "s" / "train_indices.csv", index=False)
    out = tmp_path / "check.csv"
    rows = check_fid_kid.main(["--npz", str(tmp_path / "d.npz"), "--splits", str(tmp_path / "s"),
                               "--out", str(out), "--smoke"])
    assert len(rows) == 4 and all(np.isfinite(r[2]) for r in rows)
    with open(out) as f:
        assert next(csv.reader(f)) == ["comparison", "n", "fid", "kid_mean", "kid_std"]


def test_diagram_is_written_and_numbers_match_the_keras_model(tmp_path):
    total = arch_reference.draw(tmp_path / "arch.png")
    assert (tmp_path / "arch.png").stat().st_size > 5000
    from pretrained_reference import build_reference
    assert total == build_reference(10, 64, "ResNet50", weights=None).count_params()
