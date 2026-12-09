"""Smoke test of the pretrained-reference pipeline: random weights, 4 steps, fake data.
It checks the code (trials, run records, selection, single TEST evaluation), not accuracy.
Needs TensorFlow, scikit-learn, pyyaml. Run from the repo root:  python -m pytest tests/test_reference.py -v
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tensorflow")
pytest.importorskip("sklearn")
yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "experiments"))
import run_reference  # noqa: E402


@pytest.fixture()
def fake(tmp_path):
    rng = np.random.default_rng(0)
    n = 60
    x = rng.integers(0, 256, (n, 64, 64, 3), dtype=np.uint8)
    y = np.arange(n) % 10
    np.savez_compressed(tmp_path / "subset_64.npz", x=x, y=y)
    splits = tmp_path / "splits"
    splits.mkdir()
    for name, rows in {"train": range(0, 40), "val": range(40, 50), "test": range(50, 60)}.items():
        pd.DataFrame({"index": list(rows), "file": [f"f{i}" for i in rows], "label": y[list(rows)],
                      "split": name}).to_csv(splits / f"{name}_indices.csv", index=False)
    cfg = {"reference": {"backbone": "MobileNetV2", "weights": "imagenet", "num_classes": 10, "dropout": 0.1},
           "training": {"seed": 0, "batch_size": 64, "max_steps": 3000, "eval_every": 150,
                        "patience": 5, "optimizer": "adam"},
           "trials": [{"name": "t1", "input_size": 64, "lr": 1e-3}, {"name": "t2", "input_size": 64, "lr": 1e-4}]}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    return tmp_path


def _args(fake, *extra):
    return ["--config", str(fake / "cfg.yaml"), "--npz", str(fake / "subset_64.npz"),
            "--splits", str(fake / "splits"), "--runs-dir", str(fake / "runs"),
            "--ckpt-dir", str(fake / "ckpt"), "--member", "tester", "--smoke", *extra]


def test_trials_write_run_records_and_selection(fake):
    run_reference.main(_args(fake))
    rec = json.loads((fake / "runs" / "ref_t1.json").read_text())
    for key in ["member", "commit", "seed", "config", "gpu", "train_time_s", "peak_gpu_mb",
                "parameters", "val_accuracy", "val_macro_f1", "inference_s_per_image"]:
        assert key in rec                                       # fields required by the brief
    assert rec["member"] == "tester" and rec["steps_run"] <= 4
    sel = json.loads((fake / "runs" / "ref_selection.json").read_text())
    assert sel["best_trial"] == "t1" and Path(sel["checkpoint"]).exists()


def test_resume_skips_finished_trials(fake, capsys):
    run_reference.main(_args(fake))
    run_reference.main(_args(fake))
    assert "skip t1: record exists" in capsys.readouterr().out


def test_test_split_is_evaluated_only_once(fake):
    run_reference.main(_args(fake))
    run_reference.main(_args(fake, "--test"))
    out = json.loads((fake / "runs" / "ref_test.json").read_text())
    assert 0.0 <= out["test_accuracy"] <= 1.0 and "test_macro_f1" in out
    with pytest.raises(SystemExit):
        run_reference.main(_args(fake, "--test"))               # second TEST run is refused


def test_more_than_eight_trials_is_rejected(fake):
    cfg = yaml.safe_load((fake / "cfg.yaml").read_text())
    cfg["trials"] = [{"name": f"t{i}", "input_size": 64, "lr": 1e-3} for i in range(9)]
    (fake / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        run_reference.main(_args(fake))
