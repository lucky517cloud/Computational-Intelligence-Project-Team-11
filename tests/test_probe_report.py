import json

import numpy as np
import pytest

from src.analysis import probe_report as R
from src.analysis import probes as P


def test_per_class_metrics_and_confusions():
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 0, 1, 1, 2, 1])
    rows, cm = R.per_class_metrics(y, p, num_classes=3)
    assert rows[0]["f1"] == 1.0
    assert rows[2]["recall"] == pytest.approx(0.5)
    assert rows[1]["precision"] == pytest.approx(2 / 3)
    assert rows[2]["support"] == 2
    assert R.top_confusions(cm, top=1) == [(2, 1, 1)]
    # per-class F1 average equals the macro-F1 from probes.py
    assert np.mean([r["f1"] for r in rows]) == pytest.approx(P.macro_f1(y, p, 3))


def test_full_report_reproduces_trained_probe(tmp_path):
    pytest.importorskip("tensorflow")
    rng = np.random.RandomState(0)
    n, d = 300, 16
    ytr = rng.randint(0, 10, n)
    centers = rng.randn(10, d) * 3
    xtr = centers[ytr] + rng.randn(n, d)
    yva = rng.randint(0, 10, 100)
    xva = centers[yva] + rng.randn(100, d)
    cache = tmp_path / "cache"
    cache.mkdir()
    np.savez(cache / "w.weights.h5.means.npz", xtr=xtr, ytr=ytr, xva=xva, yva=yva)
    common = ["--weights", "w.weights.h5", "--latent_dim", str(d), "--cache_dir", str(cache),
              "--checkpoint_dir", str(tmp_path / "ck"), "--runs_dir", str(tmp_path / "runs"),
              "--selected_dir", str(tmp_path), "--epochs", "30", "--max_trials", "2"]
    for model in ["linear", "mlp"]:
        P.main(["--model", model] + common)
    out = R.main(["--weights", "w.weights.h5", "--latent_dim", str(d), "--cache_dir", str(cache),
                  "--checkpoint_dir", str(tmp_path / "ck"),
                  "--selected", str(tmp_path / "probe_linear_selected.json"),
                  str(tmp_path / "probe_mlp_selected.json"),
                  "--out_dir", str(tmp_path / "fig"), "--summary", str(tmp_path / "s.json")])
    assert len(out) == 2
    for run, s in out.items():
        assert s["reproduces_recorded_numbers"]
        assert len(s["per_class"]) == 10
        assert (tmp_path / "fig" / f"{run}_val_confusion.png").exists()
    assert json.load(open(tmp_path / "s.json")).keys() == out.keys()
