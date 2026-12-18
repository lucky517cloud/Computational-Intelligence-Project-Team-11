import json
import os

import numpy as np
import pytest

from src.analysis import probes as P


def test_macro_f1_and_accuracy():
    y = np.array([0, 0, 1, 1, 2, 2])
    assert P.accuracy(y, y) == 1.0
    assert P.macro_f1(y, y, num_classes=3) == 1.0
    p = np.array([0, 0, 1, 1, 2, 1])
    assert P.accuracy(y, p) == pytest.approx(5 / 6)
    # class 2: tp=1 fp=0 fn=1 -> 2/3 ; class 1: tp=2 fp=1 fn=0 -> 0.8 ; class 0 -> 1
    assert P.macro_f1(y, p, num_classes=3) == pytest.approx((1 + 0.8 + 2 / 3) / 3)


def test_standardizer_fits_on_train_only():
    tr = np.random.RandomState(0).randn(500, 8) * 3 + 5
    va = np.random.RandomState(1).randn(100, 8) * 3 + 5
    mu, sd = P.fit_standardizer(tr)
    z = P.apply_standardizer(tr, mu, sd)
    assert np.allclose(z.mean(axis=0), 0, atol=1e-4)
    assert np.allclose(z.std(axis=0), 1, atol=1e-3)
    assert P.apply_standardizer(va, mu, sd).dtype == np.float32


def test_grids_respect_trial_limit():
    assert len(P.trial_grid("linear")) <= P.MAX_TRIALS
    assert len(P.trial_grid("mlp")) <= P.MAX_TRIALS


def test_select_best_prefers_earlier_on_tie():
    recs = [{"run_name": "a", "metrics_val": {"macro_f1": 0.5}},
            {"run_name": "b", "metrics_val": {"macro_f1": 0.7}},
            {"run_name": "c", "metrics_val": {"macro_f1": 0.7}}]
    assert P.select_best(recs)["run_name"] == "b"


def test_full_run_on_synthetic_means(tmp_path):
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
    for model in ["linear", "mlp"]:
        sel = P.main(["--model", model, "--weights", "w.weights.h5", "--latent_dim", str(d),
                      "--cache_dir", str(cache), "--runs_dir", str(tmp_path / "runs"),
                      "--selected_dir", str(tmp_path), "--checkpoint_dir", str(tmp_path / "ck"),
                      "--epochs", "30",
                      "--max_trials", "2"])
        assert sel["n_trials"] == 2
        assert sel["metrics_val"]["accuracy"] > 0.5      # clusters are well separated
        rec = json.load(open(tmp_path / "runs" / f"probe_{model}_t1.json"))
        for k in ["run_name", "study", "model", "member", "git_commit", "config", "seed",
                  "hardware", "training_time_sec", "peak_gpu_memory_mb", "metrics_val", "history"]:
            assert k in rec
        assert rec["table_id"] == "1.3"
        assert os.path.exists(tmp_path / f"probe_{model}_selected.json")
        assert os.path.exists(tmp_path / "ck" / f"probe_{model}_t1.weights.h5")


def test_label_efficiency_uses_only_subset(tmp_path):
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
    train_idx = np.arange(n) * 3 + 7                      # non-contiguous on purpose
    import csv
    def write(path, idx, lab, split):
        with open(path, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["index", "file", "label", "split"])
            for i, l in zip(idx, lab):
                w.writerow([int(i), f"f{i}", int(l), split])
    write(tmp_path / "train.csv", train_idx, ytr, "train")
    sub = np.arange(0, n, 10)
    write(tmp_path / "sub.csv", train_idx[sub], ytr[sub], "train")
    sel = {"config": {"learning_rate": 1e-3, "l2": 1e-3}}
    (tmp_path / "sel.json").write_text(json.dumps(sel))
    summ = P.main(["--model", "linear", "--weights", "w.weights.h5", "--latent_dim", str(d),
                   "--cache_dir", str(cache), "--runs_dir", str(tmp_path / "runs"),
                   "--selected_dir", str(tmp_path), "--checkpoint_dir", str(tmp_path / "ck"),
                   "--train_csv", str(tmp_path / "train.csv"), "--label_csv", str(tmp_path / "sub.csv"),
                   "--config_from", str(tmp_path / "sel.json"), "--epochs", "20"])
    assert summ["num_train_labels"] == 30
    rec = json.load(open(tmp_path / "runs" / "probe_linear_10pct_s123.json"))
    assert rec["table_id"] == "1.4"
    assert (tmp_path / "probe_linear_10pct_s42_selected.json").exists()
