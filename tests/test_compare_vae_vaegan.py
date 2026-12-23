"""Tests for the VAE vs. VAE-GAN comparison helpers and Table 2.4 (no TensorFlow needed)."""
import json
import os

import numpy as np
import pytest

from src.analysis import compare_vae_vaegan as C


def test_val_examples_are_fixed_and_one_per_class():
    labels = np.repeat(np.arange(10), 20)
    a = C.pick_val_examples(labels, per_class=1, seed=0)
    b = C.pick_val_examples(labels, per_class=1, seed=0)
    assert a == b                                   # same images for both models
    assert sorted(labels[a].tolist()) == list(range(10))


def test_pair_indices_belong_to_the_right_classes():
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(10), 15)
    means = rng.normal(size=(150, 4)) + labels[:, None]
    pairs = C.pick_pair_indices(means, labels, [(0, 1), (5, 6)])
    assert [(labels[i], labels[j]) for i, j in pairs] == [(0, 1), (5, 6)]


def test_mse_and_active_units():
    x = np.zeros((2, 4, 4, 3))
    assert C.mse_01(x, x) == 0.0
    assert C.mse_01(-np.ones_like(x), np.ones_like(x)) == pytest.approx(1.0)
    means = np.zeros((100, 3))
    means[:, 0] = np.linspace(-1, 1, 100)           # variance ~0.34 -> active
    means[:, 1] = np.linspace(-0.05, 0.05, 100)      # variance < 0.01 -> inactive
    assert C.active_units(means) == 1


def test_linear_cka_identity_and_rotation():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(200, 8))
    q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    assert C.linear_cka(a, a) == pytest.approx(1.0)
    assert C.linear_cka(a, 3 * a @ q) == pytest.approx(1.0)      # invariant to rotation/scale
    assert C.linear_cka(a, rng.normal(size=(200, 8))) < 0.3


def _write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f)


def test_table_rows_from_records(tmp_path):
    res = tmp_path / "results"
    _write(str(res / "probe_linear_selected.json"), {"selected_run": "probe_linear_t7"})
    _write(str(res / "probe_linear_vaegan_selected.json"), {"selected_run": "probe_linear_vaegan"})
    _write(str(res / "runs/probe_linear_t7.json"), {"metrics_val": {"accuracy": 0.4, "macro_f1": 0.39}})
    _write(str(res / "runs/probe_linear_vaegan.json"), {"metrics_val": {"accuracy": 0.45, "macro_f1": 0.44}})
    _write(str(res / "test/probe_linear_t7_test.json"), {"metrics_test": {"accuracy": 0.38, "macro_f1": 0.37}})
    _write(str(res / "summary.json"), {"vae": {"active_units": 256, "val_mse_01": 0.0131},
                                       "vaegan": {"active_units": 256, "val_mse_01": 0.0114}})
    rows, warnings = C.build_table_rows(str(res / "runs"), str(res / "test"), str(res),
                                        str(res / "summary.json"))
    assert rows[0]["val_macro_f1"] == "0.3900" and rows[0]["test_accuracy"] == "0.3800"
    assert rows[1]["val_accuracy"] == "0.4500" and rows[1]["test_accuracy"] == ""   # TEST not run
    assert rows[1]["val_mse_01"] == "0.01140"
    assert any("TEST not run" in w for w in warnings)
    C.write_table(rows, str(tmp_path / "t.csv"), str(tmp_path / "t.md"))
    assert "VAE-GAN" in (tmp_path / "t.md").read_text()


def test_dry_run_summary_is_flagged(tmp_path):
    _write(str(tmp_path / "s.json"), {"dry_run": True})
    _, warnings = C.build_table_rows(str(tmp_path), str(tmp_path), str(tmp_path), str(tmp_path / "s.json"))
    assert any("DRY RUN" in w for w in warnings)
