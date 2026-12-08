import json

import numpy as np
import pytest

from src.analysis import evaluate_test as E
from src.analysis import probes as P


def test_refuses_without_final():
    with pytest.raises(SystemExit):
        E.main(["--name", "x", "--predictions", "p.npz"])


def test_most_confused_pair_adds_both_directions():
    cm = np.zeros((10, 10), dtype=int)
    cm[0, 2], cm[2, 0], cm[1, 3] = 4, 5, 8
    pair = E.most_confused_pair(cm)
    assert pair["classes"] == ["agama", "horned viper"] and pair["errors"] == 9


def test_test_csv_must_contain_only_test_rows(tmp_path):
    good, bad = tmp_path / "t.csv", tmp_path / "v.csv"
    good.write_text("index,file,label,split\n0,a,1,test\n")
    bad.write_text("index,file,label,split\n0,a,1,val\n")
    E.assert_test_csv(str(good))
    with pytest.raises(ValueError):
        E.assert_test_csv(str(bad))


def test_mode_b_runs_once_only(tmp_path):
    y = np.array([0, 0, 2, 2, 1, 1])
    np.savez(tmp_path / "p.npz", y_true=y, y_pred=np.array([0, 2, 2, 0, 1, 1]))
    args = ["--final", "--name", "m", "--predictions", str(tmp_path / "p.npz"),
            "--out_dir", str(tmp_path / "t"), "--figure_dir", str(tmp_path / "f")]
    out = E.main(args)
    assert out["m"]["metrics_test"]["accuracy"] == pytest.approx(4 / 6)
    assert (tmp_path / "f" / "m_test_confusion.png").exists()
    with pytest.raises(FileExistsError):
        E.main(args)                                        # the second TEST run is refused


def test_probe_mode_with_synthetic_test_data(tmp_path, monkeypatch):
    pytest.importorskip("tensorflow")
    rng = np.random.RandomState(0)
    n, d = 300, 16
    centers = rng.randn(10, d) * 3
    ytr, yva, yte = (rng.randint(0, 10, k) for k in (n, 100, 120))
    xtr, xva, xte = (centers[y] + rng.randn(len(y), d) for y in (ytr, yva, yte))
    cache = tmp_path / "cache"
    cache.mkdir()
    np.savez(cache / "w.weights.h5.means.npz", xtr=xtr, ytr=ytr, xva=xva, yva=yva)
    common = ["--weights", "w.weights.h5", "--latent_dim", str(d), "--cache_dir", str(cache),
              "--checkpoint_dir", str(tmp_path / "ck"), "--runs_dir", str(tmp_path / "runs"),
              "--selected_dir", str(tmp_path), "--epochs", "30", "--max_trials", "2"]
    P.main(["--model", "linear"] + common)
    monkeypatch.setattr(E, "encode_test_means", lambda args: (xte, yte))   # no real TEST data here
    out = E.main(["--final", "--test_csv", "unused.csv", "--weights", "w.weights.h5",
                  "--latent_dim", str(d), "--cache_dir", str(cache),
                  "--checkpoint_dir", str(tmp_path / "ck"),
                  "--selected", str(tmp_path / "probe_linear_selected.json"),
                  "--out_dir", str(tmp_path / "t"), "--figure_dir", str(tmp_path / "f")])
    (run, summary), = out.items()
    assert summary["metrics_test"]["accuracy"] > 0.5 and summary["split"] == "test"
    assert json.load(open(tmp_path / "t" / f"{run}_test.json"))["table_id"] == "1.3"
