"""Tests for src/evaluation/fid_monitor.py. No TensorFlow and no download needed: a small
fake feature extractor stands in for Inception (the real one is tested in test_fid_kid.py).
Run from the repo root:   python -m pytest tests/test_fid_monitor.py -v
"""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "evaluation"))
import fid_monitor as fm  # noqa: E402
from fid_kid import to_uint8  # noqa: E402

RNG = np.random.default_rng(0)
PROJ = RNG.standard_normal((64 * 64 * 3, 24)).astype(np.float32)


def fake_features(images, value_range="uint8", batch_size=50, weights=None):
    """Stand-in for inception_features: fixed random projection of the pixels."""
    x = to_uint8(images, value_range).reshape(len(images), -1).astype(np.float32) / 255.0
    return (x @ PROJ).astype(np.float64)


def real_images(n=300, seed=1):
    return np.random.default_rng(seed).integers(0, 256, (n, 64, 64, 3), dtype=np.uint8)


def make(tmp_path, gen, **kw):
    return fm.FIDMonitor(gen, real_images(), out_csv=tmp_path / "fid.csv",
                         cache_path=tmp_path / "stats.npz", feature_fn=fake_features,
                         min_images=kw.pop("min_images", 2048), **kw)


def same_distribution_generator(n=2048, seed=2):
    def g():  # real-like images, already mapped to [-1, 1]
        x = np.random.default_rng(seed).integers(0, 256, (n, 64, 64, 3)).astype(np.float32)
        return x / 127.5 - 1.0
    return g


def test_fid_small_for_same_distribution_and_large_for_noise_in_other_range(tmp_path):
    good = make(tmp_path, same_distribution_generator()).evaluate(step=1, epoch=1)
    def blank():  # a collapsed generator: every image is the same grey
        return np.zeros((2048, 64, 64, 3), np.float32)
    bad = make(tmp_path / "b", blank).evaluate(step=1, epoch=1)
    assert good["fid"] < bad["fid"]


def test_rejects_fewer_than_2048_generated_images(tmp_path):
    mon = make(tmp_path, same_distribution_generator(n=1000))
    with pytest.raises(ValueError, match="2048"):
        mon.evaluate(step=1)


def test_rejects_wrong_layout(tmp_path):
    mon = make(tmp_path, lambda: np.zeros((2048, 3, 64, 64), np.float32))   # NCHW
    with pytest.raises(ValueError, match="NHWC"):
        mon.evaluate(step=1)


def test_nan_images_do_not_crash_training_and_are_logged(tmp_path):
    mon = make(tmp_path, lambda: np.full((2048, 64, 64, 3), np.nan, np.float32))
    row = mon.evaluate(step=3, epoch=3)
    assert np.isnan(row["fid"]) and mon.best_step is None


def test_csv_best_tracking_and_resume_after_restart(tmp_path):
    seeds = iter([5, 6, 7])
    mon = make(tmp_path, lambda: same_distribution_generator(seed=next(seeds))())
    for e in (1, 2, 3):
        mon.evaluate(step=e * 100, epoch=e)
    assert len(mon.history) == 3 and sum(r["is_best"] for r in mon.history) >= 1
    # simulate a Colab restart: a new monitor on the same CSV continues the same curve
    mon2 = make(tmp_path, same_distribution_generator())
    assert len(mon2.history) == 3 and mon2.best_fid == pytest.approx(mon.best_fid)
    mon2.evaluate(step=400, epoch=4)
    assert len(mon2.history) == 4
    assert len((tmp_path / "fid.csv").read_text().strip().splitlines()) == 5   # header + 4


def test_real_stats_cache_reused_and_invalidated(tmp_path):
    a = make(tmp_path, same_distribution_generator())
    calls = []
    def counting(*args, **kw):
        calls.append(1)
        return fake_features(*args, **kw)
    fm.FIDMonitor(same_distribution_generator(), real_images(), out_csv=tmp_path / "x.csv",
                  cache_path=tmp_path / "stats.npz", feature_fn=counting)
    assert calls == []                                    # same images -> cache hit
    fm.FIDMonitor(same_distribution_generator(), real_images(seed=99), out_csv=tmp_path / "y.csv",
                  cache_path=tmp_path / "stats.npz", feature_fn=counting)
    assert calls == [1]                                   # different images -> recomputed


def test_keras_hook_logs_fid_and_respects_interval(tmp_path):
    mon = make(tmp_path, same_distribution_generator(), every_n_epochs=2, total_epochs=5)
    for epoch in range(5):                                # Keras passes 0-based epochs
        logs = {}
        mon.on_epoch_end(epoch, logs)
        assert ("fid" in logs) == (epoch + 1 in (1, 3, 5))
    assert [r["epoch"] for r in mon.history] == [1, 3, 5]


def test_plot_and_summary_files(tmp_path):
    mon = make(tmp_path, same_distribution_generator())
    mon.evaluate(step=1, epoch=1); mon.evaluate(step=2, epoch=2)
    assert Path(mon.plot(tmp_path / "fid.png")).stat().st_size > 0
    s = mon.save_summary()
    assert s["n_points"] == 2 and s["n_generated_per_point"] == 2048


def test_prior_generator_uses_fixed_noise_and_placeholder_shape():
    calls = []
    def decoder(z, training=False):
        calls.append(z.shape)
        return np.tanh(z[:, :1, None, None] * np.ones((1, 64, 64, 3), np.float32))
    g = fm.make_prior_generator(decoder, latent_dim=16, n=300, batch_size=128)
    assert np.array_equal(g(), g())                       # same noise every call
    assert g().shape == (300, 64, 64, 3)
    assert fm.make_placeholder_generator(n=10)().shape == (10, 64, 64, 3)


def test_sample_grid_logger_writes_png(tmp_path):
    imgs = np.random.default_rng(0).uniform(-1, 1, (64, 64, 64, 3)).astype(np.float32)
    log = fm.SampleGridLogger(lambda: imgs, out_dir=tmp_path, every_n_epochs=5)
    assert fm.make_grid(imgs).shape == (8 * 64, 8 * 64, 3)
    log.on_epoch_end(0)       # epoch 1 -> saved
    log.on_epoch_end(1)       # epoch 2 -> skipped
    assert [p.name for p in tmp_path.glob("*.png")] == ["grid_epoch_0001.png"]
