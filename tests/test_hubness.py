import numpy as np

from src.analysis.latent import (standardize, k_occurrence, hub_summary,
                                 distance_to_center_by_class, class_overlap_matrix,
                                 plot_hub_examples)


def _cloud_with_central_hub(seed=0):
    rng = np.random.default_rng(seed)
    means = rng.normal(0, 1, size=(200, 16)).astype("float32")
    means[0] = 0.0                      # image 0 sits exactly at the centre
    labels = np.arange(200) % 10
    return means, labels


def test_central_point_is_a_hub():
    means, labels = _cloud_with_central_hub()
    counts = k_occurrence(means, k=10)
    assert counts.shape == (200,)
    assert counts.sum() == 200 * 10                     # every image lists 10 neighbours
    assert int(np.argmax(counts)) == 0 or counts[0] > counts.mean() * 3
    summary = hub_summary(counts, labels, top=20)
    assert abs(sum(summary["top_hub_class_share"].values()) - 1.0) < 1e-6


def test_distance_to_center_by_class_orders_classes():
    rng = np.random.default_rng(1)
    labels = np.repeat(np.arange(10), 20)
    means = rng.normal(0, 1, size=(200, 8)) * (1 + labels[:, None])   # class 9 is the widest
    d = distance_to_center_by_class(means, labels)
    assert d["agama"] < d["bubble"]


def test_standardize_uses_reference_statistics():
    rng = np.random.default_rng(2)
    ref = rng.normal(5, 3, size=(500, 4))
    z = standardize(ref, ref)
    assert np.allclose(z.mean(axis=0), 0, atol=1e-6) and np.allclose(z.std(axis=0), 1, atol=1e-3)
    shifted = standardize(ref + 3.0, ref)
    assert np.allclose(shifted.mean(axis=0), 1.0, atol=0.15)    # +3 over std 3


def test_cosine_overlap_rows_sum_to_one_and_hub_plot_saved(tmp_path):
    means, labels = _cloud_with_central_hub()
    overlap = class_overlap_matrix(means, labels, k=5, metric="cosine")
    assert np.allclose(overlap.sum(axis=1), 1.0)
    images = np.random.default_rng(3).uniform(-1, 1, size=(200, 64, 64, 3)).astype("float32")
    plot_hub_examples(images, labels, k_occurrence(means, k=5), top=12,
                      out_path=tmp_path / "hubs.png")
    assert (tmp_path / "hubs.png").exists()
