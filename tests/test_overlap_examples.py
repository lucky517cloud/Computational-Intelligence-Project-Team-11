import csv
import json

import numpy as np

from src.analysis import overlap_examples as O


def test_pick_queries_prefers_images_with_most_b_neighbours():
    labels = np.array([0, 0, 0, 1, 1, 1])
    idx = np.array([[3, 4], [1, 2], [0, 1], [0, 1], [0, 5], [3, 4]])   # neighbours of every image
    chosen, counts = O.pick_queries(idx, labels, class_a=0, class_b=1, n=2)
    assert chosen.tolist() == [0, 1] and counts.tolist() == [2, 0]
    stats = O.pair_statistics(idx, labels, 0, 1)
    assert stats["images_with_at_least_half_neighbours_in_b"] == 1 / 3
    assert abs(stats["mean_share_of_neighbours"] - 1 / 3) < 1e-9


def test_neighbour_indices_exclude_the_point_itself():
    z = np.random.RandomState(0).randn(30, 8)
    idx = O.neighbour_indices(z, k=5)
    assert idx.shape == (30, 5)
    assert not (idx == np.arange(30)[:, None]).any()


def test_full_run_on_synthetic_data(tmp_path):
    rng = np.random.RandomState(0)
    n_tr, n_va, d = 400, 200, 12
    ytr, yva = rng.randint(0, 10, n_tr), rng.randint(0, 10, n_va)
    centers = rng.randn(10, d) * 2
    xtr, xva = centers[ytr] + rng.randn(n_tr, d), centers[yva] + rng.randn(n_va, d)
    cache = tmp_path / "cache"
    cache.mkdir()
    np.savez(cache / "w.weights.h5.means.npz", xtr=xtr, ytr=ytr, xva=xva, yva=yva)
    # a tiny dataset file whose VAL part matches the cached labels
    x_all = rng.randint(0, 256, (n_va, 64, 64, 3)).astype(np.uint8)
    np.savez(tmp_path / "d.npz", x=x_all, y=yva)
    with open(tmp_path / "val.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "file", "label", "split"])
        for i in range(n_va):
            w.writerow([i, f"f{i}", int(yva[i]), "val"])
    out = O.main(["--weights", "w.weights.h5", "--latent_dim", str(d), "--cache_dir", str(cache),
                  "--npz", str(tmp_path / "d.npz"), "--val_csv", str(tmp_path / "val.csv"),
                  "--pairs", "0:2", "1:0", "--out_dir", str(tmp_path / "fig"), "--n_queries", "3"])
    assert set(out) == {"agama->horned viper", "boa constrictor->agama"}
    assert (tmp_path / "fig" / "vae_z256_overlap_0_2.png").exists()
    assert (tmp_path / "fig" / "vae_z256_overlap_1_0.png").exists()
    assert json.load(open(tmp_path / "fig" / "vae_z256_overlap_examples.json")).keys() == out.keys()
