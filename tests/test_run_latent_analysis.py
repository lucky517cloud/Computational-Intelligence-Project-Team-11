import numpy as np
import pytest

from src.analysis.latent import class_overlap_matrix, most_overlapping_pairs


def test_class_overlap_matrix_separated_vs_mixed():
    rng = np.random.default_rng(0)
    centers = rng.normal(0, 10, size=(10, 8))
    labels = np.repeat(np.arange(10), 30)
    means = centers[labels] + rng.normal(0, 0.1, size=(300, 8))
    separated = class_overlap_matrix(means, labels, k=5)
    assert np.allclose(separated.sum(axis=1), 1.0)
    assert np.allclose(np.diag(separated), 1.0)           # neighbours are all from the same class

    mixed_means = means.copy()
    mixed_means[labels == 1] = centers[0] + rng.normal(0, 0.1, size=(30, 8))   # class 1 sits on class 0
    mixed = class_overlap_matrix(mixed_means, labels, k=5)
    top = most_overlapping_pairs(mixed, top=1)[0]
    assert (top[0], top[1]) == (0, 1) and top[2] > 0.3


def test_full_pipeline_on_a_tiny_dataset(tmp_path):
    pytest.importorskip("tensorflow")
    from src.models.vae.vae import VAE
    from src.analysis.run_latent_analysis import main

    rng = np.random.default_rng(1)
    x = rng.integers(0, 256, size=(100, 64, 64, 3), dtype=np.uint8)
    y = np.arange(100) % 10
    np.savez(tmp_path / "d.npz", x=x, y=y)
    with open(tmp_path / "val.csv", "w") as f:
        f.write("index,file,label,split\n")
        for i in range(100):
            f.write(f"{i},n0/img{i}.JPEG,{y[i]},val\n")

    vae = VAE(latent_dim=16)
    vae(np.zeros((1, 64, 64, 3), dtype="float32"))
    vae.save_weights(tmp_path / "vae.weights.h5")

    summary = main(["--run_name", "tiny", "--weights", str(tmp_path / "vae.weights.h5"),
                    "--latent_dim", "16", "--npz", str(tmp_path / "d.npz"),
                    "--val_csv", str(tmp_path / "val.csv"), "--out_dir", str(tmp_path / "out"),
                    "--threshold", "0.0", "--k", "5",
                    "--standardize", "--train_csv", str(tmp_path / "val.csv")])
    assert summary["n_images"] == 100 and summary["latent_dim"] == 16
    for name in ["active_units.png", "tsne.png", "umap.png", "traversals.png",
                 "interpolations.png", "class_overlap.png", "hubs.png",
                 "class_overlap_std.png", "latent_summary.json"]:
        assert (tmp_path / "out" / f"tiny_{name}").exists(), name
