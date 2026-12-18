import numpy as np
import pytest

from src.analysis.latent import (make_placeholder_means, encode_means,
                                 active_units, tsne_projection, umap_projection)


def test_active_units_counts_only_varying_dims():
    rng = np.random.default_rng(0)
    means = np.zeros((500, 8), dtype="float32")
    means[:, :3] = rng.normal(0, 1, size=(500, 3))      # 3 dims that vary
    means[:, 3:] = rng.normal(0, 0.01, size=(500, 5))   # 5 near-constant dims
    mask, var = active_units(means, threshold=0.01)
    assert mask.shape == (8,) and var.shape == (8,)
    assert mask.sum() == 3 and mask[:3].all()


def test_encode_means_batches_and_keeps_mean_only():
    images = np.random.uniform(-1, 1, size=(10, 64, 64, 3)).astype("float32")
    fake_encoder = lambda x: (x.reshape(len(x), -1)[:, :4], np.zeros((len(x), 4)))
    means = encode_means(fake_encoder, images, batch_size=3)
    assert means.shape == (10, 4)
    assert np.allclose(means, images.reshape(10, -1)[:, :4])


def test_encode_means_with_real_encoder_interface():
    pytest.importorskip("tensorflow")
    from src.models.vae.encoder import build_encoder
    encoder = build_encoder(latent_dim=16)
    images = np.random.uniform(-1, 1, size=(20, 64, 64, 3)).astype("float32")
    means = encode_means(encoder, images, batch_size=8)
    assert means.shape == (20, 16)


def test_tsne_and_umap_shapes_and_files(tmp_path):
    means, labels = make_placeholder_means(n_per_class=30, latent_dim=16)
    z_t = tsne_projection(means, labels, tmp_path / "tsne.png")
    z_u = umap_projection(means, labels, tmp_path / "umap.png")
    assert z_t.shape == (300, 2) and z_u.shape == (300, 2)
    assert (tmp_path / "tsne.png").exists() and (tmp_path / "umap.png").exists()
