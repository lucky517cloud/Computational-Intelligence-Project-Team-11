import numpy as np
import pytest

from src.analysis.latent import (top_active_dims, traversal_values, latent_traversal,
                                 traversal_grid, class_example_index,
                                 interpolate_latents, interpolate_images,
                                 plot_image_grid, interpolation_figure)


def test_top_active_dims_sorted_by_variance():
    rng = np.random.default_rng(0)
    means = np.zeros((400, 6), dtype="float32")
    means[:, 4] = rng.normal(0, 2.0, 400)      # most active
    means[:, 1] = rng.normal(0, 1.0, 400)      # second
    means[:, 3] = rng.normal(0, 0.001, 400)    # inactive
    assert top_active_dims(means, k=5) == [4, 1]


def test_traversal_values_span_the_data():
    means = np.random.default_rng(1).normal(2.0, 0.5, size=(300, 4)).astype("float32")
    v = traversal_values(means, dim=2, n_values=7, n_std=3.0)
    col = means[:, 2]
    assert v.shape == (7,)
    assert np.isclose(v[0], col.mean() - 3 * col.std(), atol=1e-5)
    assert np.isclose(v[-1], col.mean() + 3 * col.std(), atol=1e-5)


def test_traversal_changes_only_one_dimension():
    seen = {}

    def fake_decode(z):
        seen["z"] = np.array(z)
        return np.zeros((len(z), 64, 64, 3), dtype="float32")

    base = np.arange(8, dtype="float32")
    values = np.array([-1.0, 0.0, 1.0], dtype="float32")
    out = latent_traversal(fake_decode, base, dim=3, values=values)
    z = seen["z"]
    assert out.shape == (3, 64, 64, 3)
    assert np.allclose(z[:, 3], values)
    other = [d for d in range(8) if d != 3]
    assert np.allclose(z[:, other], base[other])      # every other dimension untouched


def test_interpolation_endpoints_and_midpoint():
    a, b = np.zeros(5, dtype="float32"), np.full(5, 2.0, dtype="float32")
    z = interpolate_latents(a, b, steps=5)
    assert z.shape == (5, 5)
    assert np.allclose(z[0], a) and np.allclose(z[-1], b)
    assert np.allclose(z[2], 1.0)


def test_class_example_index_belongs_to_class():
    means, labels = (np.random.default_rng(2).normal(size=(60, 4)).astype("float32"),
                     np.repeat(np.arange(6), 10))
    for cls in range(6):
        assert labels[class_example_index(means, labels, cls)] == cls


def test_figures_with_real_decoder_interface(tmp_path):
    pytest.importorskip("tensorflow")
    from src.models.vae.decoder import build_decoder
    decoder = build_decoder(latent_dim=16)
    rng = np.random.default_rng(3)
    means = rng.normal(size=(100, 16)).astype("float32")
    labels = np.repeat(np.arange(10), 10)
    images = rng.uniform(-1, 1, size=(100, 64, 64, 3)).astype("float32")

    grid, values = traversal_grid(decoder, means, dims=[0, 1, 2], n_values=5)
    assert grid.shape == (3, 5, 64, 64, 3) and values.shape == (3, 5)
    plot_image_grid(grid, tmp_path / "trav.png", row_labels=["d0", "d1", "d2"])
    assert (tmp_path / "trav.png").exists()

    g = interpolation_figure(decoder, means, labels, images, [(0, 1), (3, 4)],
                             steps=6, out_path=tmp_path / "interp.png")
    assert g.shape == (2, 8, 64, 64, 3)
    assert (tmp_path / "interp.png").exists()
