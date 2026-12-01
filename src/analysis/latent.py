"""Latent-space analysis (Member 3).

Everything here works on latent MEANS of shape (N, latent_dim), never on
sampled z vectors: the mean is deterministic, a sample adds random noise.

Part 1 (this file so far):
    encode_means     images -> latent means (batched)
    active_units     which latent dimensions are used (variance > 0.01)
    tsne_projection  2-D t-SNE plot coloured by class
    umap_projection  2-D UMAP plot coloured by class
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

# Canonical label mapping (README section 2.1 / ICD section 5.2)
CLASS_NAMES = ["agama", "boa constrictor", "horned viper", "Chihuahua",
               "Japanese spaniel", "joystick", "monitor", "radio telescope",
               "stopwatch", "bubble"]


def make_placeholder_means(n_per_class=100, latent_dim=128, seed=0):
    """Fake latent means (one Gaussian blob per class) to test the code."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 3, size=(10, latent_dim))
    means = np.concatenate([c + rng.normal(0, 1, size=(n_per_class, latent_dim))
                            for c in centers])
    labels = np.repeat(np.arange(10), n_per_class)
    return means.astype("float32"), labels


def encode_means(encode_fn, images, batch_size=256):
    """Run the encoder in batches and keep only the mean.

    encode_fn: callable images -> (mean, log_var), e.g. `vae.encode`
               or the Keras encoder model itself.
    images:    array (N, 64, 64, 3), float32 in [-1, 1].
    Returns:   array (N, latent_dim).
    """
    out = []
    for i in range(0, len(images), batch_size):
        batch = np.asarray(images[i:i + batch_size], dtype="float32")
        mean, _log_var = encode_fn(batch)
        out.append(np.asarray(mean))
    return np.concatenate(out, axis=0)


def active_units(means, threshold=0.01):
    """A latent dimension is active if the variance of its posterior mean
    over the images exceeds `threshold` (project definition, 0.01).

    Returns (active_mask, variances): boolean (latent_dim,) and float (latent_dim,).
    """
    variances = np.asarray(means).var(axis=0)
    return variances > threshold, variances


def _scatter_by_class(z2, labels, title, out_path):
    fig, ax = plt.subplots(figsize=(8, 7))
    for k, name in enumerate(CLASS_NAMES):
        m = labels == k
        ax.scatter(z2[m, 0], z2[m, 1], s=6, alpha=0.7, label=f"{k}: {name}")
    ax.legend(fontsize=7, markerscale=2, loc="best")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150)
    plt.close(fig)


def tsne_projection(means, labels, out_path=None, perplexity=30, seed=0,
                    title="t-SNE of VAL latent means"):
    """2-D t-SNE of the latent means. Returns the (N, 2) coordinates."""
    means = np.asarray(means)
    perplexity = min(perplexity, max(5, (len(means) - 1) // 3))  # must be < N
    z2 = TSNE(n_components=2, perplexity=perplexity, init="pca",
              random_state=seed).fit_transform(means)
    _scatter_by_class(z2, np.asarray(labels), title, out_path)
    return z2


def umap_projection(means, labels, out_path=None, n_neighbors=15, min_dist=0.1,
                    seed=0, title="UMAP of VAL latent means"):
    """2-D UMAP of the latent means. Returns the (N, 2) coordinates."""
    import umap  # imported here so the rest of the file works without it
    means = np.asarray(means)
    z2 = umap.UMAP(n_components=2, n_neighbors=min(n_neighbors, len(means) - 1),
                   min_dist=min_dist, random_state=seed).fit_transform(means)
    _scatter_by_class(z2, np.asarray(labels), title, out_path)
    return z2
