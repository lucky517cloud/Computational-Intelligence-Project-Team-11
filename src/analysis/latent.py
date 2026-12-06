"""Latent-space analysis (Member 3).

Everything here works on latent MEANS of shape (N, latent_dim), never on
sampled z vectors: the mean is deterministic, a sample adds random noise.

Part 1 - projections:
    encode_means     images -> latent means (batched)
    active_units     which latent dimensions are used (variance > 0.01)
    tsne_projection  2-D t-SNE plot coloured by class
    umap_projection  2-D UMAP plot coloured by class

Part 2 - traversals and interpolation (need a decoder: `decode_fn(z) -> images`):
    top_active_dims      the k most active latent dimensions
    traversal_values     the values a single dimension is swept over
    latent_traversal     decode copies of one latent where only one dimension changes
    traversal_grid       traversals of several dimensions at once
    class_example_index  the most typical image of a class
    interpolate_latents  straight line between two latent vectors
    interpolate_images   the decoded images along that line
    interpolation_figure figure: original -> decoded path -> original, for class pairs
    plot_image_grid      draw a grid of images with row/column labels

Part 3 - class overlap and dimension usage:
    class_overlap_matrix   share of each class's nearest neighbours that belong to another class
    most_overlapping_pairs the class pairs that overlap most
    plot_overlap_heatmap   heat map of the overlap matrix
    plot_dimension_variances  bar chart of the variance of every latent dimension

Part 4 - hubness and normalisation (why nearest-neighbour overlap can mislead):
    standardize                  z-score latent means with statistics from a reference set (TRAIN)
    k_occurrence                 how often each image appears in other images' k-NN lists
    hub_summary                  which classes the strongest hubs belong to
    distance_to_center_by_class  mean distance of each class to the centre of the latent cloud
    plot_hub_examples            the images that are neighbours of the most others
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


# ---------------------------------------------------------------------------
# Part 2: traversals and interpolation
# ---------------------------------------------------------------------------
def top_active_dims(means, k=5, threshold=0.01):
    """The k most active latent dimensions (largest variance, above threshold)."""
    mask, variances = active_units(means, threshold)
    order = np.argsort(-variances)
    return [int(d) for d in order[:k] if mask[d]]


def traversal_values(means, dim, n_values=7, n_std=3.0):
    """Values to sweep dimension `dim` over: mean +/- n_std standard deviations
    of that dimension's posterior mean over the images."""
    col = np.asarray(means)[:, dim]
    return np.linspace(col.mean() - n_std * col.std(),
                       col.mean() + n_std * col.std(), n_values).astype("float32")


def latent_traversal(decode_fn, base_z, dim, values):
    """Decode copies of `base_z` in which ONLY dimension `dim` takes `values`."""
    z = np.repeat(np.asarray(base_z, dtype="float32")[None, :], len(values), axis=0)
    z[:, dim] = values
    return np.asarray(decode_fn(z))


def traversal_grid(decode_fn, means, dims, base_z=None, n_values=7, n_std=3.0):
    """Traversals of several dimensions. Returns (images, values):
    images (len(dims), n_values, 64, 64, 3), values (len(dims), n_values).
    base_z defaults to the average latent mean."""
    means = np.asarray(means, dtype="float32")
    if base_z is None:
        base_z = means.mean(axis=0)
    rows, all_values = [], []
    for d in dims:
        values = traversal_values(means, d, n_values, n_std)
        rows.append(latent_traversal(decode_fn, base_z, d, values))
        all_values.append(values)
    return np.stack(rows), np.stack(all_values)


def class_example_index(means, labels, cls):
    """Index of the image of class `cls` whose latent mean is closest to the
    class centroid (a typical example, chosen without randomness)."""
    means = np.asarray(means)
    idx = np.where(np.asarray(labels) == cls)[0]
    centroid = means[idx].mean(axis=0)
    return int(idx[np.argmin(((means[idx] - centroid) ** 2).sum(axis=1))])


def interpolate_latents(z_a, z_b, steps=8):
    """Straight line from z_a (first row) to z_b (last row): (steps, latent_dim)."""
    t = np.linspace(0.0, 1.0, steps)[:, None]
    return ((1 - t) * np.asarray(z_a)[None, :] + t * np.asarray(z_b)[None, :]).astype("float32")


def interpolate_images(decode_fn, z_a, z_b, steps=8):
    """Decoded images along the straight line between two latent vectors."""
    return np.asarray(decode_fn(interpolate_latents(z_a, z_b, steps)))


def plot_image_grid(grid, out_path=None, row_labels=None, col_labels=None,
                    title=None, cell=1.2):
    """Draw images of shape (rows, cols, H, W, 3) with values in [-1, 1]."""
    rows, cols = grid.shape[:2]
    fig, axes = plt.subplots(rows, cols, figsize=(cols * cell + 1.8, rows * cell + 0.9),
                             squeeze=False)
    for r in range(rows):
        for c in range(cols):
            ax = axes[r, c]
            ax.imshow(np.clip((grid[r, c] + 1.0) / 2.0, 0.0, 1.0))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0 and col_labels is not None:
                ax.set_title(str(col_labels[c]), fontsize=7)
            if c == 0 and row_labels is not None:
                ax.text(-0.08, 0.5, str(row_labels[r]), transform=ax.transAxes,
                        ha="right", va="center", fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def interpolation_figure(decode_fn, means, labels, images, class_pairs, steps=8,
                         out_path=None):
    """One row per class pair: original A | decoded path A -> B | original B.
    Uses the most typical image of each class (class_example_index)."""
    means = np.asarray(means)
    rows, row_labels = [], []
    for a, b in class_pairs:
        ia = class_example_index(means, labels, a)
        ib = class_example_index(means, labels, b)
        path = interpolate_images(decode_fn, means[ia], means[ib], steps)
        rows.append(np.concatenate([images[ia][None], path, images[ib][None]], axis=0))
        row_labels.append(f"{CLASS_NAMES[a]} -> {CLASS_NAMES[b]}")
    grid = np.stack(rows)
    col_labels = ["original"] + [f"{t:.2f}" for t in np.linspace(0, 1, steps)] + ["original"]
    plot_image_grid(grid, out_path, row_labels, col_labels, title="Latent interpolation")
    return grid


# ---------------------------------------------------------------------------
# Part 3: class overlap and dimension usage
# ---------------------------------------------------------------------------
def class_overlap_matrix(means, labels, k=10, metric="euclidean"):
    """overlap[a, b] = average fraction of the k nearest neighbours (in latent
    space, the point itself excluded) of class-a images that belong to class b.
    Each row sums to 1. A large off-diagonal value means the two classes overlap.
    metric: "euclidean" or "cosine"."""
    from sklearn.neighbors import NearestNeighbors
    means = np.asarray(means)
    labels = np.asarray(labels)
    _, idx = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(means).kneighbors(means)
    neighbour_labels = labels[idx[:, 1:]]
    overlap = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)))
    for a in range(len(CLASS_NAMES)):
        rows = neighbour_labels[labels == a]
        for b in range(len(CLASS_NAMES)):
            overlap[a, b] = (rows == b).mean() if len(rows) else 0.0
    return overlap


def most_overlapping_pairs(overlap, top=5):
    """Class pairs (a, b, score) with the highest symmetric overlap, a < b."""
    pairs = [(a, b, float((overlap[a, b] + overlap[b, a]) / 2))
             for a in range(len(overlap)) for b in range(a + 1, len(overlap))]
    return sorted(pairs, key=lambda t: -t[2])[:top]


def plot_overlap_heatmap(overlap, out_path=None,
                         title="Neighbour class overlap (row: class, column: neighbour class)"):
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(overlap, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=60, ha="right", fontsize=8)
    ax.set_yticklabels(CLASS_NAMES, fontsize=8)
    for a in range(overlap.shape[0]):
        for b in range(overlap.shape[1]):
            ax.text(b, a, f"{overlap[a, b]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if overlap[a, b] < 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_dimension_variances(variances, threshold=0.01, out_path=None):
    """Sorted variance of every latent dimension; dimensions above the
    threshold are active."""
    v = np.sort(np.asarray(variances))[::-1]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(v)), v, color=np.where(v > threshold, "tab:blue", "tab:gray"))
    ax.axhline(threshold, color="red", linestyle="--", linewidth=1,
               label=f"threshold {threshold}")
    ax.set_yscale("log")
    ax.set_xlabel("latent dimension (sorted)")
    ax.set_ylabel("variance of the posterior mean over VAL")
    ax.set_title(f"Active units: {int((v > threshold).sum())} of {len(v)}")
    ax.legend()
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Part 4: hubness and normalisation
# ---------------------------------------------------------------------------
def standardize(means, reference):
    """z-score `means` per dimension with the mean/std of `reference`
    (use the TRAIN latent means as reference: fit on TRAIN, apply to VAL)."""
    reference = np.asarray(reference)
    return (np.asarray(means) - reference.mean(axis=0)) / (reference.std(axis=0) + 1e-8)


def k_occurrence(means, k=10, metric="euclidean"):
    """N_k[i] = number of other images that have image i among their k nearest
    neighbours. A few images with a very large N_k are 'hubs'."""
    from sklearn.neighbors import NearestNeighbors
    means = np.asarray(means)
    _, idx = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(means).kneighbors(means)
    return np.bincount(idx[:, 1:].ravel(), minlength=len(means))


def hub_summary(counts, labels, top=50):
    """Class composition of the `top` strongest hubs (fractions per class)."""
    counts = np.asarray(counts)
    order = np.argsort(-counts)[:top]
    share = np.bincount(np.asarray(labels)[order], minlength=len(CLASS_NAMES)) / len(order)
    return {"max_k_occurrence": int(counts.max()), "mean_k_occurrence": float(counts.mean()),
            "top_hubs": int(len(order)),
            "top_hub_class_share": {CLASS_NAMES[c]: round(float(share[c]), 3)
                                    for c in range(len(CLASS_NAMES))}}


def distance_to_center_by_class(means, labels):
    """Mean Euclidean distance of each class's latent means to the centre
    (average) of all latent means. Small = the class sits near the middle."""
    means = np.asarray(means)
    labels = np.asarray(labels)
    dist = np.linalg.norm(means - means.mean(axis=0), axis=1)
    return {CLASS_NAMES[c]: round(float(dist[labels == c].mean()), 3)
            for c in range(len(CLASS_NAMES)) if (labels == c).any()}


def plot_hub_examples(images, labels, counts, top=12, out_path=None):
    """The `top` images with the largest k-occurrence, with class and count."""
    order = np.argsort(-np.asarray(counts))[:top]
    cols = min(6, top)
    rows = int(np.ceil(top / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.8), squeeze=False)
    for n in range(rows * cols):
        ax = axes[n // cols, n % cols]
        ax.axis("off")
        if n < len(order):
            i = order[n]
            ax.imshow(np.clip((images[i] + 1.0) / 2.0, 0.0, 1.0))
            ax.set_title(f"{CLASS_NAMES[int(labels[i])]}\nN={int(counts[i])}", fontsize=7)
    fig.suptitle("Strongest hubs: images that are nearest neighbours of many others", fontsize=9)
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150)
    plt.close(fig)
