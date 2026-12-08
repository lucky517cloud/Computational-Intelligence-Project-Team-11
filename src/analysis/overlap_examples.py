"""Example images for the class overlap (Member 3).

The overlap matrix says WHICH classes share neighbours; this script shows WHY, with
pictures: for a pair "a:b" it takes images of class a whose nearest neighbours in
latent space are mostly of class b, and shows each one next to those neighbours.
A green frame means the neighbour has the same class as the query, a red frame
means it belongs to another class (its name is printed above it).

Only TRAIN (for the standardiser) and VAL are used. As in the overlap analysis, the
latent means are z-scored with TRAIN statistics and compared with cosine distance.

    python -m src.analysis.overlap_examples --weights checkpoints/vae_z256.weights.h5 \
        --latent_dim 256 --run_name vae_z256

Pairs are given as class numbers "a:b" (0 agama, 1 boa constrictor, 2 horned viper, ...).
Outputs: results/figures/<run>_overlap_<a>_<b>.png and <run>_overlap_examples.json
"""
import argparse
import json
import os

import numpy as np

from src.analysis import probes as P
from src.analysis.data_utils import load_split
from src.analysis.latent import CLASS_NAMES, standardize

DEFAULT_PAIRS = ["0:2", "2:0", "1:2", "1:0"]      # agama->viper, viper->agama, boa->viper, boa->agama


def neighbour_indices(z, k=10, metric="cosine"):
    """(N, k) indices of the k nearest neighbours of every point, the point itself excluded."""
    from sklearn.neighbors import NearestNeighbors
    _, idx = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(z).kneighbors(z)
    return idx[:, 1:]


def pick_queries(idx, labels, class_a, class_b, n=6):
    """Images of class a with the most class-b images among their neighbours.
    Ties go to the lower image number, so the choice is deterministic."""
    labels = np.asarray(labels)
    members = np.where(labels == class_a)[0]
    counts = np.array([(labels[idx[i]] == class_b).sum() for i in members])
    order = np.lexsort((members, -counts))
    chosen = members[order[:n]]
    return chosen, counts[order[:n]]


def pair_statistics(idx, labels, class_a, class_b):
    """How often class-a images have class-b neighbours."""
    labels = np.asarray(labels)
    members = np.where(labels == class_a)[0]
    share = np.array([(labels[idx[i]] == class_b).mean() for i in members])
    return {"mean_share_of_neighbours": float(share.mean()),
            "images_with_at_least_half_neighbours_in_b": float((share >= 0.5).mean()),
            "n_images": int(len(members))}


def overlap_examples_figure(images, labels, idx, class_a, class_b, out_path,
                            n_queries=6, n_neighbours=5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    queries, counts = pick_queries(idx, labels, class_a, class_b, n_queries)
    cols = 1 + n_neighbours
    fig, axes = plt.subplots(len(queries), cols, figsize=(1.6 * cols + 0.4, 1.8 * len(queries) + 0.9),
                             squeeze=False)
    for r, (q, c) in enumerate(zip(queries, counts)):
        shown = [q] + list(idx[q][:n_neighbours])
        for col, i in enumerate(shown):
            ax = axes[r][col]
            ax.imshow((np.asarray(images[i]) + 1.0) / 2.0)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                title, color = f"query ({c}/{idx.shape[1]} nbrs {CLASS_NAMES[class_b]})", "black"
            else:
                same = labels[i] == class_a
                title, color = CLASS_NAMES[labels[i]], ("green" if same else "red")
            ax.set_title(title, fontsize=6.5, color=color)
            for s in ax.spines.values():
                s.set_edgecolor(color)
                s.set_linewidth(2)
    fig.suptitle(f"{CLASS_NAMES[class_a]} images and their nearest neighbours "
                 f"(red = other class, mostly {CLASS_NAMES[class_b]})", fontsize=9)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--latent_dim", type=int, required=True)
    ap.add_argument("--run_name", default="vae_z256")
    ap.add_argument("--pairs", nargs="+", default=DEFAULT_PAIRS)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--n_queries", type=int, default=6)
    ap.add_argument("--out_dir", default="results/figures")
    ap.add_argument("--npz", default="data/processed/subset_64.npz")
    ap.add_argument("--train_csv", default="data/splits/train_indices.csv")
    ap.add_argument("--val_csv", default="data/splits/val_indices.csv")
    ap.add_argument("--cache_dir", default="checkpoints/cache")
    ap.add_argument("--recompute", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    xtr, _ytr, xva, yva = P.load_means(args)                 # TRAIN and VAL means (cached)
    images, labels = load_split(args.npz, args.val_csv)       # VAL images (TEST is blocked)
    if len(images) != len(xva) or not (labels == yva).all():
        raise ValueError("cached VAL means do not match the VAL images; rerun with --recompute")
    z = standardize(xva, xtr)                                 # TRAIN statistics
    idx = neighbour_indices(z, args.k, "cosine")

    summary = {}
    for pair in args.pairs:
        a, b = (int(t) for t in pair.split(":"))
        name = f"{args.run_name}_overlap_{a}_{b}"
        overlap_examples_figure(images, labels, idx, a, b, os.path.join(args.out_dir, f"{name}.png"),
                                n_queries=args.n_queries)
        stats = pair_statistics(idx, labels, a, b)
        summary[f"{CLASS_NAMES[a]}->{CLASS_NAMES[b]}"] = stats
        print(f"{CLASS_NAMES[a]} -> {CLASS_NAMES[b]}: mean share {stats['mean_share_of_neighbours']:.3f}, "
              f"{100 * stats['images_with_at_least_half_neighbours_in_b']:.0f}% of images have >= half "
              f"their neighbours in {CLASS_NAMES[b]}  ->  {name}.png")
    with open(os.path.join(args.out_dir, f"{args.run_name}_overlap_examples.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    main()
