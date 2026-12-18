"""Latent-space analysis of a trained VAE on the VAL split (Member 3).

Run from the repository root, for example:

    python -m src.analysis.run_latent_analysis \
        --run_name vae_default \
        --weights checkpoints/vae_default.weights.h5 \
        --latent_dim 128

Only VAL images are used. TEST is blocked by data_utils.load_split.
Outputs (in --out_dir):
    <run>_active_units.png, <run>_tsne.png, <run>_umap.png, <run>_traversals.png,
    <run>_interpolations.png, <run>_class_overlap.png, <run>_hubs.png,
    <run>_latent_summary.json
and, with --standardize, <run>_class_overlap_std.png (z-scored with TRAIN
statistics, cosine distance).
"""
import argparse
import json
import os

import numpy as np

from src.analysis import latent as L
from src.analysis.data_utils import load_split

DEFAULT_PAIRS = [(3, 4), (0, 1), (1, 2), (0, 3), (5, 6), (8, 9)]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_name", default="vae_default", help="used in output file names")
    ap.add_argument("--weights", required=True, help="full VAE weights (.weights.h5)")
    ap.add_argument("--latent_dim", type=int, default=128, help="must match the trained VAE")
    ap.add_argument("--npz", default="data/processed/subset_64.npz")
    ap.add_argument("--val_csv", default="data/splits/val_indices.csv")
    ap.add_argument("--train_csv", default="data/splits/train_indices.csv",
                    help="TRAIN indices, used only for --standardize statistics")
    ap.add_argument("--standardize", action="store_true",
                    help="also compute the overlap after z-scoring with TRAIN statistics (cosine)")
    ap.add_argument("--out_dir", default="results/figures")
    ap.add_argument("--threshold", type=float, default=0.01, help="active-unit variance threshold")
    ap.add_argument("--n_dims", type=int, default=5, help="active dimensions to traverse")
    ap.add_argument("--k", type=int, default=10, help="neighbours for the class-overlap matrix")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    out = lambda name: os.path.join(args.out_dir, f"{args.run_name}_{name}")

    from src.models.vae.vae import VAE    # imported here so --help works without TensorFlow

    images, labels = load_split(args.npz, args.val_csv)       # VAL only
    print(f"VAL images: {images.shape}, classes: {np.bincount(labels).tolist()}")

    vae = VAE(latent_dim=args.latent_dim)
    vae(images[:1])                      # build the model once so the weights can be loaded
    vae.load_weights(args.weights)

    means = L.encode_means(vae.encode, images)
    mask, variances = L.active_units(means, args.threshold)
    n_active = int(mask.sum())
    print(f"active units: {n_active} of {args.latent_dim}")
    L.plot_dimension_variances(variances, args.threshold, out("active_units.png"))

    L.tsne_projection(means, labels, out("tsne.png"), seed=args.seed,
                      title=f"t-SNE of VAL latent means ({args.run_name})")
    L.umap_projection(means, labels, out("umap.png"), seed=args.seed,
                      title=f"UMAP of VAL latent means ({args.run_name})")

    dims = L.top_active_dims(means, args.n_dims, args.threshold)
    if dims:
        grid, values = L.traversal_grid(vae.decode, means, dims)
        row_labels = [f"dim {d}\n(var {variances[d]:.2f})" for d in dims]
        col_labels = [f"{v:+.1f}" for v in values[0]]
        L.plot_image_grid(grid, out("traversals.png"), row_labels, col_labels,
                          title=f"Latent traversals ({args.run_name})")
    else:
        print("no active dimension: traversals skipped")

    L.interpolation_figure(vae.decode, means, labels, images, DEFAULT_PAIRS, steps=8,
                           out_path=out("interpolations.png"))

    overlap = L.class_overlap_matrix(means, labels, k=args.k)
    L.plot_overlap_heatmap(overlap, out("class_overlap.png"))
    pairs = [{"classes": [L.CLASS_NAMES[a], L.CLASS_NAMES[b]], "score": round(s, 4)}
             for a, b, s in L.most_overlapping_pairs(overlap, top=5)]
    for p in pairs:
        print(f"overlap {p['classes'][0]} <-> {p['classes'][1]}: {p['score']:.3f}")

    # hubness: do a few images show up as neighbours of everything?
    counts = L.k_occurrence(means, k=args.k)
    hubs = L.hub_summary(counts, labels, top=50)
    L.plot_hub_examples(images, labels, counts, top=12, out_path=out("hubs.png"))
    center_dist = L.distance_to_center_by_class(means, labels)
    print("top-50 hubs by class:", hubs["top_hub_class_share"])
    print("mean distance to the centre by class:", center_dist)

    std_pairs = None
    if args.standardize:
        train_images, _ = load_split(args.npz, args.train_csv)       # TRAIN: fit statistics only
        train_means = L.encode_means(vae.encode, train_images)
        z = L.standardize(means, train_means)
        overlap_std = L.class_overlap_matrix(z, labels, k=args.k, metric="cosine")
        L.plot_overlap_heatmap(overlap_std, out("class_overlap_std.png"),
                               title="Neighbour class overlap (TRAIN-standardised, cosine)")
        std_pairs = [{"classes": [L.CLASS_NAMES[a], L.CLASS_NAMES[b]], "score": round(s, 4)}
                     for a, b, s in L.most_overlapping_pairs(overlap_std, top=5)]
        print("standardised/cosine overlap:", std_pairs)

    summary = {
        "run_name": args.run_name,
        "split": "val",
        "n_images": int(len(images)),
        "latent_dim": args.latent_dim,
        "active_threshold": args.threshold,
        "active_units": n_active,
        "top_active_dims": dims,
        "top_dim_variances": [round(float(variances[d]), 4) for d in dims],
        "class_overlap_k": args.k,
        "most_overlapping_pairs": pairs,
        "same_class_neighbour_share": {L.CLASS_NAMES[c]: round(float(overlap[c, c]), 3)
                                       for c in range(len(L.CLASS_NAMES))},
        "hubness": hubs,
        "distance_to_center_by_class": center_dist,
        "standardized_cosine_overlap_pairs": std_pairs,
        "weights": os.path.basename(args.weights),
    }
    with open(out("latent_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("saved figures and summary in", args.out_dir)
    return summary


if __name__ == "__main__":
    main()
