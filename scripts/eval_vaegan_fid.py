"""Score M1 VAE + all 6 trained VAE-GAN checkpoints with Member 1's FID/KID pipeline.

Evaluates each saved VAE-compatible checkpoint (.weights.h5) using the EXACT same
2,048 fixed prior noise vectors (seed=0) and Member 1's cached TRAIN InceptionV3
statistics (fid_real_stats_train.npz), plus computes VAL reconstruction MSE on [0,1].

Outputs:
  - results/tables/vaegan_candidates_fid.csv   (ranked by FID, lower is better)
  - results/figures/vaegan_candidates_recon.png  (side-by-side VAL reconstructions)
  - results/figures/vaegan_candidates_prior.png  (side-by-side fixed prior samples)

Usage on Google Colab (from repository root):
    python scripts/eval_vaegan_fid.py
"""
import argparse
import csv
import os
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from src.evaluation.fid_kid import (
    activation_stats,
    frechet_distance,
    inception_features,
    kid_from_features,
)
from src.evaluation.fid_monitor import load_or_compute_real_stats, make_prior_generator
from src.experiments.run_vae import find_images_key, read_index_file, to_minus1_1
from src.experiments.run_vae_gan import resolve_drive_path
from src.models.vae.vae import VAE


DEFAULT_RUNS = [
    "vae_z256",
    "vaegan_adv60",
    "vaegan_dlr1e4",
    "vaegan_fm10",
    "vaegan_default",
    "vaegan_adv5",
    "vaegan_nosn",
]


def parse_args():
    p = argparse.ArgumentParser(description="Compare M1 VAE and M2 VAE-GAN candidates on FID/KID & VAL MSE.")
    p.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    p.add_argument("--latent_dim", type=int, default=256)
    p.add_argument("--n_samples", type=int, default=2048)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dataset_path", default="/content/drive/MyDrive/CI Images/subset_64.npz")
    p.add_argument("--splits_dir", default="/content/drive/MyDrive/CI Images")
    p.add_argument("--checkpoint_dir", default="/content/drive/MyDrive/CI Project Checkpoints/checkpoints")
    p.add_argument("--fid_cache_path", default="/content/drive/MyDrive/CI Project Checkpoints/fid_real_stats_train.npz")
    p.add_argument("--out_csv", default="results/tables/vaegan_candidates_fid.csv")
    p.add_argument("--figures_dir", default="results/figures")
    p.add_argument("--drive_backup_dir", default="/content/drive/MyDrive/CI Project Checkpoints/figures_m2")
    return p.parse_args()


def to_01(arr):
    return np.clip((np.asarray(arr) + 1.0) * 0.5, 0.0, 1.0)


def save_comparison_grid(rows, out_path, title):
    n_rows = len(rows)
    n_cols = len(rows[0][1])
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 1.45, n_rows * 1.55))
    for r, (label, imgs) in enumerate(rows):
        for c in range(n_cols):
            axes[r, c].imshow(to_01(imgs[c]))
            axes[r, c].axis("off")
        axes[r, 0].set_title(label, fontsize=8.5, loc="left", fontweight="bold")
    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print("Saved grid:", out_path)


def main():
    args = parse_args()
    dataset_path = resolve_drive_path(args.dataset_path)
    splits_dir = resolve_drive_path(args.splits_dir)
    fid_cache = resolve_drive_path(args.fid_cache_path)

    train_idx = read_index_file(os.path.join(splits_dir, "train_indices.csv"))
    val_idx = read_index_file(os.path.join(splits_dir, "val_indices.csv"))

    load_path = dataset_path
    if dataset_path.startswith("/content/drive/") and os.path.exists(dataset_path):
        tmp_npz = os.path.join("/tmp", os.path.basename(dataset_path))
        if not os.path.exists(tmp_npz):
            shutil.copy2(dataset_path, tmp_npz)
        load_path = tmp_npz

    with np.load(load_path) as npz:
        raw = npz[find_images_key(npz)]
    x_train_uint8 = raw[train_idx].copy()
    x_val = to_minus1_1(raw[val_idx]).astype("float32")
    del raw

    print(f"Loading/checking TRAIN InceptionV3 stats from {fid_cache}...")
    mu_r, sigma_r, real_feats, n_real = load_or_compute_real_stats(
        x_train_uint8, cache_path=fid_cache, batch_size=args.batch_size
    )
    print(f"Real TRAIN stats ready (n={n_real}). Evaluating {len(args.runs)} checkpoints...")

    # Fixed 8 VAL images and 8 prior latents for visual side-by-side comparison
    val_vis = x_val[:8]
    rng_vis = np.random.default_rng(1)
    z_vis = rng_vis.standard_normal((8, args.latent_dim)).astype(np.float32)

    recon_rows = [("VAL Real", val_vis)]
    prior_rows = []
    results = []

    for name in args.runs:
        wpath = os.path.join(args.checkpoint_dir, f"{name}.weights.h5")
        if not os.path.exists(wpath):
            print(f"[Skip] Missing checkpoint: {wpath}")
            continue
        t0 = time.time()
        model = VAE(latent_dim=args.latent_dim, beta=1.0)
        model(x_val[:1], training=False)
        model.load_weights(wpath)

        # Deterministic VAL reconstruction MSE (using posterior mean for fair comparison)
        mean_val, _ = model.encoder.predict(x_val, batch_size=128, verbose=0)
        x_hat_val = model.decoder.predict(mean_val, batch_size=128, verbose=0)
        mse_01_mean = float(np.mean((x_val - x_hat_val) ** 2) / 4.0)

        # Fixed-noise prior generation (N = 2048) -> FID & KID
        gen_fn = make_prior_generator(model.decoder, latent_dim=args.latent_dim, n=args.n_samples, seed=args.seed)
        gen_imgs = gen_fn()
        feats = inception_features(gen_imgs, "[-1,1]", batch_size=args.batch_size, weights="imagenet")
        mu_g, sigma_g = activation_stats(feats)
        fid = float(frechet_distance(mu_r, sigma_r, mu_g, sigma_g))
        kid_m, kid_s = kid_from_features(real_feats.astype(np.float64), feats, num_subsets=20, subset_size=1000)
        elapsed = time.time() - t0

        results.append({
            "run_name": name,
            "fid_2048": round(fid, 3),
            "kid_mean": round(kid_m, 5),
            "kid_std": round(kid_s, 5),
            "val_mse_01_mean": round(mse_01_mean, 6),
            "n_generated": args.n_samples,
            "eval_seconds": round(elapsed, 1),
        })
        print(f"  {name:16s} | FID(2048)={fid:7.2f} | KID={kid_m:.4f}±{kid_s:.4f} | val_mse_01={mse_01_mean:.5f} ({elapsed:.1f}s)")

        # Visual rows
        m_vis, _ = model.encoder(val_vis, training=False)
        recon_rows.append((f"{name} (FID {fid:.1f})", model.decoder(m_vis, training=False).numpy()))
        prior_rows.append((f"{name} (FID {fid:.1f})", model.decoder(z_vis, training=False).numpy()))

    results.sort(key=lambda r: r["fid_2048"])
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print("\nRanked by FID(2048) (lower is better):")
    for i, r in enumerate(results, 1):
        print(f"  {i}. {r['run_name']:16s}  FID={r['fid_2048']:7.2f}  KID={r['kid_mean']:.4f}  val_mse_01={r['val_mse_01_mean']:.5f}")

    recon_fig = os.path.join(args.figures_dir, "vaegan_candidates_recon.png")
    prior_fig = os.path.join(args.figures_dir, "vaegan_candidates_prior.png")
    save_comparison_grid(recon_rows, recon_fig, "VAL Reconstructions — M1 VAE vs. M2 VAE-GAN Candidates")
    save_comparison_grid(prior_rows, prior_fig, "Fixed-Noise Prior Samples — M1 VAE vs. M2 VAE-GAN Candidates")

    if args.drive_backup_dir:
        os.makedirs(args.drive_backup_dir, exist_ok=True)
        for src in (args.out_csv, recon_fig, prior_fig):
            shutil.copy2(src, os.path.join(args.drive_backup_dir, os.path.basename(src)))
        print(f"Backed up CSV and comparison grids to: {args.drive_backup_dir}")


if __name__ == "__main__":
    main()
