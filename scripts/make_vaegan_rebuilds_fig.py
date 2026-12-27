"""Generate Milestone 2 Fig 5 (side-by-side VAL reconstructions: M1 VAE vs frozen M2 VAE-GAN)
and compute exact deterministic VAL reconstruction MSE on [0, 1] for Table 2.3.

Usage on Google Colab (takes ~30 seconds on T4):
    python scripts/make_vaegan_rebuilds_fig.py
"""
import argparse
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from src.experiments.run_vae import find_images_key, read_index_file, to_minus1_1
from src.experiments.run_vae_gan import resolve_drive_path
from src.models.vae.vae import VAE


def parse_args():
    p = argparse.ArgumentParser(description="Build Fig 5 (M1 VAE vs M2 VAE-GAN VAL rebuilds) & compute VAL MSE.")
    p.add_argument("--m1_run", default="vae_z256")
    p.add_argument("--m2_run", default="vaegan_adv10_dlr1e4")
    p.add_argument("--latent_dim", type=int, default=256)
    p.add_argument("--n_images", type=int, default=8)
    p.add_argument("--dataset_path", default="/content/drive/MyDrive/CI Images/subset_64.npz")
    p.add_argument("--splits_dir", default="/content/drive/MyDrive/CI Images")
    p.add_argument("--checkpoint_dir", default="/content/drive/MyDrive/CI Project Checkpoints/checkpoints")
    p.add_argument("--out_fig", default="results/figures/vaegan_rebuilds_val.png")
    p.add_argument("--drive_backup_dir", default="/content/drive/MyDrive/CI Project Checkpoints/figures_m2")
    return p.parse_args()


def to_01(arr):
    return np.clip((np.asarray(arr) + 1.0) * 0.5, 0.0, 1.0)


def eval_model_val(ckpt_path, x_val, latent_dim=256, batch_size=128):
    vae = VAE(latent_dim=latent_dim)
    _ = vae(tf.zeros((1, 64, 64, 3), dtype=tf.float32), training=False)
    vae.load_weights(ckpt_path)

    # Deterministic VAL reconstruction MSE on [0, 1] using encoder mean mu
    sq_err_sum = 0.0
    n_elems = 0
    for i in range(0, len(x_val), batch_size):
        xb = x_val[i : i + batch_size]
        mu, _ = vae.encoder(xb, training=False)
        x_hat = vae.decoder(mu, training=False).numpy()
        diff = to_01(xb) - to_01(x_hat)
        sq_err_sum += float(np.sum(diff ** 2))
        n_elems += diff.size
    det_mse = sq_err_sum / n_elems

    # Reconstruct the first 8 VAL images for visual comparison
    mu_8, _ = vae.encoder(x_val[:8], training=False)
    recon_8 = vae.decoder(mu_8, training=False).numpy()
    return det_mse, recon_8


def main():
    args = parse_args()
    dataset_path = resolve_drive_path(args.dataset_path)
    splits_dir = resolve_drive_path(args.splits_dir)
    val_idx = read_index_file(os.path.join(splits_dir, "val_indices.csv"))

    load_path = dataset_path
    if dataset_path.startswith("/content/drive/") and os.path.exists(dataset_path):
        tmp_npz = os.path.join("/tmp", os.path.basename(dataset_path))
        if not os.path.exists(tmp_npz):
            shutil.copy2(dataset_path, tmp_npz)
        load_path = tmp_npz

    with np.load(load_path) as npz:
        raw = npz[find_images_key(npz)]
    x_val = to_minus1_1(raw[val_idx]).astype("float32")
    del raw

    m1_ckpt = os.path.join(args.checkpoint_dir, f"{args.m1_run}.weights.h5")
    m2_ckpt = os.path.join(args.checkpoint_dir, f"{args.m2_run}.weights.h5")

    m1_mse, m1_recon = eval_model_val(m1_ckpt, x_val, latent_dim=args.latent_dim)
    m2_mse, m2_recon = eval_model_val(m2_ckpt, x_val, latent_dim=args.latent_dim)

    print(f"[M1] {args.m1_run:22s} deterministic VAL MSE [0,1] = {m1_mse:.6f}")
    print(f"[M2] {args.m2_run:22s} deterministic VAL MSE [0,1] = {m2_mse:.6f}")

    rows = [
        ("VAL Real (Ground Truth)", x_val[: args.n_images]),
        (f"M1 VAE — {args.m1_run} (VAL MSE {m1_mse:.5f})", m1_recon[: args.n_images]),
        (f"M2 VAE-GAN — {args.m2_run} (VAL MSE {m2_mse:.5f})", m2_recon[: args.n_images]),
    ]

    fig, axes = plt.subplots(3, args.n_images, figsize=(args.n_images * 1.52, 5.3))
    plt.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.03, wspace=0.08, hspace=0.34)
    for r, (label, imgs) in enumerate(rows):
        for c in range(args.n_images):
            axes[r, c].imshow(to_01(imgs[c]))
            axes[r, c].axis("off")
        pos = axes[r, 0].get_position()
        fig.text(pos.x0, pos.y1 + 0.014, label, fontsize=10.5, fontweight="bold", ha="left", va="bottom")

    fig.suptitle(
        "Milestone 2 (Fig 5) — Side-by-Side VAL Reconstructions: M1 VAE vs. Frozen M2 VAE-GAN",
        fontsize=12.5,
        fontweight="bold",
        y=0.97,
    )
    os.makedirs(os.path.dirname(args.out_fig) or ".", exist_ok=True)
    plt.savefig(args.out_fig, dpi=180)
    plt.close(fig)
    print("Saved Fig 5:", args.out_fig)

    if args.drive_backup_dir and os.path.isdir(os.path.dirname(args.drive_backup_dir)):
        os.makedirs(args.drive_backup_dir, exist_ok=True)
        dst = os.path.join(args.drive_backup_dir, os.path.basename(args.out_fig))
        shutil.copy2(args.out_fig, dst)
        print("Backed up to Drive:", dst)


if __name__ == "__main__":
    main()
