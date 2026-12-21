"""Class-conditional synthetic banks from the frozen VAE-GAN (Member 1).

Method: encode real TRAIN images with the frozen encoder, fit one Gaussian per
class to the latent means (covariance shrunk towards its diagonal, because with
about 110 images in 256 dimensions the plain covariance is rank deficient),
sample from it and decode.

Two banks are written, because at 10 % labels only the labelled 10 % of TRAIN
may be used for anything that needs labels:
    synth_vaegan_100pct.npz   Gaussians fitted with all TRAIN labels
    synth_vaegan_10pct.npz    Gaussians fitted on the labelled 10 % only
Keys: images (N,64,64,3) uint8 RGB, labels (N,) 0..9. Rows are shuffled.

Colab, from the repo root (after mounting Drive):
    python -m src.generation.conditional_generation
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from src.data.dataset import load_split
from src.models.vae.vae import VAE

DRIVE = "/content/drive/MyDrive"
FROZEN_SHA = "426b371479ff85422a51d0ab1dd6d8db8e04c04d555e8393e943f32f7637f0f6"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fit_gaussian(z, shrink):
    z = z.astype(np.float64)
    cov = np.cov(z, rowvar=False)
    cov = (1 - shrink) * cov + shrink * np.diag(np.diag(cov))
    chol = np.linalg.cholesky(cov + 1e-6 * np.eye(len(cov)))
    return z.mean(axis=0), chol


def make_bank(model, x, y, per_class, shrink, seed):
    z_real = model.encoder.predict(x, batch_size=128, verbose=0)[0]
    rng = np.random.default_rng(seed)
    images, labels = [], []
    for c in range(10):
        mean, chol = fit_gaussian(z_real[y == c], shrink)
        z = mean + rng.standard_normal((per_class, len(mean))) @ chol.T
        out = model.decoder.predict(z.astype(np.float32), batch_size=128, verbose=0)
        images.append(np.clip(np.rint((out + 1) * 127.5), 0, 255).astype(np.uint8))
        labels.append(np.full(per_class, c, dtype=np.int64))
    images, labels = np.concatenate(images), np.concatenate(labels)
    order = rng.permutation(len(labels))
    return images[order], labels[order]


def save_grid(images, labels, path):
    """One row per class, 10 samples each."""
    from PIL import Image
    rows = [np.concatenate(images[labels == c][:10], axis=1) for c in range(10)]
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=f"{DRIVE}/CI Images/subset_64.npz")
    p.add_argument("--splits_dir", default=f"{DRIVE}/CI Images")
    p.add_argument("--weights", default=f"{DRIVE}/CI Project Checkpoints/checkpoints/"
                                        "vaegan_adv10_dlr1e4.weights.h5")
    p.add_argument("--sha256", default=FROZEN_SHA)
    p.add_argument("--out_dir", default=f"{DRIVE}/CI Project Checkpoints/synthetic")
    # TRAIN has under 1,200 images in any class, so this covers ratio 1.0
    p.add_argument("--per_class", type=int, default=1200)
    p.add_argument("--shrink", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if sha256(args.weights) != args.sha256:
        raise SystemExit("Weights hash differs from the frozen checkpoint. Stop and ask Member 2.")
    model = VAE(latent_dim=256)
    model(np.zeros((1, 64, 64, 3), np.float32))
    model.load_weights(args.weights)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    info = {}
    for tag, csv in (("100pct", "train_indices.csv"), ("10pct", "labelled10pct_indices.csv")):
        x, y = load_split(args.data, Path(args.splits_dir) / csv)
        real = np.bincount(y, minlength=10)
        if args.per_class < real.max():
            raise SystemExit(f"--per_class must be at least {real.max()} for {tag}")
        start = time.time()
        images, labels = make_bank(model, x, y, args.per_class, args.shrink, args.seed)
        seconds = time.time() - start
        path = out / f"synth_vaegan_{tag}.npz"
        np.savez_compressed(path, images=images, labels=labels)
        save_grid(images, labels, out / f"synth_vaegan_{tag}_grid.png")
        info[path.name] = {
            "path": str(path), "keys": ["images", "labels"], "sha256": sha256(path),
            "fitted_on": csv, "real_per_class": real.tolist(), "per_class": args.per_class,
            "shrink": args.shrink, "seed": args.seed, "weights_sha256": args.sha256,
            "seconds_including_encoding": round(seconds, 1),
        }
        print(path, images.shape, images.dtype, np.bincount(labels))
    (out / "synthetic_banks.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()