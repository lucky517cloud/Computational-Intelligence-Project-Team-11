"""Class-conditional synthetic image banks for the augmentation study (Member 1, Milestone 2).

Method (the class-conditional method chosen for Generation with the Decoder):
  encode the labelled TRAIN images with the frozen encoder -> latent MEANS;
  fit one Gaussian per class to those means (Ledoit-Wolf shrinkage covariance);
  sample z ~ N(mu_c, Sigma_c) and decode with the frozen decoder.
Why: no extra training and no pretrained network; the same decoder as the unconditional samples.
Why shrinkage: with 10% labels there are only ~110 images per class but 256 latent dimensions,
so the plain sample covariance is singular. Shrinkage keeps it valid; same method for both banks.

LABEL RULE (brief, section 5): in the 10% setting the generator may use ONLY the labelled 10% of
TRAIN for anything that needs labels. The class Gaussians need labels, so two banks are made:
  synth_10pct_<model>.npz  : Gaussians fitted on results/splits/labelled10pct_indices.csv only
  synth_100pct_<model>.npz : Gaussians fitted on all TRAIN
Use the 10pct bank for every 10%-label run and the 100pct bank for every 100%-label run.
TEST and VAL are never used here.

Each .npz holds  images (N,64,64,3) uint8 [0,255]   labels (N,) int64 0..9
Order is class-interleaved (0,1,...,9,0,1,...,9,...): ANY prefix whose length is a multiple of 10
is exactly balanced. Ratio r at L labelled real images needs round(r*L/10) images per class.

Run on Colab (T4), from the repo root:
  python src/experiments/make_synth_banks.py --model vaegan --latent_dim 256 \\
      --weights ".../checkpoints/vaegan_adv10_dlr1e4.weights.h5" \\
      --expect_sha256 426b371479ff85422a51d0ab1dd6d8db8e04c04d555e8393e943f32f7637f0f6
(--model vae with vae_z256.weights.h5 makes the same banks from the Milestone 1 VAE, for comparison.)
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "data"))
sys.path.insert(0, str(ROOT / "src" / "evaluation"))

NUM_CLASSES = 10


# ----------------------------------------------------------------------------- pure numpy part
def fit_class_gaussians(means, labels, num_classes=NUM_CLASSES):
    """One (mu, sigma) per class from latent means; sigma = Ledoit-Wolf shrinkage covariance."""
    from sklearn.covariance import LedoitWolf
    out = []
    for c in range(num_classes):
        z = means[labels == c].astype(np.float64)
        if len(z) < 5:
            raise ValueError(f"class {c} has only {len(z)} images: cannot fit a Gaussian")
        out.append((z.mean(0), LedoitWolf().fit(z).covariance_))
    return out


def sample_bank(gaussians, n_per_class, decode_fn, seed=0, batch_size=256):
    """Sample n_per_class latents per class, decode, return (uint8 images, labels), interleaved."""
    rng = np.random.default_rng(seed)
    zs = []
    for mu, sigma in gaussians:                     # fixed seed, class by class
        zs.append(rng.multivariate_normal(mu, sigma, size=n_per_class, method="eigh"))
    z = np.stack(zs, axis=1).reshape(-1, mu.shape[0]).astype(np.float32)   # (n, C, d) -> interleaved
    labels = np.tile(np.arange(len(gaussians)), n_per_class).astype(np.int64)
    imgs = []
    for i in range(0, len(z), batch_size):
        imgs.append(np.asarray(decode_fn(z[i:i + batch_size])))
    x = np.concatenate(imgs)
    x = np.clip((x + 1.0) * 127.5, 0, 255).round().astype(np.uint8)        # [-1,1] -> uint8
    return x, labels


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------- model loading
def load_model(weights, latent_dim):
    """Return (encode_means_fn, decode_fn), both in the [-1, 1] pixel range.

    The frozen VAE-GAN (vaegan_adv10_dlr1e4) has the SAME architecture as the Milestone 1 VAE
    (the discriminator was discarded at save time), so it loads straight into VAE(latent_dim).
    The encoder returns [mean, log_var]; we use the MEAN (index 0), as for the probes.
    """
    from src.models.vae.vae import VAE
    m = VAE(latent_dim=latent_dim)
    m(np.zeros((1, 64, 64, 3), np.float32))                 # build the layers, then load weights
    m.load_weights(weights)
    return (lambda x: np.asarray(m.encoder(x, training=False)[0]),
            lambda z: m.decoder(z, training=False))


def encode_means(encode_fn, images_uint8, batch_size=256):
    out = []
    for i in range(0, len(images_uint8), batch_size):
        x = images_uint8[i:i + batch_size].astype(np.float32) / 127.5 - 1.0   # uint8 -> [-1, 1]
        out.append(encode_fn(x))
    return np.concatenate(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["vae", "vaegan"], required=True,
                    help="only a label for file names: both load into the M1 VAE class")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--latent_dim", type=int, default=256)
    ap.add_argument("--npz", default=str(ROOT / "data" / "processed" / "subset_64.npz"))
    ap.add_argument("--splits", default=None)
    ap.add_argument("--out_dir", default=str(ROOT / "results" / "synthetic"))
    ap.add_argument("--n_per_class_100", type=int, default=1200, help="ratio 1 at 100%% needs ~1,103")
    ap.add_argument("--n_per_class_10", type=int, default=150, help="ratio 1 at 10%% needs ~110")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--expect_sha256", default=None, help="stop if the weights file hash differs")
    a = ap.parse_args(argv)

    import pandas as pd
    from dataset import find_splits_dir, load_split
    splits = Path(a.splits or find_splits_dir(ROOT))
    x_tr, y_tr = load_split(a.npz, splits / "train_indices.csv", "uint8")        # TRAIN only
    lab_idx = pd.read_csv(splits / "labelled10pct_indices.csv")["index"].to_numpy()
    tr_idx = pd.read_csv(splits / "train_indices.csv")["index"].to_numpy()
    pos = {int(v): i for i, v in enumerate(tr_idx)}
    sub = np.array([pos[int(v)] for v in lab_idx])                               # labelled 10% inside TRAIN
    print(f"TRAIN {len(x_tr)} images, labelled 10% subset {len(sub)} images")

    wsha = sha256_of(a.weights)
    if a.expect_sha256 and wsha != a.expect_sha256.lower():
        raise SystemExit(f"weights hash mismatch: file {wsha} != expected {a.expect_sha256}")
    print("weights sha256:", wsha)
    encode_fn, decode_fn = load_model(a.weights, a.latent_dim)
    means = encode_means(encode_fn, x_tr)                                        # encode TRAIN once
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    for tag, rows, n_pc in (("10pct", sub, a.n_per_class_10), ("100pct", np.arange(len(x_tr)), a.n_per_class_100)):
        gauss = fit_class_gaussians(means[rows], y_tr[rows])
        images, labels = sample_bank(gauss, n_pc, decode_fn, seed=a.seed)
        path = out / f"synth_{tag}_{a.model}.npz"
        np.savez_compressed(path, images=images, labels=labels)
        meta = {"file": path.name, "generator": a.model, "weights": str(a.weights), "weights_sha256": wsha,
                "latent_dim": a.latent_dim, "method": "per-class Gaussian on latent means, Ledoit-Wolf",
                "fitted_on_images": int(len(rows)), "fitted_on": "labelled 10% of TRAIN" if tag == "10pct" else "all TRAIN",
                "n_per_class": n_pc, "n_total": int(len(images)), "seed": a.seed,
                "value_range": "uint8 [0,255]", "order": "class-interleaved, any prefix of 10k images is balanced"}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        try:                                                                      # sample grid: one row per class
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            from fid_monitor import make_grid
            first = images[:10 * 10].astype(np.float32) / 127.5 - 1.0             # 10 images per class
            order = np.argsort(labels[:100], kind="stable")
            plt.imsave(out / f"samples_{tag}_{a.model}.png", make_grid(first[order], nrow=10))
        except Exception as e:
            print("grid skipped:", e)
        print(f"{tag}: {images.shape} -> {path}  ({path.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
