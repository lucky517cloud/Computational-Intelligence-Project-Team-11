"""Check the FID monitor on REAL TRAIN images and make the first reference points (Member 1).

Run in Google Colab with a T4 GPU, from the repo root:

    python src/experiments/run_fid_monitor_check.py \
        --npz  "/content/drive/MyDrive/<your folder>/subset_64.npz" \
        --cache "/content/drive/MyDrive/CI Project Checkpoints/fid_real_stats_train.npz" \
        --vae_weights "/content/drive/MyDrive/CI Project Checkpoints/checkpoints/vae_z256.weights.h5" \
        --latent_dim 256

It evaluates THREE generators with exactly the settings the monitor will use in VAE-GAN training
(2,048 generated images, same Inception implementation, same TRAIN statistics):
    1. uniform noise       -> the 'worst case' reference (FID about 400 is expected)
    2. the selected VAE    -> the baseline Member 2's VAE-GAN has to beat (prior samples)
    3. TRAIN vs TRAIN      -> the floor: a perfect generator still gets this FID at N = 2048
Results: results/tables/fid_monitor_check.csv. Only TRAIN images are used (never VAL/TEST).
--smoke: random Inception weights and tiny sizes (checks the code only, no download).
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "data"))
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
from dataset import find_splits_dir, load_split                       # noqa: E402
import fid_monitor as fm                                              # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", default=str(ROOT / "data" / "processed" / "subset_64.npz"))
    ap.add_argument("--splits", default=None)
    ap.add_argument("--cache", default=str(ROOT / "fid_real_stats_train.npz"),
                    help="where the TRAIN Inception statistics are cached (put it on Drive)")
    ap.add_argument("--vae_weights", default=None, help="weights of the selected VAE (vae_z256)")
    ap.add_argument("--latent_dim", type=int, default=256)
    ap.add_argument("--n", type=int, default=2048, help="generated images per point")
    ap.add_argument("--out_csv", default=str(ROOT / "results" / "tables" / "fid_monitor_check.csv"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)

    weights, n = ("imagenet", a.n) if not a.smoke else (None, 40)
    splits = a.splits or find_splits_dir(ROOT)
    train, _ = load_split(a.npz, Path(splits) / "train_indices.csv", "uint8")      # TRAIN only
    if a.smoke:
        train = train[:120]
    print(f"TRAIN images: {len(train)}")

    tmp_csv = Path(a.out_csv).with_name("_fid_monitor_scratch.csv")
    tmp_csv.unlink(missing_ok=True)
    mon = fm.FIDMonitor(lambda: None, train, out_csv=tmp_csv, cache_path=a.cache,
                        weights=weights, min_images=1 if a.smoke else 2048, compute_kid=True)
    print(f"real statistics ready ({mon.real_stats_seconds:.0f}s; cached at {a.cache})")

    rng = np.random.default_rng(0)
    gens = {"uniform noise": fm.make_placeholder_generator(n=n, seed=0)}
    pick = rng.choice(len(train), n, replace=False)
    gens["TRAIN images (floor at this N)"] = \
        lambda: train[pick].astype(np.float32) / 127.5 - 1.0                        # [-1, 1]
    if a.vae_weights:
        from src.models.vae.vae import VAE
        vae = VAE(latent_dim=a.latent_dim)
        vae(np.zeros((1, 64, 64, 3), np.float32))                                   # build, then load
        vae.load_weights(a.vae_weights)
        gens["selected VAE, prior samples"] = fm.make_prior_generator(
            vae.decoder, a.latent_dim, n=n, seed=0)

    rows = []
    for name, g in gens.items():
        mon.generator_fn = g
        r = mon.evaluate(step=0, epoch=0)
        rows.append([name, r["n_generated"], r["n_real"], r["fid"], r["kid_mean"], r["kid_std"], r["seconds"]])
        print(f"{name:32s} N={r['n_generated']}  FID {r['fid']:8.2f}  KID {r['kid_mean']:.4f}  ({r['seconds']:.0f}s)")
    tmp_csv.unlink(missing_ok=True)

    Path(a.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["generator", "n_generated", "n_real_train", "fid", "kid_mean", "kid_std", "seconds"])
        w.writerows(rows)
    print("saved", a.out_csv)
    return rows


if __name__ == "__main__":
    main()
