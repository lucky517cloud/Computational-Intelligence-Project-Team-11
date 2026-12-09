"""FID/KID pipeline check on REAL images (Member 1, Milestone 1: "tested on real images").

Run it where the ImageNet Inception weights can be downloaded (e.g. Google Colab):
    python src/experiments/check_fid_kid.py --n 1000

It takes two disjoint sets of N real TRAIN images (A and B, same distribution) and N random
noise images, and reports
    * FID and KID  A vs B      -> should be small (the two sets come from the same distribution)
    * FID and KID  A vs noise  -> should be much larger
    * FID of A vs B for smaller sample sizes -> shows that FID is biased upwards for small N
Only TRAIN images are used (never TEST). Results are printed and written to a CSV file.
--smoke uses random Inception weights and a handful of images: it checks the code only.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "data"))
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
from dataset import find_splits_dir, load_split                                  # noqa: E402
from fid_kid import fid_from_features, inception_features, kid_from_features    # noqa: E402


def run(npz, splits, n, weights, sizes, seed=0, batch_size=50):
    x, _ = load_split(npz, Path(splits) / "train_indices.csv", "uint8")        # TRAIN only
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    if 2 * n > len(order):
        raise ValueError(f"need 2 x {n} TRAIN images, only {len(order)} available")
    real_a, real_b = x[order[:n]], x[order[n:2 * n]]
    noise = rng.integers(0, 256, (n, 64, 64, 3), dtype=np.uint8)
    fa, fb, fn = (inception_features(v, "uint8", batch_size=batch_size, weights=weights)
                  for v in (real_a, real_b, noise))

    def row(name, f1, f2):
        kid_mean, kid_std = kid_from_features(f1, f2, num_subsets=50, subset_size=min(1000, len(f1)))
        return [name, len(f1), fid_from_features(f1, f2), kid_mean, kid_std]

    rows = [row("TRAIN vs other TRAIN", fa, fb), row("TRAIN vs uniform noise", fa, fn)]
    for m in sizes:                                                              # bias with small N
        if 2 <= m < n:
            rows.append(row(f"TRAIN vs other TRAIN, smaller N", fa[:m], fb[:m]))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", default=str(ROOT / "data" / "processed" / "subset_64.npz"))
    ap.add_argument("--splits", default=None, help="folder with the split CSVs (auto-detected)")
    ap.add_argument("--n", type=int, default=1000, help="images per set")
    ap.add_argument("--out", default=str(ROOT / "results" / "tables" / "fid_pipeline_check.csv"))
    ap.add_argument("--smoke", action="store_true", help="random weights, tiny sets (code check only)")
    a = ap.parse_args(argv)

    splits = a.splits or find_splits_dir(ROOT)
    n, weights, sizes = (a.n, "imagenet", [100, 250, 500]) if not a.smoke else (30, None, [10, 20])
    rows = run(a.npz, splits, n, weights, sizes, batch_size=50 if not a.smoke else 5)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["comparison", "n", "fid", "kid_mean", "kid_std"])
        w.writerows(rows)
    for r in rows:
        print(f"{r[0]:32s} N={r[1]:5d}  FID {r[2]:9.3f}  KID {r[3]:8.5f} +- {r[4]:.5f}")
    return rows


if __name__ == "__main__":
    main()
