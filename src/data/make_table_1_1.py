"""Make Table 1.1 (images per class and split) and the example-images figure.

Reads  the split CSVs (data/splits or results/splits)  and  data/processed/subset_64.npz
(the .npz stays out of Git).
Writes results/tables/table_1_1_dataset.csv and results/figures/example_images.png.

Run from anywhere:
    python src/data/make_table_1_1.py
"""
import argparse
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # draw to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # so we can import build_subset
from build_subset import CLASS_NAMES, CLASSES              # noqa: E402
from dataset import find_splits_dir, read_arrays           # noqa: E402

ROOT = Path(__file__).resolve().parents[2]                  # repo root


def make_table(splits_dir, tables_dir):
    df = pd.concat([pd.read_csv(Path(splits_dir) / f"{s}_indices.csv")
                    for s in ["train", "val", "test"]])
    t = (df.groupby(["label", "split"]).size().unstack()
           .reindex(columns=["train", "val", "test"]).fillna(0).astype(int))
    t.insert(0, "class", CLASS_NAMES)       # rows are ordered by label 0..9
    t.insert(0, "wnid", CLASSES)
    t["total"] = t[["train", "val", "test"]].sum(axis=1)

    rej = pd.read_csv(Path(splits_dir) / "rejected.csv")    # unreadable files that were skipped
    t["rejected"] = [int((rej["wnid"] == w).sum()) for w in CLASSES]

    totals = t[["train", "val", "test", "total", "rejected"]].sum().tolist()
    t.loc["Total"] = ["", ""] + totals

    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    t.to_csv(tables_dir / "table_1_1_dataset.csv", index_label="label")

    # Colour-mode conversions (grayscale / CMYK -> RGB), if the builder logged them.
    conv = Path(splits_dir) / "conversions.csv"
    if conv.exists():
        shutil.copy(conv, tables_dir / "table_1_1_conversions.csv")
    return t


def make_figure(npz_path, figures_dir, per_class=8):
    arrays = read_arrays(npz_path)
    X, y = arrays["images"], arrays["labels"]
    fig, ax = plt.subplots(len(CLASSES), per_class, figsize=(per_class, 10.5))
    for c in range(len(CLASSES)):
        for j, i in enumerate(np.where(y == c)[0][:per_class]):
            ax[c, j].imshow(X[i])
            ax[c, j].axis("off")
        ax[c, 0].set_title(CLASS_NAMES[c], fontsize=7, loc="left")
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / "example_images.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=str(ROOT / "data" / "processed" / "subset_64.npz"))
    ap.add_argument("--splits", default=None, help="folder with the split CSVs (auto-detected)")
    ap.add_argument("--tables", default=str(ROOT / "results" / "tables"))
    ap.add_argument("--figures", default=str(ROOT / "results" / "figures"))
    a = ap.parse_args()

    splits_dir = a.splits or find_splits_dir(ROOT)
    print(make_table(splits_dir, a.tables))
    make_figure(a.npz, a.figures)
    print("Saved table_1_1_dataset.csv and example_images.png")


if __name__ == "__main__":
    main()
