"""Team T42 ImageNet subset: 10 classes, 64x64 RGB, TRAIN/VAL/TEST splits.

Design choices (documented because the brief asks for them):
  * Resize: the SHORTER side is scaled to 64 px with Lanczos resampling, so the
    aspect ratio is kept (no stretching).
  * Crop:   centre 64x64 crop. Approximation: this trims the edges of wide or
    tall photos, so part of the object can be cut off.
  * Colour: every image is converted to RGB. Grayscale ('L') images get their
    single channel copied to R, G and B; CMYK images are converted by Pillow's
    standard CMYK->RGB formula (an approximation of the true colours).
  * Splits: VAL = 10 % of each class's training folder (stratified, seed 0).
            TEST = the 50 official ILSVRC-2012 validation images of each class.
  * Storage (ICD section 5.4): ONE file, dataset.npz, with the fields
        images (N,64,64,3) uint8 | labels (N,) | wnids (N,) | filenames (N,).
    Pixels stay uint8 (0..255) in the file because float32 [-1,1] would be about
    630 MB, far over the 200 MB limit of the brief. The ICD value range [-1,1]
    is delivered when loading: src/data/dataset.py load_split() returns [-1,1]
    by default.
"""
import argparse
import hashlib
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# Team T42 assignment card: WordNet ID -> label number (position in this list).
CLASSES = ["n01687978", "n01742172", "n01753488", "n02085620", "n02085782",
           "n03602883", "n03782006", "n04044716", "n04328186", "n09229709"]
CLASS_NAMES = ["agama", "boa constrictor", "horned viper", "Chihuahua",
               "Japanese spaniel", "joystick", "monitor", "radio telescope",
               "stopwatch", "bubble"]
WNID2LABEL = {w: i for i, w in enumerate(CLASSES)}

NPZ_NAME = "dataset.npz"   # name required by the ICD (section 5.4)
SIZE = 64            # output image side in pixels
SPLIT_SEED = 0       # seed for the TRAIN/VAL split
LABELLED_SEED = 1    # seed for the fixed 10 % labelled subset (used again in Milestone 2)

KAGGLE_ROOTS = [
    "/kaggle/input/competitions/imagenet-object-localization-challenge",
    "/kaggle/input/imagenet-object-localization-challenge",
]


def find_raw_root(user_path=None):
    """Return the folder that contains ILSVRC/ and LOC_val_solution.csv."""
    if user_path:
        return Path(user_path)
    for p in KAGGLE_ROOTS:
        if Path(p).exists():
            return Path(p)
    raise FileNotFoundError(
        "Raw ImageNet folder not found. Pass it explicitly with --raw-root.")


def load_image(path):
    """Read one image file -> (64x64x3 uint8 array, original colour mode)."""
    img = Image.open(path)
    mode = img.mode                    # remember 'RGB' / 'L' / 'CMYK' for the report
    img = img.convert("RGB")           # handles grayscale and CMYK
    w, h = img.size
    scale = SIZE / min(w, h)           # makes the shorter side exactly 64
    new_w = max(SIZE, round(w * scale))   # max(...) guards against rounding to 63
    new_h = max(SIZE, round(h * scale))
    img = img.resize((new_w, new_h), Image.LANCZOS)
    left = (new_w - SIZE) // 2         # centre crop
    top = (new_h - SIZE) // 2
    img = img.crop((left, top, left + SIZE, top + SIZE))
    return np.asarray(img, dtype=np.uint8), mode


def build(train_dir, val_dir, val_csv, max_per_class=None):
    """Load every image and decide its split. Returns parallel lists."""
    images, labels, names, split, rejected = [], [], [], [], []
    modes = Counter()                  # (split, original mode) -> count
    rng = np.random.default_rng(SPLIT_SEED)
    t0 = time.time()

    # ---- TRAIN and VAL come from the training folders -----------------------
    for wnid in CLASSES:
        files = sorted(os.listdir(Path(train_dir) / wnid))   # sorted = fixed order
        if max_per_class:                                    # quick smoke test only
            files = files[:max_per_class]
        good = []
        for f in files:
            try:
                arr, mode = load_image(Path(train_dir) / wnid / f)
                good.append((f, arr, mode))
            except Exception as e:                           # corrupt file: log it, go on
                rejected.append((wnid, f, str(e)))
        n_val = round(0.1 * len(good))                       # 10 % of THIS class
        val_pos = set(rng.permutation(len(good))[:n_val].tolist())
        for i, (f, arr, mode) in enumerate(good):
            s = "val" if i in val_pos else "train"
            images.append(arr)
            labels.append(WNID2LABEL[wnid])
            names.append(f"{wnid}/{f}")
            split.append(s)
            modes[(s, mode)] += 1
        print(f"{wnid}: {len(good)} images ({(time.time() - t0) / 60:.1f} min)")

    # ---- TEST = official ILSVRC-2012 validation images of our classes -------
    sol = pd.read_csv(val_csv).sort_values("ImageId")
    sol["wnid"] = sol["PredictionString"].str.split().str[0]  # first token = WordNet ID
    for _, r in sol[sol["wnid"].isin(CLASSES)].iterrows():
        try:
            arr, mode = load_image(Path(val_dir) / f"{r.ImageId}.JPEG")
        except Exception as e:
            rejected.append((r.wnid, r.ImageId, str(e)))
            continue
        images.append(arr)
        labels.append(WNID2LABEL[r.wnid])
        names.append(f"val/{r.ImageId}")
        split.append("test")
        modes[("test", mode)] += 1

    return images, labels, names, split, rejected, modes


def save(out_dir, images, labels, names, split, rejected, modes, npz_name=NPZ_NAME):
    """Write the array, the index files and the logs; print table + SHA-256."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    X, y = np.stack(images), np.array(labels)
    splits = pd.DataFrame({"index": range(len(X)), "file": names,
                           "label": y, "split": split})

    # Fixed 10 % labelled subset, drawn ONCE from TRAIN, class by class.
    rng2 = np.random.default_rng(LABELLED_SEED)
    parts = []
    for lab in range(len(CLASSES)):
        g = splits[(splits.split == "train") & (splits.label == lab)]
        pick = rng2.choice(g.index.to_numpy(), size=round(0.1 * len(g)), replace=False)
        parts.append(splits.loc[np.sort(pick)])
    labelled = pd.concat(parts)

    wnids = np.array([CLASSES[int(l)] for l in y])          # one WordNet ID per image
    np.savez_compressed(out_dir / npz_name, images=X, labels=y,
                        wnids=wnids, filenames=np.array(names))
    for s in ["train", "val", "test"]:
        splits[splits.split == s].to_csv(out_dir / f"{s}_indices.csv", index=False)
    labelled.to_csv(out_dir / "labelled10pct_indices.csv", index=False)
    pd.DataFrame(rejected, columns=["wnid", "file", "error"]).to_csv(
        out_dir / "rejected.csv", index=False)
    pd.DataFrame([(s, m, c) for (s, m), c in sorted(modes.items())],
                 columns=["split", "original_mode", "count"]).to_csv(
        out_dir / "conversions.csv", index=False)

    print("X shape:", X.shape)
    print("SHA-256:", hashlib.sha256(X.tobytes()).hexdigest())
    print(splits.groupby(["label", "split"]).size().unstack()
          .reindex(columns=["train", "val", "test"]).fillna(0).astype(int))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-root", default=None,
                    help="folder containing ILSVRC/ and LOC_val_solution.csv "
                         "(auto-detected on Kaggle)")
    ap.add_argument("--out", default="out", help="output folder")
    ap.add_argument("--npz-name", default=NPZ_NAME, help="name of the array file")
    ap.add_argument("--max-per-class", type=int, default=None,
                    help="SMOKE TEST ONLY: use at most N training images per class. "
                         "The result is NOT the real dataset.")
    a = ap.parse_args()

    base = find_raw_root(a.raw_root)
    res = build(base / "ILSVRC/Data/CLS-LOC/train",
                base / "ILSVRC/Data/CLS-LOC/val",
                base / "LOC_val_solution.csv",
                max_per_class=a.max_per_class)
    save(a.out, *res, npz_name=a.npz_name)


if __name__ == "__main__":
    main()
