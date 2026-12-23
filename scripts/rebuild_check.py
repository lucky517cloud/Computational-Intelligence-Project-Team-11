"""Rebuild check (Member 1, Milestone 2, week 15): did re-running the subset builder on the raw
ImageNet files reproduce the dataset EXACTLY?

Step 1 (Kaggle notebook with the ImageNet competition data attached; GPU not needed):
    python src/data/build_subset.py --out /kaggle/working/rebuilt
Step 2 (same notebook, original files uploaded as a Kaggle dataset, or on your laptop):
    python scripts/rebuild_check.py --rebuilt /kaggle/working/rebuilt --original <folder with the
        ORIGINAL subset_64.npz and the 6 split CSVs> --member "Member 1"
It compares: the image array (every pixel), the labels, and each index file (train / val / test /
labelled10pct / rejected / conversions). It writes results/runs/rebuild_check.json in the run-record
format that src/tools/make_tables.py accepts (run_id, study, status).
Exit code 0 = identical, 1 = something differs (the JSON lists what).
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CSV_FILES = ["train_indices.csv", "val_indices.csv", "test_indices.csv",
             "labelled10pct_indices.csv", "rejected.csv", "conversions.csv"]


def load_xy(npz):
    d = np.load(npz)
    keys = set(d.files)
    return d["images" if "images" in keys else "x"], d["labels" if "labels" in keys else "y"]


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def find_npz(folder):
    f = sorted(Path(folder).glob("*.npz"))
    if not f:
        raise SystemExit(f"no .npz file in {folder}")
    return f[0]


def compare(rebuilt, original):
    rebuilt, original = Path(rebuilt), Path(original)
    out = {"checks": {}}
    xa, ya = load_xy(find_npz(original))
    xb, yb = load_xy(find_npz(rebuilt))
    out["checks"]["image_array_shape"] = {"original": list(xa.shape), "rebuilt": list(xb.shape)}
    same_shape = xa.shape == xb.shape
    out["checks"]["images_identical"] = bool(same_shape and np.array_equal(xa, xb))
    out["checks"]["labels_identical"] = bool(ya.shape == yb.shape and np.array_equal(ya, yb))
    out["sha256_images_original"] = hashlib.sha256(np.ascontiguousarray(xa).tobytes()).hexdigest()
    out["sha256_images_rebuilt"] = hashlib.sha256(np.ascontiguousarray(xb).tobytes()).hexdigest()
    if same_shape:
        out["n_images_different"] = int((xa != xb).reshape(len(xa), -1).any(1).sum())
    for name in CSV_FILES:                       # byte-for-byte comparison of the index files
        a, b = original / name, rebuilt / name
        out["checks"][name] = bool(a.exists() and b.exists() and sha_file(a) == sha_file(b))
    out["identical"] = all(v is True for k, v in out["checks"].items() if k != "image_array_shape")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rebuilt", required=True, help="folder written by build_subset.py")
    ap.add_argument("--original", required=True, help="folder with the original npz + split CSVs")
    ap.add_argument("--member", default="Member 1")
    ap.add_argument("--out", default=str(ROOT / "results" / "runs" / "rebuild_check.json"))
    a = ap.parse_args(argv)
    res = compare(a.rebuilt, a.original)
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=ROOT).stdout.strip() or None
    except Exception:
        commit = None
    rec = {"run_id": "rebuild_check", "run": "rebuild_check", "study": "dataset_rebuild",
           "task": "rebuild_subset_from_raw", "status": "completed" if res["identical"] else "failed",
           "member": a.member, "commit": commit, "git_commit": commit, **res}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=2))
    print(json.dumps({k: rec[k] for k in ("status", "identical", "checks")}, indent=2))
    print("saved", a.out)
    return 0 if res["identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
