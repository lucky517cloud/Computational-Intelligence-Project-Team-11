"""python -m pytest tests/test_rebuild_check.py -v   (no TensorFlow, no raw data needed)"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rebuild_check as rc  # noqa: E402


def make_folder(d, x, y):
    d.mkdir()
    np.savez_compressed(d / "subset_64.npz", x=x, y=y)
    for n in rc.CSV_FILES:
        (d / n).write_text("a,b\n1,2\n")


def test_identical_rebuild_passes_and_changed_pixel_fails(tmp_path):
    x = np.random.default_rng(0).integers(0, 256, (20, 64, 64, 3), dtype=np.uint8)
    y = np.arange(20) % 10
    make_folder(tmp_path / "orig", x, y)
    shutil.copytree(tmp_path / "orig", tmp_path / "same")
    assert rc.main(["--rebuilt", str(tmp_path / "same"), "--original", str(tmp_path / "orig"),
                    "--out", str(tmp_path / "ok.json")]) == 0
    assert json.loads((tmp_path / "ok.json").read_text())["status"] == "completed"
    x2 = x.copy(); x2[3, 0, 0, 0] ^= 1                    # a single changed pixel
    make_folder(tmp_path / "bad", x2, y)
    assert rc.main(["--rebuilt", str(tmp_path / "bad"), "--original", str(tmp_path / "orig"),
                    "--out", str(tmp_path / "bad.json")]) == 1
    r = json.loads((tmp_path / "bad.json").read_text())
    assert r["status"] == "failed" and r["n_images_different"] == 1 and r["checks"]["images_identical"] is False


def test_changed_index_file_is_detected(tmp_path):
    x = np.zeros((5, 64, 64, 3), np.uint8); y = np.arange(5)
    make_folder(tmp_path / "orig", x, y); shutil.copytree(tmp_path / "orig", tmp_path / "re")
    (tmp_path / "re" / "val_indices.csv").write_text("a,b\n9,9\n")
    res = rc.compare(tmp_path / "re", tmp_path / "orig")
    assert res["identical"] is False and res["checks"]["val_indices.csv"] is False
