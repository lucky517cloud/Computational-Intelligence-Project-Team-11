"""Tests for load_image() in src/data/build_subset.py (no ImageNet needed)."""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data"))
from build_subset import CLASSES, CLASS_NAMES, SIZE, load_image, save  # noqa: E402


def _save(tmp_path, mode, size, name, color=None):
    p = tmp_path / name
    Image.new(mode, size, color).save(p, format="JPEG")
    return p


@pytest.mark.parametrize("mode,size", [
    ("RGB", (500, 375)),     # normal landscape photo
    ("RGB", (300, 800)),     # tall photo
    ("L", (400, 300)),       # grayscale
    ("CMYK", (400, 300)),    # CMYK
    ("RGB", (40, 30)),       # smaller than 64: must be upscaled, not crash
])
def test_output_is_64x64_rgb_uint8(tmp_path, mode, size):
    arr, original_mode = load_image(_save(tmp_path, mode, size, "a.jpg"))
    assert arr.shape == (SIZE, SIZE, 3)
    assert arr.dtype == np.uint8
    assert original_mode == mode           # the original mode is reported for the log


def test_grayscale_copies_channel_to_rgb(tmp_path):
    arr, _ = load_image(_save(tmp_path, "L", (200, 200), "g.jpg", color=100))
    assert np.allclose(arr[..., 0], arr[..., 1], atol=1) and np.allclose(arr[..., 1], arr[..., 2], atol=1)


def test_same_file_gives_same_array(tmp_path):
    p = _save(tmp_path, "RGB", (321, 123), "r.jpg", color=(10, 200, 30))
    a, _ = load_image(p)
    b, _ = load_image(p)
    assert np.array_equal(a, b)            # deterministic -> reproducible dataset


def test_centre_crop_keeps_the_middle(tmp_path):
    # 3 vertical stripes: red | green | blue. After a centre crop the middle (green) must dominate.
    img = Image.new("RGB", (300, 100))
    img.paste((255, 0, 0), (0, 0, 100, 100))
    img.paste((0, 255, 0), (100, 0, 200, 100))
    img.paste((0, 0, 255), (200, 0, 300, 100))
    p = tmp_path / "stripes.png"
    img.save(p)
    arr, _ = load_image(p)
    assert arr[32, 32].tolist() == [0, 255, 0]
    assert arr[..., 1].mean() > arr[..., 0].mean() and arr[..., 1].mean() > arr[..., 2].mean()


def test_card_lists_are_consistent():
    assert len(CLASSES) == len(CLASS_NAMES) == 10
    assert len(set(CLASSES)) == 10


def test_save_writes_x_and_y_only(tmp_path):
    # 10 classes x 12 tiny images, all TRAIN (enough rows for the 10 % labelled draw)
    rng = np.random.default_rng(0)
    images, labels, names, split = [], [], [], []
    for lab, wnid in enumerate(CLASSES):
        for i in range(12):
            images.append(rng.integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8))
            labels.append(lab); names.append(f"{wnid}/{wnid}_{i}.JPEG"); split.append("train")
    save(tmp_path, images, labels, names, split, [], {})
    d = np.load(tmp_path / "subset_64.npz")
    assert set(d.files) == {"x", "y"}                       # same layout as the file on Drive
    assert d["x"].shape == (120, SIZE, SIZE, 3) and d["x"].dtype == np.uint8
    assert list(d["y"][:12]) == [0] * 12
