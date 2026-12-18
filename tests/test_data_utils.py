import numpy as np
import pytest

from src.analysis.data_utils import load_split, read_split_csv, to_minus1_1


def _make_files(tmp_path, split="val"):
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, size=(12, 64, 64, 3), dtype=np.uint8)
    y = np.arange(12) % 10
    np.savez(tmp_path / "d.npz", x=x, y=y)
    idx = [2, 5, 7]
    with open(tmp_path / "s.csv", "w") as f:
        f.write("index,file,label,split\n")
        for i in idx:
            f.write(f"{i},n0/img{i}.JPEG,{y[i]},{split}\n")
    return x, y, idx


def test_to_minus1_1_maps_endpoints():
    out = to_minus1_1(np.array([0, 255], dtype=np.uint8))
    assert out.dtype == np.float32
    assert out[0] == -1.0 and out[1] == 1.0


def test_load_split_selects_rows_and_normalises(tmp_path):
    x, y, idx = _make_files(tmp_path)
    images, labels = load_split(tmp_path / "d.npz", tmp_path / "s.csv")
    assert images.shape == (3, 64, 64, 3) and images.dtype == np.float32
    assert images.min() >= -1.0 and images.max() <= 1.0
    assert labels.tolist() == y[idx].tolist()
    assert np.allclose(images[0], x[idx[0]] / 127.5 - 1.0, atol=1e-6)


def test_test_split_is_blocked_by_default(tmp_path):
    _make_files(tmp_path, split="test")
    with pytest.raises(ValueError):
        read_split_csv(tmp_path / "s.csv")
    indices, _ = read_split_csv(tmp_path / "s.csv", allow_test=True)
    assert len(indices) == 3


def test_label_mismatch_is_detected(tmp_path):
    _make_files(tmp_path)
    lines = (tmp_path / "s.csv").read_text().splitlines()
    parts = lines[1].split(",")
    parts[2] = str((int(parts[2]) + 1) % 10)      # wrong label on the first row
    lines[1] = ",".join(parts)
    (tmp_path / "s.csv").write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError):
        load_split(tmp_path / "d.npz", tmp_path / "s.csv")
