"""Unit tests for Member 4's encoder classifier, data protection, shared augmentation and metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from src.data.classifier_data import load_split_arrays
from src.data.transforms import make_classifier_train_batch_transform
from src.experiments.run_classifiers import compute_confusion_matrix, compute_macro_f1
from src.models.classifiers.encoder_classifier import build_encoder_classifier
from src.models.vae.encoder import build_encoder

# conv1..conv4 (896+18,496+73,856+295,168) + z_mean (1,048,832) + logits (2,570)
EXPECTED_DEFAULT_PARAMS = 1_439_818


@pytest.fixture()
def vae_weights(tmp_path: Path) -> Path:
    enc = build_encoder(latent_dim=256)
    path = tmp_path / "vae_z256_encoder.weights.h5"
    enc.save_weights(str(path))
    return path


def test_encoder_classifier_shapes_and_modes(vae_weights: Path):
    x = tf.random.uniform((4, 64, 64, 3), minval=-1.0, maxval=1.0)

    sup = build_encoder_classifier(latent_dim=256, encoder_weights=None, trainable_encoder=True)
    assert sup(x, training=False).shape == (4, 10)
    assert len(sup.trainable_variables) > 2

    probe = build_encoder_classifier(latent_dim=256, encoder_weights=vae_weights, trainable_encoder=False)
    assert len(probe.encoder_backbone.trainable_variables) == 0
    assert len(probe.trainable_variables) == 2  # logits kernel + bias

    partial = build_encoder_classifier(
        latent_dim=256, encoder_weights=vae_weights, trainable_encoder=True, unfreeze_from_layer="conv3"
    )
    trainable = {l.name: l.trainable for l in partial.encoder_backbone.layers}
    assert trainable["conv1"] is False
    assert trainable["conv2"] is False
    assert trainable["conv3"] is True
    assert trainable["conv4"] is True
    assert trainable["z_mean"] is True


def test_z_log_var_branch_is_not_part_of_classifier():
    model = build_encoder_classifier(latent_dim=256)
    assert "z_log_var" not in [l.name for l in model.encoder_backbone.layers]
    assert model.count_params() == EXPECTED_DEFAULT_PARAMS


def test_pretrained_weights_are_actually_loaded(vae_weights: Path):
    reference = build_encoder(latent_dim=256)
    reference.load_weights(str(vae_weights))
    model = build_encoder_classifier(latent_dim=256, encoder_weights=vae_weights)
    for name in ("conv1", "conv4", "z_mean"):
        np.testing.assert_allclose(
            model.encoder_backbone.get_layer(name).get_weights()[0],
            reference.get_layer(name).get_weights()[0],
        )


def test_invalid_freeze_arguments_raise():
    with pytest.raises(ValueError, match="not found"):
        build_encoder_classifier(latent_dim=256, unfreeze_from_layer="does_not_exist")
    with pytest.raises(ValueError, match="conflicts"):
        build_encoder_classifier(latent_dim=256, trainable_encoder=False, unfreeze_from_layer="conv3")


def test_missing_weights_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        build_encoder_classifier(latent_dim=256, encoder_weights=tmp_path / "nope.weights.h5")


def test_test_split_blocked_by_default(tmp_path: Path):
    npz_path = tmp_path / "subset_64.npz"
    x = np.zeros((4, 64, 64, 3), dtype=np.uint8)
    y = np.array([0, 1, 2, 3], dtype=np.int32)
    np.savez(npz_path, x=x, y=y)

    test_csv = tmp_path / "test_indices.csv"
    test_csv.write_text("index,file,label,split\n0,a.jpg,0,test\n1,b.jpg,1,test\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Protocol violation blocked"):
        load_split_arrays(npz_path, test_csv, allow_test=False)

    imgs, lbls = load_split_arrays(npz_path, test_csv, allow_test=True)
    assert imgs.shape == (2, 64, 64, 3)
    assert imgs.dtype == np.float32
    np.testing.assert_allclose(imgs, -1.0)
    np.testing.assert_array_equal(lbls, [0, 1])


def test_shared_augmentation_preserves_shape_and_range():
    aug = make_classifier_train_batch_transform(seed=42)
    x = tf.random.uniform((8, 64, 64, 3), minval=-1.0, maxval=1.0)
    y = tf.range(8, dtype=tf.int32)
    x_aug, y_aug = aug((x, y))
    assert x_aug.shape == (8, 64, 64, 3)
    assert float(tf.reduce_min(x_aug)) >= -1.0 - 1e-5  # interpolation may differ by float rounding
    assert float(tf.reduce_max(x_aug)) <= 1.0 + 1e-5
    np.testing.assert_array_equal(y_aug.numpy(), y.numpy())


def test_macro_f1_and_confusion_matrix():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    assert compute_macro_f1(y_true, y_pred, num_classes=2) == pytest.approx(11 / 15)
    assert compute_confusion_matrix(y_true, y_pred, num_classes=2) == [[1, 1], [0, 2]]
