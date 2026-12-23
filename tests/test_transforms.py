"""Tests for the shared image transforms."""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from src.data.transforms import (
    normalize_images,
    build_classifier_augmentation,
    make_classifier_train_batch_transform,
)


@pytest.fixture
def images():
    rng = np.random.default_rng(42)

    return rng.integers(
        0,
        256,
        size=(8, 64, 64, 3),
        dtype=np.uint8
    )


def test_normalize_images_uint8(images):

    output = normalize_images(images)

    assert output.shape == images.shape
    assert output.dtype == tf.float32

    values = output.numpy()

    assert values.min() >= -1.0
    assert values.max() <= 1.0


def test_normalize_images_float_01():

    x = np.random.default_rng(1).uniform(
        0, 1, (4, 64, 64, 3)
    ).astype(np.float32)

    output = normalize_images(x, input_range="0_1")

    assert output.shape == x.shape
    assert output.numpy().min() >= -1.0
    assert output.numpy().max() <= 1.0


def test_normalize_images_rejects_invalid_shape():

    x = np.zeros((64, 64), dtype=np.float32)

    with pytest.raises(ValueError):
        normalize_images(x)


def test_augmentation_preserves_shape(images):

    augmentation = build_classifier_augmentation(seed=42)

    x = tf.convert_to_tensor(images, dtype=tf.float32)

    output = augmentation(x, training=True)

    assert output.shape == x.shape
    assert output.dtype == tf.float32


def test_augmentation_eval_mode_does_not_change_images(images):

    augmentation = build_classifier_augmentation(seed=42)

    x = tf.convert_to_tensor(images, dtype=tf.float32)

    output = augmentation(x, training=False)

    np.testing.assert_allclose(
        output.numpy(),
        x.numpy()
    )


def test_augmentation_produces_finite_values(images):

    augmentation = build_classifier_augmentation(seed=42)

    x = tf.convert_to_tensor(images, dtype=tf.float32)

    output = augmentation(x, training=True)

    assert np.isfinite(output.numpy()).all()


def test_batch_transform_preserves_labels(images):

    transform = make_classifier_train_batch_transform(seed=42)

    x = tf.convert_to_tensor(images, dtype=tf.float32)

    labels = tf.constant(
        [0, 1, 2, 3, 4, 5, 6, 7],
        dtype=tf.int32
    )

    output_images, output_labels = transform((x, labels))

    assert output_images.shape == x.shape

    np.testing.assert_array_equal(
        output_labels.numpy(),
        labels.numpy()
    )