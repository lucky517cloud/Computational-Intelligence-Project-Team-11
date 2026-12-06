"""Shared image preprocessing and classifier augmentation.

The project stores RGB images as 64x64 NHWC arrays. Integer image arrays are
converted from [0, 255] to the model input range [-1, 1], matching the README
and the classifier input contract. Classifier comparisons should use the same
augmentation policy returned by :func:`build_classifier_augmentation`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math
from typing import Any


__all__ = [
    "build_classifier_augmentation",
    "make_classifier_train_batch_transform",
    "normalize_images",
]

_IMAGE_BATCH_KEYS = ("images", "image", "x")
_VALID_INPUT_RANGES = {"auto", "0_255", "0_1", "-1_1"}


def _tensorflow() -> Any:
    """Import TensorFlow only when a transform is used."""
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover - depends on runtime
        raise RuntimeError("TensorFlow is required for image transforms.") from exc
    return tf


def _validate_image_shape(images: Any, tf: Any) -> Any:
    """Require one RGB image or a batch of RGB images in channel-last layout."""
    rank = images.shape.rank
    if rank not in (3, 4):
        raise ValueError(
            "images must have shape (height, width, 3) or "
            "(batch, height, width, 3); channel-last RGB data is required."
        )

    expected_shape = [None, None, 3] if rank == 3 else [None, None, None, 3]
    try:
        return tf.ensure_shape(images, expected_shape)
    except (TypeError, ValueError) as exc:
        raise ValueError("images must have three RGB channels in the last dimension.") from exc


def _assert_range(values: Any, low: float, high: float, name: str, tf: Any) -> Any:
    """Check a tensor's value range in eager mode and in traced graphs."""
    lower_check = tf.debugging.assert_greater_equal(
        values,
        tf.cast(low, values.dtype),
        message=f"{name} values must be greater than or equal to {low}.",
    )
    upper_check = tf.debugging.assert_less_equal(
        values,
        tf.cast(high, values.dtype),
        message=f"{name} values must be less than or equal to {high}.",
    )
    if tf.executing_eagerly():
        return values
    with tf.control_dependencies([lower_check, upper_check]):
        return tf.identity(values)


def normalize_images(images: Any, *, input_range: str = "auto") -> Any:
    """Convert RGB image(s) to float32 in [-1, 1].

    Args:
        images: A single ``(H, W, 3)`` image or an NHWC batch.
        input_range: ``"auto"`` treats integer tensors as [0, 255] and float
            tensors as already normalized to [-1, 1]. Use ``"0_255"`` or
            ``"0_1"`` explicitly for floating-point images in those ranges.

    This function does not resize or crop. The dataset builder owns the
    project's aspect-ratio-preserving resize and centre-crop preprocessing.
    """
    tf = _tensorflow()
    tensor = _validate_image_shape(tf.convert_to_tensor(images), tf)

    if not isinstance(input_range, str) or input_range not in _VALID_INPUT_RANGES:
        choices = ", ".join(sorted(_VALID_INPUT_RANGES))
        raise ValueError(f"input_range must be one of: {choices}.")

    if input_range == "auto":
        if tensor.dtype.is_integer:
            selected_range = "0_255"
        elif tensor.dtype.is_floating:
            selected_range = "-1_1"
        else:
            raise TypeError("images must use an integer or floating-point dtype.")
    else:
        selected_range = input_range

    values = tf.debugging.check_numerics(
        tf.cast(tensor, tf.float32), "images must contain only finite values."
    )

    if selected_range == "0_255":
        values = _assert_range(values, 0.0, 255.0, "0_255 image", tf)
        return values * (2.0 / 255.0) - 1.0
    if selected_range == "0_1":
        values = _assert_range(values, 0.0, 1.0, "0_1 image", tf)
        return values * 2.0 - 1.0

    values = _assert_range(values, -1.0, 1.0, "-1_1 image", tf)
    return values


def build_classifier_augmentation(
    seed: int | None = None,
    *,
    horizontal_flip: bool = True,
    translation_fraction: float = 0.1,
) -> Any:
    """Build the shared, mild training-only augmentation for classifiers.

    By default, each image may be flipped horizontally and translated by up
    to 10 percent in either spatial dimension. These policy parameters can be
    set from the team's frozen classifier configuration. Reflection filling
    preserves the image value range at the borders. Calling the returned layer
    with ``training=False`` leaves validation and test images unchanged.
    """
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
    ):
        raise ValueError("seed must be a non-negative integer or None.")
    if not isinstance(horizontal_flip, bool):
        raise TypeError("horizontal_flip must be a bool.")
    if (
        isinstance(translation_fraction, bool)
        or not isinstance(translation_fraction, (int, float))
        or not math.isfinite(float(translation_fraction))
        or not 0.0 <= float(translation_fraction) <= 0.5
    ):
        raise ValueError("translation_fraction must be a finite number from 0 to 0.5.")

    tf = _tensorflow()
    layers = []
    if horizontal_flip:
        layers.append(tf.keras.layers.RandomFlip("horizontal", seed=seed))
    if translation_fraction > 0:
        translation_seed = None if seed is None else seed + 1
        layers.append(
            tf.keras.layers.RandomTranslation(
                height_factor=float(translation_fraction),
                width_factor=float(translation_fraction),
                fill_mode="reflect",
                seed=translation_seed,
            )
        )
    if not layers:
        layers.append(tf.keras.layers.Identity())

    return tf.keras.Sequential(
        layers,
        name="shared_classifier_augmentation",
    )


def make_classifier_train_batch_transform(
    seed: int | None = None,
    *,
    image_key: str | None = None,
    horizontal_flip: bool = True,
    translation_fraction: float = 0.1,
) -> Callable[[Any], Any]:
    """Create a ``Trainer.train_batch_transform`` for labeled classifier batches.

    Tuple/list batches use their first item as images and keep labels and any
    sample weights unchanged. Mapping batches use ``images``, ``image`` or
    ``x`` by default; pass ``image_key`` for a different mapping key. The
    callable only augments training batches; validation data should not be
    passed through it.
    """
    augmentation = build_classifier_augmentation(
        seed,
        horizontal_flip=horizontal_flip,
        translation_fraction=translation_fraction,
    )

    def transform(batch: Any) -> Any:
        if isinstance(batch, Mapping):
            if image_key is not None:
                if image_key not in batch:
                    raise KeyError(f"image_key {image_key!r} is missing from the batch.")
                selected_key = image_key
            else:
                matches = [key for key in _IMAGE_BATCH_KEYS if key in batch]
                if len(matches) != 1:
                    raise ValueError(
                        "Mapping batches must contain exactly one of "
                        f"{_IMAGE_BATCH_KEYS}; pass image_key explicitly if needed."
                    )
                selected_key = matches[0]

            transformed = dict(batch)
            transformed[selected_key] = augmentation(batch[selected_key], training=True)
            return transformed

        if isinstance(batch, tuple):
            if len(batch) < 2:
                raise ValueError("Classifier batches must include images and labels.")
            return (augmentation(batch[0], training=True), *batch[1:])

        if isinstance(batch, list):
            if len(batch) < 2:
                raise ValueError("Classifier batches must include images and labels.")
            return [augmentation(batch[0], training=True), *batch[1:]]

        raise TypeError(
            "batch must be a mapping, tuple, or list containing images and labels."
        )

    return transform
