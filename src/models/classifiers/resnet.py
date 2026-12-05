"""ResNet-type image classifier for the project's 64x64 RGB images.

The model is created from random initialization and returns class logits. It
contains no pretrained weights or softmax layer, so it can be used directly
with ``SparseCategoricalCrossentropy(from_logits=True)`` and the shared Trainer.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any


def _tensorflow() -> Any:
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover - depends on runtime
        raise RuntimeError("TensorFlow is required to build the ResNet classifier.") from exc
    return tf


def _validate_model_options(
    input_shape: Sequence[int],
    num_classes: int,
    base_filters: int,
    blocks_per_stage: Sequence[int],
    weight_decay: float,
) -> tuple[tuple[int, int, int], tuple[int, int, int, int]]:
    shape = tuple(input_shape)
    if len(shape) != 3 or any(type(value) is not int or value <= 0 for value in shape):
        raise ValueError("input_shape must contain three positive integers (height, width, channels).")
    if shape[2] != 3:
        raise ValueError("The project ResNet expects RGB input with three channels.")
    if type(num_classes) is not int or num_classes < 2:
        raise ValueError("num_classes must be an integer greater than one.")
    if type(base_filters) is not int or base_filters <= 0:
        raise ValueError("base_filters must be a positive integer.")
    blocks = tuple(blocks_per_stage)
    if len(blocks) != 4 or any(type(value) is not int or value <= 0 for value in blocks):
        raise ValueError("blocks_per_stage must contain four positive integers.")
    if (
        isinstance(weight_decay, bool)
        or not isinstance(weight_decay, (int, float))
        or not math.isfinite(float(weight_decay))
        or weight_decay < 0
    ):
        raise ValueError("weight_decay must be a non-negative number.")
    return (shape[0], shape[1], shape[2]), blocks


def build_resnet_classifier(
    *,
    input_shape: Sequence[int] = (64, 64, 3),
    num_classes: int = 10,
    base_filters: int = 32,
    blocks_per_stage: Sequence[int] = (2, 2, 2, 2),
    weight_decay: float = 0.0,
    name: str = "resnet18_type_classifier",
) -> Any:
    """Build a small-image ResNet-18-type classifier with random initialization.

    The stem uses a 3x3 convolution with stride one and no max-pooling, which
    preserves useful detail in 64x64 images. The four residual stages use
    ``base_filters * (1, 2, 4, 8)`` channels. The final Dense layer returns
    logits for labels ``0..num_classes-1``.

    ``blocks_per_stage`` defaults to two basic residual blocks per stage. Tests
    and smoke runs may use ``(1, 1, 1, 1)`` to build a smaller network.
    """
    shape, blocks = _validate_model_options(
        input_shape, num_classes, base_filters, blocks_per_stage, weight_decay
    )
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string.")

    tf = _tensorflow()
    regularizer = tf.keras.regularizers.l2(float(weight_decay)) if weight_decay else None
    inputs = tf.keras.Input(shape=shape, name="images")
    x = tf.keras.layers.Conv2D(
        base_filters,
        kernel_size=3,
        strides=1,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        kernel_regularizer=regularizer,
        name="stem_conv",
    )(inputs)
    x = tf.keras.layers.BatchNormalization(name="stem_bn")(x)
    x = tf.keras.layers.Activation("relu", name="stem_relu")(x)

    for stage_index, block_count in enumerate(blocks):
        filters = base_filters * (2**stage_index)
        for block_index in range(block_count):
            stride = 2 if stage_index > 0 and block_index == 0 else 1
            block_name = f"stage{stage_index + 1}_block{block_index + 1}"
            shortcut = x

            x = tf.keras.layers.Conv2D(
                filters,
                kernel_size=3,
                strides=stride,
                padding="same",
                use_bias=False,
                kernel_initializer="he_normal",
                kernel_regularizer=regularizer,
                name=f"{block_name}_conv1",
            )(x)
            x = tf.keras.layers.BatchNormalization(name=f"{block_name}_bn1")(x)
            x = tf.keras.layers.Activation("relu", name=f"{block_name}_relu1")(x)
            x = tf.keras.layers.Conv2D(
                filters,
                kernel_size=3,
                strides=1,
                padding="same",
                use_bias=False,
                kernel_initializer="he_normal",
                kernel_regularizer=regularizer,
                name=f"{block_name}_conv2",
            )(x)
            x = tf.keras.layers.BatchNormalization(name=f"{block_name}_bn2")(x)

            input_channels = shortcut.shape[-1]
            if stride != 1 or input_channels != filters:
                shortcut = tf.keras.layers.Conv2D(
                    filters,
                    kernel_size=1,
                    strides=stride,
                    padding="same",
                    use_bias=False,
                    kernel_initializer="he_normal",
                    kernel_regularizer=regularizer,
                    name=f"{block_name}_shortcut_conv",
                )(shortcut)
                shortcut = tf.keras.layers.BatchNormalization(
                    name=f"{block_name}_shortcut_bn"
                )(shortcut)

            x = tf.keras.layers.Add(name=f"{block_name}_add")([x, shortcut])
            x = tf.keras.layers.Activation("relu", name=f"{block_name}_relu2")(x)

    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pool")(x)
    logits = tf.keras.layers.Dense(num_classes, name="logits")(x)
    return tf.keras.Model(inputs=inputs, outputs=logits, name=name.strip())
