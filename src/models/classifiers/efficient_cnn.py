"""Lightweight EfficientNet/MobileNet-style CNN for 64x64 RGB images (Milestone 2, Member 4).

Trained from random initialization (no pretrained weights). Follows the ICD data contract:
input (N, 64, 64, 3) NHWC float32 in [-1, 1], output (N, 10) raw logits (use
SparseCategoricalCrossentropy(from_logits=True)), plugging directly into the shared Trainer.

Architecture (MBConv inverted residuals + depthwise separable convs + Squeeze-and-Excitation):
    image (64x64x3)
      -> Stem Conv 3x3 stride 2 + BN + Swish (32x32)
      -> Stage 1: 1x MBConv1 (k=3, stride=1, 32x32)
      -> Stage 2: 2x MBConv4 (k=3, stride=2, 16x16)
      -> Stage 3: 2x MBConv4 (k=5, stride=2, 8x8)
      -> Stage 4: 2x MBConv6 (k=3, stride=2, 4x4)
      -> Head Conv 1x1 + BN + Swish -> GlobalAveragePooling2D -> [optional Dense] -> Dropout -> Dense(num_classes)
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def _tensorflow() -> Any:
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("TensorFlow is required to build the Efficient CNN classifier.") from exc
    return tf


def _make_divisible(value: float, divisor: int = 8) -> int:
    new_val = max(divisor, int(value + divisor / 2) // divisor * divisor)
    if new_val < 0.9 * value:
        new_val += divisor
    return new_val


def _validate_options(
    input_shape: Sequence[int],
    num_classes: int,
    width_mult: float,
    dropout_rate: float,
    drop_connect_rate: float,
    se_ratio: float,
    hidden_units: int,
) -> tuple[int, int, int]:
    shape = tuple(input_shape)
    if len(shape) != 3 or any(type(v) is not int or v <= 0 for v in shape):
        raise ValueError("input_shape must contain three positive integers (height, width, channels).")
    if shape[2] != 3:
        raise ValueError("The project Efficient CNN expects RGB input with three channels.")
    if type(num_classes) is not int or num_classes < 2:
        raise ValueError("num_classes must be an integer greater than one.")
    if isinstance(width_mult, bool) or not isinstance(width_mult, (int, float)) or width_mult <= 0:
        raise ValueError("width_mult must be a positive number.")
    for label, val in (("dropout_rate", dropout_rate), ("drop_connect_rate", drop_connect_rate)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not 0 <= val < 1:
            raise ValueError(f"{label} must be in [0, 1).")
    if isinstance(se_ratio, bool) or not isinstance(se_ratio, (int, float)) or not 0 <= se_ratio <= 1:
        raise ValueError("se_ratio must be in [0, 1].")
    if type(hidden_units) is not int or hidden_units < 0:
        raise ValueError("hidden_units must be a non-negative integer.")
    return shape


def _se_block(x: Any, channels: int, se_ratio: float, name: str) -> Any:
    if se_ratio <= 0.0:
        return x
    tf = _tensorflow()
    L = tf.keras.layers
    reduced = max(1, int(channels * se_ratio))
    se = L.GlobalAveragePooling2D(keepdims=True, name=f"{name}_squeeze")(x)
    se = L.Conv2D(
        reduced, kernel_size=1, padding="same", activation="swish",
        kernel_initializer="he_normal", name=f"{name}_reduce",
    )(se)
    se = L.Conv2D(
        channels, kernel_size=1, padding="same", activation="sigmoid",
        kernel_initializer="he_normal", name=f"{name}_expand",
    )(se)
    return L.Multiply(name=f"{name}_scale")([x, se])


def _mbconv_block(
    inputs: Any,
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int,
    expand_ratio: int,
    se_ratio: float,
    drop_connect_rate: float,
    name: str,
) -> Any:
    tf = _tensorflow()
    L = tf.keras.layers
    expanded = in_channels * expand_ratio
    x = inputs

    if expand_ratio != 1:
        x = L.Conv2D(
            expanded, kernel_size=1, padding="same", use_bias=False,
            kernel_initializer="he_normal", name=f"{name}_expand_conv",
        )(x)
        x = L.BatchNormalization(name=f"{name}_expand_bn")(x)
        x = L.Activation("swish", name=f"{name}_expand_act")(x)

    x = L.DepthwiseConv2D(
        kernel_size=kernel_size, strides=stride, padding="same", use_bias=False,
        depthwise_initializer="he_normal", name=f"{name}_dwconv",
    )(x)
    x = L.BatchNormalization(name=f"{name}_dw_bn")(x)
    x = L.Activation("swish", name=f"{name}_dw_act")(x)

    x = _se_block(x, expanded, se_ratio=se_ratio, name=f"{name}_se")

    x = L.Conv2D(
        out_channels, kernel_size=1, padding="same", use_bias=False,
        kernel_initializer="he_normal", name=f"{name}_project_conv",
    )(x)
    x = L.BatchNormalization(name=f"{name}_project_bn")(x)

    if stride == 1 and in_channels == out_channels:
        if drop_connect_rate > 0.0:
            x = L.Dropout(
                drop_connect_rate, noise_shape=(None, 1, 1, 1),
                name=f"{name}_drop_connect",
            )(x)
        x = L.Add(name=f"{name}_add")([inputs, x])

    return x


def build_efficient_cnn(
    *,
    input_shape: Sequence[int] = (64, 64, 3),
    num_classes: int = 10,
    width_mult: float = 1.0,
    dropout_rate: float = 0.2,
    drop_connect_rate: float = 0.1,
    se_ratio: float = 0.25,
    hidden_units: int = 0,
    name: str = "efficient_cnn",
) -> Any:
    """Build an EfficientNet/MobileNet-style CNN from scratch returning raw class logits."""
    shape = _validate_options(
        input_shape, num_classes, width_mult, dropout_rate,
        drop_connect_rate, se_ratio, hidden_units,
    )
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string.")

    tf = _tensorflow()
    L = tf.keras.layers

    inputs = tf.keras.Input(shape=shape, name="images")

    c0 = _make_divisible(24 * width_mult)
    x = L.Conv2D(
        c0, kernel_size=3, strides=2, padding="same", use_bias=False,
        kernel_initializer="he_normal", name="stem_conv",
    )(inputs)
    x = L.BatchNormalization(name="stem_bn")(x)
    x = L.Activation("swish", name="stem_act")(x)

    stage_specs = [
        (_make_divisible(24 * width_mult), 1, 1, 1, 3),   # 32x32
        (_make_divisible(40 * width_mult), 2, 2, 4, 3),   # 16x16
        (_make_divisible(80 * width_mult), 2, 2, 4, 5),   # 8x8
        (_make_divisible(128 * width_mult), 2, 2, 6, 3),  # 4x4
    ]

    total_blocks = sum(spec[1] for spec in stage_specs)
    block_idx = 0
    in_c = c0

    for stage_i, (out_c, num_blocks, first_stride, exp_ratio, k_size) in enumerate(stage_specs, start=1):
        for b_i in range(num_blocks):
            stride = first_stride if b_i == 0 else 1
            dc = drop_connect_rate * (block_idx / max(1, total_blocks))
            x = _mbconv_block(
                x,
                in_channels=in_c,
                out_channels=out_c,
                kernel_size=k_size,
                stride=stride,
                expand_ratio=exp_ratio,
                se_ratio=se_ratio,
                drop_connect_rate=dc,
                name=f"stage{stage_i}_block{b_i + 1}",
            )
            in_c = out_c
            block_idx += 1

    head_channels = _make_divisible(320 * width_mult)
    x = L.Conv2D(
        head_channels, kernel_size=1, padding="same", use_bias=False,
        kernel_initializer="he_normal", name="head_conv",
    )(x)
    x = L.BatchNormalization(name="head_bn")(x)
    x = L.Activation("swish", name="head_act")(x)
    x = L.GlobalAveragePooling2D(name="global_avg_pool")(x)

    if hidden_units > 0:
        x = L.Dense(hidden_units, activation="swish", kernel_initializer="he_normal", name="head_dense")(x)

    if dropout_rate > 0.0:
        x = L.Dropout(dropout_rate, name="head_dropout")(x)

    logits = L.Dense(num_classes, name="logits")(x)
    return tf.keras.Model(inputs=inputs, outputs=logits, name=name.strip())
