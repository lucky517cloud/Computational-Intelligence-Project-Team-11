"""Small Vision Transformer (ViT) for the project's 64x64 RGB images (Milestone 2, Member 3).

Trained from random initialization (no pretrained weights). Follows the data contract of
the other classifiers (ICD): input (N, 64, 64, 3) NHWC float32 in [-1, 1], output (N, 10)
raw logits (use SparseCategoricalCrossentropy(from_logits=True)), so it plugs directly
into the shared Trainer.

Architecture (pre-LayerNorm ViT, Dosovitskiy et al. 2021, adapted to 64x64):
    image -> patch embedding (Conv2D, kernel = stride = patch_size)
          -> flatten to a sequence of (64/patch)^2 tokens
          -> prepend a learnable [CLS] token, add learnable position embeddings
          -> `depth` x [ LN -> multi-head self-attention -> +residual
                         LN -> MLP (GELU)                 -> +residual ]
          -> final LayerNorm -> take the [CLS] token -> Dense(num_classes) logits

Adaptation to small images: a patch of 8x8 gives 64 tokens (4x4 gives 256). A small width
and depth are used because the dataset has only ~12k training images; dropout is the main
regularizer, and weight decay comes from the AdamW optimizer (so no L2 kernel regularizer
is added here, to avoid decaying the weights twice).
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any


def _tensorflow() -> Any:
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover - depends on runtime
        raise RuntimeError("TensorFlow is required to build the ViT classifier.") from exc
    return tf


@lru_cache(maxsize=1)
def _custom_layers() -> tuple[Any, Any]:
    """Create the two small custom layers once (TensorFlow is imported lazily)."""
    tf = _tensorflow()

    class ClassToken(tf.keras.layers.Layer):
        """Prepend one learnable [CLS] token to the token sequence."""

        def build(self, input_shape):
            self.cls = self.add_weight(
                name="cls_token",
                shape=(1, 1, int(input_shape[-1])),
                initializer=tf.keras.initializers.TruncatedNormal(stddev=0.02),
                trainable=True,
            )
            super().build(input_shape)

        def call(self, tokens):
            batch = tf.shape(tokens)[0]
            cls = tf.tile(tf.cast(self.cls, tokens.dtype), [batch, 1, 1])
            return tf.concat([cls, tokens], axis=1)

        def compute_output_shape(self, input_shape):
            length = None if input_shape[1] is None else input_shape[1] + 1
            return (input_shape[0], length, input_shape[2])

    class PositionEmbedding(tf.keras.layers.Layer):
        """Add a learnable position embedding to every token."""

        def build(self, input_shape):
            self.pos = self.add_weight(
                name="position_embedding",
                shape=(1, int(input_shape[1]), int(input_shape[2])),
                initializer=tf.keras.initializers.TruncatedNormal(stddev=0.02),
                trainable=True,
            )
            super().build(input_shape)

        def call(self, tokens):
            return tokens + tf.cast(self.pos, tokens.dtype)

        def compute_output_shape(self, input_shape):
            return tuple(input_shape)

    return ClassToken, PositionEmbedding


def _validate_options(
    input_shape: Sequence[int],
    num_classes: int,
    patch_size: int,
    embed_dim: int,
    depth: int,
    num_heads: int,
    mlp_ratio: float,
    dropout_rate: float,
    attention_dropout_rate: float,
) -> tuple[int, int, int]:
    shape = tuple(input_shape)
    if len(shape) != 3 or any(type(v) is not int or v <= 0 for v in shape):
        raise ValueError("input_shape must contain three positive integers (height, width, channels).")
    if shape[2] != 3:
        raise ValueError("The project ViT expects RGB input with three channels.")
    if type(num_classes) is not int or num_classes < 2:
        raise ValueError("num_classes must be an integer greater than one.")
    if type(patch_size) is not int or patch_size <= 0:
        raise ValueError("patch_size must be a positive integer.")
    if shape[0] % patch_size or shape[1] % patch_size:
        raise ValueError(f"patch_size={patch_size} must divide the image size {shape[:2]}.")
    for label, value in (("embed_dim", embed_dim), ("depth", depth), ("num_heads", num_heads)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{label} must be a positive integer.")
    if embed_dim % num_heads:
        raise ValueError("embed_dim must be divisible by num_heads.")
    if isinstance(mlp_ratio, bool) or not isinstance(mlp_ratio, (int, float)) or mlp_ratio <= 0:
        raise ValueError("mlp_ratio must be a positive number.")
    for label, value in (("dropout_rate", dropout_rate), ("attention_dropout_rate", attention_dropout_rate)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < 1:
            raise ValueError(f"{label} must be in [0, 1).")
    return shape


def build_vit_classifier(
    *,
    input_shape: Sequence[int] = (64, 64, 3),
    num_classes: int = 10,
    patch_size: int = 8,
    embed_dim: int = 128,
    depth: int = 6,
    num_heads: int = 4,
    mlp_ratio: float = 2.0,
    dropout_rate: float = 0.1,
    attention_dropout_rate: float = 0.0,
    name: str = "vit_classifier",
) -> Any:
    """Build a small ViT classifier with random initialization that returns class logits."""
    shape = _validate_options(
        input_shape, num_classes, patch_size, embed_dim, depth, num_heads,
        mlp_ratio, dropout_rate, attention_dropout_rate,
    )
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string.")

    tf = _tensorflow()
    L = tf.keras.layers
    ClassToken, PositionEmbedding = _custom_layers()

    inputs = tf.keras.Input(shape=shape, name="images")

    # Patch embedding: a strided convolution = linear projection of each flattened patch.
    x = L.Conv2D(
        embed_dim, kernel_size=patch_size, strides=patch_size, padding="valid",
        kernel_initializer="glorot_uniform", name="patch_embedding",
    )(inputs)
    num_tokens = (shape[0] // patch_size) * (shape[1] // patch_size)
    x = L.Reshape((num_tokens, embed_dim), name="patch_tokens")(x)
    x = ClassToken(name="class_token")(x)
    x = PositionEmbedding(name="position_embedding")(x)
    x = L.Dropout(dropout_rate, name="embedding_dropout")(x)

    hidden_dim = int(round(embed_dim * mlp_ratio))
    for i in range(depth):
        block = f"block{i + 1}"
        # Multi-head self-attention sub-layer (pre-LN, residual).
        h = L.LayerNormalization(epsilon=1e-6, name=f"{block}_ln1")(x)
        h = L.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
            dropout=attention_dropout_rate,
            name=f"{block}_attention",
        )(h, h)
        h = L.Dropout(dropout_rate, name=f"{block}_attn_dropout")(h)
        x = L.Add(name=f"{block}_add1")([x, h])
        # MLP sub-layer (pre-LN, residual).
        h = L.LayerNormalization(epsilon=1e-6, name=f"{block}_ln2")(x)
        h = L.Dense(hidden_dim, activation="gelu", name=f"{block}_mlp_fc1")(h)
        h = L.Dropout(dropout_rate, name=f"{block}_mlp_dropout1")(h)
        h = L.Dense(embed_dim, name=f"{block}_mlp_fc2")(h)
        h = L.Dropout(dropout_rate, name=f"{block}_mlp_dropout2")(h)
        x = L.Add(name=f"{block}_add2")([x, h])

    x = L.LayerNormalization(epsilon=1e-6, name="final_ln")(x)
    cls = L.Lambda(lambda t: t[:, 0], output_shape=(embed_dim,), name="cls_output")(x)
    logits = L.Dense(num_classes, name="logits")(cls)
    return tf.keras.Model(inputs=inputs, outputs=logits, name=name.strip())
