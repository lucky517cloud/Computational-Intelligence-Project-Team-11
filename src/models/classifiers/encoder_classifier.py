"""Encoder-based image classifiers for Milestone 1 (Member 4 - Aya Mohamed Hasan).

Uses Member 2's backbone (`build_encoder`) and its deterministic `z_mean` output.
The unused `z_log_var` branch is cut off, so it is neither trained nor counted
in the parameter totals of Table 1.3.

Modes (selected only through the arguments):
- supervised : encoder_weights=None, trainable_encoder=True   (random init)
- finetune   : encoder_weights=<vae_z256 .weights.h5>, trainable_encoder=True,
               optionally unfreeze_from_layer="conv3" (partial unfreezing)
- frozen     : encoder_weights=<...>, trainable_encoder=False (linear-probe style)

Data contract (ICD Sections 3 and 11):
- Input : (N, 64, 64, 3), NHWC, float32 in [-1, 1]
- Output: (N, 10) raw logits (use from_logits=True)
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from tensorflow import keras
from tensorflow.keras import layers

from src.models.vae.encoder import build_encoder


NUM_CLASSES = 10


def _set_encoder_trainability(
    backbone: keras.Model,
    *,
    trainable_encoder: bool,
    unfreeze_from_layer: str | None,
) -> None:
    if not trainable_encoder:
        if unfreeze_from_layer is not None:
            raise ValueError(
                "trainable_encoder=False conflicts with unfreeze_from_layer="
                f"{unfreeze_from_layer!r}. Use one or the other."
            )
        backbone.trainable = False
        return

    backbone.trainable = True
    if unfreeze_from_layer is None:
        return

    names = [layer.name for layer in backbone.layers]
    if unfreeze_from_layer not in names:
        raise ValueError(
            f"unfreeze_from_layer={unfreeze_from_layer!r} not found in encoder layers: {names}"
        )
    unfreeze = False
    for layer in backbone.layers:
        if layer.name == unfreeze_from_layer:
            unfreeze = True
        layer.trainable = unfreeze


def build_encoder_classifier(
    *,
    latent_dim: int = 256,
    filters: Sequence[int] = (32, 64, 128, 256),
    num_classes: int = NUM_CLASSES,
    head_hidden_dim: int | None = None,
    dropout_rate: float = 0.0,
    encoder_weights: str | Path | None = None,
    trainable_encoder: bool = True,
    unfreeze_from_layer: str | None = None,
    name: str = "encoder_classifier",
) -> keras.Model:
    """Encoder (z_mean) + optional hidden layer + optional dropout + Dense(num_classes) logits."""
    # Default model name ("encoder") is kept so the saved VAE weights file loads
    # into exactly the same structure Member 2 saved.
    full_encoder = build_encoder(latent_dim=latent_dim, filters=tuple(filters))

    if encoder_weights is not None:
        weights_path = Path(encoder_weights)
        if not weights_path.exists():
            raise FileNotFoundError(
                f"VAE encoder weights not found at {str(weights_path)!r}. "
                "Verify Google Drive is mounted and the path matches results/vae_selected.json."
            )
        full_encoder.load_weights(str(weights_path))

    # Keep only the z_mean output; layers (and their loaded weights) are shared.
    backbone = keras.Model(full_encoder.inputs, full_encoder.outputs[0], name="vae_encoder_z_mean")
    _set_encoder_trainability(
        backbone, trainable_encoder=trainable_encoder, unfreeze_from_layer=unfreeze_from_layer
    )

    inputs = keras.Input(shape=(64, 64, 3), name="image")
    x = backbone(inputs)

    if head_hidden_dim is not None and int(head_hidden_dim) > 0:
        x = layers.Dense(int(head_hidden_dim), activation="relu", name="head_dense")(x)
    if dropout_rate and float(dropout_rate) > 0.0:
        x = layers.Dropout(float(dropout_rate), name="head_dropout")(x)

    logits = layers.Dense(num_classes, name="logits")(x)
    model = keras.Model(inputs=inputs, outputs=logits, name=name)
    model.encoder_backbone = backbone
    return model