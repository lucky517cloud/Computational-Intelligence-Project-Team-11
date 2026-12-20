"""Tests for the ViT classifier (Milestone 2, Member 3)."""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from src.models.classifiers.vit import build_vit_classifier  # noqa: E402


def small_vit(**overrides):
    options = dict(embed_dim=32, depth=2, num_heads=4, mlp_ratio=2.0, patch_size=8)
    options.update(overrides)
    return build_vit_classifier(**options)


def test_output_shape_and_logits():
    model = small_vit()
    x = np.random.uniform(-1, 1, (5, 64, 64, 3)).astype("float32")
    y = model(x, training=False).numpy()
    assert y.shape == (5, 10)
    assert np.isfinite(y).all()
    # raw logits: rows do not sum to 1 (no softmax inside the model)
    assert not np.allclose(y.sum(axis=1), 1.0)


def test_patch_size_changes_token_count_not_output():
    for patch in (4, 8, 16):
        model = small_vit(patch_size=patch)
        assert model.output_shape == (None, 10)
        tokens = (64 // patch) ** 2 + 1
        assert model.get_layer("position_embedding").pos.shape == (1, tokens, 32)


def test_trains_one_step_and_gradients_are_finite():
    model = small_vit(dropout_rate=0.0)
    x = np.random.uniform(-1, 1, (8, 64, 64, 3)).astype("float32")
    y = np.random.randint(0, 10, size=(8,))
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    with tf.GradientTape() as tape:
        loss = loss_fn(y, model(x, training=True))
    grads = tape.gradient(loss, model.trainable_variables)
    assert all(g is not None for g in grads)
    assert all(np.isfinite(g.numpy()).all() for g in grads)


def test_same_seed_same_weights():
    tf.keras.utils.set_random_seed(0)
    a = small_vit()
    tf.keras.utils.set_random_seed(0)
    b = small_vit()
    for wa, wb in zip(a.get_weights(), b.get_weights()):
        np.testing.assert_array_equal(wa, wb)


def test_parameter_count_of_default_model_is_reasonable():
    params = build_vit_classifier().count_params()
    assert 500_000 < params < 3_000_000


@pytest.mark.parametrize(
    "bad",
    [
        dict(patch_size=7),            # does not divide 64
        dict(embed_dim=30),            # not divisible by heads
        dict(num_classes=1),
        dict(depth=0),
        dict(dropout_rate=1.0),
        dict(input_shape=(64, 64, 1)),
        dict(name=""),
    ],
)
def test_invalid_options_raise(bad):
    with pytest.raises(ValueError):
        build_vit_classifier(**bad)
