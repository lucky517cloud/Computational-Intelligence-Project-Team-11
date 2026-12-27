"""Tests for the Efficient CNN classifier (Milestone 2, Member 4)."""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from src.models.classifiers.efficient_cnn import build_efficient_cnn  # noqa: E402


def test_output_shape_and_raw_logits():
    model = build_efficient_cnn(width_mult=1.0)
    x = np.random.uniform(-1, 1, (4, 64, 64, 3)).astype("float32")
    y = model(x, training=False).numpy()
    assert y.shape == (4, 10)
    assert y.dtype == np.float32
    assert np.isfinite(y).all()
    assert not np.allclose(y.sum(axis=1), 1.0)


def test_trains_one_step_and_gradients_are_finite():
    model = build_efficient_cnn(width_mult=0.75, dropout_rate=0.0)
    x = np.random.uniform(-1, 1, (6, 64, 64, 3)).astype("float32")
    y = np.random.randint(0, 10, size=(6,))
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    with tf.GradientTape() as tape:
        loss = loss_fn(y, model(x, training=True))
    grads = tape.gradient(loss, model.trainable_variables)
    assert all(g is not None for g in grads)
    assert all(np.isfinite(g.numpy()).all() for g in grads)


def test_same_seed_same_weights():
    tf.keras.utils.set_random_seed(42)
    a = build_efficient_cnn(width_mult=1.0)
    tf.keras.utils.set_random_seed(42)
    b = build_efficient_cnn(width_mult=1.0)
    for wa, wb in zip(a.get_weights(), b.get_weights()):
        np.testing.assert_array_equal(wa, wb)


def test_parameter_count_is_compact():
    params = build_efficient_cnn(width_mult=1.0).count_params()
    assert 150_000 < params < 1_000_000


@pytest.mark.parametrize(
    "bad",
    [
        dict(input_shape=(64, 64, 1)),
        dict(num_classes=1),
        dict(width_mult=0.0),
        dict(dropout_rate=1.0),
        dict(drop_connect_rate=-0.1),
        dict(se_ratio=1.5),
        dict(hidden_units=-5),
        dict(name=""),
    ],
)
def test_invalid_options_raise(bad):
    with pytest.raises(ValueError):
        build_efficient_cnn(**bad)
