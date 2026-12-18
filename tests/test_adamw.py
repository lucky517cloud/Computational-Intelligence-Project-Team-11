"""Own AdamW vs the library version on a small least-squares problem.

Needs TensorFlow / Keras (the tests are skipped if it is not installed).
Run from the repo root:   python -m pytest tests/test_adamw.py -v
"""
import sys
from pathlib import Path

import numpy as np
import pytest

keras = pytest.importorskip("keras")
tf = pytest.importorskip("tensorflow")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "training"))
from adamw_custom import AdamWNumpy, CustomAdamW  # noqa: E402

LR, WD, B1, B2, EPS = 0.05, 0.1, 0.9, 0.999, 1e-7


def _problem():
    """Loss = 0.5 * mean((A theta - b)^2), a small convex problem with a known gradient."""
    rng = np.random.default_rng(0)
    A = rng.normal(size=(20, 5)).astype(np.float32)
    b = rng.normal(size=(20,)).astype(np.float32)
    theta0 = rng.normal(size=(5,)).astype(np.float32)
    return A, b, theta0


def _grad(theta, A, b):
    return A.T @ (A @ theta - b) / len(b)


def _run_keras(optimizer, steps):
    A, b, theta0 = _problem()
    theta = tf.Variable(theta0)
    path = [theta.numpy().copy()]
    for _ in range(steps):
        with tf.GradientTape() as tape:
            loss = 0.5 * tf.reduce_mean(tf.square(tf.linalg.matvec(A, theta) - b))
        optimizer.apply_gradients([(tape.gradient(loss, theta), theta)])
        path.append(theta.numpy().copy())
    return np.array(path)


def test_numpy_version_matches_keras_adamw():
    keras_path = _run_keras(keras.optimizers.AdamW(LR, WD, B1, B2, EPS), steps=50)
    A, b, theta0 = _problem()
    opt, theta, mine = AdamWNumpy(LR, WD, B1, B2, EPS), theta0.astype(np.float64), [theta0]
    for _ in range(50):
        theta = opt.step(theta, _grad(theta.astype(np.float32), A, b))
        mine.append(theta.copy())
    assert np.abs(np.array(mine) - keras_path).max() < 1e-4        # whole trajectory agrees


def test_keras_version_matches_library_adamw():
    lib = _run_keras(keras.optimizers.AdamW(LR, WD, B1, B2, EPS), steps=50)
    own = _run_keras(CustomAdamW(LR, WD, B1, B2, EPS), steps=50)
    assert np.abs(own - lib).max() < 1e-5                           # same path as the library


def test_first_step_is_about_lr_per_coordinate():
    # After bias correction the first Adam step is ~ lr * sign(g) (the decay is tiny here).
    opt = AdamWNumpy(lr=0.01, weight_decay=0.0)
    new = opt.step(np.zeros(3), np.array([5.0, -2.0, 0.3]))
    assert np.allclose(new, -0.01 * np.sign([5.0, -2.0, 0.3]), atol=1e-4)


def test_weight_decay_shrinks_weights_even_with_zero_gradient():
    opt = AdamWNumpy(lr=0.1, weight_decay=0.5)
    theta = np.array([2.0, -4.0])
    for _ in range(3):
        theta = opt.step(theta, np.zeros(2))
    assert np.allclose(theta, np.array([2.0, -4.0]) * (1 - 0.1 * 0.5) ** 3)   # decoupled decay only


def test_custom_adamw_trains_a_keras_model():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(64, 4)).astype(np.float32)
    y = (x @ np.array([1.0, -2.0, 0.5, 3.0], dtype=np.float32))[:, None]
    model = keras.Sequential([keras.layers.Input((4,)), keras.layers.Dense(1)])
    model.compile(optimizer=CustomAdamW(learning_rate=0.05, weight_decay=0.0), loss="mse")
    first = model.evaluate(x, y, verbose=0)
    model.fit(x, y, epochs=60, batch_size=16, verbose=0)
    assert model.evaluate(x, y, verbose=0) < 0.1 * first
