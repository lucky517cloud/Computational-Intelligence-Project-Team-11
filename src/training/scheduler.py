"""Step-based learning-rate schedules for controlled optimizer experiments."""

from __future__ import annotations

from typing import Any, Mapping


def build_learning_rate_schedule(
    name: str,
    *,
    initial_learning_rate: float,
    total_steps: int,
    decay_steps: int | None = None,
    decay_rate: float = 0.96,
    staircase: bool = False,
    alpha: float = 0.0,
) -> Any:
    """Build a constant, cosine, or exponential schedule measured in steps."""
    if initial_learning_rate <= 0:
        raise ValueError("initial_learning_rate must be positive.")
    if total_steps <= 0:
        raise ValueError("total_steps must be positive.")
    effective_decay_steps = int(total_steps if decay_steps is None else decay_steps)
    if effective_decay_steps <= 0:
        raise ValueError("decay_steps must be positive.")
    if decay_rate <= 0:
        raise ValueError("decay_rate must be positive.")
    if alpha < 0:
        raise ValueError("alpha cannot be negative.")

    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover - depends on the runtime
        raise RuntimeError("TensorFlow is required to create a learning-rate schedule.") from exc

    normalized = name.strip().lower()
    if normalized == "constant":
        return float(initial_learning_rate)
    if normalized == "cosine":
        return tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=float(initial_learning_rate),
            decay_steps=effective_decay_steps,
            alpha=float(alpha),
        )
    if normalized == "exponential":
        return tf.keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=float(initial_learning_rate),
            decay_steps=effective_decay_steps,
            decay_rate=float(decay_rate),
            staircase=bool(staircase),
        )
    raise ValueError("name must be one of: constant, cosine, exponential.")


def build_schedule_from_config(config: Mapping[str, Any], *, total_steps: int) -> Any:
    """Create a learning-rate value or schedule from a configuration mapping."""
    name = str(config.get("name", "constant"))
    initial_lr = float(config["initial_learning_rate"])
    return build_learning_rate_schedule(
        name,
        initial_learning_rate=initial_lr,
        total_steps=int(config.get("total_steps", total_steps)),
        decay_steps=config.get("decay_steps"),
        decay_rate=float(config.get("decay_rate", 0.96)),
        staircase=bool(config.get("staircase", False)),
        alpha=float(config.get("alpha", 0.0)),
    )
