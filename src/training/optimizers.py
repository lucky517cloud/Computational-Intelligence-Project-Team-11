"""Factories for the optimizer implementations used by the project."""

from __future__ import annotations

from typing import Any, Mapping

from .scheduler import build_schedule_from_config


PROJECT_OPTIMIZERS = ("sgd", "rmsprop", "adam", "adamw", "nadam")


def build_optimizer(name: str, learning_rate: Any, **kwargs: Any) -> Any:
    """Create a Keras optimizer by name without changing library defaults."""
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover - depends on the runtime
        raise RuntimeError("TensorFlow is required to create a project optimizer.") from exc

    normalized = name.strip().lower().replace("_", "").replace("-", "")
    classes = {
        "sgd": tf.keras.optimizers.SGD,
        "rmsprop": tf.keras.optimizers.RMSprop,
        "adam": tf.keras.optimizers.Adam,
        "adamw": getattr(tf.keras.optimizers, "AdamW", None),
        "nadam": tf.keras.optimizers.Nadam,
    }
    optimizer_class = classes.get(normalized)
    if optimizer_class is None:
        if normalized == "adamw":
            raise RuntimeError("This TensorFlow version does not provide keras.optimizers.AdamW.")
        supported = ", ".join(PROJECT_OPTIMIZERS)
        raise ValueError(f"Unknown optimizer {name!r}. Supported values: {supported}.")

    options = dict(kwargs)
    if normalized == "sgd":
        options.setdefault("momentum", 0.9)
        options.setdefault("nesterov", True)
    return optimizer_class(learning_rate=learning_rate, **options)


def build_optimizer_from_config(config: Mapping[str, Any], *, total_steps: int | None = None) -> Any:
    """Build an optimizer and optional learning-rate schedule from a config mapping."""
    name = str(config["name"])
    schedule_cfg = config.get("schedule") or config.get("lr_schedule")
    if schedule_cfg is not None:
        if total_steps is None and "total_steps" not in schedule_cfg:
            raise ValueError("total_steps is required when building a scheduled optimizer.")
        schedule_payload = dict(schedule_cfg)
        if "initial_learning_rate" not in schedule_payload and "learning_rate" in config:
            schedule_payload["initial_learning_rate"] = config["learning_rate"]
        learning_rate = build_schedule_from_config(
            schedule_payload,
            total_steps=int(schedule_payload.get("total_steps", total_steps)),
        )
    else:
        learning_rate = float(config["learning_rate"])

    reserved = {"name", "learning_rate", "schedule", "lr_schedule"}
    extra_kwargs = {k: v for k, v in config.items() if k not in reserved}
    return build_optimizer(name, learning_rate=learning_rate, **extra_kwargs)
