"""TensorFlow checkpoint management for resumable training runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping


def _tensorflow() -> Any:
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover - depends on the runtime
        raise RuntimeError(
            "TensorFlow is required for checkpointing. Use the project's TensorFlow runtime."
        ) from exc
    return tf


class CheckpointStore:
    """Keep rolling checkpoints for resume and a separate best-validation checkpoint."""

    def __init__(
        self,
        *,
        model: Any,
        optimizer: Any,
        state: Any,
        iterator: Any,
        directory: str | Path,
        max_to_keep: int = 3,
        extra_trackables: Mapping[str, Any] | None = None,
    ) -> None:
        if max_to_keep <= 0:
            raise ValueError("max_to_keep must be positive.")
        tf = _tensorflow()
        root = Path(directory)
        self.root = root
        trackables: dict[str, Any] = {
            "model": model,
            "optimizer": optimizer,
            "state": state,
            "iterator": iterator,
        }
        if extra_trackables:
            collisions = set(trackables).intersection(extra_trackables)
            if collisions:
                raise ValueError(
                    f"extra_trackables cannot override reserved keys: {sorted(collisions)}"
                )
            trackables.update(extra_trackables)
        self.checkpoint = tf.train.Checkpoint(**trackables)
        self.latest_manager = tf.train.CheckpointManager(
            self.checkpoint,
            str(root / "latest"),
            max_to_keep=max_to_keep,
            checkpoint_name="ckpt",
        )
        self.best_manager = tf.train.CheckpointManager(
            self.checkpoint,
            str(root / "best"),
            max_to_keep=1,
            checkpoint_name="best",
        )

    @property
    def latest_path(self) -> str | None:
        return self.latest_manager.latest_checkpoint

    @property
    def best_path(self) -> str | None:
        return self.best_manager.latest_checkpoint

    def restore_latest(self) -> str | None:
        path = self.latest_path
        if path:
            self.checkpoint.restore(path).expect_partial()
        return path

    def save_latest(self, step: int) -> str:
        path = self.latest_manager.save(checkpoint_number=int(step))
        if path is None:
            raise RuntimeError("TensorFlow did not create a latest checkpoint.")
        return path

    def save_best(self, step: int) -> str:
        path = self.best_manager.save(checkpoint_number=int(step))
        if path is None:
            raise RuntimeError("TensorFlow did not create a best checkpoint.")
        return path

    def restore_best(self) -> str | None:
        path = self.best_path
        if path:
            self.checkpoint.restore(path).expect_partial()
        return path
