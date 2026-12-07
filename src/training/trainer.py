"""Model-agnostic TensorFlow training loop shared by project experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
import platform
from pathlib import Path
import subprocess
import time
from typing import Any, Callable, Iterable, Mapping

from .checkpoint import CheckpointStore
from .run_record import (
    RUN_RECORD_SCHEMA_VERSION,
    RunRecorder,
    append_jsonl,
    to_jsonable,
    validate_run_record,
)


BatchMetrics = Mapping[str, Any]
TrainStep = Callable[[Any, Any, Any], BatchMetrics]
EvalStep = Callable[[Any, Any], BatchMetrics]
BatchTransform = Callable[[Any], Any]


@dataclass(frozen=True)
class TrainerConfig:
    run_id: str
    max_steps: int
    validation_interval_steps: int
    checkpoint_interval_steps: int = 100
    early_stopping_patience: int = 5
    monitor: str = "val_loss"
    monitor_mode: str = "min"
    min_delta: float = 0.0
    validation_steps: int | None = None
    seed: int = 0
    member: str = "Member 5"
    study: str = "framework"
    task: str = "training"
    table_id: str | None = None
    model_name: str | None = None
    steps_per_epoch: int | None = None
    checkpoint_dir: str | None = None
    run_record_path: str | None = None
    history_path: str | None = None
    resume: bool = False
    max_to_keep: int = 3

    def __post_init__(self) -> None:
        if not self.run_id.strip():
            raise ValueError("run_id must not be empty.")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive.")
        if self.validation_interval_steps <= 0:
            raise ValueError("validation_interval_steps must be positive.")
        if self.checkpoint_interval_steps <= 0:
            raise ValueError("checkpoint_interval_steps must be positive.")
        if self.early_stopping_patience < 0:
            raise ValueError("early_stopping_patience cannot be negative.")
        if not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError("min_delta must be a finite non-negative number.")
        if self.validation_steps is not None and self.validation_steps <= 0:
            raise ValueError("validation_steps must be positive when provided.")
        if self.steps_per_epoch is not None and self.steps_per_epoch <= 0:
            raise ValueError("steps_per_epoch must be positive when provided.")
        if self.max_to_keep <= 0:
            raise ValueError("max_to_keep must be positive.")
        if self.monitor_mode not in {"min", "max"}:
            raise ValueError("monitor_mode must be 'min' or 'max'.")
        if not self.monitor.strip():
            raise ValueError("monitor must not be empty.")
        if self.table_id is not None and (
            not isinstance(self.table_id, str) or not self.table_id.strip()
        ):
            raise ValueError("table_id must be a non-empty string when provided.")


def _tensorflow() -> Any:
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover - depends on the runtime
        raise RuntimeError(
            "TensorFlow is required by the shared training framework."
        ) from exc
    return tf


def _scalar(value: Any) -> float:
    if hasattr(value, "numpy"):
        value = value.numpy()
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def _batch_size(batch: Any) -> int:
    candidate = batch
    if isinstance(batch, Mapping):
        candidate = next(iter(batch.values()))
        for key in ("images", "image", "x"):
            if key in batch:
                candidate = batch[key]
                break
    elif isinstance(batch, (tuple, list)) and batch:
        candidate = batch[0]
    shape = getattr(candidate, "shape", None)
    if shape is not None and len(shape) > 0 and shape[0] is not None:
        return int(shape[0])
    return 1


class _MetricAccumulator:
    def __init__(self) -> None:
        self.weighted_sums: dict[str, float] = {}
        self.total_weight = 0

    def add(self, metrics: BatchMetrics, weight: int) -> None:
        weight = max(1, int(weight))
        for name, value in metrics.items():
            scalar = _scalar(value)
            self.weighted_sums[name] = self.weighted_sums.get(name, 0.0) + scalar * weight
        self.total_weight += weight

    def means(self, prefix: str) -> dict[str, float]:
        if self.total_weight == 0:
            return {}
        return {
            f"{prefix}_{name}": total / self.total_weight
            for name, total in self.weighted_sums.items()
        }

    def clear(self) -> None:
        self.weighted_sums.clear()
        self.total_weight = 0


def _make_training_state(tf: Any, monitor_mode: str) -> Any:
    state = tf.Module(name="trainer_state")
    state.global_step = tf.Variable(0, dtype=tf.int64, trainable=False, name="global_step")
    state.epoch = tf.Variable(0, dtype=tf.int64, trainable=False, name="epoch")
    initial_best = float("inf") if monitor_mode == "min" else float("-inf")
    state.best_value = tf.Variable(initial_best, dtype=tf.float32, trainable=False, name="best_value")
    state.best_step = tf.Variable(0, dtype=tf.int64, trainable=False, name="best_step")
    state.bad_validations = tf.Variable(0, dtype=tf.int64, trainable=False, name="bad_validations")
    return state


class Trainer:
    """Run a fixed-step training loop with validation, checkpointing, and JSON records.

    ``train_step_fn`` receives ``(model, optimizer, batch)`` and returns scalar
    metrics such as ``{"loss": loss, "accuracy": accuracy}``. ``eval_step_fn``
    receives ``(model, batch)`` and returns the same kind of mapping. These
    callbacks let classifiers and models with custom objectives share the loop.
    """

    def __init__(
        self,
        *,
        model: Any,
        optimizer: Any,
        train_dataset: Iterable[Any],
        validation_dataset: Iterable[Any],
        train_step_fn: TrainStep,
        eval_step_fn: EvalStep,
        config: TrainerConfig,
        train_batch_transform: BatchTransform | None = None,
        extra_trackables: Mapping[str, Any] | None = None,
        repo_root: str | Path | None = None,
    ) -> None:
        self.tf = _tensorflow()
        self.tf.keras.utils.set_random_seed(config.seed)
        self.model = model
        self.optimizer = optimizer
        self.train_dataset = train_dataset
        self.validation_dataset = validation_dataset
        self.train_step_fn = train_step_fn
        self.eval_step_fn = eval_step_fn
        self.config = config
        self.train_batch_transform = train_batch_transform
        self.repo_root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
        if not callable(getattr(train_dataset, "repeat", None)):
            raise TypeError("train_dataset must be a tf.data.Dataset with repeat().")
        self.train_iterator = iter(train_dataset.repeat())
        self.state = _make_training_state(self.tf, config.monitor_mode)
        self.checkpoint_dir = Path(
            config.checkpoint_dir
            or Path.home() / ".cache" / "cse473" / "checkpoints" / config.run_id
        )
        record_path = Path(
            config.run_record_path or Path("results/runs") / f"{config.run_id}.json"
        )
        self.history_path = Path(
            config.history_path or Path("results/runs") / f"{config.run_id}.jsonl"
        )
        self.checkpoints = CheckpointStore(
            model=model,
            optimizer=optimizer,
            state=self.state,
            iterator=self.train_iterator,
            directory=self.checkpoint_dir,
            max_to_keep=config.max_to_keep,
            extra_trackables=extra_trackables,
        )
        if not config.resume and (self.checkpoints.latest_path or self.checkpoints.best_path):
            raise FileExistsError(
                f"Checkpoint directory already contains checkpoints at {str(self.checkpoint_dir)!r}; "
                "use resume=True or choose a new run_id/checkpoint_dir."
            )

        resolved_model_name = (
            config.model_name
            or getattr(model, "name", None)
            or type(model).__name__
        )
        effective_config = asdict(config)
        effective_config.pop("resume", None)
        effective_config["checkpoint_dir"] = str(self.checkpoint_dir)
        effective_config["run_record_path"] = str(record_path)
        effective_config["history_path"] = str(self.history_path)
        initial_record = {
            "schema_version": RUN_RECORD_SCHEMA_VERSION,
            "run_id": config.run_id,
            "member": config.member,
            "study": config.study,
            "task": config.task,
            "table_id": config.table_id,
            "model": resolved_model_name,
            "seed": config.seed,
            "status": "running",
            "config": effective_config,
            "optimizer": self._optimizer_config(),
            "git_commit": self._git_commit(),
            "hardware": self._hardware_info(),
            "training": {
                "max_steps": config.max_steps,
                "validation_interval_steps": config.validation_interval_steps,
                "checkpoint_interval_steps": config.checkpoint_interval_steps,
                "steps_per_epoch": config.steps_per_epoch,
            },
            "metrics": {},
            "checkpoints": {},
        }
        if config.resume:
            if self.checkpoints.restore_latest() is None:
                raise FileNotFoundError(
                    f"resume=True but no latest checkpoint exists under {str(self.checkpoint_dir)!r}."
                )
        self.recorder = RunRecorder(record_path, initial_record, resume=config.resume)
        validate_run_record(self.recorder.data, require_finished=False)

    def fit(self) -> dict[str, Any]:
        started = time.perf_counter()
        self._reset_gpu_memory_stats()
        train_metrics = _MetricAccumulator()
        latest_validation: dict[str, float] = {}
        best_validation: dict[str, float] = dict(
            self.recorder.data.get("metrics", {}).get("best_validation", {})
        )
        status = "completed"

        try:
            first_step = int(self.state.global_step.numpy())
            if first_step >= self.config.max_steps:
                raise ValueError(
                    f"Checkpoint step {first_step} already meets max_steps={self.config.max_steps}."
                )

            for _ in range(first_step, self.config.max_steps):
                batch = next(self.train_iterator)
                if self.train_batch_transform is not None:
                    batch = self.train_batch_transform(batch)

                batch_results = self.train_step_fn(self.model, self.optimizer, batch)
                train_metrics.add(batch_results, _batch_size(batch))
                step = int(self.state.global_step.assign_add(1).numpy())
                if self.config.steps_per_epoch is not None:
                    self.state.epoch.assign(step // self.config.steps_per_epoch)

                should_validate = (
                    step % self.config.validation_interval_steps == 0
                    or step == self.config.max_steps
                )
                should_checkpoint = (
                    step % self.config.checkpoint_interval_steps == 0
                    or should_validate
                )
                if should_checkpoint and not should_validate:
                    latest_path = self.checkpoints.save_latest(step)
                    self.recorder.update(checkpoints={
                        **self.recorder.data.get("checkpoints", {}),
                        "latest": latest_path,
                    })

                if not should_validate:
                    continue

                train_summary = train_metrics.means("train")
                latest_validation = self._evaluate()
                combined_metrics = {**train_summary, **latest_validation}
                monitored_value = self._monitor_value(latest_validation)
                improved = self._is_improved(monitored_value)

                if improved:
                    self.state.best_value.assign(monitored_value)
                    self.state.best_step.assign(step)
                    self.state.bad_validations.assign(0)
                    best_validation = dict(latest_validation)
                    best_path = self.checkpoints.save_best(step)
                    checkpoint_paths = dict(self.recorder.data.get("checkpoints", {}))
                    checkpoint_paths["best"] = best_path
                    self.recorder.update(checkpoints=checkpoint_paths)
                else:
                    self.state.bad_validations.assign_add(1)

                latest_path = self.checkpoints.save_latest(step)
                checkpoint_paths = dict(self.recorder.data.get("checkpoints", {}))
                checkpoint_paths["latest"] = latest_path
                self.recorder.update(checkpoints=checkpoint_paths)
                append_jsonl(
                    self.history_path,
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "step": step,
                        "epoch": int(self.state.epoch.numpy()),
                        **combined_metrics,
                    },
                )
                self.recorder.update(
                    training={
                        **self.recorder.data.get("training", {}),
                        "steps_completed": step,
                        "epoch": int(self.state.epoch.numpy()),
                        "best_step": int(self.state.best_step.numpy()),
                    },
                    metrics={
                        **self.recorder.data.get("metrics", {}),
                        "latest_validation": latest_validation,
                        "best_validation": best_validation or latest_validation,
                    },
                )
                train_metrics.clear()

                if (
                    not improved
                    and self.config.early_stopping_patience > 0
                    and int(self.state.bad_validations.numpy()) >= self.config.early_stopping_patience
                ):
                    status = "early_stopped"
                    break

            completed_steps = int(self.state.global_step.numpy())
            completed_epoch = int(self.state.epoch.numpy())
            best_step = int(self.state.best_step.numpy())
            best_path = self.checkpoints.restore_best()
            if best_path:
                checkpoint_paths = dict(self.recorder.data.get("checkpoints", {}))
                checkpoint_paths["best"] = best_path
                self.recorder.update(checkpoints=checkpoint_paths)

            duration = time.perf_counter() - started
            self.recorder.add_training_time(duration)
            peak_gpu_bytes = self._peak_gpu_memory_bytes()
            training_info = dict(self.recorder.data.get("training", {}))
            training_info.update({
                "steps_completed": completed_steps,
                "epoch": completed_epoch,
                "best_step": best_step,
                "run_duration_seconds": duration,
                "parameter_count": self._parameter_count(),
                "peak_gpu_memory_bytes": peak_gpu_bytes,
                "peak_gpu_memory_mb": (
                    peak_gpu_bytes / (1024 ** 2) if peak_gpu_bytes is not None else None
                ),
            })
            self.recorder.update(
                status=status,
                training=training_info,
                metrics={
                    **self.recorder.data.get("metrics", {}),
                    "latest_validation": latest_validation,
                    "best_validation": best_validation or latest_validation,
                },
                finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )
            validate_run_record(self.recorder.data, require_finished=True)
            return dict(self.recorder.data)
        except Exception as exc:
            duration = time.perf_counter() - started
            self.recorder.add_training_time(duration)
            self.recorder.update(
                status="failed",
                training={
                    **self.recorder.data.get("training", {}),
                    "steps_completed": int(self.state.global_step.numpy()),
                    "run_duration_seconds": duration,
                },
                error={"type": type(exc).__name__, "message": str(exc)},
                finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )
            raise

    def _evaluate(self) -> dict[str, float]:
        accumulator = _MetricAccumulator()
        for batch_index, batch in enumerate(self.validation_dataset):
            if self.config.validation_steps is not None and batch_index >= self.config.validation_steps:
                break
            results = self.eval_step_fn(self.model, batch)
            accumulator.add(results, _batch_size(batch))
        summary = accumulator.means("val")
        if not summary:
            raise ValueError("Validation dataset produced no batches or no metrics.")
        return summary

    def _monitor_value(self, validation_metrics: Mapping[str, float]) -> float:
        key = self.config.monitor
        if key in validation_metrics:
            value = float(validation_metrics[key])
        elif not key.startswith("val_") and f"val_{key}" in validation_metrics:
            value = float(validation_metrics[f"val_{key}"])
        else:
            raise KeyError(
                f"Monitor {key!r} not found. Validation metrics: {sorted(validation_metrics)}"
            )
        if not math.isfinite(value):
            raise ValueError(f"Monitored metric {key!r} is not finite: {value!r}.")
        return value

    def _is_improved(self, value: float) -> bool:
        best = float(self.state.best_value.numpy())
        if self.config.monitor_mode == "min":
            return value < best - self.config.min_delta
        return value > best + self.config.min_delta

    def _optimizer_config(self) -> Any:
        get_config = getattr(self.optimizer, "get_config", None)
        if callable(get_config):
            return to_jsonable(get_config())
        return {"class_name": type(self.optimizer).__name__}

    def _hardware_info(self) -> dict[str, Any]:
        physical_gpus = self.tf.config.list_physical_devices("GPU")
        return {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "tensorflow": self.tf.__version__,
            "gpu_devices": [device.name for device in physical_gpus],
            "cpu_devices": [device.name for device in self.tf.config.list_physical_devices("CPU")],
        }

    def _reset_gpu_memory_stats(self) -> None:
        try:
            devices = self.tf.config.list_logical_devices("GPU")
            for idx, device in enumerate(devices):
                for target in (f"GPU:{idx}", device.name):
                    try:
                        self.tf.config.experimental.reset_memory_stats(target)
                        break
                    except (AttributeError, RuntimeError, ValueError):
                        continue
        except (AttributeError, RuntimeError, ValueError):
            pass

    def _peak_gpu_memory_bytes(self) -> int | None:
        try:
            devices = self.tf.config.list_logical_devices("GPU")
            peaks: list[int] = []
            for idx, device in enumerate(devices):
                for target in (f"GPU:{idx}", device.name):
                    try:
                        peaks.append(int(self.tf.config.experimental.get_memory_info(target)["peak"]))
                        break
                    except (AttributeError, RuntimeError, ValueError):
                        continue
            return max(peaks) if peaks else None
        except (AttributeError, RuntimeError, ValueError):
            return None

    def _parameter_count(self) -> int | None:
        try:
            return int(self.model.count_params())
        except (AttributeError, ValueError):
            try:
                return int(sum(self.tf.keras.backend.count_params(v) for v in self.model.trainable_variables))
            except (AttributeError, TypeError, ValueError):
                return None

    def _git_commit(self) -> str | None:
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=self.repo_root,
                check=True,
                capture_output=True,
                text=True,
                timeout=2,
            )
            return result.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
