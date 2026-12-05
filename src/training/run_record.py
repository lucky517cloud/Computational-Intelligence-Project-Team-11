"""Small, dependency-free helpers for reproducible training run records."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from enum import Enum
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping


RUN_RECORD_SCHEMA_VERSION = 1
VALID_RUN_STATUSES = ("running", "completed", "early_stopped", "failed", "abandoned")
REQUIRED_RUN_RECORD_FIELDS = (
    "schema_version",
    "run_id",
    "member",
    "study",
    "model",
    "git_commit",
    "seed",
    "status",
    "config",
    "hardware",
    "training",
    "metrics",
    "cumulative_training_seconds",
)


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def to_jsonable(value: Any) -> Any:
    """Convert common Python, NumPy, and TensorFlow values to JSON values."""
    if is_dataclass(value) and not isinstance(value, type):
        return to_jsonable(asdict(value))
    if isinstance(value, Enum):
        return to_jsonable(value.value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if hasattr(value, "numpy"):
        return to_jsonable(value.numpy())
    if hasattr(value, "item"):
        try:
            return to_jsonable(value.item())
        except (TypeError, ValueError):
            pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def write_json(path: str | Path, value: Mapping[str, Any]) -> None:
    """Atomically replace a JSON file so interrupted runs don't truncate it."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = to_jsonable(value)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = stream.name
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temporary_path, destination)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def append_jsonl(path: str | Path, value: Mapping[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(to_jsonable(value), sort_keys=True, allow_nan=False))
        stream.write("\n")


class RunRecorder:
    """Persist one run record, updating the same file when a run resumes."""

    def __init__(
        self,
        path: str | Path,
        initial_record: Mapping[str, Any],
        *,
        resume: bool = False,
    ) -> None:
        self.path = Path(path)
        self.data: dict[str, Any]

        if resume and not self.path.exists():
            raise FileNotFoundError(
                f"Cannot resume: run record does not exist at {str(self.path)!r}."
            )
        if not resume and self.path.exists():
            raise FileExistsError(
                f"Run record already exists at {str(self.path)!r}; use resume=True to continue it."
            )

        self.path.parent.mkdir(parents=True, exist_ok=True)
        if resume:
            with self.path.open("r", encoding="utf-8") as stream:
                self.data = json.load(stream)
            if self.data.get("run_id") != initial_record.get("run_id"):
                raise ValueError("Cannot resume: run_id does not match the existing record.")
            if self.data.get("config") != to_jsonable(initial_record.get("config", {})):
                raise ValueError("Cannot resume: effective config differs from the existing run.")
            if self.data.get("status") in {"completed", "early_stopped"}:
                raise ValueError("Cannot resume a run that already finished successfully.")
            self.data["status"] = "running"
            self.data["resumed"] = True
            self.data["resume_count"] = int(self.data.get("resume_count", 0)) + 1
            self.data["resumed_at"] = utc_timestamp()
        else:
            self.data = to_jsonable(dict(initial_record))
            self.data.setdefault("schema_version", RUN_RECORD_SCHEMA_VERSION)
            self.data.setdefault("status", "running")
            self.data.setdefault("started_at", utc_timestamp())
            self.data["resumed"] = False
            self.data["resume_count"] = 0
            self.data["cumulative_training_seconds"] = 0.0

        self.data["updated_at"] = utc_timestamp()
        self.flush()

    def update(self, **fields: Any) -> None:
        self.data.update(to_jsonable(fields))
        self.data["updated_at"] = utc_timestamp()
        self.flush()

    def add_training_time(self, seconds: float) -> None:
        previous = float(self.data.get("cumulative_training_seconds", 0.0))
        self.data["cumulative_training_seconds"] = previous + max(0.0, float(seconds))
        self.data["updated_at"] = utc_timestamp()
        self.flush()

    def flush(self) -> None:
        write_json(self.path, self.data)


def find_run_record_errors(
    record: Mapping[str, Any],
    *,
    require_finished: bool = False,
) -> list[str]:
    """Return schema validation errors for a training run record."""
    errors: list[str] = []
    for field in REQUIRED_RUN_RECORD_FIELDS:
        if field not in record:
            errors.append(f"Missing required field: {field}")

    schema_version = record.get("schema_version")
    if type(schema_version) is not int or schema_version != RUN_RECORD_SCHEMA_VERSION:
        errors.append(
            f"Field 'schema_version' must be {RUN_RECORD_SCHEMA_VERSION}, got {schema_version!r}."
        )

    if "run_id" in record and (not isinstance(record["run_id"], str) or not record["run_id"].strip()):
        errors.append("Field 'run_id' must be a non-empty string.")
    if "member" in record and (not isinstance(record["member"], str) or not record["member"].strip()):
        errors.append("Field 'member' must be a non-empty string.")
    if "study" in record and (not isinstance(record["study"], str) or not record["study"].strip()):
        errors.append("Field 'study' must be a non-empty string.")
    if record.get("table_id") is not None and (
        not isinstance(record["table_id"], str) or not record["table_id"].strip()
    ):
        errors.append("Field 'table_id' must be a non-empty string when provided.")
    if "model" in record and (not isinstance(record["model"], str) or not record["model"].strip()):
        errors.append("Field 'model' must be a non-empty string.")
    if "seed" in record and type(record["seed"]) is not int:
        errors.append("Field 'seed' must be an integer.")
    if "status" in record and record["status"] not in VALID_RUN_STATUSES:
        errors.append(f"Field 'status' must be one of {VALID_RUN_STATUSES}, got {record['status']!r}.")
    if "config" in record and not isinstance(record["config"], Mapping):
        errors.append("Field 'config' must be a JSON object.")
    if "hardware" in record and not isinstance(record["hardware"], Mapping):
        errors.append("Field 'hardware' must be a JSON object.")

    training = record.get("training")
    if "training" in record:
        if not isinstance(training, Mapping):
            errors.append("Field 'training' must be a JSON object.")
        elif require_finished and record.get("status") in {"completed", "early_stopped"}:
            if not isinstance(training.get("steps_completed"), int) or training["steps_completed"] <= 0:
                errors.append("Finished run record must record positive integer 'training.steps_completed'.")

    metrics = record.get("metrics")
    if "metrics" in record:
        if not isinstance(metrics, Mapping):
            errors.append("Field 'metrics' must be a JSON object.")
        elif require_finished and record.get("status") in {"completed", "early_stopped"}:
            if not isinstance(metrics.get("best_validation"), Mapping) or not metrics["best_validation"]:
                errors.append("Finished run record must include non-empty 'metrics.best_validation'.")

    elapsed = record.get("cumulative_training_seconds")
    if "cumulative_training_seconds" in record:
        if not isinstance(elapsed, (int, float)) or not math.isfinite(float(elapsed)) or float(elapsed) < 0:
            errors.append("Field 'cumulative_training_seconds' must be a finite non-negative number.")

    if require_finished and record.get("status") not in {"completed", "early_stopped"}:
        errors.append(f"Expected a finished run status, got {record.get('status')!r}.")

    return errors


def validate_run_record(
    record: Mapping[str, Any],
    *,
    require_finished: bool = False,
) -> Mapping[str, Any]:
    """Validate a run record against the project schema and return it."""
    errors = find_run_record_errors(record, require_finished=require_finished)
    if errors:
        raise ValueError("Invalid run record: " + "; ".join(errors))
    return record


def load_run_record(
    path: str | Path,
    *,
    validate: bool = True,
    require_finished: bool = False,
) -> dict[str, Any]:
    """Load a JSON run record from disk and optionally validate its schema."""
    with Path(path).open("r", encoding="utf-8") as stream:
        record = json.load(stream)
    if validate:
        validate_run_record(record, require_finished=require_finished)
    return record
