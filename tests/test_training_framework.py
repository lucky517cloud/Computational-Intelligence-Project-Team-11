"""Tests for Member 5's training framework, table metadata, and run records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import pytest

try:
    import numpy as np
except ImportError:
    np = None

try:
    import tensorflow as tf
except ImportError:  # Run-record and NPZ row-loader tests do not require TensorFlow.
    tf = None

from src.training.optimizers import PROJECT_OPTIMIZERS, build_optimizer, build_optimizer_from_config
from src.training.run_record import (
    RunRecorder,
    find_run_record_errors,
    load_run_record,
    validate_run_record,
)
from src.training.scheduler import build_learning_rate_schedule
from src.training.trainer import Trainer, TrainerConfig


def _tiny_model() -> Any:
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(8, 8, 3)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(4),
        ],
        name="tiny_test_model",
    )


def _tiny_datasets(seed: int = 0) -> tuple[Any, Any]:
    rng = np.random.default_rng(seed)
    x_train = rng.uniform(-1.0, 1.0, size=(16, 8, 8, 3)).astype(np.float32)
    y_train = rng.integers(0, 4, size=(16,), dtype=np.int32)
    x_val = rng.uniform(-1.0, 1.0, size=(8, 8, 8, 3)).astype(np.float32)
    y_val = rng.integers(0, 4, size=(8,), dtype=np.int32)
    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)).batch(4)
    val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(4)
    return train_ds, val_ds


def _steps():
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    def train_step(model, optimizer, batch):
        x, y = batch
        with tf.GradientTape() as tape:
            logits = model(x, training=True)
            loss = loss_fn(y, logits)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        acc = tf.reduce_mean(tf.cast(tf.argmax(logits, axis=1, output_type=tf.int32) == y, tf.float32))
        return {"loss": loss, "accuracy": acc}

    def eval_step(model, batch):
        x, y = batch
        logits = model(x, training=False)
        loss = loss_fn(y, logits)
        acc = tf.reduce_mean(tf.cast(tf.argmax(logits, axis=1, output_type=tf.int32) == y, tf.float32))
        return {"loss": loss, "accuracy": acc}

    return train_step, eval_step


@pytest.mark.skipif(tf is None or np is None, reason="TensorFlow and NumPy are required")
def test_build_optimizers_and_schedules():
    for name in PROJECT_OPTIMIZERS:
        sched = build_learning_rate_schedule("cosine", initial_learning_rate=1e-3, total_steps=10, alpha=0.1)
        opt = build_optimizer(name, learning_rate=sched)
        assert opt is not None

    cfg_opt = build_optimizer_from_config(
        {
            "name": "sgd",
            "learning_rate": 0.01,
            "schedule": {"name": "exponential", "decay_steps": 5, "decay_rate": 0.9},
        },
        total_steps=10,
    )
    assert isinstance(cfg_opt, tf.keras.optimizers.SGD)
    assert bool(cfg_opt.nesterov) is True


@pytest.mark.skipif(tf is None or np is None, reason="TensorFlow and NumPy are required")
def test_trainer_checkpoint_resume_and_run_record(tmp_path: Path):
    train_ds, val_ds = _tiny_datasets(seed=1)
    train_step, eval_step = _steps()

    run_id = "unit-resume-run"
    record_path = tmp_path / "runs" / f"{run_id}.json"
    history_path = tmp_path / "runs" / f"{run_id}.jsonl"
    ckpt_dir = tmp_path / "ckpts" / run_id

    base_cfg = TrainerConfig(
        run_id=run_id,
        max_steps=6,
        validation_interval_steps=3,
        checkpoint_interval_steps=3,
        early_stopping_patience=0,
        seed=7,
        study="unit_test",
        table_id="2.1",
        model_name="tiny_test_model",
        steps_per_epoch=4,
        checkpoint_dir=str(ckpt_dir),
        run_record_path=str(record_path),
        history_path=str(history_path),
        resume=False,
    )

    calls = 0

    def failing_step(model, optimizer, batch):
        nonlocal calls
        calls += 1
        if calls > 3:
            raise RuntimeError("boom")
        return train_step(model, optimizer, batch)

    sched_1 = build_learning_rate_schedule("cosine", initial_learning_rate=1e-3, total_steps=6)
    trainer_1 = Trainer(
        model=_tiny_model(),
        optimizer=build_optimizer("adam", learning_rate=sched_1),
        train_dataset=train_ds,
        validation_dataset=val_ds,
        train_step_fn=failing_step,
        eval_step_fn=eval_step,
        config=base_cfg,
    )
    with pytest.raises(RuntimeError, match="boom"):
        trainer_1.fit()

    failed_record = load_run_record(record_path, validate=True, require_finished=False)
    assert failed_record["status"] == "failed"
    assert failed_record["training"]["steps_completed"] == 3

    with pytest.raises(FileExistsError, match="already contains checkpoints"):
        Trainer(
            model=_tiny_model(),
            optimizer=build_optimizer("adam", learning_rate=1e-3),
            train_dataset=train_ds,
            validation_dataset=val_ds,
            train_step_fn=train_step,
            eval_step_fn=eval_step,
            config=base_cfg,
        )

    resume_cfg = TrainerConfig(**{**base_cfg.__dict__, "resume": True})
    sched_2 = build_learning_rate_schedule("cosine", initial_learning_rate=1e-3, total_steps=6)
    trainer_2 = Trainer(
        model=_tiny_model(),
        optimizer=build_optimizer("adam", learning_rate=sched_2),
        train_dataset=train_ds,
        validation_dataset=val_ds,
        train_step_fn=train_step,
        eval_step_fn=eval_step,
        config=resume_cfg,
    )
    assert int(trainer_2.state.global_step.numpy()) == 3
    record = trainer_2.fit()

    validate_run_record(record, require_finished=True)
    assert record["status"] == "completed"
    assert record["resumed"] is True
    assert record["resume_count"] == 1
    assert record["table_id"] == "2.1"
    assert record["training"]["steps_completed"] == 6
    assert record["cumulative_training_seconds"] > 0
    assert history_path.exists()
    lines = history_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[-1])["step"] == 6


def test_run_record_validation_catches_missing_fields(tmp_path: Path):
    errors = find_run_record_errors({"run_id": "x"}, require_finished=True)
    assert any("member" in err for err in errors)
    rec = RunRecorder(
        tmp_path / "r.json",
        {
            "run_id": "r1",
            "member": "Member 5",
            "study": "s",
            "model": "m",
            "git_commit": "abc",
            "seed": 0,
            "config": {},
            "hardware": {},
            "training": {"steps_completed": 2},
            "metrics": {"best_validation": {"val_loss": 1.0}},
        },
    )
    rec.update(status="completed")
    validate_run_record(rec.data, require_finished=True)


def test_run_record_refuses_overwrite_and_missing_resume(tmp_path: Path):
    path = tmp_path / "runs" / "record.json"
    initial = {
        "schema_version": 1,
        "run_id": "record",
        "member": "Member 5",
        "study": "unit_test",
        "model": "tiny_test_model",
        "table_id": " ",
        "git_commit": "abc",
        "seed": 1,
        "config": {},
        "hardware": {},
        "training": {},
        "metrics": {},
    }

    with pytest.raises(FileNotFoundError, match="run record does not exist"):
        RunRecorder(path, initial, resume=True)

    RunRecorder(path, initial)
    with pytest.raises(FileExistsError, match="Run record already exists"):
        RunRecorder(path, initial)


def test_run_record_validation_checks_schema_version_and_integer_seed():
    record = {
        "schema_version": 2,
        "run_id": "record",
        "member": "Member 5",
        "study": "unit_test",
        "model": "tiny_test_model",
        "table_id": " ",
        "git_commit": "abc",
        "seed": True,
        "status": "running",
        "config": {},
        "hardware": {},
        "training": {},
        "metrics": {},
        "cumulative_training_seconds": 0.0,
    }
    errors = find_run_record_errors(record)
    assert any("schema_version" in error for error in errors)
    assert any("seed" in error for error in errors)
    assert any("table_id" in error for error in errors)


@pytest.mark.parametrize(
    "overrides",
    [
        {"min_delta": -0.1},
        {"min_delta": float("nan")},
        {"validation_steps": 0},
        {"max_to_keep": 0},
        {"monitor": ""},
        {"table_id": " "},
    ],
)
def test_trainer_config_rejects_invalid_values(overrides: dict[str, Any]):
    config = {"run_id": "config-test", "max_steps": 2, "validation_interval_steps": 1}
    with pytest.raises(ValueError):
        TrainerConfig(**{**config, **overrides})


@pytest.mark.skipif(np is None, reason="NumPy is required")
def test_smoke_loader_detects_x_y_and_reads_requested_rows_only(tmp_path: Path):
    from src.experiments.framework_smoke import (
        _load_npz_headers,
        _read_npz_rows,
        _resolve_images_key,
        _resolve_labels_key,
    )

    images = np.arange(6 * 64 * 64 * 3, dtype=np.uint32).reshape(6, 64, 64, 3).astype(np.uint8)
    labels = np.arange(6, dtype=np.int32)
    dataset_path = tmp_path / "small_dataset.npz"
    np.savez_compressed(dataset_path, x=images, y=labels)

    headers = _load_npz_headers(dataset_path)
    images_key = _resolve_images_key(headers, configured=None)
    labels_key = _resolve_labels_key(headers, configured=None, num_images=6)
    selected_indices = np.asarray([4, 1], dtype=np.int64)

    selected_images = _read_npz_rows(dataset_path, images_key, selected_indices, headers[images_key])
    selected_labels = _read_npz_rows(dataset_path, labels_key, selected_indices, headers[labels_key])

    assert images_key == "x"
    assert labels_key == "y"
    np.testing.assert_array_equal(selected_images, images[selected_indices])
    np.testing.assert_array_equal(selected_labels, labels[selected_indices])
