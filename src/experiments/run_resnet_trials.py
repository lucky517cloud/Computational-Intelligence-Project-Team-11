"""Train Member 5's three preregistered Milestone 1 ResNet trials.

Run one trial or all three frozen trials from the repository root::

    python -m src.experiments.run_resnet_trials --all \
      --npz-path /path/to/subset_64.npz --splits-dir /path/to/CI-images \
      --checkpoint-root /path/to/persistent/checkpoints

Only TRAIN and VAL are loaded. TEST is never read by this runner.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import tensorflow as tf
import yaml

from src.data.classifier_data import load_split_arrays, make_tf_datasets
from src.data.transforms import make_classifier_train_batch_transform
from src.models.classifiers.resnet import build_resnet_classifier
from src.training.optimizers import build_optimizer_from_config
from src.training.trainer import Trainer, TrainerConfig


def _apply_change(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    if len(parts) != 2 or parts[0] not in {"model", "optimizer"}:
        raise ValueError(f"Unsupported trial override {dotted_key!r}.")
    config[parts[0]][parts[1]] = value


def _trial_config(base: Mapping[str, Any], trial: Mapping[str, Any]) -> dict[str, Any]:
    config = deepcopy(dict(base))
    config["run_id"] = str(trial["id"])
    for key, value in trial.get("changes", {}).items():
        _apply_change(config, str(key), value)
    return config


def _metrics(model: Any, images: np.ndarray, labels: np.ndarray, batch_size: int) -> dict[str, Any]:
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    logits = np.concatenate(
        [
            model(images[start : start + batch_size], training=False).numpy()
            for start in range(0, len(images), batch_size)
        ],
        axis=0,
    )
    predictions = np.argmax(logits, axis=1).astype(np.int32)
    confusion = np.zeros((10, 10), dtype=np.int64)
    np.add.at(confusion, (labels.astype(np.int32), predictions), 1)
    class_f1: list[float] = []
    for class_id in range(10):
        tp = int(confusion[class_id, class_id])
        fp = int(confusion[:, class_id].sum()) - tp
        fn = int(confusion[class_id, :].sum()) - tp
        denominator = 2 * tp + fp + fn
        class_f1.append(2.0 * tp / denominator if denominator else 0.0)
    return {
        "loss": float(loss_fn(labels, logits).numpy()),
        "accuracy": float(np.mean(predictions == labels)),
        "macro_f1": float(np.mean(class_f1)),
        "confusion_matrix": confusion.tolist(),
        "num_samples": int(len(labels)),
    }


def _step_functions():
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    @tf.function
    def train_step(model, optimizer, batch):
        images, labels = batch
        with tf.GradientTape() as tape:
            logits = model(images, training=True)
            loss = loss_fn(labels, logits)
            if model.losses:
                loss += tf.add_n(model.losses)
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(
            (gradient, variable)
            for gradient, variable in zip(gradients, model.trainable_variables)
            if gradient is not None
        )
        accuracy = tf.reduce_mean(
            tf.cast(
                tf.argmax(logits, axis=1, output_type=tf.int32) == tf.cast(labels, tf.int32),
                tf.float32,
            )
        )
        return {"loss": loss, "accuracy": accuracy}

    @tf.function
    def eval_step(model, batch):
        images, labels = batch
        logits = model(images, training=False)
        loss = loss_fn(labels, logits)
        accuracy = tf.reduce_mean(
            tf.cast(
                tf.argmax(logits, axis=1, output_type=tf.int32) == tf.cast(labels, tf.int32),
                tf.float32,
            )
        )
        return {"loss": loss, "accuracy": accuracy}

    return train_step, eval_step


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_trial(config: dict[str, Any], *, resume: bool) -> dict[str, Any]:
    data = config["data"]
    model_config = config["model"]
    train_config = config["training"]
    output = config["output"]
    run_id = config["run_id"]
    seed = int(config["seed"])
    runs_dir = Path(output["runs_dir"])
    checkpoint_dir = Path(output["checkpoint_root"]) / run_id
    record_path = runs_dir / f"{run_id}.json"
    config_path = runs_dir / f"{run_id}_config.yaml"
    history_path = runs_dir / f"{run_id}.jsonl"

    if resume and config_path.exists():
        with config_path.open("r", encoding="utf-8") as stream:
            saved_config = yaml.safe_load(stream)
        if saved_config != config:
            raise ValueError(
                f"Cannot resume {run_id}: the effective experiment config differs from {config_path}."
            )
    elif resume and record_path.exists():
        raise FileNotFoundError(
            f"Cannot safely resume {run_id}: its effective config file is missing at {config_path}."
        )
    if record_path.exists():
        with record_path.open("r", encoding="utf-8") as stream:
            existing = json.load(stream)
        if existing.get("status") in {"completed", "early_stopped"}:
            print(f"SKIP {run_id}: already finished ({existing['status']}).")
            return existing
        if not resume:
            raise FileExistsError(
                f"Run record already exists and is unfinished: {record_path}; pass --resume."
            )

    tf.keras.utils.set_random_seed(seed)
    model = build_resnet_classifier(
        input_shape=tuple(model_config["input_shape"]),
        num_classes=int(model_config["num_classes"]),
        base_filters=int(model_config["base_filters"]),
        blocks_per_stage=tuple(model_config["blocks_per_stage"]),
        weight_decay=0.0,
        name=config.get("model_name", "resnet18_type_classifier"),
    )
    train_ds, val_ds, num_train, num_val = make_tf_datasets(
        npz_path=data["npz_path"],
        train_csv=data["train_csv"],
        val_csv=data["val_csv"],
        batch_size=int(data["batch_size"]),
        seed=seed,
    )
    optimizer_config = deepcopy(config["optimizer"])
    optimizer = build_optimizer_from_config(
        optimizer_config, total_steps=int(train_config["max_steps"])
    )
    augmentation = config["augmentation"]
    augment = (
        make_classifier_train_batch_transform(
            seed=seed,
            horizontal_flip=bool(augmentation["horizontal_flip"]),
            translation_fraction=float(augmentation["translation_fraction"]),
        )
        if augmentation["enabled"]
        else None
    )
    steps_per_epoch = max(1, (num_train + int(data["batch_size"]) - 1) // int(data["batch_size"]))
    trainer_config = TrainerConfig(
        run_id=run_id,
        max_steps=int(train_config["max_steps"]),
        validation_interval_steps=int(train_config["validation_interval_steps"]),
        checkpoint_interval_steps=int(train_config["checkpoint_interval_steps"]),
        early_stopping_patience=int(train_config["early_stopping_patience"]),
        monitor=str(train_config["monitor"]),
        monitor_mode=str(train_config["monitor_mode"]),
        min_delta=float(train_config["min_delta"]),
        seed=seed,
        member=str(config["member"]),
        study=str(config["study"]),
        task=str(config["task"]),
        table_id=str(config["table_id"]),
        model_name=str(config["model_name"]),
        steps_per_epoch=steps_per_epoch,
        checkpoint_dir=str(checkpoint_dir),
        run_record_path=str(record_path),
        history_path=str(history_path),
        resume=resume,
        max_to_keep=int(train_config["max_to_keep"]),
    )
    train_step, eval_step = _step_functions()
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        train_dataset=train_ds,
        validation_dataset=val_ds,
        train_step_fn=train_step,
        eval_step_fn=eval_step,
        config=trainer_config,
        train_batch_transform=augment,
    )
    runs_dir.mkdir(parents=True, exist_ok=True)
    with config_path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False)
    record = trainer.fit()

    val_images, val_labels = load_split_arrays(
        data["npz_path"], data["val_csv"], allow_test=False
    )
    detailed = _metrics(model, val_images, val_labels, int(data["batch_size"]))
    weights_path = checkpoint_dir / f"{run_id}_best.weights.h5"
    model.save_weights(str(weights_path))
    trainer.recorder.update(
        experiment_metadata={
            "label_fraction": 1.0,
            "num_train": int(num_train),
            "num_val": int(num_val),
            "trainable_params": int(sum(np.prod(v.shape) for v in model.trainable_variables)),
            "total_params": int(model.count_params()),
            "trial_id": run_id,
            "trial_changes": config.get("trial_changes", {}),
            "best_weights_path": str(weights_path),
            "best_weights_sha256": _sha256(weights_path),
            "effective_config_path": str(config_path),
        },
        metrics={**record.get("metrics", {}), "best_val_detailed": detailed},
    )
    from src.training.run_record import validate_run_record

    validate_run_record(trainer.recorder.data, require_finished=True)
    print(
        f"{run_id}: status={record['status']} steps={record['training']['steps_completed']} "
        f"VAL acc={detailed['accuracy']:.4f} macro_f1={detailed['macro_f1']:.4f}"
    )
    return trainer.recorder.data


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/resnet_trials.yaml"))
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--trial", help="Run one frozen trial ID.")
    selection.add_argument("--all", action="store_true", help="Run all three frozen trials in order.")
    parser.add_argument("--npz-path")
    parser.add_argument("--splits-dir")
    parser.add_argument("--runs-dir")
    parser.add_argument("--checkpoint-root")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume unfinished runs; finished runs are skipped.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    with args.config.open("r", encoding="utf-8") as stream:
        base = yaml.safe_load(stream)
    if args.npz_path:
        base["data"]["npz_path"] = args.npz_path
    if args.splits_dir:
        splits = Path(args.splits_dir)
        base["data"]["train_csv"] = str(splits / "train_indices.csv")
        base["data"]["val_csv"] = str(splits / "val_indices.csv")
    if args.runs_dir:
        base["output"]["runs_dir"] = args.runs_dir
    if args.checkpoint_root:
        base["output"]["checkpoint_root"] = args.checkpoint_root

    trials = base.get("trials", [])
    selected = trials if args.all else [item for item in trials if item["id"] == args.trial]
    if not selected:
        raise SystemExit(f"Unknown trial {args.trial!r}; choose from {[item['id'] for item in trials]}.")
    failures = []
    for trial in selected:
        config = _trial_config(base, trial)
        config["trial_changes"] = deepcopy(trial.get("changes", {}))
        try:
            run_trial(config, resume=args.resume)
        except Exception as exc:
            failures.append((trial["id"], exc))
            print(f"FAILED {trial['id']}: {type(exc).__name__}: {exc}")
    if failures:
        print(f"{len(failures)} of {len(selected)} selected trial(s) failed; see each JSON run record.")
        return 1
    print(f"Finished or skipped {len(selected)} selected ResNet trial(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
