"""Train Member 3's preregistered Milestone 2 ViT trials (Table 2.1).

Same protocol as ``run_resnet_trials`` (shared Trainer, augmentation, early stopping on
VAL, 4,500-step ceiling, one JSON run record per trial); only the model is different.
Run on Colab (training is never done locally), from the repository root::

    python -m src.experiments.run_vit_trials --all --resume \
      --npz-path /content/subset_64.npz --splits-dir results/splits \
      --checkpoint-root "/content/drive/MyDrive/CI Project Checkpoints/checkpoints/m2_vit"

Only TRAIN and VAL are loaded. TEST is never read by this runner.
The trial helpers (_trial_config, _metrics, _step_functions, _sha256) are reused from
Member 5's runner so every classifier is trained and measured the same way.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
import yaml

from src.data.classifier_data import load_split_arrays, make_tf_datasets
from src.data.transforms import make_classifier_train_batch_transform
from src.experiments.run_resnet_trials import (
    _metrics,
    _sha256,
    _step_functions,
    _trial_config,
)
from src.models.classifiers.vit import build_vit_classifier
from src.training.optimizers import build_optimizer_from_config
from src.training.run_record import validate_run_record
from src.training.trainer import Trainer, TrainerConfig

MODEL_KEYS = (
    "input_shape", "num_classes", "patch_size", "embed_dim", "depth", "num_heads",
    "mlp_ratio", "dropout_rate", "attention_dropout_rate",
)


def build_model_from_config(model_config: dict[str, Any], name: str) -> Any:
    options = {key: model_config[key] for key in MODEL_KEYS if key in model_config}
    options["input_shape"] = tuple(options["input_shape"])
    return build_vit_classifier(name=name, **options)


def run_trial(config: dict[str, Any], *, resume: bool) -> dict[str, Any]:
    data = config["data"]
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
    # --resume only continues runs that really have a checkpoint; a trial that has not
    # started yet simply starts from scratch (so `--all --resume` is safe to use always).
    has_checkpoint = any((checkpoint_dir / "latest").glob("ckpt-*.index"))
    can_resume = record_path.exists() and has_checkpoint
    if record_path.exists():
        with record_path.open("r", encoding="utf-8") as stream:
            existing = json.load(stream)
        if existing.get("status") in {"completed", "early_stopped"}:
            print(f"SKIP {run_id}: already finished ({existing['status']}).")
            return existing
        if not (resume and can_resume):
            raise FileExistsError(
                f"Run record exists and is unfinished: {record_path}, but it cannot be resumed "
                f"(pass --resume, and a checkpoint must exist under {checkpoint_dir})."
            )
    resume = resume and can_resume

    tf.keras.utils.set_random_seed(seed)
    model = build_model_from_config(config["model"], config.get("model_name", "vit_classifier"))
    train_ds, val_ds, num_train, num_val = make_tf_datasets(
        npz_path=data["npz_path"],
        train_csv=data["train_csv"],
        val_csv=data["val_csv"],
        batch_size=int(data["batch_size"]),
        seed=seed,
    )
    optimizer = build_optimizer_from_config(
        deepcopy(config["optimizer"]), total_steps=int(train_config["max_steps"])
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

    # fit() restores the best-VAL checkpoint, so these are the best-VAL weights.
    val_images, val_labels = load_split_arrays(data["npz_path"], data["val_csv"], allow_test=False)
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
    validate_run_record(trainer.recorder.data, require_finished=True)
    print(
        f"{run_id}: status={record['status']} steps={record['training']['steps_completed']} "
        f"VAL acc={detailed['accuracy']:.4f} macro_f1={detailed['macro_f1']:.4f}"
    )
    return trainer.recorder.data


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/vit_trials.yaml"))
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--trial", help="Run one trial ID.")
    selection.add_argument("--all", action="store_true", help="Run all listed trials in order.")
    parser.add_argument("--npz-path")
    parser.add_argument("--splits-dir")
    parser.add_argument("--runs-dir")
    parser.add_argument("--checkpoint-root")
    parser.add_argument(
        "--resume", action="store_true",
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
    if len(trials) > 8:
        raise SystemExit("At most 8 hyperparameter trials per model are allowed.")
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
    print(f"Finished or skipped {len(selected)} selected ViT trial(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
