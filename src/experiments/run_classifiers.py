"""CLI runner for Milestone 1 classifier studies (Member 4 - Aya Mohamed Hasan).

Modes
-----
Train (100% labels)  : --config <yaml> --run-id <id> [overrides]
Train (10% labels)   : --from-run <winning_run_id> --run-id <id> --use-10pct --seed <s>
                       (re-uses the winner's saved effective config UNCHANGED, README 10.4)
Resume a run         : --run-id <id> --resume
One-time TEST eval   : --run-id <id> --eval-test-once

Every training run saves its effective config to <runs_dir>/<run_id>_config.yaml
and exports the best weights to <checkpoint_root>/<run_id>/<run_id>_best.weights.h5
(with SHA-256 stored in the run record). The TEST evaluation rebuilds the model
from that saved config and loads that exact weights file.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
import yaml

from src.data.classifier_data import load_split_arrays, make_tf_datasets
from src.data.transforms import make_classifier_train_batch_transform
from src.models.classifiers.encoder_classifier import build_encoder_classifier
from src.training.optimizers import build_optimizer_from_config
from src.training.run_record import load_run_record, utc_timestamp, write_json
from src.training.trainer import Trainer, TrainerConfig

DEFAULT_RUNS_DIR = "results/runs"


# ----------------------------------------------------------------------------- metrics
def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 10) -> float:
    f1_scores: list[float] = []
    for cls in range(num_classes):
        tp = int(np.sum((y_true == cls) & (y_pred == cls)))
        fp = int(np.sum((y_true != cls) & (y_pred == cls)))
        fn = int(np.sum((y_true == cls) & (y_pred != cls)))
        denom = 2 * tp + fp + fn
        f1_scores.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1_scores))


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 10) -> list[list[int]]:
    """Rows = true class, columns = predicted class."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm.tolist()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate_split_metrics(model, images: np.ndarray, labels: np.ndarray, batch_size: int = 128) -> dict[str, Any]:
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    all_logits = []
    for i in range(0, len(images), batch_size):
        batch_x = tf.convert_to_tensor(images[i : i + batch_size], dtype=tf.float32)
        all_logits.append(model(batch_x, training=False).numpy())
    logits = np.concatenate(all_logits, axis=0)
    loss = float(loss_fn(labels, logits).numpy())
    preds = np.argmax(logits, axis=1).astype(np.int32)
    return {
        "loss": loss,
        "accuracy": float(np.mean(preds == labels)),
        "macro_f1": compute_macro_f1(labels, preds, num_classes=10),
        "confusion_matrix": compute_confusion_matrix(labels, preds, num_classes=10),
        "num_samples": int(len(labels)),
    }


# ----------------------------------------------------------------------------- steps
def make_step_functions():
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    @tf.function
    def train_step(model, optimizer, batch):
        x, y = batch
        with tf.GradientTape() as tape:
            logits = model(x, training=True)
            loss = loss_fn(y, logits)
            if model.losses:
                loss = loss + tf.add_n(model.losses)
        variables = model.trainable_variables
        grads = tape.gradient(loss, variables)
        pairs = [(g, v) for g, v in zip(grads, variables) if g is not None]
        optimizer.apply_gradients(pairs)
        preds = tf.argmax(logits, axis=1, output_type=tf.int32)
        acc = tf.reduce_mean(tf.cast(preds == tf.cast(y, tf.int32), tf.float32))
        return {"loss": loss, "accuracy": acc}

    @tf.function
    def eval_step(model, batch):
        x, y = batch
        logits = model(x, training=False)
        loss = loss_fn(y, logits)
        preds = tf.argmax(logits, axis=1, output_type=tf.int32)
        acc = tf.reduce_mean(tf.cast(preds == tf.cast(y, tf.int32), tf.float32))
        return {"loss": loss, "accuracy": acc}

    return train_step, eval_step


# ----------------------------------------------------------------------------- config
def apply_cli_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    cfg = deepcopy(cfg)
    if args.run_id:
        cfg["run_id"] = args.run_id
    if args.study:
        cfg["study"] = args.study
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    if args.npz_path:
        cfg["data"]["npz_path"] = args.npz_path
    if args.splits_dir:
        sdir = Path(args.splits_dir)
        cfg["data"]["train_csv"] = str(sdir / "train_indices.csv")
        cfg["data"]["val_csv"] = str(sdir / "val_indices.csv")
        cfg["data"]["test_csv"] = str(sdir / "test_indices.csv")
        cfg["data"]["label_efficiency_csv"] = str(sdir / "labelled10pct_indices.csv")
    if args.encoder_weights:
        cfg["model"]["encoder_weights"] = args.encoder_weights
    if args.checkpoint_root:
        cfg["output"]["checkpoint_root"] = args.checkpoint_root
    if args.runs_dir:
        cfg["output"]["runs_dir"] = args.runs_dir
    if args.lr is not None:
        cfg["optimizer"]["learning_rate"] = float(args.lr)
    if args.weight_decay is not None:
        cfg["optimizer"]["weight_decay"] = float(args.weight_decay)
    if args.dropout is not None:
        cfg["model"]["dropout_rate"] = float(args.dropout)
    if args.head_hidden is not None:
        cfg["model"]["head_hidden_dim"] = None if args.head_hidden <= 0 else int(args.head_hidden)
    if args.unfreeze_from is not None:
        cfg["model"]["unfreeze_from_layer"] = None if args.unfreeze_from == "all" else args.unfreeze_from
    if args.freeze_encoder:
        cfg["model"]["trainable_encoder"] = False
    if args.max_steps is not None:
        cfg["training"]["max_steps"] = int(args.max_steps)
    return cfg


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train/evaluate M1 encoder classifiers.")
    p.add_argument("--config", default=None, help="Base YAML (not needed with --from-run/--resume/--eval-test-once).")
    p.add_argument("--from-run", default=None, help="Start from the saved effective config of this earlier run.")
    p.add_argument("--run-id", default=None)
    p.add_argument("--study", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--npz-path", default=None)
    p.add_argument("--splits-dir", default=None)
    p.add_argument("--encoder-weights", default=None)
    p.add_argument("--checkpoint-root", default=None)
    p.add_argument("--runs-dir", default=None, help="Where run records/configs/eval JSON go (default results/runs).")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--head-hidden", type=int, default=None, help="Hidden units in head (0 = none).")
    p.add_argument("--unfreeze-from", default=None, help="Encoder layer name to unfreeze from, or 'all'.")
    p.add_argument("--freeze-encoder", action="store_true")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--use-10pct", action="store_true", help="Train on the fixed 10%% labelled TRAIN subset.")
    p.add_argument("--resume", action="store_true", help="Resume an interrupted run (needs --run-id only).")
    p.add_argument("--eval-test-once", action="store_true",
                   help="Evaluate the run's best weights on VAL and TEST, once.")
    p.add_argument("--force-eval", action="store_true", help="Allow a second TEST evaluation (e.g. after a crash).")
    return p


def resolve_config(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict[str, Any]:
    runs_dir = Path(args.runs_dir or DEFAULT_RUNS_DIR)

    def saved(run_id: str) -> Path:
        return runs_dir / f"{run_id}_config.yaml"

    if args.eval_test_once or args.resume:
        if not args.run_id:
            parser.error("--run-id is required with --eval-test-once / --resume")
        source = saved(args.run_id)
        if not source.exists():
            parser.error(f"saved config not found: {source} (pass the same --runs-dir used for training)")
    elif args.from_run:
        if not args.run_id:
            parser.error("--run-id is required with --from-run")
        source = saved(args.from_run)
        if not source.exists():
            parser.error(f"saved config of run {args.from_run!r} not found: {source}")
    else:
        if not args.config:
            parser.error("--config is required (or use --from-run / --resume / --eval-test-once)")
        source = Path(args.config)

    with source.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = apply_cli_overrides(cfg, args)
    if not (args.eval_test_once or args.resume):
        cfg["use_10pct"] = bool(args.use_10pct)
        cfg["parent_run"] = args.from_run
    else:
        cfg.setdefault("use_10pct", False)
    return cfg


def build_model(cfg: dict[str, Any], *, load_pretrained: bool = True):
    m = cfg["model"]
    model = build_encoder_classifier(
        latent_dim=int(m["latent_dim"]),
        filters=tuple(m["filters"]),
        num_classes=int(m["num_classes"]),
        head_hidden_dim=m.get("head_hidden_dim"),
        dropout_rate=float(m.get("dropout_rate", 0.0)),
        encoder_weights=m.get("encoder_weights") if load_pretrained else None,
        trainable_encoder=bool(m.get("trainable_encoder", True)),
        unfreeze_from_layer=m.get("unfreeze_from_layer"),
        name=cfg.get("model_name", "encoder_classifier"),
    )
    trainable = int(sum(int(np.prod(tuple(v.shape))) for v in model.trainable_variables))
    total = int(model.count_params())
    return model, trainable, total


# ----------------------------------------------------------------------------- final eval
def run_final_eval(cfg: dict[str, Any], *, force: bool) -> None:
    run_id = cfg["run_id"]
    runs_dir = Path(cfg["output"]["runs_dir"])
    ckpt_dir = Path(cfg["output"]["checkpoint_root"]) / run_id
    out_path = runs_dir / f"{run_id}_final_eval.json"
    if out_path.exists() and not force:
        raise FileExistsError(
            f"{out_path} already exists. Each final model is evaluated on TEST once (README 2.3). "
            "Use --force-eval only if the earlier evaluation crashed."
        )

    weights_path = ckpt_dir / f"{run_id}_best.weights.h5"
    if not weights_path.exists():
        raise FileNotFoundError(f"Best weights not found: {weights_path}")
    weights_sha256 = sha256_file(weights_path)

    record_path = runs_dir / f"{run_id}.json"
    if record_path.exists():
        recorded = (
            load_run_record(record_path, validate=False)
            .get("experiment_metadata", {})
            .get("best_weights_sha256")
        )
        if recorded and recorded != weights_sha256:
            raise RuntimeError(
                f"Weights file hash {weights_sha256} differs from the hash recorded at training time {recorded}."
            )

    model, trainable_params, total_params = build_model(cfg, load_pretrained=False)
    model.load_weights(str(weights_path))

    data_cfg = cfg["data"]
    bs = int(data_cfg["batch_size"])
    x_val, y_val = load_split_arrays(data_cfg["npz_path"], data_cfg["val_csv"], allow_test=False)
    x_test, y_test = load_split_arrays(data_cfg["npz_path"], data_cfg["test_csv"], allow_test=True)
    val_eval = evaluate_split_metrics(model, x_val, y_val, batch_size=bs)
    test_eval = evaluate_split_metrics(model, x_test, y_test, batch_size=bs)
    # Save TEST predictions in this same evaluation (Member 3's evaluate_test.py mode B needs them).
    test_logits = np.concatenate([
        model(tf.convert_to_tensor(x_test[i : i + bs], dtype=tf.float32), training=False).numpy()
        for i in range(0, len(x_test), bs)
    ])
    test_pred = np.argmax(test_logits, axis=1).astype(np.int32)
    assert abs(float(np.mean(test_pred == y_test)) - test_eval["accuracy"]) < 1e-9
    np.savez(runs_dir / f"{run_id}_test_predictions.npz", y_true=y_test.astype(np.int32), y_pred=test_pred)

    payload = {
        "run_id": run_id,
        "member": cfg["member"],
        "model": cfg.get("model_name", "encoder_classifier"),
        "task": cfg.get("task"),
        "seed": int(cfg["seed"]),
        "label_fraction": 0.1 if cfg.get("use_10pct") else 1.0,
        "parent_run": cfg.get("parent_run"),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "evaluated_at": utc_timestamp(),
        "checkpoint_path": str(weights_path),
        "checkpoint_sha256": weights_sha256,
        "val": val_eval,
        "test": test_eval,
    }
    write_json(out_path, payload)
    print(f"Saved final VAL/TEST evaluation to {out_path}")
    print(f"Checkpoint SHA-256: {weights_sha256}")
    print(f"VAL  acc={val_eval['accuracy']:.4f}, macro_f1={val_eval['macro_f1']:.4f}")
    print(f"TEST acc={test_eval['accuracy']:.4f}, macro_f1={test_eval['macro_f1']:.4f}")


# ----------------------------------------------------------------------------- training
def run_training(cfg: dict[str, Any], *, resume: bool) -> None:
    run_id = cfg["run_id"]
    seed = int(cfg["seed"])
    data_cfg, opt_cfg = cfg["data"], cfg["optimizer"]
    aug_cfg, train_cfg, out_cfg = cfg["augmentation"], cfg["training"], cfg["output"]
    use_10pct = bool(cfg.get("use_10pct", False))
    label_fraction = 0.1 if use_10pct else 1.0

    runs_dir = Path(out_cfg["runs_dir"])
    ckpt_dir = Path(out_cfg["checkpoint_root"]) / run_id
    record_path = runs_dir / f"{run_id}.json"
    if not resume and record_path.exists():
        raise FileExistsError(
            f"Run record {record_path} already exists. Use a new --run-id, or --resume to continue it."
        )

    model, trainable_params, total_params = build_model(cfg)

    runs_dir.mkdir(parents=True, exist_ok=True)
    config_path = runs_dir / f"{run_id}_config.yaml"
    with config_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    train_csv = data_cfg["label_efficiency_csv"] if use_10pct else data_cfg["train_csv"]
    batch_size = int(data_cfg["batch_size"])
    train_ds, val_ds, num_train, num_val = make_tf_datasets(
        npz_path=data_cfg["npz_path"],
        train_csv=train_csv,
        val_csv=data_cfg["val_csv"],
        batch_size=batch_size,
        seed=seed,
    )
    steps_per_epoch = max(1, (num_train + batch_size - 1) // batch_size)

    optimizer = build_optimizer_from_config(opt_cfg, total_steps=int(train_cfg["max_steps"]))
    augment_fn = (
        make_classifier_train_batch_transform(
            seed=seed,
            horizontal_flip=bool(aug_cfg.get("horizontal_flip", True)),
            translation_fraction=float(aug_cfg.get("translation_fraction", 0.1)),
        )
        if bool(aug_cfg.get("enabled", True))
        else None
    )

    train_step, eval_step = make_step_functions()
    trainer_config = TrainerConfig(
        run_id=run_id,
        max_steps=int(train_cfg["max_steps"]),
        validation_interval_steps=int(train_cfg["validation_interval_steps"]),
        checkpoint_interval_steps=int(train_cfg.get("checkpoint_interval_steps", 100)),
        early_stopping_patience=int(train_cfg.get("early_stopping_patience", 5)),
        monitor=str(train_cfg.get("monitor", "val_loss")),
        monitor_mode=str(train_cfg.get("monitor_mode", "min")),
        min_delta=float(train_cfg.get("min_delta", 0.0)),
        seed=seed,
        member=str(cfg["member"]),
        study=str(cfg["study"]),
        task=str(cfg["task"]),
        model_name=str(cfg.get("model_name", "encoder_classifier")),
        steps_per_epoch=steps_per_epoch,
        checkpoint_dir=str(ckpt_dir),
        run_record_path=str(record_path),
        history_path=str(runs_dir / f"{run_id}.jsonl"),
        resume=resume,
        max_to_keep=int(train_cfg.get("max_to_keep", 3)),
    )
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        train_dataset=train_ds,
        validation_dataset=val_ds,
        train_step_fn=train_step,
        eval_step_fn=eval_step,
        config=trainer_config,
        train_batch_transform=augment_fn,
    )
    record = trainer.fit()

    # Trainer.fit() has already restored the best checkpoint into `model`
    # (CheckpointStore.restore_best). Verify that instead of assuming it.
    x_val, y_val = load_split_arrays(data_cfg["npz_path"], data_cfg["val_csv"], allow_test=False)
    val_detailed = evaluate_split_metrics(model, x_val, y_val, batch_size=batch_size)
    expected = record.get("metrics", {}).get("best_validation", {}).get("val_loss")
    if expected is not None and abs(float(expected) - val_detailed["loss"]) > 1e-3:
        print(
            f"WARNING: VAL loss of the model in memory ({val_detailed['loss']:.5f}) differs from the "
            f"recorded best ({float(expected):.5f}). The best checkpoint may not have been restored; "
            "do NOT trust this run's macro-F1 until this is explained."
        )

    best_weights = ckpt_dir / f"{run_id}_best.weights.h5"
    model.save_weights(str(best_weights))
    weights_sha256 = sha256_file(best_weights)

    trainer.recorder.update(
        experiment_metadata={
            "label_fraction": label_fraction,
            "use_10pct": use_10pct,
            "parent_run": cfg.get("parent_run"),
            "num_train": num_train,
            "num_val": num_val,
            "trainable_params": trainable_params,
            "total_params": total_params,
            "model_config": cfg["model"],
            "optimizer_config": opt_cfg,
            "augmentation_config": aug_cfg,
            "effective_config_path": str(config_path),
            "best_weights_path": str(best_weights),
            "best_weights_sha256": weights_sha256,
        },
        metrics={**record.get("metrics", {}), "best_val_detailed": val_detailed},
    )
    print(
        f"Finished {run_id}: status={record['status']}, trainable={trainable_params:,}/{total_params:,}, "
        f"VAL acc={val_detailed['accuracy']:.4f}, macro_f1={val_detailed['macro_f1']:.4f}"
    )
    print(f"Best weights: {best_weights}\nSHA-256: {weights_sha256}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    cfg = resolve_config(args, parser)
    tf.keras.utils.set_random_seed(int(cfg["seed"]))
    if args.eval_test_once:
        run_final_eval(cfg, force=args.force_eval)
    else:
        run_training(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
    