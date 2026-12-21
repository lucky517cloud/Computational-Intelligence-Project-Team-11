"""Train and evaluate classifiers with 10% real + synthetic data (Milestone 2 Step 5, Table 2.5).

Re-uses any winning classifier's saved effective config (`effnet_t08_lr3e-3_nose`,
`resnet_t02_lr1e-3`, or `vit_t04_patch4`) UNCHANGED and trains on `labelled10pct_indices.csv`
mixed with Member 1's class-conditional synthetic `.npz` images.

Examples
--------
10% real-only baseline (mix_ratio=0.0):
    python -m src.experiments.run_augmentation \
      --from-run effnet_t08_lr3e-3_nose --run-id aug_effnet_real10_s42 \
      --mix-ratio 0.0 --seed 42 --npz-path /path/to/subset_64.npz \
      --splits-dir /path/to/CI-images --checkpoint-root /path/to/checkpoints/m2_aug

10% real + 1:1 VAE-GAN synthetic images:
    python -m src.experiments.run_augmentation \
      --from-run effnet_t08_lr3e-3_nose --run-id aug_effnet_vaegan_r1_s42 \
      --synthetic-npz /path/to/vaegan_synth.npz --source-tag vaegan --mix-ratio 1.0 --seed 42 \
      --npz-path /path/to/subset_64.npz --splits-dir /path/to/CI-images \
      --checkpoint-root /path/to/checkpoints/m2_aug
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

from src.data.classifier_data import load_split_arrays
from src.data.synthetic_mix import make_mixed_tf_datasets
from src.data.transforms import make_classifier_train_batch_transform
from src.experiments.run_resnet_trials import _metrics, _step_functions
from src.models.classifiers.efficient_cnn import build_efficient_cnn
from src.models.classifiers.resnet import build_resnet_classifier
from src.models.classifiers.vit import build_vit_classifier
from src.training.optimizers import build_optimizer_from_config
from src.training.run_record import load_run_record, utc_timestamp, write_json
from src.training.trainer import Trainer, TrainerConfig

DEFAULT_RUNS_DIR = "results/runs"

EFFNET_KEYS = (
    "input_shape", "num_classes", "width_mult", "stem_filters", "stage_specs",
    "se_ratio", "dropout_rate", "drop_connect_rate", "weight_decay",
)
RESNET_KEYS = ("input_shape", "num_classes", "base_filters", "blocks_per_stage", "weight_decay")
VIT_KEYS = (
    "input_shape", "num_classes", "patch_size", "embed_dim", "depth", "num_heads",
    "mlp_ratio", "dropout_rate", "attention_dropout_rate",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_classifier_from_config(cfg: dict[str, Any]) -> tuple[Any, int, int]:
    """Instantiate Efficient CNN, ResNet, or ViT from its saved effective trial config."""
    model_cfg = cfg["model"]
    name = str(cfg.get("model_name", "classifier"))
    run_id_hint = f"{cfg.get('parent_run', '')} {name}".lower()

    if "effnet" in run_id_hint or "efficient" in run_id_hint or "stage_specs" in model_cfg:
        opts = {k: model_cfg[k] for k in EFFNET_KEYS if k in model_cfg}
        if "input_shape" in opts:
            opts["input_shape"] = tuple(opts["input_shape"])
        if "stage_specs" in opts:
            opts["stage_specs"] = [tuple(spec) for spec in opts["stage_specs"]]
        model = build_efficient_cnn(name=name, **opts)
    elif "vit" in run_id_hint or "patch_size" in model_cfg:
        opts = {k: model_cfg[k] for k in VIT_KEYS if k in model_cfg}
        if "input_shape" in opts:
            opts["input_shape"] = tuple(opts["input_shape"])
        model = build_vit_classifier(name=name, **opts)
    elif "resnet" in run_id_hint or "blocks_per_stage" in model_cfg:
        opts = {k: model_cfg[k] for k in RESNET_KEYS if k in model_cfg}
        if "input_shape" in opts:
            opts["input_shape"] = tuple(opts["input_shape"])
        if "blocks_per_stage" in opts:
            opts["blocks_per_stage"] = tuple(opts["blocks_per_stage"])
        model = build_resnet_classifier(name=name, **opts)
    else:
        raise ValueError(f"Could not infer classifier architecture from config for {run_id_hint!r}.")

    trainable = int(sum(int(np.prod(tuple(v.shape))) for v in model.trainable_variables))
    total = int(model.count_params())
    return model, trainable, total


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train/evaluate M2 Step 5 synthetic augmentation runs (Table 2.5).")
    p.add_argument("--from-run", default=None, help="Winning classifier run_id whose saved config is reused.")
    p.add_argument("--run-id", required=True, help="Unique run ID for this augmentation experiment.")
    p.add_argument("--synthetic-npz", default=None, help="Path to Member 1's class-conditional synthetic .npz.")
    p.add_argument("--source-tag", default="real10pct", help="Generator label (e.g., real10pct, vaegan, ddpm).")
    p.add_argument("--mix-ratio", type=float, default=1.0, help="Synthetic-to-real ratio per class (0.0 = real only).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--npz-path", default=None)
    p.add_argument("--splits-dir", default=None)
    p.add_argument("--checkpoint-root", default=None)
    p.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--eval-test-once", action="store_true")
    p.add_argument("--force-eval", action="store_true")
    return p


def resolve_config(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict[str, Any]:
    runs_dir = Path(args.runs_dir)
    saved_self = runs_dir / f"{args.run_id}_config.yaml"

    if args.eval_test_once or args.resume:
        if not saved_self.exists():
            parser.error(f"Saved config not found at {saved_self}")
        with saved_self.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    else:
        if not args.from_run:
            parser.error("--from-run is required when starting a new augmentation run.")
        parent_cfg_path = runs_dir / f"{args.from_run}_config.yaml"
        if not parent_cfg_path.exists():
            parser.error(f"Parent run config not found at {parent_cfg_path}")
        with parent_cfg_path.open("r", encoding="utf-8") as f:
            cfg = deepcopy(yaml.safe_load(f))
        cfg["run_id"] = args.run_id
        cfg["parent_run"] = args.from_run
        cfg["member"] = "member4"
        cfg["study"] = "synthetic_augmentation"
        cfg["task"] = "m2_step5_synthetic_augmentation"
        cfg["table_id"] = "2.5"
        cfg["seed"] = int(args.seed)
        cfg["augmentation_mix"] = {
            "source_tag": str(args.source_tag),
            "synthetic_npz": str(args.synthetic_npz) if args.synthetic_npz else None,
            "mix_ratio": float(args.mix_ratio) if args.synthetic_npz else 0.0,
        }

    if args.npz_path:
        cfg["data"]["npz_path"] = args.npz_path
    if args.splits_dir:
        sdir = Path(args.splits_dir)
        cfg["data"]["train_csv"] = str(sdir / "train_indices.csv")
        cfg["data"]["val_csv"] = str(sdir / "val_indices.csv")
        cfg["data"]["test_csv"] = str(sdir / "test_indices.csv")
        cfg["data"]["label_efficiency_csv"] = str(sdir / "labelled10pct_indices.csv")
    if args.checkpoint_root:
        cfg["output"]["checkpoint_root"] = args.checkpoint_root
    cfg["output"]["runs_dir"] = str(runs_dir)
    return cfg


def run_final_eval(cfg: dict[str, Any], *, force: bool) -> None:
    run_id = cfg["run_id"]
    runs_dir = Path(cfg["output"]["runs_dir"])
    ckpt_dir = Path(cfg["output"]["checkpoint_root"]) / run_id
    out_path = runs_dir / f"{run_id}_final_eval.json"
    if out_path.exists() and not force:
        raise FileExistsError(f"{out_path} already exists; pass --force-eval only after an interrupted eval.")

    weights_path = ckpt_dir / f"{run_id}_best.weights.h5"
    if not weights_path.exists():
        raise FileNotFoundError(f"Best weights not found: {weights_path}")
    weights_sha256 = _sha256(weights_path)

    record_path = runs_dir / f"{run_id}.json"
    if record_path.exists():
        recorded = (
            load_run_record(record_path, validate=False)
            .get("experiment_metadata", {})
            .get("best_weights_sha256")
        )
        if recorded and recorded != weights_sha256:
            raise RuntimeError(f"Weights hash {weights_sha256} != recorded hash {recorded}.")

    model, trainable_params, total_params = build_classifier_from_config(cfg)
    model.load_weights(str(weights_path))

    data_cfg = cfg["data"]
    bs = int(data_cfg["batch_size"])
    x_val, y_val = load_split_arrays(data_cfg["npz_path"], data_cfg["val_csv"], allow_test=False)
    x_test, y_test = load_split_arrays(data_cfg["npz_path"], data_cfg["test_csv"], allow_test=True)
    val_eval = _metrics(model, x_val, y_val, batch_size=bs)
    test_eval = _metrics(model, x_test, y_test, batch_size=bs)

    test_logits = np.concatenate([
        model(x_test[i : i + bs], training=False).numpy()
        for i in range(0, len(x_test), bs)
    ], axis=0)
    test_pred = np.argmax(test_logits, axis=1).astype(np.int32)
    np.savez(runs_dir / f"{run_id}_test_predictions.npz", y_true=y_test.astype(np.int32), y_pred=test_pred)

    payload = {
        "run_id": run_id,
        "member": cfg["member"],
        "study": cfg["study"],
        "table_id": "2.5",
        "model": cfg.get("model_name", "classifier"),
        "parent_run": cfg.get("parent_run"),
        "augmentation_mix": cfg.get("augmentation_mix", {}),
        "seed": int(cfg["seed"]),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "evaluated_at": utc_timestamp(),
        "checkpoint_path": str(weights_path),
        "checkpoint_sha256": weights_sha256,
        "val": val_eval,
        "test": test_eval,
    }
    write_json(out_path, payload)
    print(f"Saved Step 5 final VAL/TEST evaluation to {out_path}")
    print(f"VAL  acc={val_eval['accuracy']:.4f}, macro_f1={val_eval['macro_f1']:.4f}")
    print(f"TEST acc={test_eval['accuracy']:.4f}, macro_f1={test_eval['macro_f1']:.4f}")


def run_training(cfg: dict[str, Any], *, resume: bool) -> None:
    run_id = cfg["run_id"]
    seed = int(cfg["seed"])
    data_cfg, opt_cfg = cfg["data"], cfg["optimizer"]
    aug_cfg, train_cfg, out_cfg = cfg["augmentation"], cfg["training"], cfg["output"]
    mix_cfg = cfg.get("augmentation_mix", {})

    runs_dir = Path(out_cfg["runs_dir"])
    ckpt_dir = Path(out_cfg["checkpoint_root"]) / run_id
    record_path = runs_dir / f"{run_id}.json"
    if not resume and record_path.exists():
        raise FileExistsError(f"Run record {record_path} already exists; use --resume or a new --run-id.")

    model, trainable_params, total_params = build_classifier_from_config(cfg)
    runs_dir.mkdir(parents=True, exist_ok=True)
    config_path = runs_dir / f"{run_id}_config.yaml"
    with config_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    batch_size = int(data_cfg["batch_size"])
    real_10pct_csv = data_cfg.get("label_efficiency_csv", str(Path(data_cfg["train_csv"]).with_name("labelled10pct_indices.csv")))
    train_ds, val_ds, mix_meta = make_mixed_tf_datasets(
        real_npz_path=data_cfg["npz_path"],
        real_10pct_csv=real_10pct_csv,
        val_csv=data_cfg["val_csv"],
        synthetic_npz_path=mix_cfg.get("synthetic_npz"),
        mix_ratio=float(mix_cfg.get("mix_ratio", 0.0)),
        batch_size=batch_size,
        seed=seed,
    )
    steps_per_epoch = max(1, (mix_meta["num_total"] + batch_size - 1) // batch_size)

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

    train_step, eval_step = _step_functions()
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
        model_name=str(cfg.get("model_name", "classifier")),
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

    x_val, y_val = load_split_arrays(data_cfg["npz_path"], data_cfg["val_csv"], allow_test=False)
    val_detailed = _metrics(model, x_val, y_val, batch_size=batch_size)
    best_weights = ckpt_dir / f"{run_id}_best.weights.h5"
    model.save_weights(str(best_weights))
    weights_sha256 = _sha256(best_weights)

    trainer.recorder.update(
        experiment_metadata={
            "table_id": "2.5",
            "parent_run": cfg.get("parent_run"),
            "source_tag": mix_cfg.get("source_tag", "real10pct"),
            **mix_meta,
            "trainable_params": trainable_params,
            "total_params": total_params,
            "effective_config_path": str(config_path),
            "best_weights_path": str(best_weights),
            "best_weights_sha256": weights_sha256,
        },
        metrics={**record.get("metrics", {}), "best_val_detailed": val_detailed},
    )
    print(
        f"Finished {run_id} (source={mix_cfg.get('source_tag')}, ratio={mix_meta['mix_ratio']}): "
        f"status={record['status']}, VAL acc={val_detailed['accuracy']:.4f}, macro_f1={val_detailed['macro_f1']:.4f}"
    )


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
