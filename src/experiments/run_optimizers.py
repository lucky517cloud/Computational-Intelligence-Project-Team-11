"""Member 5's Milestone 2 optimiser study (README section 8.2).

The best advanced classifier (selected by VAL macro-F1, README 8.1) is
retrained with SGD (Nesterov), RMSprop, Adam, AdamW and NAdam:

* Stage 1: five learning rates per optimiser on a log scale (25 runs).
* Stage 2: two other values of one key setting (momentum, beta_2 or
  weight decay) at each optimiser's best stage-1 learning rate
  (10 runs; 35 in total).
* Stage 3: two more seeds for each optimiser's best setting
  (10 runs; 45 records, i.e. three seeds per best setting).

Selection is by VAL macro-F1 only. TEST is evaluated once, at the very
end, through the explicit ``eval-test --confirm-test-once`` command.

Examples (from the repository root)::

    python -m src.experiments.run_optimizers list --stage 1
    python -m src.experiments.run_optimizers list --stage all
    python -m src.experiments.run_optimizers select-best-classifier
    python -m src.experiments.run_optimizers collect-table-2-1 --dry-run
    python -m src.experiments.run_optimizers run --stage 1 --dry-run
    python -m src.experiments.run_optimizers run --stage 1 \\
      --npz-path /path/to/subset_64.npz --splits-dir /path/to/splits \\
      --runs-dir /path/to/persistent/runs \\
      --checkpoint-root /path/to/persistent/checkpoints --resume
    python -m src.experiments.run_optimizers collect

TensorFlow, the dataset and matplotlib are only imported by the commands
that need them, so listing the run list, selecting from run records and
generating Tables 2.1/2.2 work on a machine without a GPU or the data.

Team decision (2026-12-21): the Milestone 1 ResNet trials count as the
ResNet entry for Table 2.1, so no fresh Milestone 2 ResNet trials are
required for that table. The best-classifier decision still needs the
Member 3 ViT and Member 4 efficient-CNN trial records.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
import re
import statistics
from typing import Any, Mapping, Sequence

import yaml

DEFAULT_CONFIG = Path("configs/optimizers/sweep.yaml")
CLASSIFIERS = ("resnet", "efficient_cnn", "vit")
# Which member owns each classifier file (README section 6). Member 5 must
# not implement the other two; a missing builder is reported, not filled in.
CLASSIFIER_OWNERS = {
    "resnet": ("Member 5", "src/models/classifiers/resnet.py"),
    "efficient_cnn": ("Member 4", "src/models/classifiers/efficient_cnn.py"),
    "vit": ("Member 3", "src/models/classifiers/vit.py"),
}
TEAMMATE_BUILDER_NAMES = {
    "efficient_cnn": (
        "build_efficient_cnn_classifier",
        "build_efficient_cnn",
        "build_classifier",
    ),
    "vit": ("build_vit_classifier", "build_vit", "build_classifier"),
}
FINISHED_STATUSES = {"completed", "early_stopped"}
# A diverged/failed run is still a recorded result of the sweep (README
# 10.1); it counts as "done" for completeness but never wins a selection.
DONE_STATUSES = FINISHED_STATUSES | {"failed"}


class MissingTeammateModelError(RuntimeError):
    """A classifier owned by another member is missing or empty."""


class IncompleteSweepError(RuntimeError):
    """A later stage cannot be generated because earlier records are missing."""


class NoRunRecordsError(RuntimeError):
    """Table/figure generation was asked for but no real records exist."""


# --------------------------------------------------------------------------- config
def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Load and validate the optimiser-sweep YAML configuration."""
    with Path(path).open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Sweep config {path} must contain a YAML mapping.")
    validate_config(config)
    return config


def validate_config(config: Mapping[str, Any]) -> None:
    """Check the sweep spec matches README 8.2 (5 optimisers x 5 LRs x ...)."""
    classifier = config.get("classifier", "resnet")
    if classifier not in CLASSIFIERS:
        raise ValueError(f"classifier must be one of {CLASSIFIERS}, got {classifier!r}.")
    optimizers = config.get("optimizers")
    if not isinstance(optimizers, Mapping) or not optimizers:
        raise ValueError("Sweep config must define an 'optimizers' mapping.")
    for name, spec in optimizers.items():
        if not isinstance(spec, Mapping):
            raise ValueError(f"Optimizer {name!r} must be a mapping.")
        rates = spec.get("learning_rates") or []
        if len(rates) != 5:
            raise ValueError(
                f"Optimizer {name!r} must have exactly five learning rates "
                f"(README 8.2), got {len(rates)}."
            )
        if any(float(rate) <= 0 for rate in rates):
            raise ValueError(f"Optimizer {name!r} learning rates must be positive.")
        if list(rates) != sorted(rates) or len(set(rates)) != len(rates):
            raise ValueError(f"Optimizer {name!r} learning rates must be increasing and unique.")
        key = spec.get("key_setting") or {}
        alternatives = key.get("alternatives") or []
        if not key.get("name") or len(alternatives) != 2:
            raise ValueError(
                f"Optimizer {name!r} needs a key_setting with exactly two "
                "alternative values (README 8.2)."
            )
        if key.get("default") in alternatives:
            raise ValueError(
                f"Optimizer {name!r} key-setting alternatives must differ from the default."
            )
    extra_seeds = config.get("extra_seeds") or []
    if len(extra_seeds) != 2:
        raise ValueError("extra_seeds must contain exactly two seeds (README 8.2).")
    if int(config.get("seed", 42)) in [int(seed) for seed in extra_seeds]:
        raise ValueError("extra_seeds must differ from the main seed.")


def _number_token(value: float) -> str:
    """Compact, filesystem-safe token: 0.001 -> '1e-3', 0.95 -> '0p95'."""
    number = float(value)
    if number == 0:
        return "0"
    if 0 < abs(number) <= 0.1:
        exponent = math.floor(math.log10(abs(number)))
        mantissa = number / (10**exponent)
        mantissa_text = f"{mantissa:.2f}".rstrip("0").rstrip(".")
        return f"{mantissa_text}e{exponent}"
    return f"{number:g}".replace(".", "p").replace("-", "m")


def _optimizer_config(
    config: Mapping[str, Any],
    optimizer: str,
    learning_rate: float,
    key_name: str,
    key_value: Any,
) -> dict[str, Any]:
    spec = config["optimizers"][optimizer]
    result: dict[str, Any] = {"name": optimizer, "learning_rate": float(learning_rate)}
    result.update(deepcopy(dict(spec.get("defaults") or {})))
    result[key_name] = key_value
    schedule = config.get("schedule")
    if schedule:
        result["schedule"] = deepcopy(dict(schedule))
    return result


def _planned_run(
    config: Mapping[str, Any],
    *,
    classifier: str,
    optimizer: str,
    stage: int,
    learning_rate: float,
    seed: int,
    key_value: Any,
) -> dict[str, Any]:
    spec = config["optimizers"][optimizer]
    key_name = str(spec["key_setting"]["name"])
    key_default = spec["key_setting"]["default"]
    is_default = key_value == key_default
    run_id = f"opt_{classifier}_{optimizer}_lr{_number_token(learning_rate)}"
    if not is_default:
        run_id += f"_{key_name}-{_number_token(float(key_value))}"
    run_id += f"_s{seed}"
    return {
        "run_id": run_id,
        "stage": stage,
        "classifier": classifier,
        "optimizer": optimizer,
        "optimizer_display_name": spec.get("display_name", optimizer),
        "learning_rate": float(learning_rate),
        "key_setting_name": key_name,
        "key_setting_value": key_value,
        "key_setting_is_default": is_default,
        "seed": int(seed),
        "member": str(config.get("member", "Member 5")),
        "optimizer_config": _optimizer_config(
            config, optimizer, learning_rate, key_name, key_value
        ),
    }


def stage1_runs(
    config: Mapping[str, Any], classifier: str | None = None
) -> list[dict[str, Any]]:
    """The 25 stage-1 learning-rate runs, in config order."""
    chosen = classifier or str(config.get("classifier", "resnet"))
    if chosen not in CLASSIFIERS:
        raise ValueError(f"classifier must be one of {CLASSIFIERS}, got {chosen!r}.")
    runs = []
    for optimizer, spec in config["optimizers"].items():
        for rate in spec["learning_rates"]:
            runs.append(
                _planned_run(
                    config,
                    classifier=chosen,
                    optimizer=str(optimizer),
                    stage=1,
                    learning_rate=float(rate),
                    seed=int(config.get("seed", 42)),
                    key_value=spec["key_setting"]["default"],
                )
            )
    return runs


# --------------------------------------------------------------------------- records
def load_run_records(runs_dir: str | Path) -> list[dict[str, Any]]:
    """Load every JSON run record in a directory (missing dir -> empty)."""
    directory = Path(runs_dir)
    if not directory.is_dir():
        return []
    records = []
    for path in sorted(directory.glob("*.json")):
        try:
            with path.open("r", encoding="utf-8") as stream:
                record = json.load(stream)
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(record, dict) and record.get("run_id"):
            record["_record_path"] = str(path)
            records.append(record)
    return records


def record_id(record: Mapping[str, Any]) -> str | None:
    """Run identifier across the project's record shapes.

    Framework records use ``run_id``; probe records use ``run_name`` and
    pretrained-reference records use ``run``.
    """
    for field in ("run_id", "run_name", "run"):
        value = record.get(field)
        if value:
            return str(value)
    return None


def load_all_run_records(runs_dir: str | Path) -> list[dict[str, Any]]:
    """Load every JSON record, including probe/reference record shapes.

    ``load_run_records`` stays strict (``run_id`` only) for the sweep;
    Table 2.1 also needs the Milestone 1 probe and pretrained-reference
    records, which use different identifier/metric fields.
    """
    directory = Path(runs_dir)
    if not directory.is_dir():
        return []
    records = []
    for path in sorted(directory.glob("*.json")):
        try:
            with path.open("r", encoding="utf-8") as stream:
                record = json.load(stream)
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(record, dict) and record_id(record):
            record["_record_path"] = str(path)
            records.append(record)
    return records


def optimizer_metadata(record: Mapping[str, Any]) -> dict[str, Any]:
    """Optimiser-study metadata stored in a record, with run-ID fallback."""
    metadata = record.get("experiment_metadata") or {}
    study = metadata.get("optimizer_study") if isinstance(metadata, Mapping) else None
    if isinstance(study, Mapping) and study.get("optimizer"):
        return dict(study)
    match = re.match(
        r"opt_(resnet|efficient_cnn|vit)_(sgd|rmsprop|adamw|adam|nadam)_lr([0-9.]+e-?\d+)",
        str(record.get("run_id", "")),
    )
    if match:
        return {
            "classifier": match.group(1),
            "optimizer": match.group(2),
            "learning_rate": float(match.group(3)),
            "stage": None,
        }
    return {}


def is_optimizer_record(record: Mapping[str, Any], classifier: str | None = None) -> bool:
    metadata = optimizer_metadata(record)
    if not metadata:
        return False
    if metadata.get("smoke"):
        return False
    if classifier is not None and metadata.get("classifier") != classifier:
        return False
    return True


def record_val_macro_f1(record: Mapping[str, Any]) -> float | None:
    metrics = record.get("metrics") or {}
    if isinstance(metrics, Mapping):
        detailed = metrics.get("best_val_detailed") or {}
        if isinstance(detailed, Mapping) and detailed.get("macro_f1") is not None:
            return float(detailed["macro_f1"])
        best = metrics.get("best_validation") or {}
        if isinstance(best, Mapping):
            for key in ("val_macro_f1", "macro_f1"):
                if best.get(key) is not None:
                    return float(best[key])
    # Probe records: metrics_val; pretrained reference: top-level fields.
    metrics_val = record.get("metrics_val") or {}
    if isinstance(metrics_val, Mapping) and metrics_val.get("macro_f1") is not None:
        return float(metrics_val["macro_f1"])
    if record.get("val_macro_f1") is not None:
        return float(record["val_macro_f1"])
    return None


def record_val_accuracy(record: Mapping[str, Any]) -> float | None:
    metrics = record.get("metrics") or {}
    if isinstance(metrics, Mapping):
        detailed = metrics.get("best_val_detailed") or {}
        if isinstance(detailed, Mapping) and detailed.get("accuracy") is not None:
            return float(detailed["accuracy"])
        best = metrics.get("best_validation") or {}
        if isinstance(best, Mapping) and best.get("val_accuracy") is not None:
            return float(best["val_accuracy"])
    metrics_val = record.get("metrics_val") or {}
    if isinstance(metrics_val, Mapping) and metrics_val.get("accuracy") is not None:
        return float(metrics_val["accuracy"])
    if record.get("val_accuracy") is not None:
        return float(record["val_accuracy"])
    return None


def _records_by_run_id(records: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    return {str(record["run_id"]): record for record in records if record.get("run_id")}


def _require_stage_complete(
    planned: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
    *,
    stage_label: str,
) -> dict[str, Mapping[str, Any]]:
    by_id = _records_by_run_id(records)
    missing, unfinished = [], []
    for run in planned:
        record = by_id.get(str(run["run_id"]))
        if record is None:
            missing.append(str(run["run_id"]))
        elif record.get("status") not in DONE_STATUSES:
            unfinished.append(f"{run['run_id']} ({record.get('status')})")
    if missing or unfinished:
        parts = [f"{stage_label} is not complete, so the next stage cannot be generated yet."]
        if missing:
            parts.append(f"Missing run records ({len(missing)}): " + ", ".join(missing))
        if unfinished:
            parts.append("Unfinished runs: " + ", ".join(unfinished))
        raise IncompleteSweepError("\n".join(parts))
    return by_id


def _best_finished(
    candidates: Sequence[Mapping[str, Any]],
    records_by_id: Mapping[str, Mapping[str, Any]],
    *,
    what: str,
) -> dict[str, Any]:
    """Best planned run by VAL macro-F1 among finished records."""
    scored = []
    for run in candidates:
        record = records_by_id.get(str(run["run_id"]))
        if record is None or record.get("status") not in FINISHED_STATUSES:
            continue
        score = record_val_macro_f1(record)
        if score is not None:
            scored.append((score, run))
    if not scored:
        raise IncompleteSweepError(
            f"No finished run with a VAL macro-F1 for {what}; "
            "check the run records (failed runs cannot be selected)."
        )
    scored.sort(key=lambda item: item[0], reverse=True)
    best = dict(scored[0][1])
    best["val_macro_f1"] = scored[0][0]
    return best


def best_stage1_per_optimizer(
    config: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    classifier: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Best learning rate per optimiser from complete stage-1 records."""
    planned = stage1_runs(config, classifier)
    by_id = _require_stage_complete(planned, records, stage_label="Stage 1 (25 LR runs)")
    result = {}
    for optimizer in config["optimizers"]:
        candidates = [run for run in planned if run["optimizer"] == optimizer]
        result[str(optimizer)] = _best_finished(
            candidates, by_id, what=f"optimiser {optimizer!r} stage 1"
        )
    return result


def stage2_runs(
    config: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    classifier: str | None = None,
) -> list[dict[str, Any]]:
    """The 10 stage-2 key-setting runs, from stage-1 best learning rates."""
    chosen = classifier or str(config.get("classifier", "resnet"))
    best = best_stage1_per_optimizer(config, records, chosen)
    runs = []
    for optimizer, spec in config["optimizers"].items():
        for value in spec["key_setting"]["alternatives"]:
            runs.append(
                _planned_run(
                    config,
                    classifier=chosen,
                    optimizer=str(optimizer),
                    stage=2,
                    learning_rate=float(best[str(optimizer)]["learning_rate"]),
                    seed=int(config.get("seed", 42)),
                    key_value=value,
                )
            )
    return runs


def best_setting_per_optimizer(
    config: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    classifier: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Best of the 7 settings per optimiser (stage 1 + stage 2, seed 42)."""
    chosen = classifier or str(config.get("classifier", "resnet"))
    stage1 = stage1_runs(config, chosen)
    stage2 = stage2_runs(config, records, chosen)
    by_id = _require_stage_complete(
        [*stage1, *stage2], records, stage_label="Stages 1+2 (35 runs)"
    )
    result = {}
    for optimizer in config["optimizers"]:
        candidates = [
            run for run in [*stage1, *stage2] if run["optimizer"] == optimizer
        ]
        result[str(optimizer)] = _best_finished(
            candidates, by_id, what=f"optimiser {optimizer!r} best setting"
        )
    return result


def stage3_runs(
    config: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    classifier: str | None = None,
) -> list[dict[str, Any]]:
    """The 10 extra-seed runs for each optimiser's best setting."""
    chosen = classifier or str(config.get("classifier", "resnet"))
    best = best_setting_per_optimizer(config, records, chosen)
    runs = []
    for optimizer in config["optimizers"]:
        setting = best[str(optimizer)]
        for seed in config["extra_seeds"]:
            runs.append(
                _planned_run(
                    config,
                    classifier=chosen,
                    optimizer=str(optimizer),
                    stage=3,
                    learning_rate=float(setting["learning_rate"]),
                    seed=int(seed),
                    key_value=setting["key_setting_value"],
                )
            )
    return runs


def planned_runs_for_stage(
    config: Mapping[str, Any],
    stage: int,
    records: Sequence[Mapping[str, Any]],
    classifier: str | None = None,
) -> list[dict[str, Any]]:
    if stage == 1:
        return stage1_runs(config, classifier)
    if stage == 2:
        return stage2_runs(config, records, classifier)
    if stage == 3:
        return stage3_runs(config, records, classifier)
    raise ValueError("stage must be 1, 2 or 3.")


def select_overall_winner(
    config: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    classifier: str | None = None,
) -> dict[str, Any]:
    """Winning optimiser/setting by three-seed mean VAL macro-F1.

    Requires all 45 records. The representative run for the one TEST
    evaluation is the winning setting's original seed-42 run, so the
    luckiest seed is never picked for TEST.
    """
    chosen = classifier or str(config.get("classifier", "resnet"))
    best = best_setting_per_optimizer(config, records, chosen)
    stage3 = stage3_runs(config, records, chosen)
    by_id = _require_stage_complete(stage3, records, stage_label="Stage 3 (extra seeds)")
    summaries = []
    for optimizer, setting in best.items():
        seed_runs = [setting] + [
            run for run in stage3 if run["optimizer"] == optimizer
        ]
        scores = []
        for run in seed_runs:
            record = by_id[str(run["run_id"])]
            score = record_val_macro_f1(record)
            if record.get("status") not in FINISHED_STATUSES or score is None:
                raise IncompleteSweepError(
                    f"Run {run['run_id']} has no finished VAL macro-F1, so the "
                    "three-seed comparison is not complete."
                )
            scores.append(score)
        summaries.append(
            {
                "optimizer": optimizer,
                "classifier": chosen,
                "learning_rate": float(setting["learning_rate"]),
                "key_setting_name": setting["key_setting_name"],
                "key_setting_value": setting["key_setting_value"],
                "representative_run_id": setting["run_id"],
                "seed_run_ids": [run["run_id"] for run in seed_runs],
                "val_macro_f1_by_seed": scores,
                "val_macro_f1_mean": statistics.fmean(scores),
                "val_macro_f1_sd": statistics.stdev(scores) if len(scores) > 1 else 0.0,
            }
        )
    summaries.sort(key=lambda item: item["val_macro_f1_mean"], reverse=True)
    return {"winner": summaries[0], "per_optimizer": summaries}


# --------------------------------------------------------------------------- best classifier
def _record_classifier(record: Mapping[str, Any]) -> str | None:
    metadata = record.get("experiment_metadata") or {}
    if isinstance(metadata, Mapping) and metadata.get("classifier") in CLASSIFIERS:
        return str(metadata["classifier"])
    text = " ".join(
        str(record.get(field, ""))
        for field in ("task", "model", "model_name", "run_id", "run_name", "run")
    ).lower()
    # Member 4's trials use effnet_* run IDs and model_name
    # "efficient_cnn" (verified on Milestone2, 2026-12-21).
    if "efficient" in text or "mobilenet" in text or "effnet" in text:
        return "efficient_cnn"
    if "vit" in text or "vision_transformer" in text or "vision transformer" in text:
        return "vit"
    if "resnet" in text:
        return "resnet"
    return None


def _is_m2_classifier_record(record: Mapping[str, Any]) -> bool:
    """True for Milestone 2 advanced-classifier trials (Table 2.1)."""
    if str(record.get("table_id")) == "2.1":
        return True
    study = str(record.get("study", "")).lower()
    return study in {"advanced_classifiers", "advanced_classifier", "m2_classifiers"}


def _is_m1_resnet_record(record: Mapping[str, Any]) -> bool:
    """True for Member 5's Milestone 1 ResNet trials (Table 1.3).

    Team decision (2026-12-21): these trials count as the ResNet entry
    for Table 2.1. The pretrained ResNet50 reference records are a
    different model and must never be mistaken for this entry, so the
    task/model/study must match the M1 ResNet trials exactly.
    """
    if _is_m2_classifier_record(record) or is_optimizer_record(record):
        return False
    study = str(record.get("study", "")).lower()
    task = str(record.get("task", "")).lower()
    model = str(record.get("model", "")).lower()
    return (
        study == "m1_classifiers"
        and task == "resnet_classifier"
        and "resnet" in model
        and "pretrained" not in model
    )


def _record_learning_rate(record: Mapping[str, Any]) -> float | None:
    """Initial learning rate from trial changes or the optimiser record."""
    metadata = record.get("experiment_metadata") or {}
    if isinstance(metadata, Mapping):
        changes = metadata.get("trial_changes") or {}
        if isinstance(changes, Mapping) and changes.get("optimizer.learning_rate") is not None:
            return float(changes["optimizer.learning_rate"])
    optimizer = record.get("optimizer") or {}
    if isinstance(optimizer, Mapping):
        rate = optimizer.get("learning_rate")
        if isinstance(rate, Mapping):
            config = rate.get("config") or {}
            if isinstance(config, Mapping) and config.get("initial_learning_rate") is not None:
                return float(config["initial_learning_rate"])
        elif rate is not None:
            return float(rate)
    return None


def classifier_model_status(repo_root: str | Path = ".") -> dict[str, dict[str, Any]]:
    """Whether each classifier's model file exists and is non-empty."""
    root = Path(repo_root)
    status = {}
    for classifier, (owner, relative) in CLASSIFIER_OWNERS.items():
        path = root / relative
        status[classifier] = {
            "owner": owner,
            "path": relative,
            "exists": path.is_file(),
            "bytes": path.stat().st_size if path.is_file() else 0,
        }
    return status


def _finished_trials(
    records: Sequence[Mapping[str, Any]], predicate: Any
) -> list[Mapping[str, Any]]:
    return [
        record
        for record in records
        if predicate(record)
        and record.get("status") in FINISHED_STATUSES
        and record_val_macro_f1(record) is not None
    ]


def _best_record(
    trials: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    return max(
        trials, key=lambda record: record_val_macro_f1(record) or -1.0, default=None
    )


def select_best_classifier(
    records: Sequence[Mapping[str, Any]],
    *,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    """Report the section 8.1 decision state from run records.

    Team decision (2026-12-21): Member 5's Milestone 1 ResNet trials
    count as the ResNet entry for Table 2.1, so ResNet needs no fresh
    Milestone 2 trials. If fresh M2 ResNet trials ever exist they
    supersede the reused M1 entry. ViT (Member 3) and efficient CNN
    (Member 4) still need finished M2 trial records; until then the
    decision is NOT DECIDED and ResNet is only the entry to beat.
    """
    model_status = classifier_model_status(repo_root)
    per_classifier: dict[str, dict[str, Any]] = {}
    for classifier in CLASSIFIERS:
        m2_trials = _finished_trials(
            records,
            lambda record, name=classifier: _is_m2_classifier_record(record)
            and _record_classifier(record) == name,
        )
        m1_trials = (
            _finished_trials(records, _is_m1_resnet_record)
            if classifier == "resnet"
            else []
        )
        # Fresh M2 ResNet trials would supersede the reused M1 entry.
        if classifier == "resnet" and m2_trials:
            entry_trials, source = m2_trials, "milestone_2_trials"
        elif classifier == "resnet" and m1_trials:
            entry_trials, source = m1_trials, "milestone_1_trials_reused"
        elif m2_trials:
            entry_trials, source = m2_trials, "milestone_2_trials"
        else:
            entry_trials, source = [], "missing"
        best = _best_record(entry_trials)
        per_classifier[classifier] = {
            "owner": CLASSIFIER_OWNERS[classifier][0],
            "model_file": model_status[classifier],
            "finished_trials": len(entry_trials),
            "finished_m2_trials": len(m2_trials),
            "finished_m1_trials_reused": len(m1_trials) if source == "milestone_1_trials_reused" else 0,
            "entry_source": source,
            "best_run_id": record_id(best) if best else None,
            "best_val_macro_f1": record_val_macro_f1(best) if best else None,
            "best_val_accuracy": record_val_accuracy(best) if best else None,
            "best_learning_rate": _record_learning_rate(best) if best else None,
        }
    m1_best = _best_record(_finished_trials(records, _is_m1_resnet_record))

    missing = []
    for classifier in CLASSIFIERS:
        owner, relative = CLASSIFIER_OWNERS[classifier]
        info = per_classifier[classifier]
        if classifier != "resnet" and info["model_file"]["bytes"] == 0:
            missing.append(
                f"{owner}: {relative} is empty/missing - the {classifier} "
                "implementation is needed (Member 5 must not write it)."
            )
        if info["finished_trials"] == 0:
            if classifier == "resnet":
                missing.append(
                    f"{owner}: no finished ResNet trial records found "
                    "(Milestone 1 trials count for Table 2.1 per the "
                    "2026-12-21 team decision)."
                )
            else:
                missing.append(
                    f"{owner}: no finished Milestone 2 {classifier} trial run "
                    "records (Table 2.1 / study 'advanced_classifiers') yet."
                )
    complete = all(
        per_classifier[name]["finished_trials"] > 0 for name in CLASSIFIERS
    )
    best_classifier = None
    if complete:
        best_classifier = max(
            CLASSIFIERS,
            key=lambda name: per_classifier[name]["best_val_macro_f1"] or -1.0,
        )
    # Current entry to beat: best finished advanced-classifier entry so
    # far (ResNet from reused M1 trials today). Never the decision
    # while any classifier is still missing.
    entered = [
        name for name in CLASSIFIERS if per_classifier[name]["finished_trials"] > 0
    ]
    entry_to_beat = (
        max(entered, key=lambda name: per_classifier[name]["best_val_macro_f1"] or -1.0)
        if entered
        else None
    )
    return {
        "complete": complete,
        "best_classifier": best_classifier,
        "entry_to_beat": entry_to_beat,
        "per_classifier": per_classifier,
        "missing": missing,
        "m1_resnet_entry": {
            "best_run_id": record_id(m1_best) if m1_best else None,
            "best_val_macro_f1": record_val_macro_f1(m1_best) if m1_best else None,
            "best_val_accuracy": record_val_accuracy(m1_best) if m1_best else None,
            "best_learning_rate": _record_learning_rate(m1_best) if m1_best else None,
            "note": (
                "Milestone 1 ResNet trials count as the ResNet entry for "
                "Table 2.1 (team decision, 2026-12-21); no fresh M2 "
                "ResNet trials are required for that table."
            ),
        },
        # Backwards-compatible alias for the pre-decision field name.
        "m1_resnet_reference": {
            "best_run_id": record_id(m1_best) if m1_best else None,
            "best_val_macro_f1": record_val_macro_f1(m1_best) if m1_best else None,
            "note": (
                "Milestone 1 ResNet trials count as the ResNet entry for "
                "Table 2.1 (team decision, 2026-12-21)."
            ),
        },
    }


def format_best_classifier_report(report: Mapping[str, Any]) -> str:
    lines = ["Advanced-classifier selection (README 8.1, VAL macro-F1 only):"]
    for classifier in CLASSIFIERS:
        info = report["per_classifier"][classifier]
        score = info["best_val_macro_f1"]
        score_text = f"{score:.4f}" if score is not None else "-"
        lines.append(
            f"  {classifier:<14} owner={info['owner']} "
            f"model_file_bytes={info['model_file']['bytes']} "
            f"finished_trials={info['finished_trials']} "
            f"(m2={info['finished_m2_trials']}, "
            f"m1_reused={info['finished_m1_trials_reused']}) "
            f"source={info['entry_source']} "
            f"best_run={info['best_run_id'] or '-'} best_val_macro_f1={score_text}"
        )
    entry = report["m1_resnet_entry"]
    if entry["best_run_id"]:
        rate = entry["best_learning_rate"]
        rate_text = f" lr={rate:g}" if rate is not None else ""
        lines.append(
            "  ResNet entry for Table 2.1 (Milestone 1 trials reused per "
            f"team decision 2026-12-21): {entry['best_run_id']}{rate_text} "
            f"VAL macro-F1={entry['best_val_macro_f1']:.4f}."
        )
    if report["complete"]:
        lines.append(f"Best classifier: {report['best_classifier']}")
    else:
        lines.append("Best classifier: NOT DECIDED YET. Still needed:")
        lines.extend(f"  - {item}" for item in report["missing"])
    return "\n".join(lines)


# --------------------------------------------------------------------------- table + figure
TABLE_COLUMNS = (
    "run_id",
    "stage",
    "classifier",
    "optimizer",
    "learning_rate",
    "key_setting",
    "key_value",
    "seed",
    "status",
    "val_accuracy",
    "val_macro_f1",
    "best_step",
    "steps_completed",
    "training_seconds",
    "trainable_params",
    "total_params",
    "member",
    "best_setting_for_optimizer",
    "three_seed_val_macro_f1_mean",
    "three_seed_val_macro_f1_sd",
    "three_seed_n",
)


def _setting_key(metadata: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        metadata.get("classifier"),
        metadata.get("optimizer"),
        metadata.get("learning_rate"),
        metadata.get("key_setting_name"),
        metadata.get("key_setting_value"),
    )


def table_rows(
    config: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    classifier: str | None = None,
) -> list[dict[str, Any]]:
    """Table 2.2 rows generated from real optimiser run records only."""
    chosen = classifier or str(config.get("classifier", "resnet"))
    optimiser_records = [
        record for record in records if is_optimizer_record(record, chosen)
    ]
    if not optimiser_records:
        raise NoRunRecordsError(
            f"No optimiser run records for classifier {chosen!r} were found. "
            "Table 2.2 is generated from real run records only, so nothing "
            "was written. Run stage 1 first (or pass the --runs-dir that "
            "holds the sweep records)."
        )
    # Best setting per optimiser, only when stages 1+2 are complete.
    best_settings: set[tuple[Any, ...]] = set()
    try:
        for setting in best_setting_per_optimizer(config, records, chosen).values():
            best_settings.add(
                (
                    chosen,
                    setting["optimizer"],
                    setting["learning_rate"],
                    setting["key_setting_name"],
                    setting["key_setting_value"],
                )
            )
    except IncompleteSweepError:
        best_settings = set()
    # Three-seed summaries for settings that have extra-seed records.
    scores_by_setting: dict[tuple[Any, ...], list[float]] = {}
    for record in optimiser_records:
        score = record_val_macro_f1(record)
        if record.get("status") in FINISHED_STATUSES and score is not None:
            scores_by_setting.setdefault(_setting_key(optimizer_metadata(record)), []).append(score)

    def sort_key(record: Mapping[str, Any]) -> tuple[Any, ...]:
        metadata = optimizer_metadata(record)
        known = list(config["optimizers"])
        optimizer_order = (
            known.index(metadata["optimizer"])
            if metadata.get("optimizer") in known
            else len(known)
        )
        return (
            optimizer_order,
            int(metadata.get("stage") or 99),
            float(metadata.get("learning_rate") or 0.0),
            int(record.get("seed") or 0),
            str(record.get("run_id")),
        )

    rows = []
    for record in sorted(optimiser_records, key=sort_key):
        metadata = optimizer_metadata(record)
        training = record.get("training") or {}
        experiment = record.get("experiment_metadata") or {}
        setting = _setting_key(metadata)
        scores = scores_by_setting.get(setting, [])
        is_best = setting in best_settings
        rows.append(
            {
                "run_id": record.get("run_id"),
                "stage": metadata.get("stage"),
                "classifier": metadata.get("classifier"),
                "optimizer": metadata.get("optimizer"),
                "learning_rate": metadata.get("learning_rate"),
                "key_setting": metadata.get("key_setting_name"),
                "key_value": metadata.get("key_setting_value"),
                "seed": record.get("seed"),
                "status": record.get("status"),
                "val_accuracy": record_val_accuracy(record),
                "val_macro_f1": record_val_macro_f1(record),
                "best_step": training.get("best_step"),
                "steps_completed": training.get("steps_completed"),
                "training_seconds": record.get("cumulative_training_seconds"),
                "trainable_params": experiment.get("trainable_params"),
                "total_params": experiment.get("total_params"),
                "member": record.get("member"),
                "best_setting_for_optimizer": is_best,
                "three_seed_val_macro_f1_mean": (
                    statistics.fmean(scores) if is_best and len(scores) == 3 else None
                ),
                "three_seed_val_macro_f1_sd": (
                    statistics.stdev(scores) if is_best and len(scores) == 3 else None
                ),
                "three_seed_n": len(scores) if is_best else None,
            }
        )
    return rows


def _format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4f}" if abs(value) < 10 else f"{value:.1f}"
    return str(value)


def write_table_2_2(
    config: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    tables_dir: str | Path,
    classifier: str | None = None,
) -> tuple[Path, Path]:
    """Write Table 2.2 as CSV + Markdown from run records (never by hand)."""
    rows = table_rows(config, records, classifier)
    directory = Path(tables_dir)
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / "table_2_2_optimisers.csv"
    md_path = directory / "table_2_2_optimisers.md"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(TABLE_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {column: ("" if row[column] is None else row[column]) for column in TABLE_COLUMNS}
            )
    chosen = classifier or str(config.get("classifier", "resnet"))
    md_columns = (
        "run_id", "stage", "optimizer", "learning_rate", "key_setting",
        "key_value", "seed", "status", "val_accuracy", "val_macro_f1",
        "training_seconds", "best_setting_for_optimizer",
        "three_seed_val_macro_f1_mean", "three_seed_val_macro_f1_sd",
    )
    lines = [
        f"# Table 2.2 - Optimisers on the best classifier ({chosen})",
        "",
        "Generated by `python -m src.experiments.run_optimizers collect` from "
        "the JSON run records in `results/runs/`. Selection metric: VAL "
        "macro-F1. Do not edit by hand.",
        "",
        "| " + " | ".join(md_columns) + " |",
        "|" + "---|" * len(md_columns),
    ]
    for row in rows:
        lines.append(
            "| " + " | ".join(_format_cell(row[column]) for column in md_columns) + " |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


# --------------------------------------------------------------------------- table 2.1
TABLE_2_1_COLUMNS = (
    "section",
    "model",
    "owner",
    "status",
    "selected_run",
    "trials",
    "val_accuracy",
    "val_macro_f1",
    "trainable_params",
    "total_params",
    "training_seconds",
    "source",
    "notes",
)


def _record_params(record: Mapping[str, Any]) -> tuple[Any, Any]:
    metadata = record.get("experiment_metadata") or {}
    trainable = total = None
    if isinstance(metadata, Mapping):
        trainable = metadata.get("trainable_params")
        total = metadata.get("total_params")
    training = record.get("training") or {}
    if trainable is None and isinstance(training, Mapping):
        trainable = training.get("parameter_count")
    if trainable is None:
        trainable = record.get("parameters")
    if total is None:
        total = record.get("parameters", trainable)
    return trainable, total


def _record_training_seconds(record: Mapping[str, Any]) -> float | None:
    for field in ("cumulative_training_seconds", "training_time_sec", "train_time_s"):
        if record.get(field) is not None:
            return float(record[field])
    training = record.get("training") or {}
    if isinstance(training, Mapping) and training.get("run_duration_seconds") is not None:
        return float(training["run_duration_seconds"])
    return None


def _is_label_efficiency_record(record: Mapping[str, Any]) -> bool:
    """10%-label runs belong to Table 1.4, not the Table 2.1 comparison."""
    if "10pct" in str(record_id(record) or ""):
        return True
    if "10pct" in str(record.get("study", "")):
        return True
    metadata = record.get("experiment_metadata") or {}
    if isinstance(metadata, Mapping):
        fraction = metadata.get("label_fraction")
        if fraction is not None and float(fraction) < 1.0:
            return True
    return False


def _table_2_1_row(
    *,
    section: str,
    model: str,
    owner: str,
    trials: Sequence[Mapping[str, Any]],
    source: str,
    notes: str,
    pending_notes: str,
) -> dict[str, Any]:
    best = _best_record(trials)
    if best is None:
        # Pending rows carry no invented numbers, ever.
        return {
            "section": section,
            "model": model,
            "owner": owner,
            "status": "pending",
            "selected_run": None,
            "trials": 0,
            "val_accuracy": None,
            "val_macro_f1": None,
            "trainable_params": None,
            "total_params": None,
            "training_seconds": None,
            "source": source,
            "notes": pending_notes,
        }
    trainable, total = _record_params(best)
    return {
        "section": section,
        "model": model,
        "owner": owner,
        "status": "complete",
        "selected_run": record_id(best),
        "trials": len(trials),
        "val_accuracy": record_val_accuracy(best),
        "val_macro_f1": record_val_macro_f1(best),
        "trainable_params": trainable,
        "total_params": total,
        "training_seconds": _record_training_seconds(best),
        "source": source,
        "notes": notes,
    }


def table_2_1_rows(
    records: Sequence[Mapping[str, Any]],
    *,
    repo_root: str | Path = ".",
) -> list[dict[str, Any]]:
    """Table 2.1 rows from real run records only (README 8.6).

    Advanced classifiers (ResNet entry from the reused Milestone 1
    trials per the 2026-12-21 team decision; efficient CNN / ViT
    pending until Members 4/3 deliver), Milestone 1 classifiers, and
    the pretrained reference. Selection within each model is by VAL
    macro-F1; TEST numbers are deliberately not included. Pending
    rows have empty metric cells - nothing is invented.
    """
    report = select_best_classifier(records, repo_root=repo_root)
    rows: list[dict[str, Any]] = []

    advanced_labels = {
        "resnet": "ResNet-type classifier",
        "efficient_cnn": "Efficient CNN classifier",
        "vit": "ViT classifier",
    }
    for classifier in CLASSIFIERS:
        info = report["per_classifier"][classifier]
        if classifier == "resnet" and info["entry_source"] == "milestone_1_trials_reused":
            trials = _finished_trials(records, _is_m1_resnet_record)
            source = "Milestone 1 trials reused for Table 2.1 (team decision 2026-12-21)"
            notes = "Best of the 3 M1 ResNet trials by VAL macro-F1."
        else:
            trials = _finished_trials(
                records,
                lambda record, name=classifier: _is_m2_classifier_record(record)
                and _record_classifier(record) == name,
            )
            source = "Milestone 2 advanced-classifier trials (Table 2.1)"
            notes = "Best trial by VAL macro-F1."
        owner, relative = CLASSIFIER_OWNERS[classifier]
        rows.append(
            _table_2_1_row(
                section="advanced_classifiers",
                model=advanced_labels[classifier],
                owner=owner,
                trials=trials,
                source=source,
                notes=notes,
                pending_notes=(
                    f"Pending: ask {owner} for {relative} and finished "
                    "Milestone 2 trial records."
                ),
            )
        )

    def m1_group(predicate: Any) -> list[Mapping[str, Any]]:
        return _finished_trials(
            records,
            lambda record: predicate(record)
            and not _is_label_efficiency_record(record),
        )

    m1_rows = [
        (
            "Linear probe (frozen VAE encoder)",
            "Member 3",
            lambda r: str(r.get("study", "")).lower() == "probe_linear",
        ),
        (
            "MLP probe (frozen VAE encoder)",
            "Member 3",
            lambda r: str(r.get("study", "")).lower() == "probe_mlp",
        ),
        (
            "Fine-tuned encoder",
            "Member 4",
            lambda r: str(r.get("task", "")).lower() == "finetuned_encoder",
        ),
        (
            "Supervised baseline (encoder architecture, random init)",
            "Member 4",
            lambda r: str(r.get("task", "")).lower() == "supervised_baseline",
        ),
    ]
    for label, owner, predicate in m1_rows:
        rows.append(
            _table_2_1_row(
                section="milestone_1_classifiers",
                model=label,
                owner=owner,
                trials=m1_group(predicate),
                source="Milestone 1 classifier trials (Table 1.3 records)",
                notes="Best 100%-label trial by VAL macro-F1.",
                pending_notes="Pending: no finished Milestone 1 trial records found.",
            )
        )

    def is_pretrained(record: Mapping[str, Any]) -> bool:
        # ref_t1..ref_t8 trial records; ref_selection/ref_test have no
        # VAL trial metrics and are excluded by the finished/metric
        # filter in _finished_trials only if status is present, so
        # require the trial shape explicitly.
        config = record.get("config") or {}
        reference = config.get("reference") if isinstance(config, Mapping) else None
        return (
            isinstance(reference, Mapping)
            and bool(reference.get("weights"))
            and record.get("val_macro_f1") is not None
        )

    # Pretrained records have no status field; treat scored trials as
    # finished for this reference row only.
    pretrained = [
        record
        for record in records
        if is_pretrained(record) and record_val_macro_f1(record) is not None
    ]
    rows.append(
        _table_2_1_row(
            section="pretrained_reference",
            model="Pretrained reference (ResNet50, ImageNet weights)",
            owner="Member 1",
            trials=pretrained,
            source="Pretrained-reference trials (ref_t* records)",
            notes=(
                "Reference only, not eligible for the best-classifier "
                "decision (pretrained weights). Best trial by VAL macro-F1."
            ),
            pending_notes="Pending: no pretrained-reference trial records found.",
        )
    )
    return rows


def format_table_2_1_markdown(rows: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "# Table 2.1 - Advanced classifiers, Milestone 1 classifiers, "
        "pretrained reference",
        "",
        "Generated by `python -m src.experiments.run_optimizers "
        "collect-table-2-1` from the JSON run records in `results/runs/`. "
        "Selection metric: VAL macro-F1. Pending rows have no numbers - "
        "they are waiting for the owning member's trial records. "
        "Do not edit by hand.",
        "",
        "| " + " | ".join(TABLE_2_1_COLUMNS) + " |",
        "|" + "---|" * len(TABLE_2_1_COLUMNS),
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(_format_cell(row[column]) for column in TABLE_2_1_COLUMNS)
            + " |"
        )
    return "\n".join(lines) + "\n"


def write_table_2_1(
    records: Sequence[Mapping[str, Any]],
    tables_dir: str | Path,
    *,
    repo_root: str | Path = ".",
) -> tuple[Path, Path]:
    """Write Table 2.1 as CSV + Markdown. Only called explicitly."""
    rows = table_2_1_rows(records, repo_root=repo_root)
    directory = Path(tables_dir)
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / "table_2_1_classifiers.csv"
    md_path = directory / "table_2_1_classifiers.md"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(TABLE_2_1_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    column: ("" if row[column] is None else row[column])
                    for column in TABLE_2_1_COLUMNS
                }
            )
    md_path.write_text(format_table_2_1_markdown(rows), encoding="utf-8")
    return csv_path, md_path


def write_lr_curve_figure(
    config: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    figures_dir: str | Path,
    classifier: str | None = None,
) -> Path:
    """Optimiser learning-rate curves (stage 1) from real run records."""
    chosen = classifier or str(config.get("classifier", "resnet"))
    series: dict[str, list[tuple[float, float]]] = {}
    for record in records:
        if not is_optimizer_record(record, chosen):
            continue
        metadata = optimizer_metadata(record)
        score = record_val_macro_f1(record)
        if (
            int(metadata.get("stage") or 0) == 1
            and record.get("status") in FINISHED_STATUSES
            and score is not None
        ):
            series.setdefault(str(metadata["optimizer"]), []).append(
                (float(metadata["learning_rate"]), score)
            )
    if not series:
        raise NoRunRecordsError(
            "No finished stage-1 optimiser records were found, so the "
            "learning-rate curve figure was not written."
        )
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on runtime
        raise RuntimeError("matplotlib is required for the LR-curve figure.") from exc
    directory = Path(figures_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "optimiser_lr_curves.png"
    figure, axis = plt.subplots(figsize=(8, 5))
    for optimizer in config["optimizers"]:
        points = sorted(series.get(str(optimizer), []))
        if not points:
            continue
        display = config["optimizers"][optimizer].get("display_name", optimizer)
        axis.plot(
            [point[0] for point in points],
            [point[1] for point in points],
            marker="o",
            label=str(display),
        )
    axis.set_xscale("log")
    axis.set_xlabel("Initial learning rate (cosine schedule)")
    axis.set_ylabel("VAL macro-F1")
    axis.set_title(f"Optimiser learning-rate curves ({chosen}, stage 1)")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)
    return path


# --------------------------------------------------------------------------- model building
def build_classifier(
    classifier: str,
    config: Mapping[str, Any],
    *,
    repo_root: str | Path = ".",
) -> Any:
    """Build a classifier model (logits out) or report the missing owner.

    ResNet is Member 5's and is built directly. The efficient CNN
    (Member 4) and ViT (Member 3) are imported lazily and are never
    implemented here: an empty/missing file raises
    :class:`MissingTeammateModelError` naming the member to ask.
    Expected teammate interface: a builder function (see
    ``TEAMMATE_BUILDER_NAMES``) accepting ``input_shape``/``num_classes``
    plus any settings under ``classifiers.<name>`` in the sweep config,
    returning a Keras model that outputs 10 logits for [-1, 1] inputs.
    """
    if classifier not in CLASSIFIERS:
        raise ValueError(f"classifier must be one of {CLASSIFIERS}, got {classifier!r}.")
    model_config = dict((config.get("classifiers") or {}).get(classifier) or {})
    model_name = str(model_config.pop("model_name", f"{classifier}_classifier"))
    if classifier == "resnet":
        from src.models.classifiers.resnet import build_resnet_classifier

        return build_resnet_classifier(
            input_shape=tuple(model_config.get("input_shape", (64, 64, 3))),
            num_classes=int(model_config.get("num_classes", 10)),
            base_filters=int(model_config.get("base_filters", 32)),
            blocks_per_stage=tuple(model_config.get("blocks_per_stage", (2, 2, 2, 2))),
            weight_decay=0.0,
            name=model_name,
        )
    owner, relative = CLASSIFIER_OWNERS[classifier]
    status = classifier_model_status(repo_root)[classifier]
    if status["bytes"] == 0:
        raise MissingTeammateModelError(
            f"Cannot build {classifier!r}: {relative} is empty/missing. "
            f"Ask {owner} for the implementation (Member 5 must not write "
            "another member's model)."
        )
    module = importlib.import_module(f"src.models.classifiers.{classifier}")
    builder = None
    for name in TEAMMATE_BUILDER_NAMES[classifier]:
        candidate = getattr(module, name, None)
        if callable(candidate):
            builder = candidate
            break
    if builder is None:
        raise MissingTeammateModelError(
            f"Cannot build {classifier!r}: {relative} defines none of "
            f"{TEAMMATE_BUILDER_NAMES[classifier]}. Ask {owner} to expose a "
            "builder accepting input_shape/num_classes and returning logits."
        )
    kwargs: dict[str, Any] = {
        "input_shape": tuple(model_config.get("input_shape", (64, 64, 3))),
        "num_classes": int(model_config.get("num_classes", 10)),
    }
    kwargs.update(
        {key: value for key, value in model_config.items() if key not in kwargs}
    )
    try:
        parameters = inspect.signature(builder).parameters
    except (TypeError, ValueError):  # pragma: no cover - exotic callables
        parameters = {}
    if parameters and not any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    ):
        kwargs = {key: value for key, value in kwargs.items() if key in parameters}
        if "name" in parameters:
            kwargs["name"] = model_name
    return builder(**kwargs)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _effective_config(
    config: Mapping[str, Any],
    planned: Mapping[str, Any],
    *,
    member: str | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    effective = deepcopy(dict(config))
    effective["run_id"] = str(planned["run_id"]) + ("_smoke" if smoke else "")
    effective["classifier"] = planned["classifier"]
    effective["seed"] = int(planned["seed"])
    effective["model_name"] = (
        (config.get("classifiers") or {})
        .get(planned["classifier"], {})
        .get("model_name", f"{planned['classifier']}_classifier")
    )
    effective["optimizer"] = deepcopy(dict(planned["optimizer_config"]))
    effective["optimizer_study"] = {
        key: planned[key]
        for key in (
            "stage",
            "classifier",
            "optimizer",
            "learning_rate",
            "key_setting_name",
            "key_setting_value",
            "key_setting_is_default",
            "seed",
        )
    }
    effective["optimizer_study"]["smoke"] = smoke
    if member:
        effective["member"] = member
    if smoke:
        effective["study"] = "optimizer_study_smoke"
        effective["table_id"] = None
        effective["training"] = {
            **dict(effective["training"]),
            "max_steps": 10,
            "validation_interval_steps": 5,
            "checkpoint_interval_steps": 5,
            "early_stopping_patience": 0,
        }
    return effective


def _detailed_metrics(model: Any, images: Any, labels: Any, batch_size: int) -> dict[str, Any]:
    import numpy as np
    import tensorflow as tf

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
    class_f1 = []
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
    import tensorflow as tf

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
                tf.argmax(logits, axis=1, output_type=tf.int32)
                == tf.cast(labels, tf.int32),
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
                tf.argmax(logits, axis=1, output_type=tf.int32)
                == tf.cast(labels, tf.int32),
                tf.float32,
            )
        )
        return {"loss": loss, "accuracy": accuracy}

    return train_step, eval_step


def _latest_checkpoint_exists(checkpoint_dir: str | Path) -> bool:
    """True if the Trainer's latest-checkpoint manager has a checkpoint.

    ``CheckpointStore`` keeps rolling checkpoints under
    ``<checkpoint_dir>/latest`` via ``tf.train.CheckpointManager``
    (checkpoint_name="ckpt"), which writes a ``checkpoint`` state file
    plus ``ckpt-<step>.index``/data files. The Trainer raises if
    ``resume=True`` but no latest checkpoint exists, and also if
    ``resume=False`` but checkpoints already exist - so the runner must
    only ask it to resume when a latest checkpoint is really there.
    """
    latest_dir = Path(checkpoint_dir) / "latest"
    return (latest_dir / "checkpoint").is_file() and any(
        latest_dir.glob("ckpt-*.index")
    )


def run_one(
    config: Mapping[str, Any],
    planned: Mapping[str, Any],
    *,
    resume: bool = False,
    retry_failed: bool = False,
    dry_run: bool = False,
    smoke: bool = False,
    member: str | None = None,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    """Train one planned optimiser run (or describe it, for --dry-run).

    Finished runs are skipped, failed runs are skipped unless
    ``retry_failed``, and unfinished runs need ``resume`` - the same
    resume-friendly behaviour as ``run_resnet_trials.py``, so a Colab
    session can simply rerun the stage command. ``resume`` here means
    "skip finished, resume interrupted, start fresh otherwise": the
    Trainer itself is only told to resume when a latest checkpoint
    actually exists for the run.
    """
    effective = _effective_config(config, planned, member=member, smoke=smoke)
    run_id = str(effective["run_id"])
    output = effective["output"]
    runs_dir = Path(output["runs_dir"])
    checkpoint_dir = Path(output["checkpoint_root"]) / run_id
    record_path = runs_dir / f"{run_id}.json"
    config_path = runs_dir / f"{run_id}_config.yaml"

    if dry_run:
        status = classifier_model_status(repo_root)[str(planned["classifier"])]
        print(
            f"DRY-RUN {run_id}: stage={planned['stage']} "
            f"classifier={planned['classifier']} optimizer={planned['optimizer']} "
            f"lr={planned['learning_rate']:g} "
            f"{planned['key_setting_name']}={planned['key_setting_value']} "
            f"seed={planned['seed']} max_steps={effective['training']['max_steps']}"
        )
        if status["bytes"] == 0:
            owner, relative = CLASSIFIER_OWNERS[str(planned["classifier"])]
            print(
                f"  WARNING: {relative} is empty/missing (ask {owner}); "
                "a real run would stop here."
            )
        return {"run_id": run_id, "status": "dry_run"}

    if record_path.exists():
        with record_path.open("r", encoding="utf-8") as stream:
            existing = json.load(stream)
        if existing.get("status") in FINISHED_STATUSES:
            print(f"SKIP {run_id}: already finished ({existing['status']}).")
            return existing
        if existing.get("status") == "failed" and not retry_failed:
            print(
                f"SKIP {run_id}: recorded as failed. Failures stay in the "
                "record; pass --retry-failed only for an infrastructure "
                "failure, not a diverged optimiser setting."
            )
            return existing
        if not resume and not retry_failed:
            raise FileExistsError(
                f"Run record already exists and is unfinished: {record_path}; "
                "pass --resume."
            )
        if retry_failed and existing.get("status") == "failed":
            # Continue the same recorded run from its latest checkpoint;
            # a fresh rerun would silently erase a recorded failure.
            resume = True
    if resume and config_path.exists():
        with config_path.open("r", encoding="utf-8") as stream:
            saved = yaml.safe_load(stream)
        if saved != effective:
            raise ValueError(
                f"Cannot resume {run_id}: the effective config differs from "
                f"{config_path}. Use the same paths/settings as the first attempt."
            )
    elif resume and record_path.exists():
        raise FileNotFoundError(
            f"Cannot safely resume {run_id}: effective config missing at {config_path}."
        )
    # --resume at this level means "skip finished, resume interrupted,
    # start fresh otherwise". The Trainer is stricter: resume=True
    # requires an existing latest checkpoint, resume=False refuses if
    # checkpoints exist. So only tell it to resume when a latest
    # checkpoint is really on disk (interrupted run); a fresh run -
    # including one interrupted before its first checkpoint - starts
    # normally instead of failing with FileNotFoundError.
    trainer_resume = bool(resume and _latest_checkpoint_exists(checkpoint_dir))
    if resume and not trainer_resume:
        print(
            f"START {run_id}: no latest checkpoint under {checkpoint_dir}; "
            "starting fresh (--resume only resumes interrupted runs)."
        )

    data = effective["data"]
    missing_files = [
        str(data[key])
        for key in ("npz_path", "train_csv", "val_csv")
        if not Path(data[key]).exists()
    ]
    if missing_files:
        raise FileNotFoundError(
            "Dataset/split files not found (they live outside Git, on Drive): "
            + ", ".join(missing_files)
            + ". Pass --npz-path and --splits-dir."
        )

    # Fail fast on a missing teammate model before importing TensorFlow.
    status = classifier_model_status(repo_root)[str(planned["classifier"])]
    if status["bytes"] == 0:
        owner, relative = CLASSIFIER_OWNERS[str(planned["classifier"])]
        raise MissingTeammateModelError(
            f"Cannot run {run_id}: {relative} is empty/missing. Ask {owner} "
            "for the implementation (Member 5 must not write it)."
        )

    import numpy as np
    import tensorflow as tf

    from src.data.classifier_data import load_split_arrays, make_tf_datasets
    from src.data.transforms import make_classifier_train_batch_transform
    from src.training.optimizers import build_optimizer_from_config
    from src.training.run_record import validate_run_record
    from src.training.trainer import Trainer, TrainerConfig

    seed = int(effective["seed"])
    tf.keras.utils.set_random_seed(seed)
    model = build_classifier(str(planned["classifier"]), effective, repo_root=repo_root)
    train_ds, val_ds, num_train, num_val = make_tf_datasets(
        npz_path=data["npz_path"],
        train_csv=data["train_csv"],
        val_csv=data["val_csv"],
        batch_size=int(data["batch_size"]),
        seed=seed,
    )
    train_config = effective["training"]
    optimizer = build_optimizer_from_config(
        effective["optimizer"], total_steps=int(train_config["max_steps"])
    )
    augmentation = effective["augmentation"]
    augment = (
        make_classifier_train_batch_transform(
            seed=seed,
            horizontal_flip=bool(augmentation["horizontal_flip"]),
            translation_fraction=float(augmentation["translation_fraction"]),
        )
        if augmentation["enabled"]
        else None
    )
    steps_per_epoch = max(
        1, (num_train + int(data["batch_size"]) - 1) // int(data["batch_size"])
    )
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
        member=str(effective["member"]),
        study=str(effective["study"]),
        task=str(effective["task"]),
        table_id=effective.get("table_id"),
        model_name=str(effective["model_name"]),
        steps_per_epoch=steps_per_epoch,
        checkpoint_dir=str(checkpoint_dir),
        run_record_path=str(record_path),
        history_path=str(runs_dir / f"{run_id}.jsonl"),
        resume=trainer_resume,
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
        yaml.safe_dump(effective, stream, sort_keys=False)
    record = trainer.fit()

    val_images, val_labels = load_split_arrays(
        data["npz_path"], data["val_csv"], allow_test=False
    )
    detailed = _detailed_metrics(model, val_images, val_labels, int(data["batch_size"]))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    weights_path = checkpoint_dir / f"{run_id}_best.weights.h5"
    model.save_weights(str(weights_path))
    trainer.recorder.update(
        experiment_metadata={
            "label_fraction": 1.0,
            "num_train": int(num_train),
            "num_val": int(num_val),
            "trainable_params": int(
                sum(np.prod(variable.shape) for variable in model.trainable_variables)
            ),
            "total_params": int(model.count_params()),
            "trial_id": run_id,
            "optimizer_study": effective["optimizer_study"],
            "best_weights_path": str(weights_path),
            "best_weights_sha256": _sha256(weights_path),
            "effective_config_path": str(config_path),
        },
        metrics={**record.get("metrics", {}), "best_val_detailed": detailed},
    )
    validate_run_record(trainer.recorder.data, require_finished=True)
    print(
        f"{run_id}: status={record['status']} "
        f"steps={record['training']['steps_completed']} "
        f"VAL acc={detailed['accuracy']:.4f} macro_f1={detailed['macro_f1']:.4f}"
    )
    return trainer.recorder.data


def run_stage(
    config: Mapping[str, Any],
    stage: int,
    *,
    resume: bool = False,
    retry_failed: bool = False,
    dry_run: bool = False,
    member: str | None = None,
    only_optimizer: str | None = None,
    limit: int | None = None,
    repo_root: str | Path = ".",
) -> int:
    """Run a whole stage sequentially, skipping finished runs."""
    records = load_run_records(config["output"]["runs_dir"])
    planned = planned_runs_for_stage(
        config, stage, records, str(config.get("classifier", "resnet"))
    )
    if only_optimizer:
        planned = [run for run in planned if run["optimizer"] == only_optimizer]
        if not planned:
            raise ValueError(f"No stage-{stage} runs for optimiser {only_optimizer!r}.")
    if limit is not None:
        planned = planned[:limit]
    if not dry_run and planned:
        # Fail once, clearly, instead of once per run.
        classifier = str(planned[0]["classifier"])
        status = classifier_model_status(repo_root)[classifier]
        if status["bytes"] == 0:
            owner, relative = CLASSIFIER_OWNERS[classifier]
            raise MissingTeammateModelError(
                f"Cannot run stage {stage}: {relative} is empty/missing. "
                f"Ask {owner} for the implementation (Member 5 must not write it)."
            )
        data = config["data"]
        missing_files = [
            str(data[key])
            for key in ("npz_path", "train_csv", "val_csv")
            if not Path(data[key]).exists()
        ]
        if missing_files:
            raise FileNotFoundError(
                "Dataset/split files not found (they live outside Git, on "
                "Drive): " + ", ".join(missing_files)
                + ". Pass --npz-path and --splits-dir."
            )
    failures = []
    for run in planned:
        try:
            run_one(
                config,
                run,
                resume=resume,
                retry_failed=retry_failed,
                dry_run=dry_run,
                member=member,
                repo_root=repo_root,
            )
        except Exception as exc:  # keep the sweep going; record stays honest
            failures.append((run["run_id"], exc))
            print(f"FAILED {run['run_id']}: {type(exc).__name__}: {exc}")
    if failures:
        print(f"{len(failures)} of {len(planned)} selected run(s) failed.")
        return 1
    print(f"Finished, skipped or dry-ran {len(planned)} stage-{stage} run(s).")
    return 0


# --------------------------------------------------------------------------- one-time TEST
def evaluate_test_once(
    config: Mapping[str, Any],
    *,
    confirm_test_once: bool = False,
    run_id: str | None = None,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    """Evaluate the selected best result on TEST exactly once.

    Guarded three ways: the caller must pass ``confirm_test_once``, the
    full 45-run sweep must be complete when selecting automatically
    (selection by three-seed mean VAL macro-F1), and an existing final
    evaluation file is never overwritten.
    """
    if not confirm_test_once:
        raise PermissionError(
            "TEST evaluation is refused without explicit confirmation. "
            "Selection is by VAL macro-F1 only; TEST is evaluated once at "
            "the end (README 2.3). Pass --confirm-test-once when the team "
            "has frozen the best result."
        )
    runs_dir = Path(config["output"]["runs_dir"])
    records = load_run_records(runs_dir)
    classifier = str(config.get("classifier", "resnet"))
    selection = None
    if run_id is None:
        selection = select_overall_winner(config, records, classifier)
        run_id = str(selection["winner"]["representative_run_id"])
    by_id = _records_by_run_id(records)
    record = by_id.get(run_id)
    if record is None or record.get("status") not in FINISHED_STATUSES:
        raise IncompleteSweepError(
            f"Run {run_id!r} has no finished run record in {runs_dir}."
        )
    out_path = runs_dir / f"{run_id}_final_eval.json"
    if out_path.exists():
        raise FileExistsError(
            f"{out_path} already exists. Each final model is evaluated on "
            "TEST once (README 2.3); it will not be overwritten."
        )
    metadata = optimizer_metadata(record)
    if metadata.get("smoke"):
        raise PermissionError(
            f"Run {run_id!r} is a smoke run; it must never be evaluated on TEST."
        )
    run_classifier = str(metadata.get("classifier") or classifier)
    checkpoint_dir = Path(config["output"]["checkpoint_root"]) / run_id
    weights_path = checkpoint_dir / f"{run_id}_best.weights.h5"
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Best weights not found: {weights_path}. Restore them from "
            "Drive/checkpoint storage before the one-time TEST evaluation."
        )
    recorded_sha = (record.get("experiment_metadata") or {}).get("best_weights_sha256")
    weights_sha = _sha256(weights_path)
    if recorded_sha and recorded_sha != weights_sha:
        raise RuntimeError(
            "Weights hash differs from the hash recorded at training time; "
            "refusing to spend the one TEST evaluation on unverified weights."
        )
    data = config["data"]
    missing_files = [
        str(data[key])
        for key in ("npz_path", "val_csv", "test_csv")
        if not Path(data[key]).exists()
    ]
    if missing_files:
        raise FileNotFoundError(
            "Dataset/split files not found: " + ", ".join(missing_files)
        )

    import numpy as np

    from src.data.classifier_data import load_split_arrays
    from src.training.run_record import utc_timestamp, write_json

    model = build_classifier(run_classifier, config, repo_root=repo_root)
    model.load_weights(str(weights_path))
    batch_size = int(data["batch_size"])
    val_images, val_labels = load_split_arrays(
        data["npz_path"], data["val_csv"], allow_test=False
    )
    test_images, test_labels = load_split_arrays(
        data["npz_path"], data["test_csv"], allow_test=True
    )
    val_eval = _detailed_metrics(model, val_images, val_labels, batch_size)
    test_eval = _detailed_metrics(model, test_images, test_labels, batch_size)
    logits = np.concatenate(
        [
            model(test_images[start : start + batch_size], training=False).numpy()
            for start in range(0, len(test_images), batch_size)
        ],
        axis=0,
    )
    predictions = np.argmax(logits, axis=1).astype(np.int32)
    np.savez(
        runs_dir / f"{run_id}_test_predictions.npz",
        y_true=test_labels.astype(np.int32),
        y_pred=predictions,
    )
    payload = {
        "run_id": run_id,
        "member": record.get("member"),
        "model": record.get("model"),
        "classifier": run_classifier,
        "optimizer_study": metadata,
        "selection": selection,
        "seed": record.get("seed"),
        "evaluated_at": utc_timestamp(),
        "checkpoint_path": str(weights_path),
        "checkpoint_sha256": weights_sha,
        "val": val_eval,
        "test": test_eval,
    }
    write_json(out_path, payload)
    print(f"Saved one-time VAL/TEST evaluation to {out_path}")
    print(f"VAL  acc={val_eval['accuracy']:.4f}, macro_f1={val_eval['macro_f1']:.4f}")
    print(f"TEST acc={test_eval['accuracy']:.4f}, macro_f1={test_eval['macro_f1']:.4f}")
    return payload


# --------------------------------------------------------------------------- CLI
def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--classifier",
        choices=CLASSIFIERS,
        default=None,
        help="Override the config classifier (the section 8.1 winner).",
    )
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument("--checkpoint-root", default=None)
    parser.add_argument("--npz-path", default=None)
    parser.add_argument("--splits-dir", default=None)
    parser.add_argument(
        "--member",
        default=None,
        help="Who is running these runs (recorded in each run record).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="Print the planned run list.")
    _add_common_arguments(list_parser)
    list_parser.add_argument("--stage", choices=("1", "2", "3", "all"), default="1")
    list_parser.add_argument("--format", choices=("text", "json"), default="text")

    run_parser = subparsers.add_parser("run", help="Run one run or a whole stage.")
    _add_common_arguments(run_parser)
    selection = run_parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--run-id", default=None)
    selection.add_argument("--stage", choices=("1", "2", "3"), default=None)
    run_parser.add_argument("--optimizer", default=None, help="Only this optimiser.")
    run_parser.add_argument("--limit", type=int, default=None)
    run_parser.add_argument("--dry-run", action="store_true")
    run_parser.add_argument(
        "--smoke",
        action="store_true",
        help="10-step pipeline check with a separate _smoke run id (single run only).",
    )
    run_parser.add_argument("--resume", action="store_true")
    run_parser.add_argument("--retry-failed", action="store_true")

    collect_parser = subparsers.add_parser(
        "collect", help="Generate Table 2.2 + LR curves from run records."
    )
    _add_common_arguments(collect_parser)
    collect_parser.add_argument("--tables-dir", default=None)
    collect_parser.add_argument("--figures-dir", default=None)

    collect_2_1_parser = subparsers.add_parser(
        "collect-table-2-1",
        help="Generate Table 2.1 from run records (pending rows marked).",
    )
    _add_common_arguments(collect_2_1_parser)
    collect_2_1_parser.add_argument("--tables-dir", default=None)
    collect_2_1_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print Table 2.1 as Markdown and write nothing.",
    )

    select_parser = subparsers.add_parser(
        "select-best-classifier",
        help="Report the section 8.1 best-classifier decision state.",
    )
    _add_common_arguments(select_parser)

    test_parser = subparsers.add_parser(
        "eval-test", help="One-time TEST evaluation of the best result."
    )
    _add_common_arguments(test_parser)
    test_parser.add_argument("--run-id", default=None)
    test_parser.add_argument(
        "--confirm-test-once",
        action="store_true",
        help="Required: confirms the team has frozen the best result and "
        "this is its single TEST evaluation.",
    )
    return parser


def _apply_cli_overrides(
    config: dict[str, Any], args: argparse.Namespace
) -> dict[str, Any]:
    if getattr(args, "classifier", None):
        config["classifier"] = args.classifier
    if getattr(args, "runs_dir", None):
        config["output"]["runs_dir"] = args.runs_dir
    if getattr(args, "checkpoint_root", None):
        config["output"]["checkpoint_root"] = args.checkpoint_root
    if getattr(args, "npz_path", None):
        config["data"]["npz_path"] = args.npz_path
    if getattr(args, "splits_dir", None):
        splits = Path(args.splits_dir)
        config["data"]["train_csv"] = str(splits / "train_indices.csv")
        config["data"]["val_csv"] = str(splits / "val_indices.csv")
        config["data"]["test_csv"] = str(splits / "test_indices.csv")
    if getattr(args, "tables_dir", None):
        config["output"]["tables_dir"] = args.tables_dir
    if getattr(args, "figures_dir", None):
        config["output"]["figures_dir"] = args.figures_dir
    return config


def _print_runs(runs: Sequence[Mapping[str, Any]], *, stage_label: str) -> None:
    print(f"{stage_label}: {len(runs)} run(s)")
    for run in runs:
        print(
            f"  {run['run_id']:<55} {run['optimizer_display_name']:<16} "
            f"lr={run['learning_rate']:g} "
            f"{run['key_setting_name']}={run['key_setting_value']} "
            f"seed={run['seed']}"
        )


def _find_planned_run(
    config: Mapping[str, Any], run_id: str
) -> dict[str, Any]:
    records = load_run_records(config["output"]["runs_dir"])
    classifier = str(config.get("classifier", "resnet"))
    stage1 = stage1_runs(config, classifier)
    for run in stage1:
        if run["run_id"] == run_id:
            return run
    for stage in (2, 3):
        try:
            planned = planned_runs_for_stage(config, stage, records, classifier)
        except IncompleteSweepError as exc:
            raise IncompleteSweepError(
                f"Run {run_id!r} is not a stage-1 run, and stage {stage} "
                f"cannot be generated yet:\n{exc}"
            ) from exc
        for run in planned:
            if run["run_id"] == run_id:
                return run
    raise ValueError(
        f"Unknown run id {run_id!r} for classifier {classifier!r}. "
        "Use the list command to see the planned run ids."
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = _apply_cli_overrides(load_config(args.config), args)
        classifier = str(config.get("classifier", "resnet"))
        records = load_run_records(config["output"]["runs_dir"])

        if args.command == "list":
            if args.stage == "all":
                all_runs: list[dict[str, Any]] = []
                stage1 = stage1_runs(config, classifier)
                all_runs.extend(stage1)
                if args.format == "text":
                    _print_runs(stage1, stage_label="Stage 1 (learning rates)")
                for stage, label in (
                    (2, "Stage 2 (key setting at best LR)"),
                    (3, "Stage 3 (extra seeds)"),
                ):
                    try:
                        planned = planned_runs_for_stage(
                            config, stage, records, classifier
                        )
                    except IncompleteSweepError as exc:
                        if args.format == "text":
                            print(f"{label}: 10 run(s) planned, not generated yet.")
                            print(f"  {exc}")
                        continue
                    all_runs.extend(planned)
                    if args.format == "text":
                        _print_runs(planned, stage_label=label)
                if args.format == "json":
                    print(json.dumps(all_runs, indent=2))
                else:
                    print(
                        "Total planned: 45 runs "
                        "(25 stage 1 + 10 stage 2 + 10 stage 3)."
                    )
                return 0
            planned = planned_runs_for_stage(
                config, int(args.stage), records, classifier
            )
            if args.format == "json":
                print(json.dumps(planned, indent=2))
            else:
                _print_runs(planned, stage_label=f"Stage {args.stage}")
            return 0

        if args.command == "run":
            if args.smoke and not args.run_id:
                parser.error("--smoke needs a single --run-id.")
            if args.run_id:
                planned = _find_planned_run(config, args.run_id)
                run_one(
                    config,
                    planned,
                    resume=args.resume,
                    retry_failed=args.retry_failed,
                    dry_run=args.dry_run,
                    smoke=args.smoke,
                    member=args.member,
                )
                return 0
            return run_stage(
                config,
                int(args.stage),
                resume=args.resume,
                retry_failed=args.retry_failed,
                dry_run=args.dry_run,
                member=args.member,
                only_optimizer=args.optimizer,
                limit=args.limit,
            )

        if args.command == "collect":
            csv_path, md_path = write_table_2_2(
                config, records, config["output"]["tables_dir"], classifier
            )
            print(f"Wrote {csv_path}")
            print(f"Wrote {md_path}")
            try:
                figure_path = write_lr_curve_figure(
                    config, records, config["output"]["figures_dir"], classifier
                )
                print(f"Wrote {figure_path}")
            except NoRunRecordsError as exc:
                print(f"Figure skipped: {exc}")
            return 0

        if args.command == "collect-table-2-1":
            all_records = load_all_run_records(config["output"]["runs_dir"])
            if args.dry_run:
                rows = table_2_1_rows(all_records)
                print(format_table_2_1_markdown(rows), end="")
                print("Dry run: nothing written.")
                return 0
            csv_path, md_path = write_table_2_1(
                all_records, config["output"]["tables_dir"]
            )
            print(f"Wrote {csv_path}")
            print(f"Wrote {md_path}")
            return 0

        if args.command == "select-best-classifier":
            report = select_best_classifier(
                load_all_run_records(config["output"]["runs_dir"])
            )
            print(format_best_classifier_report(report))
            return 0 if report["complete"] else 2

        if args.command == "eval-test":
            evaluate_test_once(
                config,
                confirm_test_once=args.confirm_test_once,
                run_id=args.run_id,
            )
            return 0
    except (
        FileExistsError,
        FileNotFoundError,
        IncompleteSweepError,
        MissingTeammateModelError,
        NoRunRecordsError,
        PermissionError,
        RuntimeError,
        ValueError,
    ) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
