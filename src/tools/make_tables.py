"""Regenerate CSV tables from the project's JSON run records.

Run from the repository root with::

    python -m src.tools.make_tables

Every JSON run record is retained, including failed and abandoned runs. Records
with a ``table_id`` are grouped into their report table; other records are
grouped by study. The Table 1.2 VAE-settings CSV uses the team's established
columns and selected-run record. ``all_runs.csv`` always contains the complete
run ledger. Nested fields become dotted columns so the ledger can grow with
the run-record schema. Selection/test summary JSONs that share the
runs directory (e.g. ``ref_selection.json``, ``ref_test.json``) are
skipped with a warning; malformed run records still raise.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Mapping

from src.training.run_record import validate_run_record


BASE_COLUMNS = (
    "run_id",
    "member",
    "study",
    "task",
    "table_id",
    "model",
    "seed",
    "status",
    "git_commit",
    "cumulative_training_seconds",
)

STUDY_TABLE_IDS = {
    "vae": "table_1_2",
    "vae_setting": "table_1_2",
    "vae_settings": "table_1_2",
    "vae_sweep": "table_1_2",
    "vae_settings_study": "table_1_2",
    "encoder_classification": "table_1_3",
    "encoder_classifiers": "table_1_3",
    "m1_classifiers": "table_1_3",
    "label_efficiency": "table_1_4",
    "advanced_classifier": "table_2_1",
    "advanced_classifiers": "table_2_1",
    "optimizer": "table_2_2",
    "optimizers": "table_2_2",
    "optimizer_study": "table_2_2",
    "optimizer_sweep": "table_2_2",
    "generation": "table_2_3",
    "fid_kid": "table_2_3",
    "vae_gan_generation": "table_2_3",
    "representation_comparison": "table_2_4",
    "vae_vae_gan_comparison": "table_2_4",
    "augmentation": "table_2_5",
    "synthetic_augmentation": "table_2_5",
    "cost": "table_2_6",
    "model_cost": "table_2_6",
}

TABLE_FILENAMES = {"table_1_2": "table_1_2_vae_settings.csv"}
VAE_SETTINGS_STUDIES = {
    "vae",
    "vae_setting",
    "vae_settings",
    "vae_sweep",
    "vae_settings_study",
}
VAE_SETTINGS_RUN_ORDER = (
    "vae_default",
    "vae_z64",
    "vae_z256",
    "vae_beta0.5",
    "vae_beta4",
    "vae_nowarm",
)
TABLE_1_2_COLUMNS = (
    "run",
    "latent_dim",
    "beta",
    "kl_warmup",
    "recon",
    "mse_01",
    "kl",
    "neg_elbo",
    "active_units",
    "training_time_sec",
    "peak_gpu_memory_mb",
    "hardware",
    "seed",
    "member",
    "selected",
)


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    if not slug:
        raise ValueError("A table/study name must contain at least one letter or digit.")
    return slug


def _table_stem(record: Mapping[str, Any]) -> str:
    config = record.get("config", {})
    configured_id = record.get("table_id")
    if configured_id is None and isinstance(config, Mapping):
        configured_id = config.get("table_id")
    if configured_id is not None:
        normalized = str(configured_id).strip().lower()
        numbered_table = re.fullmatch(r"(?:table\s*)?(\d+(?:[._]\d+)*)", normalized)
        if numbered_table:
            return f"table_{numbered_table.group(1).replace('.', '_').replace('-', '_')}".replace("__", "_")
        if normalized.startswith("table_"):
            return _slug(normalized)
        return f"table_{_slug(normalized)}"
    study = record.get("study")
    if not isinstance(study, str) or not study.strip():
        config = record.get("config")
        if isinstance(config, Mapping) and isinstance(
            config.get("reference"), Mapping
        ):
            # Pretrained-reference trial records (ref_t*) carry no
            # study/status fields; group them under their own study.
            return "study_pretrained_reference"
        return "study_unclassified"
    study_slug = _slug(study)
    return STUDY_TABLE_IDS.get(study_slug, f"study_{study_slug}")


def _record_id(record: Mapping[str, Any]) -> str:
    # Framework records use run_id, probe records run_name, and the
    # pretrained-reference trials use run (same aliases as
    # src.experiments.run_optimizers.record_id).
    value = record.get("run_id") or record.get("run_name") or record.get("run")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            "Run record must contain a non-empty 'run_id', 'run_name' or 'run'."
        )
    return value


# Keys that mark a JSON file as a selection/test summary rather than a
# run record (e.g. Member 1's ref_selection.json / ref_test.json, which
# live in results/runs/ next to the ref_t* trial records).
_SELECTION_SUMMARY_KEYS = {"best_trial", "selected_run", "selected_trial"}
_TEST_SUMMARY_KEYS = {"test_accuracy", "test_macro_f1"}


def _is_non_record_summary(path: Path, record: Mapping[str, Any]) -> bool:
    """True for selection/test summaries that are not run records.

    Such files (``*_selection.json`` with best_trial/rule fields, or a
    ``*_test.json`` carrying only test metrics) must not crash table
    generation, but anything that looks like a run record - an ID plus
    study/status/schema fields, or a config with validation metrics -
    is still validated strictly and raises when malformed.
    """
    has_id = any(
        isinstance(record.get(field), str) and record[field].strip()
        for field in ("run_id", "run_name", "run")
    )
    looks_like_record = any(
        field in record for field in ("schema_version", "study", "status")
    )
    if looks_like_record:
        return False
    if not has_id and (
        path.name.endswith("_selection.json")
        or _SELECTION_SUMMARY_KEYS & record.keys()
        or ("rule" in record and "n_trials" in record)
    ):
        return True
    # Test-evaluation summary (ref_test.json): an ID and test metrics,
    # but no config and no validation metrics, so it is not a trial.
    if (
        _TEST_SUMMARY_KEYS & record.keys()
        and "config" not in record
        and not any(
            field in record
            for field in ("metrics", "metrics_val", "val_macro_f1", "val_accuracy")
        )
    ):
        return True
    return False


def _validate_record(record: Mapping[str, Any]) -> None:
    """Accept both Member 5 schema-v1 records and the team's VAE-run format."""
    if "schema_version" in record:
        validate_run_record(record, require_finished=False)
        return

    _record_id(record)
    for field in ("study", "status"):
        value = record.get(field)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"Legacy run record field {field!r} must be a non-empty string.")
    if record.get("study") is None and record.get("status") is None:
        # Scored-trial shape (pretrained-reference ref_t* records): no
        # study/status, but a config plus validation metrics prove it
        # is a real trial record rather than a malformed one.
        has_val_metrics = any(
            field in record
            for field in ("metrics", "metrics_val", "val_macro_f1", "val_accuracy")
        )
        if not isinstance(record.get("config"), Mapping) or not has_val_metrics:
            raise ValueError(
                "Legacy run record must contain 'study'/'status', or a "
                "'config' object with validation metrics."
            )
    config = record.get("config")
    if config is not None and not isinstance(config, Mapping):
        raise ValueError("Legacy run record field 'config' must be an object when provided.")
    for field in ("metrics", "metrics_val"):
        metrics = record.get(field)
        if metrics is not None and not isinstance(metrics, Mapping):
            raise ValueError(f"Legacy run record field {field!r} must be an object when provided.")


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    if isinstance(value, Mapping):
        for key in sorted(value, key=lambda item: str(item)):
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(_flatten(value[key], child_prefix))
        return flattened
    if isinstance(value, (list, tuple)):
        flattened[prefix] = json.dumps(value, sort_keys=True, separators=(",", ":"))
    elif isinstance(value, float) and not math.isfinite(value):
        flattened[prefix] = ""
    elif value is None:
        flattened[prefix] = ""
    elif isinstance(value, bool):
        flattened[prefix] = "true" if value else "false"
    elif isinstance(value, (str, int, float)):
        flattened[prefix] = value
    else:
        flattened[prefix] = json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))
    return flattened


def load_records(runs_dir: Path) -> list[dict[str, Any]]:
    """Load and validate direct-child JSON run records, sorted by run ID."""
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"Run-record directory does not exist: {runs_dir}")

    records: list[dict[str, Any]] = []
    seen_run_ids: dict[str, Path] = {}
    for path in sorted(runs_dir.glob("*.json")):
        try:
            with path.open("r", encoding="utf-8") as stream:
                record = json.load(stream)
            if not isinstance(record, Mapping):
                raise ValueError("the top-level JSON value must be an object")
            if _is_non_record_summary(path, record):
                print(
                    f"Warning: skipping {path.name}: selection/test "
                    "summary, not a run record.",
                    file=sys.stderr,
                )
                continue
            _validate_record(record)
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid run record {path}: {exc}") from exc

        run_id = _record_id(record)
        if run_id in seen_run_ids:
            raise ValueError(
                f"Duplicate run_id {run_id!r} in {seen_run_ids[run_id]} and {path}. "
                "A resumed run should update its existing JSON record."
            )
        seen_run_ids[run_id] = path
        records.append(dict(record))
    return sorted(records, key=_record_id)


def _rows(records: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        row = _flatten(record)
        row["run_id"] = _record_id(record)
        training = record.get("training", {})
        if not isinstance(training, Mapping):
            training = {}
        row["cumulative_training_seconds"] = record.get(
            "cumulative_training_seconds",
            record.get("training_time_sec", training.get("run_duration_seconds", "")),
        )
        row["task"] = record.get("task", "")
        if record.get("table_id") is None:
            config = record.get("config", {})
            table_id = config.get("table_id") if isinstance(config, Mapping) else None
            if table_id is None:
                stem = _table_stem(record)
                row["table_id"] = stem.removeprefix("table_").replace("_", ".") if stem.startswith("table_") else ""
            else:
                row["table_id"] = table_id
        return_table_id = row.get("table_id")
        if return_table_id is not None:
            row["table_id"] = str(return_table_id)
        rows.append(row)
    return rows


def _write_csv_rows(path: Path, rows: list[Mapping[str, Any]], columns: tuple[str, ...] | list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8-sig",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = stream.name
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_path, path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def _write_csv(path: Path, records: list[Mapping[str, Any]]) -> None:
    rows = _rows(records)
    discovered_columns = sorted({key for row in rows for key in row} - set(BASE_COLUMNS))
    _write_csv_rows(path, rows, [*BASE_COLUMNS, *discovered_columns])


def _metric(metrics: Mapping[str, Any], aliases: tuple[str, ...]) -> Any:
    for name in aliases:
        if name in metrics and metrics[name] is not None:
            return metrics[name]
    return None


def _round_value(value: Any, digits: int, *, as_int: bool = False) -> Any:
    if value is None:
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(number):
        return ""
    return int(number) if as_int else round(number, digits)


def _table_1_2_rows(
    records: list[Mapping[str, Any]], selected_run: str | None
) -> list[dict[str, Any]]:
    completed = [
        record for record in records
        if str(record.get("study", "")).strip()
        and _slug(str(record["study"])) in VAE_SETTINGS_STUDIES
        and record.get("status") == "completed"
    ]
    by_name = {_record_id(record): record for record in completed}
    ordered_names = [name for name in VAE_SETTINGS_RUN_ORDER if name in by_name]
    ordered_names.extend(sorted(name for name in by_name if name not in set(ordered_names)))
    rows: list[dict[str, Any]] = []
    for run_name in ordered_names:
        record = by_name[run_name]
        config = record.get("config", {})
        config = config if isinstance(config, Mapping) else {}
        model_config = config.get("model", config)
        model_config = model_config if isinstance(model_config, Mapping) else {}
        metrics_value = record.get("metrics_val")
        if not isinstance(metrics_value, Mapping):
            metrics_value = record.get("metrics", {})
            if isinstance(metrics_value, Mapping):
                metrics_value = metrics_value.get("best_validation", metrics_value)
            else:
                metrics_value = {}
        training = record.get("training", {})
        training = training if isinstance(training, Mapping) else {}

        latent_dim = model_config.get("latent_dim")
        if latent_dim is None:
            latent_dim = metrics_value.get("latent_dim")
        training_time = record.get("training_time_sec")
        if training_time is None:
            training_time = training.get(
                "run_duration_seconds", record.get("cumulative_training_seconds")
            )
        peak_memory = record.get("peak_gpu_memory_mb")
        if peak_memory is None:
            peak_memory = training.get("peak_gpu_memory_mb")
        seed = record.get("seed", config.get("seed"))
        member = record.get("member", config.get("member", ""))
        hardware = record.get("hardware", "")
        if isinstance(hardware, (Mapping, list, tuple)):
            hardware = json.dumps(hardware, sort_keys=True, separators=(",", ":"))

        rows.append({
            "run": run_name,
            "latent_dim": _round_value(latent_dim, 0, as_int=True),
            "beta": model_config.get("beta", ""),
            "kl_warmup": model_config.get("kl_warmup", ""),
            "recon": _round_value(_metric(metrics_value, ("recon", "val_recon", "val_reconstruction_loss")), 2),
            "mse_01": _round_value(_metric(metrics_value, ("mse_01", "val_mse_01")), 5),
            "kl": _round_value(_metric(metrics_value, ("kl", "val_kl", "val_kl_loss")), 2),
            "neg_elbo": _round_value(_metric(metrics_value, ("neg_elbo", "val_neg_elbo", "val_negative_elbo")), 2),
            "active_units": _round_value(_metric(metrics_value, ("active_units", "val_active_units")), 0, as_int=True),
            "training_time_sec": _round_value(training_time, 1),
            "peak_gpu_memory_mb": _round_value(peak_memory, 1),
            "hardware": hardware,
            "seed": seed if seed is not None else "",
            "member": member,
            "selected": run_name == selected_run,
        })
    return rows


def generate_tables(
    runs_dir: Path,
    output_dir: Path,
    *,
    selected_vae_path: Path | None = None,
) -> list[Path]:
    """Write all-runs and per-table/per-study CSVs; return output paths."""
    records = load_records(runs_dir)
    if selected_vae_path is None:
        selected_vae_path = runs_dir.parent / "vae_selected.json"
    selected_run: str | None = None
    if selected_vae_path.is_file():
        try:
            with selected_vae_path.open("r", encoding="utf-8") as stream:
                selection = json.load(stream)
            if not isinstance(selection, Mapping):
                raise ValueError("selection file must contain a JSON object")
            candidate = selection.get("selected_run")
            if candidate is not None and (not isinstance(candidate, str) or not candidate.strip()):
                raise ValueError("'selected_run' must be a non-empty string when provided")
            selected_run = candidate
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"Invalid selected-VAE file {selected_vae_path}: {exc}") from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [output_dir / "all_runs.csv"]
    _write_csv(outputs[0], records)

    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        grouped.setdefault(_table_stem(record), []).append(record)
    for stem in sorted(grouped):
        path = output_dir / TABLE_FILENAMES.get(stem, f"{stem}.csv")
        if stem == "table_1_2":
            _write_csv_rows(path, _table_1_2_rows(grouped[stem], selected_run), TABLE_1_2_COLUMNS)
        else:
            _write_csv(path, grouped[stem])
        outputs.append(path)
    return outputs


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    root = _default_repo_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=root / "results" / "runs")
    parser.add_argument("--output-dir", type=Path, default=root / "results" / "tables")
    parser.add_argument("--selected-vae", type=Path, default=root / "results" / "vae_selected.json")
    args = parser.parse_args(argv)

    try:
        record_count = len(list(args.runs_dir.glob("*.json")))
        outputs = generate_tables(
            args.runs_dir,
            args.output_dir,
            selected_vae_path=args.selected_vae,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Scanned {record_count} JSON file(s) in {args.runs_dir}.")
    for path in outputs:
        print(path)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised by CLI smoke tests
    raise SystemExit(main())
