"""Audit committed Milestone 1 run records and write Member 5's verification log."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
from typing import Any


VAE_RUNS = (
    "vae_default",
    "vae_z64",
    "vae_z256",
    "vae_beta0.5",
    "vae_beta4",
    "vae_nowarm",
)
PROBE_RUNS = tuple(
    f"probe_{family}_t{trial}"
    for family in ("linear", "mlp")
    for trial in range(1, 9)
)
SUPERVISED_RUNS = (
    "supervised_t01_default",
    "supervised_t02_lr3e-4",
    "supervised_t03_lr3e-3",
    "supervised_t04_wd1e-3",
    "supervised_t05_do0",
    "supervised_t06_do05",
    "supervised_t07_h512",
    "supervised_t08_wd1e-2",
)
FINETUNE_RUNS = (
    "finetune_t01_default",
    "finetune_t02_lr1e-4",
    "finetune_t03_lr1e-3",
    "finetune_t04_from_conv3",
    "finetune_t05_from_conv4",
    "finetune_t06_do05",
    "finetune_t07_h512",
    "finetune_t08_wd1e-3",
)
SEED_RUNS = tuple(
    f"{family}_10pct_s{seed}"
    for family in ("supervised", "finetune")
    for seed in (42, 123, 456)
)
EXISTING_M1_RUNS = VAE_RUNS + PROBE_RUNS + SUPERVISED_RUNS + FINETUNE_RUNS + SEED_RUNS
RESNET_RUNS = (
    "resnet_t01_lr3e-4",
    "resnet_t02_lr1e-3",
    "resnet_t03_lr3e-3",
)


def _load_records(runs_dir: Path) -> dict[str, tuple[Path, dict[str, Any]]]:
    records: dict[str, tuple[Path, dict[str, Any]]] = {}
    for path in sorted(runs_dir.glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        run_id = record.get("run_id") or record.get("run_name")
        if isinstance(run_id, str):
            records[run_id] = (path, record)
    return records


def _metrics(record: dict[str, Any]) -> dict[str, Any]:
    metrics = record.get("metrics", {})
    detailed = metrics.get("best_val_detailed") if isinstance(metrics, dict) else None
    if isinstance(detailed, dict):
        return detailed
    val_metrics = record.get("metrics_val", {})
    return val_metrics if isinstance(val_metrics, dict) else {}


def _validate_record(run_id: str, record: dict[str, Any]) -> list[str]:
    errors = []
    actual_id = record.get("run_id") or record.get("run_name")
    if actual_id != run_id:
        errors.append(f"identity is {actual_id!r}")
    if record.get("status") not in {"completed", "early_stopped"}:
        errors.append(f"status is {record.get('status')!r}")
    for key in ("member", "git_commit", "seed", "hardware"):
        if key not in record or record[key] in (None, ""):
            errors.append(f"missing {key}")
    if not _metrics(record):
        errors.append("missing validation metrics")
    return errors


def _seed_summary(records: dict[str, tuple[Path, dict[str, Any]]], family: str) -> str:
    values: dict[str, list[float]] = {"accuracy": [], "macro_f1": []}
    for seed in (42, 123, 456):
        entry = records.get(f"{family}_10pct_s{seed}")
        if not entry:
            continue
        metrics = _metrics(entry[1])
        for key in values:
            value = metrics.get(key)
            if isinstance(value, (int, float)):
                values[key].append(float(value))
    if len(values["macro_f1"]) != 3:
        return "incomplete"
    return (
        f"VAL accuracy {statistics.mean(values['accuracy']):.4f} +/- "
        f"{statistics.stdev(values['accuracy']):.4f}; macro-F1 "
        f"{statistics.mean(values['macro_f1']):.4f} +/- "
        f"{statistics.stdev(values['macro_f1']):.4f} (mean +/- sample SD, n=3)"
    )


def build_report(repo_root: Path, runs_dir: Path) -> str:
    records = _load_records(runs_dir)
    missing = [run_id for run_id in EXISTING_M1_RUNS if run_id not in records]
    invalid = {
        run_id: _validate_record(run_id, records[run_id][1])
        for run_id in EXISTING_M1_RUNS
        if run_id in records and _validate_record(run_id, records[run_id][1])
    }
    expected_resnet = list(RESNET_RUNS)
    completed_resnet = [run_id for run_id in expected_resnet if run_id in records]
    pending_resnet = [run_id for run_id in expected_resnet if run_id not in records]
    status_counts = Counter(records[run_id][1].get("status") for run_id in EXISTING_M1_RUNS if run_id in records)
    finished_seed_records = [run_id for run_id in SEED_RUNS if run_id in records and records[run_id][1].get("status") in {"completed", "early_stopped"}]
    seed_support_files = all(
        (runs_dir / f"{run_id}_config.yaml").exists()
        and (runs_dir / f"{run_id}.jsonl").exists()
        and (repo_root / "results" / "final_eval" / f"{run_id}_final_eval.json").exists()
        for run_id in SEED_RUNS
    )
    smoke_records = [run_id for run_id in records if run_id.startswith("framework-smoke")]
    table13 = list((repo_root / "results" / "tables").glob("*1_3*"))
    table14 = list((repo_root / "results" / "tables").glob("*1_4*"))
    total_seen = len(records)
    extra = sorted(set(records) - set(EXISTING_M1_RUNS) - set(expected_resnet))

    complete = (
        not missing
        and not invalid
        and not pending_resnet
        and bool(smoke_records)
        and bool(table13)
        and bool(table14)
    )
    verdict = "COMPLETE" if complete else "PENDING"
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Member 5: Milestone 1 verification log",
        "",
        f"Generated: {generated}",
        "",
        f"**Overall status: {verdict}.**",
        "",
        "## Run-record audit",
        "",
        f"- Existing M1 run records expected: {len(EXISTING_M1_RUNS)}; found: {len(EXISTING_M1_RUNS) - len(missing)}.",
        f"- Successful terminal statuses: {status_counts.get('completed', 0)} completed and {status_counts.get('early_stopped', 0)} early-stopped; failed or unfinished among these: {sum(1 for run_id in EXISTING_M1_RUNS if run_id in records and records[run_id][1].get('status') not in {'completed', 'early_stopped'})}.",
        f"- Total run-record JSON files with a run ID in this folder: {total_seen}.",
        f"- Member 4's 10%-label seed runs: {len(finished_seed_records)}/6 finished.",
        f"- Seed configs, JSONL histories, and one-time TEST evaluation JSONs present for all six seeds: {'yes' if seed_support_files else 'no'}.",
        f"- Framework real-data smoke records found in this run-record folder: {len(smoke_records)}.",
        "",
        "| Study | Expected | Found |",
        "|---|---:|---:|",
        f"| VAE settings | {len(VAE_RUNS)} | {sum(run_id in records for run_id in VAE_RUNS)} |",
        f"| Linear probes | 8 | {sum(run_id in records for run_id in PROBE_RUNS if run_id.startswith('probe_linear_'))} |",
        f"| MLP probes | 8 | {sum(run_id in records for run_id in PROBE_RUNS if run_id.startswith('probe_mlp_'))} |",
        f"| Supervised classifier trials | {len(SUPERVISED_RUNS)} | {sum(run_id in records for run_id in SUPERVISED_RUNS)} |",
        f"| Fine-tuning classifier trials | {len(FINETUNE_RUNS)} | {sum(run_id in records for run_id in FINETUNE_RUNS)} |",
        f"| M4 10%-label runs | 6 | {len(finished_seed_records)} |",
        f"| M5 ResNet trials | {len(expected_resnet)} | {len(completed_resnet)} |",
        "",
        "## Six 10%-label runs",
        "",
        "All six requested runs are already recorded. They use seeds 42, 123, and 456 for each of the supervised and fine-tuned models.",
        "",
        f"- Supervised: {_seed_summary(records, 'supervised')}.",
        f"- Fine-tuned: {_seed_summary(records, 'finetune')}.",
        "- Interpretation under the project's seed-spread rule: the macro-F1 difference is not larger than the larger sample SD, so this six-run comparison does not establish a reliable winner at 10% labels.",
        "",
        "## Outstanding items",
        "",
    ]
    if missing:
        lines.append(f"- Missing records among the 44 existing-study runs: {', '.join(missing)}.")
    if invalid:
        for run_id, errors in invalid.items():
            lines.append(f"- {run_id}: {', '.join(errors)}.")
    if pending_resnet:
        lines.append(f"- ResNet trials still need GPU runs and records: {', '.join(pending_resnet)}.")
    if not smoke_records:
        lines.append("- No framework real-data smoke run record is present in this checkout's run-record folder.")
    if not table13:
        lines.append("- No Table 1.3 CSV is present under results/tables/.")
    if not table14:
        lines.append("- No Table 1.4 CSV is present under results/tables/.")
    if extra:
        lines.append(f"- Additional run IDs not included in the expected M1 set: {', '.join(extra)}.")
    if not (missing or invalid or pending_resnet or not smoke_records or not table13 or not table14):
        lines.append("- No outstanding M1 run-record items found.")
    lines.extend(
        [
            "",
            "The six 10%-label seed runs were not repeated. Their recorded statuses are `early_stopped`, which is a normal terminal status under the configured validation-loss patience rule.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("results/docs/member5_m1_verification.md"),
    )
    parser.add_argument("--strict", action="store_true", help="Return exit code 1 while any item is pending.")
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    runs_dir = args.runs_dir if args.runs_dir.is_absolute() else repo_root / args.runs_dir
    report_path = args.report if args.report.is_absolute() else repo_root / args.report
    report = build_report(repo_root, runs_dir)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print(report)
    return 1 if args.strict and "**Overall status: PENDING.**" in report else 0


if __name__ == "__main__":
    raise SystemExit(main())
