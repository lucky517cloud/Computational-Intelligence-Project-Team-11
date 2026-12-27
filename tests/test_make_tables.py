"""Tests for regenerating run tables from the JSON record ledger."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.tools.make_tables import generate_tables, load_records


def _record(
    run_id: str,
    *,
    study: str = "vae_settings",
    status: str = "completed",
    table_id: str | None = "Table 1.2",
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "run_id": run_id,
        "member": "Member 2",
        "study": study,
        "task": "settings",
        "table_id": table_id,
        "model": "conv_vae",
        "git_commit": "abc123",
        "seed": 3,
        "status": status,
        "config": {"latent_dim": 64, "learning_rate": 0.001},
        "hardware": {"gpu_devices": ["GPU:0"]},
        "training": {"steps_completed": 20, "peak_gpu_memory_mb": 512.0},
        "metrics": {
            "best_validation": {
                "val_reconstruction_loss": 0.12,
                "val_kl_loss": 0.03,
            }
        },
        "cumulative_training_seconds": 12.5,
    }


def _write_record(directory: Path, filename: str, record: dict[str, object]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / filename).write_text(json.dumps(record), encoding="utf-8")


def test_generate_tables_groups_by_table_and_keeps_failed_runs(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    output_dir = tmp_path / "tables"
    _write_record(runs_dir, "run-a.json", _record("run-a"))
    _write_record(runs_dir, "run-b.json", _record("run-b", status="failed"))
    _write_record(
        runs_dir,
        "run-c.json",
        _record("run-c", study="dryrun", table_id=None),
    )

    outputs = generate_tables(runs_dir, output_dir)

    assert {path.name for path in outputs} == {
        "all_runs.csv",
        "table_1_2_vae_settings.csv",
        "study_dryrun.csv",
    }
    with (output_dir / "all_runs.csv").open(encoding="utf-8-sig", newline="") as stream:
        all_rows = list(csv.DictReader(stream))
    assert [row["run_id"] for row in all_rows] == ["run-a", "run-b", "run-c"]
    assert all_rows[1]["status"] == "failed"
    assert all_rows[0]["config.latent_dim"] == "64"
    assert all_rows[0]["metrics.best_validation.val_reconstruction_loss"] == "0.12"
    assert all_rows[0]["hardware.gpu_devices"] == '["GPU:0"]'

    with (output_dir / "table_1_2_vae_settings.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        vae_rows = list(csv.DictReader(stream))
    assert [row["run"] for row in vae_rows] == ["run-a"]


def test_empty_run_directory_writes_header_only_ledger(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    output_dir = tmp_path / "tables"
    runs_dir.mkdir()

    outputs = generate_tables(runs_dir, output_dir)

    assert [path.name for path in outputs] == ["all_runs.csv"]
    with outputs[0].open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert "run_id" in reader.fieldnames
        assert list(reader) == []


def test_known_vae_study_maps_to_table_1_2_without_table_id(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    output_dir = tmp_path / "tables"
    _write_record(
        runs_dir,
        "vae-run.json",
        _record("vae-run", study="vae_settings", table_id=None),
    )

    outputs = generate_tables(runs_dir, output_dir)

    assert output_dir / "table_1_2_vae_settings.csv" in outputs


def test_legacy_vae_records_build_the_report_table_and_selected_marker(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    output_dir = tmp_path / "tables"
    runs_dir.mkdir()
    legacy = {
        "run_name": "vae_default",
        "study": "vae_settings",
        "model": "conv_vae",
        "member": "Member 2",
        "git_commit": "abc123",
        "status": "completed",
        "config": {
            "model": {"latent_dim": 128, "beta": 1.0, "kl_warmup": True},
            "seed": 42,
        },
        "seed": 42,
        "hardware": "Tesla T4",
        "training_time_sec": 131.7715,
        "peak_gpu_memory_mb": 1664.4318,
        "metrics_val": {
            "recon": 675.9,
            "mse_01": 0.013751,
            "kl": 168.31,
            "neg_elbo": 844.21,
            "active_units": 128.0,
        },
    }
    _write_record(runs_dir, "vae_default.json", legacy)
    selected_path = tmp_path / "vae_selected.json"
    selected_path.write_text(json.dumps({"selected_run": "vae_default"}), encoding="utf-8")

    outputs = generate_tables(
        runs_dir,
        output_dir,
        selected_vae_path=selected_path,
    )

    assert output_dir / "table_1_2_vae_settings.csv" in outputs
    with (output_dir / "table_1_2_vae_settings.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert rows == [{
        "run": "vae_default",
        "latent_dim": "128",
        "beta": "1.0",
        "kl_warmup": "True",
        "recon": "675.9",
        "mse_01": "0.01375",
        "kl": "168.31",
        "neg_elbo": "844.21",
        "active_units": "128",
        "training_time_sec": "131.8",
        "peak_gpu_memory_mb": "1664.4",
        "hardware": "Tesla T4",
        "seed": "42",
        "member": "Member 2",
        "selected": "True",
    }]

    with (output_dir / "all_runs.csv").open(encoding="utf-8-sig", newline="") as stream:
        all_rows = list(csv.DictReader(stream))
    assert all_rows[0]["run_id"] == "vae_default"
    assert all_rows[0]["cumulative_training_seconds"] == "131.7715"


def test_duplicate_run_ids_are_rejected(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    _write_record(runs_dir, "a.json", _record("duplicate"))
    _write_record(runs_dir, "b.json", _record("duplicate"))

    with pytest.raises(ValueError, match="Duplicate run_id"):
        load_records(runs_dir)


def test_invalid_top_level_json_is_reported_with_filename(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    (runs_dir / "bad.json").write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="bad.json.*top-level JSON value"):
        load_records(runs_dir)


def test_selection_and_test_summaries_are_skipped_with_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """ref_selection.json / ref_test.json must not crash table generation."""
    runs_dir = tmp_path / "runs"
    output_dir = tmp_path / "tables"
    _write_record(runs_dir, "run-a.json", _record("run-a"))
    _write_record(
        runs_dir,
        "ref_selection.json",
        {
            "best_trial": "t5",
            "val_macro_f1": 0.9375,
            "checkpoint": "ckpt/ref_t5.weights.h5",
            "n_trials": 8,
            "rule": "highest VAL macro-F1 (decided on VAL only)",
        },
    )
    _write_record(
        runs_dir,
        "ref_test.json",
        {
            "run": "ref_test",
            "member": "member1",
            "trial": "t5",
            "test_accuracy": 0.946,
            "test_macro_f1": 0.9458,
        },
    )

    outputs = generate_tables(runs_dir, output_dir)

    assert output_dir / "all_runs.csv" in outputs
    with (output_dir / "all_runs.csv").open(encoding="utf-8-sig", newline="") as stream:
        assert [row["run_id"] for row in csv.DictReader(stream)] == ["run-a"]
    stderr = capsys.readouterr().err
    assert "skipping ref_selection.json" in stderr
    assert "skipping ref_test.json" in stderr


def test_pretrained_reference_trial_shape_is_kept(tmp_path: Path):
    """ref_t* records (run alias, no study/status) stay in the ledger."""
    runs_dir = tmp_path / "runs"
    output_dir = tmp_path / "tables"
    _write_record(
        runs_dir,
        "ref_t5.json",
        {
            "run": "ref_t5",
            "member": "Member 1",
            "seed": 0,
            "config": {"reference": {"backbone": "ResNet50", "weights": "imagenet"}},
            "val_accuracy": 0.9363,
            "val_macro_f1": 0.9375,
        },
    )

    outputs = generate_tables(runs_dir, output_dir)

    assert output_dir / "study_pretrained_reference.csv" in outputs
    with (output_dir / "all_runs.csv").open(encoding="utf-8-sig", newline="") as stream:
        assert [row["run_id"] for row in csv.DictReader(stream)] == ["ref_t5"]


def test_malformed_record_with_run_id_still_raises(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    bad = _record("run-bad")
    bad["status"] = ""
    _write_record(runs_dir, "run-bad.json", bad)

    with pytest.raises(ValueError, match="run-bad.json"):
        load_records(runs_dir)


def test_record_shaped_json_without_id_still_raises(tmp_path: Path):
    """A file with study/status but no ID is malformed, not a summary."""
    runs_dir = tmp_path / "runs"
    _write_record(
        runs_dir,
        "mystery.json",
        {"study": "vae_settings", "status": "completed", "best_trial": "t1"},
    )

    with pytest.raises(ValueError, match="mystery.json"):
        load_records(runs_dir)
