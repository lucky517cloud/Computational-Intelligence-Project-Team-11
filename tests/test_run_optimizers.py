"""Tests for Member 5's Milestone 2 optimiser study runner.

These tests need no dataset, GPU or TensorFlow: sweep generation,
selection, table generation and the TEST guard are exercised with
synthetic run records in temporary directories. Synthetic records are
test fixtures only and are never written into ``results/``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import types

import pytest

from src.experiments.run_optimizers import (
    IncompleteSweepError,
    MissingTeammateModelError,
    NoRunRecordsError,
    best_setting_per_optimizer,
    best_stage1_per_optimizer,
    build_classifier,
    evaluate_test_once,
    load_all_run_records,
    load_config,
    main,
    run_one,
    select_best_classifier,
    select_overall_winner,
    stage1_runs,
    stage2_runs,
    stage3_runs,
    table_2_1_rows,
    table_rows,
    write_lr_curve_figure,
    write_table_2_1,
    write_table_2_2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "optimizers" / "sweep.yaml"


def _config():
    return load_config(CONFIG_PATH)


def _record(planned, macro_f1, *, status="completed"):
    """A synthetic finished run record in the project's schema-v1 shape."""
    return {
        "schema_version": 1,
        "run_id": planned["run_id"],
        "member": "Member 5",
        "study": "optimizer_study",
        "task": "optimiser_study",
        "table_id": "2.2",
        "model": "resnet18_type_classifier",
        "seed": planned["seed"],
        "status": status,
        "git_commit": None,
        "config": {},
        "hardware": {},
        "training": {"steps_completed": 100, "best_step": 90},
        "metrics": {
            "best_validation": {"val_loss": 1.0 - macro_f1, "val_accuracy": macro_f1},
            "best_val_detailed": {
                "accuracy": macro_f1,
                "macro_f1": macro_f1,
                "loss": 1.0 - macro_f1,
                "num_samples": 1225,
            },
        },
        "cumulative_training_seconds": 60.0,
        "experiment_metadata": {
            "trainable_params": 100,
            "total_params": 110,
            "optimizer_study": {
                "stage": planned["stage"],
                "classifier": planned["classifier"],
                "optimizer": planned["optimizer"],
                "learning_rate": planned["learning_rate"],
                "key_setting_name": planned["key_setting_name"],
                "key_setting_value": planned["key_setting_value"],
                "key_setting_is_default": planned["key_setting_is_default"],
                "seed": planned["seed"],
                "smoke": False,
            },
        },
    }


def _stage1_records(config):
    """Stage-1 records where each optimiser peaks at a known learning rate."""
    peak_lr = {
        "sgd": 0.01,
        "rmsprop": 0.001,
        "adam": 0.003,
        "adamw": 0.001,
        "nadam": 0.0003,
    }
    records = []
    for run in stage1_runs(config):
        score = 0.80 if run["learning_rate"] == peak_lr[run["optimizer"]] else 0.70
        records.append(_record(run, score))
    return records


def _full_records(config):
    """All 45 synthetic records; AdamW's wd=0.01 setting wins overall."""
    records = _stage1_records(config)
    stage2 = stage2_runs(config, records)
    for run in stage2:
        wins = run["optimizer"] == "adamw" and run["key_setting_value"] == 0.01
        records.append(_record(run, 0.85 if wins else 0.75))
    stage3 = stage3_runs(config, records)
    for run in stage3:
        wins = run["optimizer"] == "adamw"
        records.append(_record(run, 0.84 if wins else 0.74))
    return records


def test_stage1_has_25_unique_runs_with_expected_grids():
    config = _config()
    runs = stage1_runs(config)
    assert len(runs) == 25
    assert len({run["run_id"] for run in runs}) == 25
    by_optimizer = {}
    for run in runs:
        by_optimizer.setdefault(run["optimizer"], []).append(run["learning_rate"])
    assert set(by_optimizer) == {"sgd", "rmsprop", "adam", "adamw", "nadam"}
    assert all(len(rates) == 5 for rates in by_optimizer.values())
    # SGD's grid sits higher than the adaptive optimisers' grids.
    assert min(by_optimizer["sgd"]) > min(by_optimizer["adam"])
    assert max(by_optimizer["sgd"]) > max(by_optimizer["adam"])
    # SGD is Nesterov momentum by construction (README 8.2).
    sgd = next(run for run in runs if run["optimizer"] == "sgd")
    assert sgd["optimizer_config"]["nesterov"] is True
    assert sgd["optimizer_config"]["momentum"] == 0.9
    assert all(run["seed"] == 42 and run["stage"] == 1 for run in runs)


def test_stage2_uses_best_stage1_learning_rate_per_optimizer():
    config = _config()
    records = _stage1_records(config)
    best = best_stage1_per_optimizer(config, records)
    assert best["sgd"]["learning_rate"] == 0.01
    assert best["adam"]["learning_rate"] == 0.003
    assert best["nadam"]["learning_rate"] == 0.0003

    stage2 = stage2_runs(config, records)
    assert len(stage2) == 10
    assert len({run["run_id"] for run in stage2}) == 10
    for run in stage2:
        assert run["learning_rate"] == best[run["optimizer"]]["learning_rate"]
        assert run["key_setting_is_default"] is False
    # 25 + 10 = the 35 runs of README 8.2.
    assert len(stage1_runs(config)) + len(stage2) == 35


def test_stage2_refuses_incomplete_stage1():
    config = _config()
    with pytest.raises(IncompleteSweepError, match="Stage 1"):
        stage2_runs(config, _stage1_records(config)[:-1])


def test_best_setting_and_stage3_extra_seeds():
    config = _config()
    records = _stage1_records(config)
    stage2 = stage2_runs(config, records)
    for run in stage2:
        wins = run["optimizer"] == "adamw" and run["key_setting_value"] == 0.01
        records.append(_record(run, 0.85 if wins else 0.75))

    best = best_setting_per_optimizer(config, records)
    assert best["adamw"]["key_setting_name"] == "weight_decay"
    assert best["adamw"]["key_setting_value"] == 0.01
    # Optimisers whose stage-2 variants did not win keep their stage-1 best.
    assert best["sgd"]["stage"] == 1

    stage3 = stage3_runs(config, records)
    assert len(stage3) == 10
    assert {run["seed"] for run in stage3} == {123, 456}
    adamw_stage3 = [run for run in stage3 if run["optimizer"] == "adamw"]
    assert all(run["key_setting_value"] == 0.01 for run in adamw_stage3)
    all_ids = [run["run_id"] for run in stage1_runs(config)]
    all_ids += [run["run_id"] for run in stage2]
    all_ids += [run["run_id"] for run in stage3]
    assert len(all_ids) == 45
    assert len(set(all_ids)) == 45


def test_overall_winner_uses_three_seed_mean_and_seed42_representative():
    config = _config()
    selection = select_overall_winner(config, _full_records(config))
    winner = selection["winner"]
    assert winner["optimizer"] == "adamw"
    assert winner["key_setting_value"] == 0.01
    assert len(winner["seed_run_ids"]) == 3
    assert winner["representative_run_id"].endswith("_s42")
    assert winner["val_macro_f1_mean"] == pytest.approx((0.85 + 0.84 + 0.84) / 3)


def test_table_generation_from_synthetic_records(tmp_path: Path):
    config = _config()
    records = _full_records(config)
    rows = table_rows(config, records)
    assert len(rows) == 45
    best_rows = [row for row in rows if row["best_setting_for_optimizer"]]
    # One best setting per optimiser, three seed rows each.
    assert len(best_rows) == 15
    assert all(row["three_seed_n"] == 3 for row in best_rows)
    assert all(row["three_seed_val_macro_f1_mean"] is not None for row in best_rows)

    csv_path, md_path = write_table_2_2(config, records, tmp_path / "tables")
    with csv_path.open(encoding="utf-8", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert len(csv_rows) == 45
    assert "Table 2.2" in md_path.read_text(encoding="utf-8")

    figure_path = write_lr_curve_figure(config, records, tmp_path / "figures")
    assert figure_path.is_file()
    assert figure_path.stat().st_size > 0


def test_table_generation_without_records_writes_nothing(tmp_path: Path):
    config = _config()
    with pytest.raises(NoRunRecordsError, match="real run records only"):
        write_table_2_2(config, [], tmp_path / "tables")
    assert not (tmp_path / "tables").exists()


def test_missing_teammate_model_error_names_the_owner(tmp_path: Path):
    config = _config()
    empty_vit = tmp_path / "src" / "models" / "classifiers" / "vit.py"
    empty_vit.parent.mkdir(parents=True)
    empty_vit.write_text("", encoding="utf-8")
    with pytest.raises(MissingTeammateModelError, match="Member 3"):
        build_classifier("vit", config, repo_root=tmp_path)
    with pytest.raises(MissingTeammateModelError, match="Member 4"):
        build_classifier("efficient_cnn", config, repo_root=tmp_path)


def _m1_resnet_record(run_id, score, learning_rate):
    return {
        "run_id": run_id,
        "study": "m1_classifiers",
        "table_id": "1.3",
        "task": "resnet_classifier",
        "model": "resnet18_type_classifier",
        "status": "early_stopped",
        "seed": 42,
        "optimizer": {
            "learning_rate": {
                "config": {"initial_learning_rate": learning_rate}
            }
        },
        "metrics": {
            "best_val_detailed": {"macro_f1": score, "accuracy": score - 0.01}
        },
        "experiment_metadata": {"trainable_params": 10, "total_params": 11},
        "cumulative_training_seconds": 60.0,
    }


def _m2_trial(run_id, task, score):
    return {
        "run_id": run_id,
        "study": "advanced_classifiers",
        "table_id": "2.1",
        "task": task,
        "model": task,
        "status": "completed",
        "metrics": {"best_val_detailed": {"macro_f1": score, "accuracy": score}},
    }


def test_select_best_classifier_m1_resnet_counts_but_not_decided():
    # Team decision 2026-12-21: M1 ResNet trials are the ResNet entry
    # for Table 2.1, but the decision still needs Members 3/4.
    records = [
        _m1_resnet_record("resnet_t01_lr3e-4", 0.7024, 0.0003),
        _m1_resnet_record("resnet_t02_lr1e-3", 0.7751, 0.001),
        _m1_resnet_record("resnet_t03_lr3e-3", 0.7656, 0.003),
    ]
    report = select_best_classifier(records, repo_root=REPO_ROOT)
    assert report["complete"] is False
    assert report["best_classifier"] is None
    assert report["entry_to_beat"] == "resnet"
    resnet = report["per_classifier"]["resnet"]
    assert resnet["finished_trials"] == 3
    assert resnet["finished_m2_trials"] == 0
    assert resnet["finished_m1_trials_reused"] == 3
    assert resnet["entry_source"] == "milestone_1_trials_reused"
    assert resnet["best_run_id"] == "resnet_t02_lr1e-3"
    assert resnet["best_val_macro_f1"] == 0.7751
    assert resnet["best_learning_rate"] == 0.001
    assert report["m1_resnet_entry"]["best_val_macro_f1"] == 0.7751
    missing = "\n".join(report["missing"])
    # Wording depends on whether the teammate model file has landed
    # yet (empty file vs no trial records); either way Members 3/4
    # are the blockers. vit.py landed 2026-12-21, efficient_cnn.py
    # was delivered the same day; trial records are still missing.
    assert "Member 3" in missing and "vit" in missing
    assert "Member 4" in missing and "efficient" in missing
    # ResNet is no longer listed as missing.
    assert "no finished ResNet" not in missing
    assert "Member 5:" not in missing


def test_select_best_classifier_m1_resnet_plus_m2_teammates_decides():
    records = [
        _m1_resnet_record("resnet_t02_lr1e-3", 0.7751, 0.001),
        _m2_trial("efficient_m2_t1", "efficient_cnn_classifier", 0.75),
        _m2_trial("vit_m2_t1", "vit_classifier", 0.72),
    ]
    report = select_best_classifier(records, repo_root=REPO_ROOT)
    assert report["complete"] is True
    assert report["best_classifier"] == "resnet"
    # Trial records decide the winner; the still-empty model files in
    # the real repo remain listed because the sweep must retrain the
    # winning classifier.
    assert all("is empty/missing" in item for item in report["missing"])

    # A teammate beating the reused M1 ResNet entry wins instead.
    records[1] = _m2_trial("efficient_m2_t1", "efficient_cnn_classifier", 0.80)
    report = select_best_classifier(records, repo_root=REPO_ROOT)
    assert report["best_classifier"] == "efficient_cnn"


def test_pretrained_reference_is_never_the_resnet_entry():
    records = [
        {
            "run": "ref_t5",
            "config": {"reference": {"backbone": "ResNet50", "weights": "imagenet"}},
            "val_accuracy": 0.9363,
            "val_macro_f1": 0.9375,
            "parameters": 23608202,
            "train_time_s": 477.2,
        }
    ]
    report = select_best_classifier(records, repo_root=REPO_ROOT)
    assert report["per_classifier"]["resnet"]["finished_trials"] == 0
    assert report["entry_to_beat"] is None
    rows = table_2_1_rows(records, repo_root=REPO_ROOT)
    pretrained = next(r for r in rows if r["section"] == "pretrained_reference")
    assert pretrained["selected_run"] == "ref_t5"
    assert pretrained["val_macro_f1"] == 0.9375
    resnet = next(r for r in rows if r["model"].startswith("ResNet-type"))
    assert resnet["status"] == "pending"
    assert resnet["val_macro_f1"] is None


def test_table_2_1_rows_pending_have_no_invented_numbers(tmp_path: Path):
    records = [
        _m1_resnet_record("resnet_t01_lr3e-4", 0.7024, 0.0003),
        _m1_resnet_record("resnet_t02_lr1e-3", 0.7751, 0.001),
        {
            "run_name": "probe_linear_t7",
            "study": "probe_linear",
            "model": "linear_probe",
            "table_id": "1.3",
            "status": "completed",
            "metrics_val": {"accuracy": 0.4041, "macro_f1": 0.4035},
            "parameters": 2570,
            "training_time_sec": 20.4,
        },
    ]
    rows = table_2_1_rows(records, repo_root=REPO_ROOT)
    by_model = {row["model"]: row for row in rows}
    resnet = by_model["ResNet-type classifier"]
    assert resnet["status"] == "complete"
    assert resnet["selected_run"] == "resnet_t02_lr1e-3"
    assert resnet["trials"] == 2
    assert resnet["val_macro_f1"] == 0.7751
    assert "Milestone 1 trials reused" in resnet["source"]
    for label, owner in (
        ("Efficient CNN classifier", "Member 4"),
        ("ViT classifier", "Member 3"),
    ):
        row = by_model[label]
        assert row["status"] == "pending"
        assert row["owner"] == owner
        assert row["selected_run"] is None
        assert row["val_accuracy"] is None
        assert row["val_macro_f1"] is None
        assert row["trials"] == 0
    probe = by_model["Linear probe (frozen VAE encoder)"]
    assert probe["selected_run"] == "probe_linear_t7"
    assert probe["val_macro_f1"] == 0.4035

    csv_path, md_path = write_table_2_1(records, tmp_path / "tables", repo_root=REPO_ROOT)
    with csv_path.open(encoding="utf-8", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert len(csv_rows) == len(rows)
    pending_csv = next(r for r in csv_rows if r["model"] == "ViT classifier")
    assert pending_csv["val_macro_f1"] == ""
    assert "Pending rows have no numbers" in md_path.read_text(encoding="utf-8")


def test_table_2_1_and_selector_on_real_repo_records():
    records = load_all_run_records(REPO_ROOT / "results" / "runs")
    report = select_best_classifier(records, repo_root=REPO_ROOT)
    # All three trial sets are in results/runs/ (2026-12-21): decided.
    assert report["complete"] is True
    assert report["best_classifier"] == "efficient_cnn"
    resnet = report["per_classifier"]["resnet"]
    assert resnet["finished_m1_trials_reused"] == 3
    assert resnet["best_run_id"] == "resnet_t02_lr1e-3"
    assert resnet["best_val_macro_f1"] == pytest.approx(0.7751, abs=1e-4)
    assert resnet["best_learning_rate"] == 0.001

    rows = table_2_1_rows(records, repo_root=REPO_ROOT)
    by_model = {row["model"]: row for row in rows}
    assert by_model["ResNet-type classifier"]["val_macro_f1"] == pytest.approx(
        0.7751, abs=1e-4
    )
    eff = by_model["Efficient CNN classifier"]
    assert eff["status"] == "complete"
    assert eff["selected_run"] == "effnet_t08_lr3e-3_nose"
    assert eff["trials"] == 8
    assert eff["val_macro_f1"] == pytest.approx(0.7817, abs=1e-4)
    vit = by_model["ViT classifier"]
    assert vit["status"] == "complete"
    assert vit["selected_run"] == "vit_t04_patch4"
    assert vit["trials"] == 7
    assert vit["val_macro_f1"] == pytest.approx(0.6365, abs=1e-4)
    assert by_model["Linear probe (frozen VAE encoder)"]["selected_run"] == "probe_linear_t7"
    assert by_model["MLP probe (frozen VAE encoder)"]["selected_run"] == "probe_mlp_t5"
    assert by_model["Fine-tuned encoder"]["selected_run"] == "finetune_t03_lr1e-3"
    supervised = by_model["Supervised baseline (encoder architecture, random init)"]
    assert supervised["selected_run"] == "supervised_t07_h512"
    pretrained = by_model["Pretrained reference (ResNet50, ImageNet weights)"]
    assert pretrained["selected_run"] == "ref_t5"
    assert pretrained["trials"] == 8
    assert pretrained["val_macro_f1"] == pytest.approx(0.9375, abs=1e-4)


def test_cli_collect_table_2_1_dry_run_writes_nothing(tmp_path: Path, capsys):
    exit_code = main(
        [
            "collect-table-2-1",
            "--config",
            str(CONFIG_PATH),
            "--runs-dir",
            str(REPO_ROOT / "results" / "runs"),
            "--tables-dir",
            str(tmp_path / "tables"),
            "--dry-run",
        ]
    )
    assert exit_code == 0
    output = capsys.readouterr().out
    assert "resnet_t02_lr1e-3" in output
    assert "effnet_t08_lr3e-3_nose" in output
    assert "vit_t04_patch4" in output
    assert "Dry run: nothing written." in output
    assert not (tmp_path / "tables").exists()

    exit_code = main(
        [
            "collect-table-2-1",
            "--config",
            str(CONFIG_PATH),
            "--runs-dir",
            str(REPO_ROOT / "results" / "runs"),
            "--tables-dir",
            str(tmp_path / "tables"),
        ]
    )
    assert exit_code == 0
    assert (tmp_path / "tables" / "table_2_1_classifiers.csv").is_file()
    assert (tmp_path / "tables" / "table_2_1_classifiers.md").is_file()


def test_test_evaluation_guard_refuses_without_confirmation():
    config = _config()
    with pytest.raises(PermissionError, match="TEST"):
        evaluate_test_once(config, confirm_test_once=False)


def test_dry_run_writes_nothing(tmp_path: Path):
    config = _config()
    config["output"]["runs_dir"] = str(tmp_path / "runs")
    planned = stage1_runs(config)[0]
    result = run_one(config, planned, dry_run=True, repo_root=REPO_ROOT)
    assert result["status"] == "dry_run"
    assert not (tmp_path / "runs").exists()


def test_cli_list_and_collect_without_records(tmp_path: Path, capsys):
    assert main(["list", "--stage", "1", "--config", str(CONFIG_PATH)]) == 0
    output = capsys.readouterr().out
    assert "25 run(s)" in output

    empty_runs = tmp_path / "runs"
    empty_runs.mkdir()
    exit_code = main(
        [
            "collect",
            "--config",
            str(CONFIG_PATH),
            "--runs-dir",
            str(empty_runs),
            "--tables-dir",
            str(tmp_path / "tables"),
            "--figures-dir",
            str(tmp_path / "figures"),
        ]
    )
    assert exit_code == 2
    assert "NoRunRecordsError" in capsys.readouterr().out
    assert not (tmp_path / "tables").exists()


def test_synthetic_records_round_trip_through_json(tmp_path: Path):
    config = _config()
    records = _full_records(config)
    for record in records:
        path = tmp_path / f"{record['run_id']}.json"
        path.write_text(json.dumps(record), encoding="utf-8")
    from src.experiments.run_optimizers import load_run_records

    loaded = load_run_records(tmp_path)
    assert len(loaded) == 45
    assert select_overall_winner(config, loaded)["winner"]["optimizer"] == "adamw"


def test_selector_recognises_member4_effnet_records():
    # Member 4's real record shape (verified on Milestone2,
    # 2026-12-21): effnet_* run IDs, model_name "efficient_cnn",
    # study m2_classifiers, table 2.1. Synthetic scores mirror the
    # verified standings; fixtures only, never written to results/.
    records = [
        _m1_resnet_record("resnet_t02_lr1e-3", 0.7751, 0.001),
        {
            "run_id": "effnet_t08_lr3e-3_nose",
            "member": "Member 4",
            "study": "m2_classifiers",
            "table_id": "2.1",
            "model_name": "efficient_cnn",
            "status": "early_stopped",
            "metrics": {"best_val_detailed": {"macro_f1": 0.7817, "accuracy": 0.7755}},
        },
        _m2_trial("vit_t04_patch4", "vit_classifier", 0.6365),
    ]
    report = select_best_classifier(records, repo_root=REPO_ROOT)
    assert report["complete"] is True
    assert report["best_classifier"] == "efficient_cnn"
    eff = report["per_classifier"]["efficient_cnn"]
    assert eff["finished_trials"] == 1
    assert eff["best_run_id"] == "effnet_t08_lr3e-3_nose"
    rows = table_2_1_rows(records, repo_root=REPO_ROOT)
    row = next(r for r in rows if r["model"] == "Efficient CNN classifier")
    assert row["status"] == "complete"
    assert row["selected_run"] == "effnet_t08_lr3e-3_nose"
    assert row["val_macro_f1"] == 0.7817


# --- --resume semantics (Colab bug 2026-12-21) ---------------------------
# `run --stage 1 --optimizer adamw --resume` on fresh runs failed all 5
# with "resume=True but no latest checkpoint exists" from the Trainer.
# --resume must mean: skip finished, resume interrupted, start fresh
# otherwise. These tests drive run_one with a fake Trainer (no TF/GPU)
# and assert which resume flag the Trainer actually receives.


def _fake_trainer_harness(tmp_path: Path, monkeypatch):
    """Config/planned pointing at tmp dirs + fake TF/trainer modules.

    Returns (config, planned, captured_trainer_configs).
    """
    import src.experiments.run_optimizers as runner

    config = _config()
    runs_dir = tmp_path / "runs"
    config["output"]["runs_dir"] = str(runs_dir)
    config["output"]["checkpoint_root"] = str(tmp_path / "checkpoints")
    for key, name in (
        ("npz_path", "subset_64.npz"),
        ("train_csv", "train_indices.csv"),
        ("val_csv", "val_indices.csv"),
    ):
        path = tmp_path / name
        path.write_bytes(b"fixture")
        config["data"][key] = str(path)
    planned = next(
        run
        for run in stage1_runs(config)
        if run["optimizer"] == "adamw" and run["learning_rate"] == 0.003
    )

    captured = []

    class FakeTrainerConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class FakeRecorder:
        def __init__(self):
            self.data = {"status": "completed", "metrics": {}}

        def update(self, **kwargs):
            self.data.update(kwargs)

    class FakeTrainer:
        def __init__(self, **kwargs):
            captured.append(kwargs["config"])
            self.recorder = FakeRecorder()

        def fit(self):
            return {
                "status": "completed",
                "training": {"steps_completed": 10},
                "metrics": {},
            }

    class FakeModel:
        trainable_variables = []

        def count_params(self):
            return 100

        def save_weights(self, path):
            Path(path).write_bytes(b"weights")

    fake_tf = types.ModuleType("tensorflow")
    fake_tf.keras = types.SimpleNamespace(
        utils=types.SimpleNamespace(set_random_seed=lambda seed: None)
    )
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)
    monkeypatch.setitem(sys.modules, "numpy", types.ModuleType("numpy"))

    def _module(name, **attrs):
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)

    _module(
        "src.data.classifier_data",
        load_split_arrays=lambda *a, **k: ([], []),
        make_tf_datasets=lambda **k: (None, None, 11031, 1225),
    )
    _module(
        "src.data.transforms",
        make_classifier_train_batch_transform=lambda **k: None,
    )
    _module(
        "src.training.optimizers",
        build_optimizer_from_config=lambda *a, **k: object(),
    )
    _module("src.training.run_record", validate_run_record=lambda *a, **k: None)
    _module(
        "src.training.trainer",
        Trainer=FakeTrainer,
        TrainerConfig=FakeTrainerConfig,
    )
    monkeypatch.setattr(runner, "build_classifier", lambda *a, **k: FakeModel())
    monkeypatch.setattr(runner, "_step_functions", lambda: (None, None))
    monkeypatch.setattr(
        runner,
        "_detailed_metrics",
        lambda *a, **k: {"accuracy": 0.5, "macro_f1": 0.5},
    )
    return config, planned, captured


def test_resume_on_fresh_run_starts_fresh(tmp_path: Path, monkeypatch):
    config, planned, captured = _fake_trainer_harness(tmp_path, monkeypatch)
    result = run_one(config, planned, resume=True, repo_root=REPO_ROOT)
    assert result["status"] == "completed"
    assert len(captured) == 1
    # No checkpoint exists yet, so the Trainer must NOT be told to resume.
    assert captured[0].resume is False


def test_resume_on_interrupted_run_resumes(tmp_path: Path, monkeypatch):
    import yaml

    import src.experiments.run_optimizers as runner

    config, planned, captured = _fake_trainer_harness(tmp_path, monkeypatch)
    run_id = planned["run_id"]
    runs_dir = Path(config["output"]["runs_dir"])
    runs_dir.mkdir(parents=True)
    # Interrupted run: unfinished record + matching effective config +
    # a latest checkpoint in the CheckpointManager layout.
    (runs_dir / f"{run_id}.json").write_text(
        json.dumps({"run_id": run_id, "status": "running"}), encoding="utf-8"
    )
    effective = runner._effective_config(config, planned)
    (runs_dir / f"{run_id}_config.yaml").write_text(
        yaml.safe_dump(effective, sort_keys=False), encoding="utf-8"
    )
    latest = Path(config["output"]["checkpoint_root"]) / run_id / "latest"
    latest.mkdir(parents=True)
    (latest / "checkpoint").write_text(
        'model_checkpoint_path: "ckpt-100"\n', encoding="utf-8"
    )
    (latest / "ckpt-100.index").write_bytes(b"index")

    result = run_one(config, planned, resume=True, repo_root=REPO_ROOT)
    assert result["status"] == "completed"
    assert len(captured) == 1
    assert captured[0].resume is True


def test_resume_skips_finished_run(tmp_path: Path, monkeypatch):
    config, planned, captured = _fake_trainer_harness(tmp_path, monkeypatch)
    runs_dir = Path(config["output"]["runs_dir"])
    runs_dir.mkdir(parents=True)
    finished = {"run_id": planned["run_id"], "status": "early_stopped"}
    (runs_dir / f"{planned['run_id']}.json").write_text(
        json.dumps(finished), encoding="utf-8"
    )
    result = run_one(config, planned, resume=True, repo_root=REPO_ROOT)
    assert result == finished
    assert captured == []  # Trainer never constructed
