"""Tests for the Table 2.1 builder (Milestone 2, Member 3). Uses synthetic run records only."""
import csv
import json

import pytest

from src.analysis import compare_models as C


def record(run_id, f1, table_id, study, params=1000, peak=100.0, infer=None, gpu="Tesla T4"):
    r = {"run_id": run_id, "member": "t", "study": study, "table_id": table_id, "model": run_id,
         "seed": 42, "status": "completed", "cumulative_training_seconds": 60.0,
         "hardware": {"gpu_devices": [gpu]},
         "training": {"parameter_count": params, "run_duration_seconds": 60.0, "peak_gpu_memory_mb": peak},
         "metrics": {"best_val_detailed": {"accuracy": f1 + 0.001, "macro_f1": f1}},
         "experiment_metadata": {"label_fraction": 1.0}}
    if infer is not None:
        r["inference_time_sec_val"] = infer
    return r


def write(dirpath, name, obj):
    (dirpath / f"{name}.json").write_text(json.dumps(obj))


@pytest.fixture
def runs(tmp_path):
    d = tmp_path / "runs"
    d.mkdir()
    for rid, f1, tid, study in [
        ("vit_t01_default", 0.60, "2.1", "m2_classifiers"),
        ("vit_t04_patch4", 0.64, "2.1", "m2_classifiers"),
        ("resnet_t02_lr1e-3", 0.70, "2.1", "m2_classifiers"),
        ("resnet_t09_old_m1", 0.99, "1.3", "m1_classifiers"),        # M1 ResNet must not win in M2
        ("efficientcnn_t01_default", 0.66, "2.1", "m2_classifiers"),
        ("finetune_t03_lr1e-3", 0.67, "1.3", "m1_classifiers"),
        ("supervised_t07_h512", 0.69, "1.3", "m1_classifiers"),
        ("opt_adamw_lr1e-3", 0.95, "2.2", "optimiser_study"),         # optimiser study: not in Table 2.1
    ]:
        write(d, rid, record(rid, f1, tid, study, infer=0.1 if rid.startswith("vit") else None))
    write(d, "finetune_10pct_s42", record("finetune_10pct_s42", 0.5, "1.4", "label_efficiency"))
    for i in range(3):
        (d / "vit_t04_patch4.jsonl").open("a").write(json.dumps(
            {"step": 90 * (i + 1), "train_loss": 2 - i * .4, "train_accuracy": .2 + i * .1,
             "val_loss": 2.1 - i * .4, "val_accuracy": .25 + i * .1}) + "\n")
    t = tmp_path / "test"
    t.mkdir()
    (t / "vit_t04_patch4_test.json").write_text(json.dumps({"metrics_test": {"accuracy": 0.6, "macro_f1": 0.59}}))
    return tmp_path


def test_rows_pick_best_trial_per_model_and_ignore_other_tables(runs):
    rows, _ = C.build_rows(str(runs / "runs"), str(runs / "test"))
    by_run = {r["selected_run"]: r for r in rows}
    assert set(by_run) == {"finetune_t03_lr1e-3", "supervised_t07_h512", "resnet_t02_lr1e-3",
                           "efficientcnn_t01_default", "vit_t04_patch4"}
    assert by_run["resnet_t02_lr1e-3"]["milestone"] == "M2"           # not the M1 resnet record
    assert by_run["finetune_t03_lr1e-3"]["milestone"] == "M1 (reused)"
    assert by_run["vit_t04_patch4"]["trials"] == 2


def test_best_of_three_and_order(runs):
    rows, _ = C.build_rows(str(runs / "runs"), str(runs / "test"))
    assert [r["_group"] for r in rows] == ["finetune", "supervised", "resnet", "efficientcnn", "vit"]
    marks = {r["_group"]: r["best_of_three"] for r in rows}
    assert marks == {"finetune": "n/a", "supervised": "n/a", "resnet": "yes", "efficientcnn": "", "vit": ""}


def test_test_columns_and_empty_when_missing(runs):
    rows, warnings = C.build_rows(str(runs / "runs"), str(runs / "test"))
    vit = next(r for r in rows if r["selected_run"] == "vit_t04_patch4")
    assert (vit["test_accuracy"], vit["test_macro_f1"]) == ("0.6000", "0.5900")
    resnet = next(r for r in rows if r["_group"] == "resnet")
    assert resnet["test_accuracy"] == "" and resnet["inference_time_sec_val"] == ""
    assert any("resnet_t02_lr1e-3: no TEST result" in w for w in warnings)


def test_outputs_and_curves(runs):
    rows, _ = C.build_rows(str(runs / "runs"), str(runs / "test"))
    csv_path, md_path, png = runs / "t.csv", runs / "t.md", runs / "c.png"
    C.write_outputs(rows, str(csv_path), str(md_path))
    drawn, missing = C.plot_curves(rows, str(runs / "runs"), str(png))
    assert drawn == 1 and len(missing) == 2 and png.stat().st_size > 5000
    with open(csv_path, encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 5
    assert md_path.read_text().count("\n") == 7


def test_scratch_classifier_with_m1_labelled_records_is_kept(tmp_path):
    """Team decision: the ResNet trials (labelled 1.3) are reused for Table 2.1."""
    d = tmp_path / "runs"
    d.mkdir()
    write(d, "resnet_t02_lr1e-3", record("resnet_t02_lr1e-3", 0.77, "1.3", "m1_classifiers"))
    write(d, "vit_t04_patch4", record("vit_t04_patch4", 0.64, "2.1", "m2_classifiers"))
    write(d, "aug_vit_real10_s42", record("aug_vit_real10_s42", 0.5, "2.8", "augmentation"))
    rows, _ = C.build_rows(str(d), str(tmp_path / "test"))
    by_run = {r["selected_run"]: r for r in rows}
    assert set(by_run) == {"resnet_t02_lr1e-3", "vit_t04_patch4"}      # the aug run is not a model row
    assert by_run["resnet_t02_lr1e-3"]["milestone"] == "M1 (reused)"
    assert by_run["resnet_t02_lr1e-3"]["best_of_three"] == "yes"


def test_pretrained_reference_pulled_from_ref_records(tmp_path):
    """Pretrained reference uses ref_t*.json + ref_test.json, is marked upper reference TEST only,
    and is never eligible for best_of_three."""
    d = tmp_path / "runs"
    d.mkdir()
    write(d, "resnet_t02_lr1e-3", record("resnet_t02_lr1e-3", 0.77, "1.3", "m1_classifiers"))
    write(d, "ref_t1", {"run": "ref_t1", "gpu": "Tesla T4", "train_time_s": 350.0,
                        "peak_gpu_mb": 2000.0, "parameters": 23608202,
                        "val_accuracy": 0.86, "val_macro_f1": 0.86, "inference_s_per_image": 0.001})
    write(d, "ref_t5", {"run": "ref_t5", "gpu": "Tesla T4", "train_time_s": 477.2,
                        "peak_gpu_mb": 6254.2, "parameters": 23608202,
                        "val_accuracy": 0.9363, "val_macro_f1": 0.9375, "inference_s_per_image": 0.001})
    write(d, "ref_test", {"run": "ref_test", "trial": "t5", "gpu": "Tesla T4",
                          "parameters": 23608202, "test_accuracy": 0.946, "test_macro_f1": 0.9458})
    rows, warnings = C.build_rows(str(d), str(tmp_path / "test"))
    assert [r["_group"] for r in rows] == ["ref", "resnet"]
    ref, res = rows[0], rows[1]
    assert ref["selected_run"] == "ref_t5" and ref["trials"] == 2
    assert ref["milestone"] == "M1 (reused)" and ref["best_of_three"] == "n/a"
    assert "upper reference, TEST only" in ref["model"]
    assert "upper reference, TEST only" in ref["notes"]
    assert (ref["val_accuracy"], ref["val_macro_f1"]) == ("0.9363", "0.9375")
    assert (ref["test_accuracy"], ref["test_macro_f1"]) == ("0.9460", "0.9458")
    assert ref["trainable_parameters"] == 23608202 and ref["training_time_sec"] == "477.2"
    assert ref["peak_gpu_memory_mb"] == "6254.2" and ref["hardware"] == "Tesla T4"
    assert ref["inference_time_sec_val"] == "1.225"
    assert res["best_of_three"] == "yes"
    assert not any("ref_t5" in w for w in warnings)
