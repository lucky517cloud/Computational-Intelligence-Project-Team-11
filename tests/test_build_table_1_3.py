import json

from src.tools import build_table_1_3 as T


def _write(d, name, record):
    (d / f"{name}.json").write_text(json.dumps(record))


def _fixture(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    for i, f1 in enumerate([0.40, 0.45, 0.43], start=1):                # Member 3 layout
        _write(runs, f"probe_mlp_t{i}", {
            "run_name": f"probe_mlp_t{i}", "study": "probe_mlp", "hardware": "Tesla T4",
            "metrics_val": {"accuracy": f1 + 0.01, "macro_f1": f1}, "parameters": 136714,
            "training_time_sec": 11.4, "inference_time_sec_val": 0.29, "peak_gpu_memory_mb": 26.0})
    for i, f1 in enumerate([0.60, 0.68], start=1):                      # shared framework layout
        _write(runs, f"supervised_t0{i}_x", {
            "run_id": f"supervised_t0{i}_x", "study": "m1_classifiers",
            "hardware": {"gpu_devices": [{"name": "Tesla T4"}]},
            "metrics": {"best_val_detailed": {"accuracy": f1 + 0.005, "macro_f1": f1}},
            "training": {"parameter_count": 1573962, "run_duration_seconds": 258.5,
                         "peak_gpu_memory_mb": 1697.5}})
    _write(runs, "vae_default", {"run_name": "vae_default", "study": "vae_settings",
                                 "metrics_val": {"kl": 1.0}})
    return runs


def test_best_trial_per_model_and_empty_cells(tmp_path):
    runs = _fixture(tmp_path)
    test_dir = tmp_path / "test"
    rows, warnings = T.build_rows(str(runs), str(test_dir))
    by = {r["model"]: r for r in rows}
    assert [r["model"] for r in rows] == ["MLP probe (frozen VAE encoder)", "Supervised baseline"]
    mlp, sup = by["MLP probe (frozen VAE encoder)"], by["Supervised baseline"]
    assert mlp["selected_run"] == "probe_mlp_t2" and mlp["trials"] == 3
    assert mlp["trainable_parameters"] == 136714 and mlp["inference_time_sec_val"] == "0.290"
    assert sup["selected_run"] == "supervised_t02_x" and sup["val_macro_f1"] == "0.6800"
    assert sup["peak_gpu_memory_mb"] == "1697.5" and sup["hardware"] == "Tesla T4"
    assert sup["inference_time_sec_val"] == ""                          # never invented
    assert sup["test_accuracy"] == "" and sup["test_macro_f1"] == ""
    assert any("no inference time" in w for w in warnings)
    assert any("no TEST result" in w for w in warnings)


def test_ten_percent_runs_are_not_models_of_table_1_3(tmp_path):
    runs = _fixture(tmp_path)
    for seed in (42, 123):
        _write(runs, f"supervised_10pct_s{seed}", {
            "run_id": f"supervised_10pct_s{seed}", "study": "m1_classifiers",
            "experiment_metadata": {"label_fraction": 0.1},
            "metrics": {"best_val_detailed": {"accuracy": 0.9, "macro_f1": 0.9}}})
    rows, _ = T.build_rows(str(runs), str(tmp_path / "test"))
    assert [r["model"] for r in rows] == ["MLP probe (frozen VAE encoder)", "Supervised baseline"]
    assert rows[1]["selected_run"] == "supervised_t02_x"


def test_test_columns_are_filled_from_the_test_file(tmp_path):
    runs = _fixture(tmp_path)
    test_dir = tmp_path / "test"
    test_dir.mkdir()
    (test_dir / "supervised_t02_x_test.json").write_text(
        json.dumps({"metrics_test": {"accuracy": 0.66, "macro_f1": 0.65}}))
    rows, _ = T.build_rows(str(runs), str(test_dir))
    sup = [r for r in rows if r["model"] == "Supervised baseline"][0]
    assert sup["test_accuracy"] == "0.6600" and sup["test_macro_f1"] == "0.6500"


def test_main_writes_files(tmp_path):
    runs = _fixture(tmp_path)
    rows = T.main(["--runs_dir", str(runs), "--test_dir", str(tmp_path / "t"),
                   "--csv", str(tmp_path / "t.csv"), "--md", str(tmp_path / "t.md")])
    assert len(rows) == 2
    assert (tmp_path / "t.csv").exists() and "| Model |" in (tmp_path / "t.md").read_text()
