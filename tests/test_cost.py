"""Tests for Table 2.6 (src.evaluation.cost); pure Python, no TensorFlow."""
import json
import os

from src.evaluation import cost as K


def _write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f)


def test_field_readers_handle_all_record_layouts():
    framework = {"run_id": "vit_t01", "cumulative_training_seconds": 120.0,
                 "experiment_metadata": {"trainable_params": 10},
                 "training": {"peak_gpu_memory_mb": 50.0},
                 "inference_time_sec_val": 1.225, "hardware": {"gpu_devices": ["/physical_device:GPU:0"]}}
    probe = {"run_name": "p", "training_time_sec": 5.0, "parameters": 3, "peak_gpu_memory_mb": 1.0,
             "hardware": "Tesla T4"}
    ref = {"run": "ref_t5", "train_time_s": 9.0, "peak_gpu_mb": 7.0, "parameters": 99,
           "inference_s_per_image": 0.002, "gpu": "Tesla T4"}
    assert (K.parameters(framework), K.training_seconds(framework), K.peak_mb(framework)) == (10, 120.0, 50.0)
    assert abs(K.per_image_ms(framework) - 1.0) < 1e-9            # 1.225 s / 1225 images
    assert K.hardware(framework) == "GPU (name not recorded)"
    assert K.hardware(probe) == "Tesla T4" and K.hardware(ref) == "Tesla T4"
    assert K.training_seconds(ref) == 9.0 and abs(K.per_image_ms(ref) - 2.0) < 1e-9


def test_best_of_skips_10pct_runs_and_uses_val_f1():
    recs = {"vit_t01": {"metrics_val": {"macro_f1": 0.5}},
            "vit_t02": {"metrics_val": {"macro_f1": 0.6}},
            "vit_10pct_s42": {"metrics_val": {"macro_f1": 0.9}}}
    assert K.best_of(recs, r"vit_t\d+") == "vit_t02"
    assert K.best_of(recs, r"resnet_t\d+") is None


def test_build_rows_merges_measurements(tmp_path):
    res = tmp_path / "results"
    _write(str(res / "vae_selected.json"), {"selected_run": "vae_z256"})
    _write(str(res / "vaegan_selected.json"), {"selected_run": "vaegan_x"})
    _write(str(res / "runs/vae_z256.json"), {"run_name": "vae_z256", "training_time_sec": 60.0,
                                             "peak_gpu_memory_mb": 100.0, "hardware": "Tesla T4"})
    _write(str(res / "runs/vaegan_x.json"), {"run_name": "vaegan_x", "training_time_sec": 600.0,
                                             "peak_gpu_memory_mb": 500.0, "hardware": "Tesla T4"})
    meas = {"vae": {"parameters": 1000, "generation_ms_per_image": 0.05},
            "vaegan": {"generator_parameters": 1000, "discriminator_parameters": 200,
                       "generation_ms_per_image": 0.05}}
    rows, warnings = K.build_rows(str(res / "runs"), str(res), measurements=meas,
                                  param_csv=str(tmp_path / "none.csv"))
    by = {r["model"]: r for r in rows}
    vae = by["Convolutional VAE (chosen)"]
    gan = by["VAE-GAN (generator + discriminator)"]
    assert vae["parameters"] == "1000" and vae["time_kind"] == "generation"
    assert gan["parameters"] == "1200" and gan["training_time_min"] == "10.0"
    assert any("no run record" in w for w in warnings)              # classifiers missing here
    K.write_outputs(rows, str(tmp_path / "t.csv"), str(tmp_path / "t.md"))
    assert (tmp_path / "t.csv").read_text().startswith("model,milestone")
