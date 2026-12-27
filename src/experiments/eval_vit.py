"""Inference time and the single TEST evaluation of a trained ViT trial (Member 3, Milestone 2).

Run on Colab (T4, the same hardware as the training runs), from the repository root.

1) Safe at any time (reads VAL only): checks that the saved weights reproduce the VAL numbers of
   the run record, then measures the inference time on VAL and writes it into the run record.

    python -m src.experiments.eval_vit --run-id vit_t04_patch4 --runs-dir results/runs --measure-inference

2) TEST, ONCE, only after the team agreed on the final model (every choice was made on VAL):

    python -m src.experiments.eval_vit --run-id vit_t04_patch4 --runs-dir results/runs \
        --final-test --test-csv /content/splits/test_indices.csv

   Saves results/runs/<run_id>_test_predictions.npz (y_true, y_pred); then run
   `python -m src.analysis.evaluate_test --final --name <run_id> --predictions <that file>`.
   The script refuses to run again if the predictions file already exists, and it refuses to
   touch TEST when the weights do not reproduce the recorded VAL accuracy.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import yaml

from src.data.classifier_data import load_split_arrays
from src.experiments.run_vit_trials import build_model_from_config
from src.training.run_record import utc_timestamp, write_json


def predict_logits(model, images, batch_size):
    return np.concatenate([model(images[i:i + batch_size], training=False).numpy()
                           for i in range(0, len(images), batch_size)], axis=0)


def load_trained(cfg, run_id):
    model = build_model_from_config(cfg["model"], cfg.get("model_name", "vit_classifier"))
    weights = Path(cfg["output"]["checkpoint_root"]) / run_id / f"{run_id}_best.weights.h5"
    if not weights.exists():
        raise SystemExit(f"Weights not found: {weights} (is Google Drive mounted?)")
    model.load_weights(str(weights))
    return model


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--runs-dir", default="results/runs", help="folder with <run_id>_config.yaml and <run_id>.json")
    ap.add_argument("--npz-path", default=None, help="override the subset path of the run config")
    ap.add_argument("--val-csv", default=None, help="override the VAL index file of the run config")
    ap.add_argument("--measure-inference", action="store_true")
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--final-test", action="store_true", help="evaluate on TEST (once)")
    ap.add_argument("--test-csv", default=None, help="TEST index file (required with --final-test)")
    a = ap.parse_args(argv)
    if not (a.measure_inference or a.final_test):
        raise SystemExit("Nothing to do: pass --measure-inference and/or --final-test.")

    runs_dir = Path(a.runs_dir)
    with open(runs_dir / f"{a.run_id}_config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    record_path = runs_dir / f"{a.run_id}.json"
    with open(record_path, encoding="utf-8") as f:
        record = json.load(f)
    npz = a.npz_path or cfg["data"]["npz_path"]
    val_csv = a.val_csv or cfg["data"]["val_csv"]
    bs = int(cfg["data"]["batch_size"])
    preds_path = runs_dir / f"{a.run_id}_test_predictions.npz"
    if a.final_test and preds_path.exists():
        raise SystemExit(f"{preds_path} already exists. TEST must be used once per final model.")
    if a.final_test and not a.test_csv:
        raise SystemExit("--final-test needs an explicit --test-csv (there is no default path).")

    model = load_trained(cfg, a.run_id)
    x_val, y_val = load_split_arrays(npz, val_csv, allow_test=False)

    # Consistency check on VAL: the saved weights must reproduce the recorded VAL accuracy.
    recorded = record["metrics"]["best_val_detailed"]["accuracy"]
    now = float(np.mean(np.argmax(predict_logits(model, x_val, bs), axis=1) == y_val))
    print(f"VAL accuracy: recomputed {now:.4f} vs recorded {recorded:.4f}")
    if abs(now - recorded) > 1e-3:
        raise SystemExit("The weights/preprocessing do not reproduce the recorded VAL accuracy; "
                         "not going any further (TEST untouched).")

    if a.measure_inference:
        gpus = tf.config.list_physical_devices("GPU")
        if not gpus:
            raise SystemExit("No GPU visible. Use a T4 runtime so the number matches the training hardware.")
        gpu = tf.config.experimental.get_device_details(gpus[0]).get("device_name", gpus[0].name)
        batches = [tf.convert_to_tensor(x_val[i:i + bs]) for i in range(0, len(x_val), bs)]

        def one_pass():
            t0 = time.perf_counter()
            for b in batches:
                model(b, training=False).numpy()
            return time.perf_counter() - t0

        one_pass()  # warm-up
        times = [one_pass() for _ in range(a.repeats)]
        med = statistics.median(times)
        record["inference_time_sec_val"] = med
        record["inference_time_per_image_ms"] = 1000.0 * med / len(x_val)
        record["inference_measure"] = {
            "split": "VAL", "num_images": int(len(x_val)), "batch_size": bs, "repeats": a.repeats,
            "statistic": "median of full passes after one warm-up pass",
            "includes": "eager Keras forward pass, images already in memory",
            "device": gpu, "measured_at": utc_timestamp()}
        write_json(record_path, record)
        print(f"{a.run_id}: {med:.3f} s for {len(x_val)} VAL images "
              f"({1000.0 * med / len(x_val):.2f} ms/image) on {gpu}; spread {min(times):.3f}-{max(times):.3f} s")

    if a.final_test:
        x_test, y_test = load_split_arrays(npz, a.test_csv, allow_test=True)
        y_pred = np.argmax(predict_logits(model, x_test, bs), axis=1).astype(np.int32)
        np.savez(preds_path, y_true=y_test.astype(np.int32), y_pred=y_pred)
        print(f"TEST predictions for {len(y_test)} images saved to {preds_path}")
        print("Next: python -m src.analysis.evaluate_test --final --name "
              f"{a.run_id} --predictions {preds_path}")


if __name__ == "__main__":
    main()
