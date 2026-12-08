"""Measure inference time of trained classifiers on VAL (Member 4).

    python -m src.tools.measure_inference --run-ids <run_id> ... --runs-dir <folder with *_config.yaml>

Times a full forward pass (images -> logits, eager Keras, batch size from the run config) over
the VAL split, images already in memory. Warm-up pass excluded; reports the median of N passes.
Writes inference_time_sec_val and inference_measure into results/runs/<run_id>.json.
Needs a GPU, so the number matches the hardware of the training runs. Never reads TEST.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import tensorflow as tf
import yaml

from src.data.classifier_data import load_split_arrays
from src.experiments.run_classifiers import build_model
from src.training.run_record import utc_timestamp, write_json


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-ids", nargs="+", required=True)
    ap.add_argument("--runs-dir", required=True, help="folder holding <run_id>_config.yaml")
    ap.add_argument("--records-dir", default="results/runs", help="folder whose <run_id>.json is updated")
    ap.add_argument("--repeats", type=int, default=7)
    a = ap.parse_args(argv)

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise SystemExit("No GPU visible. Switch the runtime to a T4 GPU and try again.")
    gpu_name = tf.config.experimental.get_device_details(gpus[0]).get("device_name", gpus[0].name)

    for rid in a.run_ids:
        with open(Path(a.runs_dir) / f"{rid}_config.yaml", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        model, _, _ = build_model(cfg, load_pretrained=False)
        weights = Path(cfg["output"]["checkpoint_root"]) / rid / f"{rid}_best.weights.h5"
        model.load_weights(str(weights))
        x, _ = load_split_arrays(cfg["data"]["npz_path"], cfg["data"]["val_csv"], allow_test=False)
        bs = int(cfg["data"]["batch_size"])
        batches = [tf.convert_to_tensor(x[i:i + bs]) for i in range(0, len(x), bs)]

        def one_pass():
            t0 = time.perf_counter()
            for b in batches:
                model(b, training=False).numpy()
            return time.perf_counter() - t0

        one_pass()
        times = [one_pass() for _ in range(a.repeats)]
        med = statistics.median(times)

        path = Path(a.records_dir) / f"{rid}.json"
        with open(path, encoding="utf-8") as f:
            rec = json.load(f)
        rec["inference_time_sec_val"] = med
        rec["inference_time_per_image_ms"] = 1000.0 * med / len(x)
        rec["inference_measure"] = {
            "split": "VAL", "num_images": int(len(x)), "batch_size": bs, "repeats": a.repeats,
            "statistic": "median of full passes after one warm-up pass",
            "includes": "eager Keras forward pass, images already in memory",
            "device": gpu_name, "measured_at": utc_timestamp()}
        write_json(path, rec)
        print(f"{rid}: {med:.3f} s for {len(x)} VAL images "
              f"({1000.0 * med / len(x):.2f} ms/image) on {gpu_name}; "
              f"spread {min(times):.3f}-{max(times):.3f} s")


if __name__ == "__main__":
    main()
