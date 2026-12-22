"""Run the pretrained-reference trials and the single TEST evaluation (Member 1, Milestone 1).

Step 1 - trials (all on VAL):
    python src/experiments/run_reference.py --config configs/pretrained_reference.yaml
  Fine-tunes the reference once per trial in the config (max 8), writes one JSON run record
  per trial to results/runs/ref_<trial>.json, then writes results/ref_selection.json (NOT in runs/: it is not a run record)
  with the trial that has the best VAL macro-F1. Trials whose record exists are skipped, so
  a Colab session that dies can simply be restarted.

Step 2 - TEST, exactly once, after the trial choice is final:
    python src/experiments/run_reference.py --config configs/pretrained_reference.yaml --test
  Loads the best trial's weights, evaluates on TEST once, writes results/runs/ref_test.json.
  It refuses to run a second time.

Smoke test (random weights, 4 steps, tiny; checks the code only):  add --smoke

NOTE: this script is standalone. When Member 5's shared trainer (src/training/trainer.py,
run_record.py) is final, move the training loop and the run-record writing onto it so that
every model uses the same framework and the same record fields.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "data"))
sys.path.insert(0, str(ROOT / "src" / "models" / "classifiers"))
from dataset import find_splits_dir, load_split          # noqa: E402
#from transforms import Augmenter, AugmentConfig          # noqa: E402
from transforms import build_classifier_augmentation

MAX_TRIALS = 8                                           # brief: at most 8 hyperparameter trials


# ----------------------------------------------------------------------------- helpers
def git_commit():
    """Commit hash for the run record. If the code was not cloned with Git (for example a ZIP
    uploaded to Colab), set the environment variable GIT_COMMIT to the hash shown on GitHub."""
    env = os.environ.get("GIT_COMMIT")
    if env:
        return env.strip()
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def gpu_name():
    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        return "cpu"
    return tf.config.experimental.get_device_details(gpus[0]).get("device_name", "gpu")


def reset_gpu_peak():
    import tensorflow as tf
    if tf.config.list_physical_devices("GPU"):
        tf.config.experimental.reset_memory_stats("GPU:0")


def peak_gpu_mb():
    import tensorflow as tf
    if not tf.config.list_physical_devices("GPU"):
        return None
    return tf.config.experimental.get_memory_info("GPU:0")["peak"] / 2 ** 20


def evaluate(model, x, y, batch_size=128):
    """Top-1 accuracy, macro-F1 and inference time per image (seconds) on (x, y)."""
    t0 = time.time()
    logits = model.predict(x, batch_size=batch_size, verbose=0)
    seconds = time.time() - t0
    pred = np.argmax(logits, axis=1)
    return {"accuracy": float((pred == y).mean()),
            "macro_f1": float(f1_score(y, pred, average="macro")),
            "inference_s_per_image": seconds / len(x)}


def batches(x, y, batch_size, augmenter, rng):
    """Endless stream of augmented training batches (shuffled each pass)."""
    import tensorflow as tf

    while True:
        order = rng.permutation(len(x))

        for i in range(0, len(order) - batch_size + 1, batch_size):
            idx = order[i:i + batch_size]

            # Convert uint8 images to float32.
            # Keep the original 0-255 range expected by the pretrained model.
            xb = tf.convert_to_tensor(x[idx], dtype=tf.float32)

            # Apply the shared classifier augmentation.
            xb = augmenter(xb, training=True)

            yield xb.numpy(), y[idx]


def write_json(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2))


# ----------------------------------------------------------------------------- one trial
def run_trial(cfg, trial, data, ckpt_dir, member):
    import keras
    from pretrained_reference import build_reference

    tr, ref = cfg["training"], cfg["reference"]
    x_tr, y_tr, x_va, y_va = data
    keras.utils.set_random_seed(tr["seed"])
    rng = np.random.default_rng(tr["seed"])
    model = build_reference(ref["num_classes"], trial["input_size"], ref["backbone"],
                            ref["weights"], ref.get("dropout", 0.2))
    model.compile(optimizer=keras.optimizers.Adam(trial["lr"]),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    augmentation = build_classifier_augmentation(
        seed=tr["seed"]
    )

    stream = batches(
        x_tr,
        y_tr,
        tr["batch_size"],
        augmentation,
        rng
    )

    reset_gpu_peak()
    best, best_step, bad_evals, history, step = -1.0, 0, 0, [], 0
    ckpt = Path(ckpt_dir) / f"ref_{trial['name']}.weights.h5"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    while step < tr["max_steps"]:
        xb, yb = next(stream)
        loss = float(model.train_on_batch(xb, yb))
        step += 1
        if step % tr["eval_every"] == 0 or step == tr["max_steps"]:
            m = evaluate(model, x_va, y_va)
            history.append({"step": step, "train_loss": loss, "val_accuracy": m["accuracy"],
                            "val_macro_f1": m["macro_f1"]})
            if m["macro_f1"] > best:
                best, best_step, bad_evals = m["macro_f1"], step, 0
                model.save_weights(ckpt)                         # keep the best weights
                best_metrics = m
            else:
                bad_evals += 1
                if bad_evals >= tr["patience"]:                  # early stopping on VAL macro-F1
                    break
    train_seconds = time.time() - t_start

    return {
        "run": f"ref_{trial['name']}", "member": member, "commit": git_commit(),
        "seed": tr["seed"], "config": {"reference": ref, "training": tr, "trial": trial},
        "gpu": gpu_name(), "train_time_s": train_seconds, "peak_gpu_mb": peak_gpu_mb(),
        "parameters": int(model.count_params()), "steps_run": step, "best_step": best_step,
        "checkpoint": str(ckpt),
        "val_accuracy": best_metrics["accuracy"], "val_macro_f1": best_metrics["macro_f1"],
        "inference_s_per_image": best_metrics["inference_s_per_image"],
        "history": history,
    }


# ----------------------------------------------------------------------------- main
def load_config(path, smoke):
    cfg = yaml.safe_load(Path(path).read_text())
    if len(cfg["trials"]) > MAX_TRIALS:
        raise ValueError(f"{len(cfg['trials'])} trials: the brief allows at most {MAX_TRIALS}")
    if smoke:                                            # tiny, offline version for code tests
        cfg["reference"]["weights"] = None
        cfg["training"].update(max_steps=4, eval_every=2, patience=2, batch_size=8)
        cfg["trials"] = [dict(cfg["trials"][0], input_size=64)]
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "pretrained_reference.yaml"))
    ap.add_argument("--npz", default=str(ROOT / "data" / "processed" / "subset_64.npz"))
    ap.add_argument("--splits", default=None, help="folder with the split CSVs (auto-detected)")
    ap.add_argument("--runs-dir", default=str(ROOT / "results" / "runs"))
    ap.add_argument("--ckpt-dir", default=str(ROOT / "checkpoints"))
    ap.add_argument("--member", default="member1", help="name written into the run records")
    ap.add_argument("--test", action="store_true", help="final evaluation on TEST (once)")
    ap.add_argument("--smoke", action="store_true", help="tiny run with random weights")
    a = ap.parse_args(argv)

    cfg = load_config(a.config, a.smoke)
    splits = Path(a.splits) if a.splits else find_splits_dir(ROOT)
    runs = Path(a.runs_dir)

    if a.test:                                            # ---- TEST, exactly once ----
        out = runs / "ref_test.json"
        if out.exists():
            raise SystemExit(f"{out} already exists: TEST must be evaluated only once.")
        sel = json.loads((runs.parent / "ref_selection.json").read_text())
        from pretrained_reference import build_reference
        trial = next(t for t in cfg["trials"] if t["name"] == sel["best_trial"])
        ref = cfg["reference"]
        model = build_reference(ref["num_classes"], trial["input_size"], ref["backbone"],
                                ref["weights"], ref.get("dropout", 0.2))
        model.load_weights(sel["checkpoint"])
        x_te, y_te = load_split(a.npz, splits / "test_indices.csv", "uint8", final_eval=True)
        m = evaluate(model, x_te.astype(np.float32), y_te)
        write_json(out, {"run": "ref_test", "member": a.member, "commit": git_commit(),
                         "trial": sel["best_trial"], "gpu": gpu_name(),
                         "parameters": int(model.count_params()),
                         "test_accuracy": m["accuracy"], "test_macro_f1": m["macro_f1"],
                         "inference_s_per_image": m["inference_s_per_image"]})
        print("TEST:", m)
        return

    # ---- trials on VAL ----
    x_tr, y_tr = load_split(a.npz, splits / "train_indices.csv", "uint8")
    x_va, y_va = load_split(a.npz, splits / "val_indices.csv", "uint8")
    data = (x_tr, y_tr, x_va.astype(np.float32), y_va)
    for trial in cfg["trials"]:
        record_path = runs / f"ref_{trial['name']}.json"
        if record_path.exists():
            print(f"skip {trial['name']}: record exists")
            continue
        rec = run_trial(cfg, trial, data, a.ckpt_dir, a.member)
        write_json(record_path, rec)
        print(f"{trial['name']}: VAL macro-F1 {rec['val_macro_f1']:.4f} "
              f"acc {rec['val_accuracy']:.4f} in {rec['train_time_s']:.0f}s")

    records = [json.loads(p.read_text()) for p in sorted(runs.glob("ref_t*.json"))]
    best = max(records, key=lambda r: r["val_macro_f1"])
    write_json(runs.parent / "ref_selection.json", {
        "best_trial": best["config"]["trial"]["name"], "val_macro_f1": best["val_macro_f1"],
        "checkpoint": best["checkpoint"], "n_trials": len(records),
        "rule": "highest VAL macro-F1 (decided on VAL only)"})
    print("best trial:", best["config"]["trial"]["name"], best["val_macro_f1"])


if __name__ == "__main__":
    main()
