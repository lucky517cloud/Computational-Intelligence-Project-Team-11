"""FINAL evaluation on TEST: confusion matrix and the TEST row of Table 1.3 (Member 3).

!!  Run this ONLY after every choice has been made on VAL (probe settings frozen,
!!  the best classifier of Table 1.3 agreed by the team). Each final model is
!!  evaluated on TEST once. The script therefore
!!    * needs --final,
!!    * needs an explicit --test_csv (there is no default path),
!!    * refuses to run again if the result file already exists.

Mode A: the selected probes (frozen VAE encoder + probe trained on TRAIN)

    python -m src.analysis.evaluate_test --final --test_csv data/splits/test_indices.csv \
        --weights checkpoints/vae_z256.weights.h5 --latent_dim 256 \
        --selected results/probe_linear_selected.json results/probe_mlp_selected.json

Mode B: another team member's best classifier (the team picks it on VAL). Give its
TEST predictions as an .npz file with the arrays y_true and y_pred:

    python -m src.analysis.evaluate_test --final --name finetuned_encoder \
        --predictions path/to/test_predictions.npz

Outputs: results/test/<run>_test.json (accuracy, macro-F1, per-class numbers, the most
confused pair) and results/figures/<run>_test_confusion.png.
"""
import argparse
import csv
import json
import os
import time

import numpy as np

from src.analysis import probe_report as R
from src.analysis import probes as P
from src.analysis.latent import CLASS_NAMES


def most_confused_pair(cm):
    """Two classes confused with each other most often (both directions added)."""
    best, pair = -1, None
    for a in range(cm.shape[0]):
        for b in range(a + 1, cm.shape[0]):
            n = int(cm[a, b] + cm[b, a])
            if n > best:
                best, pair = n, (a, b)
    return {"classes": [CLASS_NAMES[pair[0]], CLASS_NAMES[pair[1]]], "errors": best,
            "a_predicted_as_b": int(cm[pair[0], pair[1]]), "b_predicted_as_a": int(cm[pair[1], pair[0]])}


def guard_output(path):
    if os.path.exists(path):
        raise FileExistsError(
            f"{path} already exists. TEST must be used once per final model; "
            "do not run it again to change a decision.")


def assert_test_csv(csv_path):
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    splits = {r.get("split", "test").strip().lower() for r in rows}
    if splits != {"test"}:
        raise ValueError(f"{csv_path} should contain only TEST rows, found splits {sorted(splits)}")


def summarise(y_true, y_pred, name, extra=None):
    rows, cm = R.per_class_metrics(y_true, y_pred)
    out = {"run_name": f"{name}_test", "evaluated_model": name, "split": "test", "table_id": "1.3",
           "metrics_test": {"accuracy": P.accuracy(y_true, y_pred), "macro_f1": P.macro_f1(y_true, y_pred)},
           "n_images": int(len(y_true)),
           "per_class": {CLASS_NAMES[c]: rows[c] for c in range(len(rows))},
           "most_confused_pair": most_confused_pair(cm),
           "top_confusions": [{"true": CLASS_NAMES[i], "predicted": CLASS_NAMES[j], "count": n}
                              for i, j, n in R.top_confusions(cm)],
           "git_commit": P.git_commit()}
    out.update(extra or {})
    return out, cm


def encode_test_means(args):
    """Encode TEST images with the frozen VAE encoder (the only place TEST images are read)."""
    from src.analysis import latent as L
    from src.analysis.data_utils import load_split
    from src.models.vae.vae import VAE
    assert_test_csv(args.test_csv)
    images, labels = load_split(args.npz, args.test_csv, allow_test=True)
    vae = VAE(latent_dim=args.latent_dim)
    vae(images[:1])
    vae.load_weights(args.weights)
    return L.encode_means(vae.encode, images), labels


def evaluate_probes(args):
    xtr, _ytr, _xva, _yva = P.load_means(args)               # TRAIN statistics only
    mu, sd = P.fit_standardizer(xtr)
    xte, yte = encode_test_means(args)
    xte_s = P.apply_standardizer(xte, mu, sd)
    results = {}
    for path in args.selected:
        sel = json.load(open(path))
        run = sel["selected_run"]
        out_json = os.path.join(args.out_dir, f"{run}_test.json")
        guard_output(out_json)
        model = "linear" if "linear" in run else "mlp"
        net = P.build_probe(model, args.latent_dim, sel["config"])
        net.load_weights(os.path.join(args.checkpoint_dir, sel["probe_weights"]))
        t0 = time.time()
        pred = np.argmax(net.predict(xte_s, batch_size=1024, verbose=0), axis=1)
        infer = time.time() - t0
        summary, cm = summarise(yte, pred, run, {"inference_time_sec_test": infer,
                                                 "parameters": int(net.count_params()),
                                                 "metrics_val": sel["metrics_val"]})
        results[run] = (summary, cm, out_json)
    return results


def evaluate_predictions(args):
    d = np.load(args.predictions)
    out_json = os.path.join(args.out_dir, f"{args.name}_test.json")
    guard_output(out_json)
    summary, cm = summarise(d["y_true"], d["y_pred"], args.name)
    return {args.name: (summary, cm, out_json)}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true",
                    help="required: confirms all choices were made on VAL")
    ap.add_argument("--test_csv", default=None, help="TEST index file (mode A)")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--latent_dim", type=int, default=None)
    ap.add_argument("--selected", nargs="+", default=None, help="selected-probe JSON files (mode A)")
    ap.add_argument("--predictions", default=None, help=".npz with y_true, y_pred (mode B)")
    ap.add_argument("--name", default=None, help="model name for mode B")
    ap.add_argument("--checkpoint_dir", default="checkpoints")
    ap.add_argument("--out_dir", default="results/test")
    ap.add_argument("--figure_dir", default="results/figures")
    ap.add_argument("--npz", default="data/processed/subset_64.npz")
    ap.add_argument("--train_csv", default="data/splits/train_indices.csv")
    ap.add_argument("--val_csv", default="data/splits/val_indices.csv")
    ap.add_argument("--cache_dir", default="checkpoints/cache")
    ap.add_argument("--recompute", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.final:
        raise SystemExit("Refusing to touch TEST without --final. Read the top of this file first.")
    if args.predictions:
        if not args.name:
            raise SystemExit("--name is required with --predictions")
        results = evaluate_predictions(args)
    else:
        if not (args.test_csv and args.weights and args.latent_dim and args.selected):
            raise SystemExit("probe mode needs --test_csv, --weights, --latent_dim and --selected")
        results = evaluate_probes(args)

    os.makedirs(args.out_dir, exist_ok=True)
    for run, (summary, cm, out_json) in results.items():
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)
        R.plot_confusion(cm, os.path.join(args.figure_dir, f"{run}_test_confusion.png"),
                         f"{run}: TEST confusion matrix (row-normalised)")
        m = summary["metrics_test"]
        print(f"{run}: TEST acc {m['accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}  "
              f"most confused: {summary['most_confused_pair']['classes']}")
    return {run: v[0] for run, v in results.items()}


if __name__ == "__main__":
    main()
