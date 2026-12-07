"""Per-class analysis of the SELECTED probes on VAL (Member 3).

Uses only TRAIN (for the standardiser) and VAL. TEST is never loaded here.
Run from the repository root after the probes have been trained:

    python -m src.analysis.probe_report --weights checkpoints/vae_z256.weights.h5 --latent_dim 256

For each selected probe (results/probe_linear_selected.json and
results/probe_mlp_selected.json) it writes
    results/figures/<run>_val_confusion.png
and one summary, results/probe_val_per_class.json, with precision / recall / F1
per class, the easiest and hardest class by F1, and the five most common
confusions. It also checks that the numbers reproduce the ones recorded in the
selected file, so the pipeline is verified end to end.
"""
import argparse
import json
import os

import numpy as np

from src.analysis import probes as P
from src.analysis.latent import CLASS_NAMES


def per_class_metrics(y_true, y_pred, num_classes=P.NUM_CLASSES):
    """Precision, recall, F1 and support for every class (0 when undefined)."""
    cm = P.confusion_matrix(y_true, y_pred, num_classes)
    out = []
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        out.append({"precision": float(prec), "recall": float(rec), "f1": float(f1),
                    "support": int(cm[c, :].sum())})
    return out, cm


def top_confusions(cm, top=5):
    """Most frequent (true -> predicted) mistakes, as (true, pred, count)."""
    pairs = [(i, j, int(cm[i, j])) for i in range(cm.shape[0])
             for j in range(cm.shape[1]) if i != j and cm[i, j] > 0]
    pairs.sort(key=lambda t: -t[2])
    return pairs[:top]


def plot_confusion(cm, out_path, title, names=CLASS_NAMES):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(norm, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    for i in range(norm.shape[0]):
        for j in range(norm.shape[1]):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] < 0.6 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="frozen VAE weights")
    ap.add_argument("--latent_dim", type=int, required=True)
    ap.add_argument("--selected", nargs="+",
                    default=["results/probe_linear_selected.json", "results/probe_mlp_selected.json"])
    ap.add_argument("--checkpoint_dir", default="checkpoints")
    ap.add_argument("--out_dir", default="results/figures")
    ap.add_argument("--summary", default="results/probe_val_per_class.json")
    ap.add_argument("--npz", default="data/processed/subset_64.npz")
    ap.add_argument("--train_csv", default="data/splits/train_indices.csv")
    ap.add_argument("--val_csv", default="data/splits/val_indices.csv")
    ap.add_argument("--cache_dir", default="checkpoints/cache")
    ap.add_argument("--recompute", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    xtr, _ytr, xva, yva = P.load_means(args)
    mu, sd = P.fit_standardizer(xtr)                      # TRAIN statistics only
    xva_s = P.apply_standardizer(xva, mu, sd)

    summary = {}
    for path in args.selected:
        sel = json.load(open(path))
        run = sel["selected_run"]
        model = "linear" if "linear" in run else "mlp"
        net = P.build_probe(model, args.latent_dim, sel["config"])
        net.load_weights(os.path.join(args.checkpoint_dir, sel["probe_weights"]))
        pred = np.argmax(net.predict(xva_s, batch_size=1024, verbose=0), axis=1)

        acc, f1 = P.accuracy(yva, pred), P.macro_f1(yva, pred)
        rows, cm = per_class_metrics(yva, pred)
        order = sorted(range(len(rows)), key=lambda c: rows[c]["f1"])
        rec = sel["metrics_val"]
        reproduces = abs(acc - rec["accuracy"]) < 0.01 and abs(f1 - rec["macro_f1"]) < 0.01
        summary[run] = {
            "accuracy": acc, "macro_f1": f1,
            "recorded_accuracy": rec["accuracy"], "recorded_macro_f1": rec["macro_f1"],
            "reproduces_recorded_numbers": bool(reproduces),
            "per_class": {CLASS_NAMES[c]: rows[c] for c in range(len(rows))},
            "easiest_class_by_f1": CLASS_NAMES[order[-1]],
            "hardest_class_by_f1": CLASS_NAMES[order[0]],
            "top_confusions": [{"true": CLASS_NAMES[i], "predicted": CLASS_NAMES[j], "count": n}
                               for i, j, n in top_confusions(cm)],
        }
        plot_confusion(cm, os.path.join(args.out_dir, f"{run}_val_confusion.png"),
                       f"{run}: VAL confusion matrix (row-normalised)")
        print(f"\n{run}: VAL acc {acc:.4f}  macro-F1 {f1:.4f}  "
              f"(recorded {rec['accuracy']:.4f} / {rec['macro_f1']:.4f}; reproduces: {reproduces})")
        for c in range(len(rows)):
            r = rows[c]
            print(f"  {CLASS_NAMES[c]:<16} P {r['precision']:.2f}  R {r['recall']:.2f}  "
                  f"F1 {r['f1']:.2f}  n={r['support']}")
        print(f"  easiest: {summary[run]['easiest_class_by_f1']}   "
              f"hardest: {summary[run]['hardest_class_by_f1']}")
        for t in summary[run]["top_confusions"]:
            print(f"  confusion: {t['true']} -> {t['predicted']}  x{t['count']}")

    os.makedirs(os.path.dirname(args.summary) or ".", exist_ok=True)
    with open(args.summary, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nsaved {args.summary} and the confusion figures in {args.out_dir}")
    return summary


if __name__ == "__main__":
    main()
