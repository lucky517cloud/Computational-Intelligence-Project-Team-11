"""Linear and one-hidden-layer MLP probes on FROZEN VAE latent means (Member 3).

Why the MEAN and not a sample z = mean + std * eps?
    The mean is deterministic: the same image always gives the same feature, so
    results are repeatable and the probe is not trained on random noise. A sample
    adds noise that carries no class information and blurs the decision boundary.
    The mean is also the encoder's best single summary of the image.

Rules followed (project description):
    * the encoder is frozen and used once; images are not augmented;
    * feature standardisation is FITTED on TRAIN only;
    * every choice (best trial, best epoch) is made on VAL;
    * TEST is never loaded here (data_utils.load_split blocks it);
    * at most MAX_TRIALS trials per probe type; one run record per trial.

Run on Colab (T4) from the repository root, for example:

    python -m src.analysis.probes --model linear --run_prefix probe_linear \
        --weights checkpoints/vae_z256.weights.h5 --latent_dim 256 --member "Member 3"
    python -m src.analysis.probes --model mlp --run_prefix probe_mlp \
        --weights checkpoints/vae_z256.weights.h5 --latent_dim 256 --member "Member 3"

Outputs: results/runs/<prefix>_t<N>.json (one per trial) and
results/<prefix>_selected.json (the best trial by VAL macro-F1).
"""
import argparse
import itertools
import json
import os
import subprocess
import time

import numpy as np

MAX_TRIALS = 8
NUM_CLASSES = 10

# Trial grids: each entry is one trial. 8 or fewer, chosen before looking at results.
LINEAR_GRID = [
    {"learning_rate": lr, "l2": l2}
    for lr, l2 in itertools.product([1e-2, 1e-3], [0.0, 1e-4, 1e-3, 1e-2])
]
MLP_GRID = [
    {"learning_rate": lr, "hidden": h, "dropout": d, "l2": 1e-4}
    for lr, h, d in [
        (1e-3, 128, 0.0), (1e-3, 256, 0.0), (1e-3, 512, 0.0), (1e-3, 256, 0.3),
        (1e-3, 512, 0.5), (3e-4, 256, 0.3), (3e-3, 256, 0.3), (1e-3, 1024, 0.5),
    ]
]


# ---------- pure numpy helpers (no TensorFlow needed, easy to test) ----------

def fit_standardizer(train_means, eps=1e-6):
    """Mean and std of each latent dimension, from TRAIN only."""
    return train_means.mean(axis=0), train_means.std(axis=0) + eps


def apply_standardizer(means, mu, sd):
    return ((means - mu) / sd).astype("float32")


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def confusion_matrix(y_true, y_pred, num_classes=NUM_CLASSES):
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def macro_f1(y_true, y_pred, num_classes=NUM_CLASSES):
    """Mean over classes of F1; a class with no true and no predicted images counts as 0."""
    cm = confusion_matrix(y_true, y_pred, num_classes)
    f1s = []
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1s))


def select_best(records, key="macro_f1"):
    """Best trial by a VAL metric. Ties go to the earlier trial."""
    best = None
    for r in records:
        if best is None or r["metrics_val"][key] > best["metrics_val"][key]:
            best = r
    return best


def trial_grid(model):
    grid = LINEAR_GRID if model == "linear" else MLP_GRID
    if len(grid) > MAX_TRIALS:
        raise ValueError(f"{len(grid)} trials exceed the limit of {MAX_TRIALS}")
    return grid


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


# ---------- Keras part ----------

def build_probe(model, latent_dim, cfg):
    from tensorflow import keras
    reg = keras.regularizers.l2(cfg["l2"]) if cfg.get("l2", 0) > 0 else None
    inp = keras.Input(shape=(latent_dim,))
    if model == "linear":
        out = keras.layers.Dense(NUM_CLASSES, kernel_regularizer=reg)(inp)
    else:
        x = keras.layers.Dense(cfg["hidden"], activation="relu", kernel_regularizer=reg)(inp)
        if cfg.get("dropout", 0) > 0:
            x = keras.layers.Dropout(cfg["dropout"])(x)
        out = keras.layers.Dense(NUM_CLASSES, kernel_regularizer=reg)(x)
    net = keras.Model(inp, out, name=f"{model}_probe")
    net.compile(
        optimizer=keras.optimizers.Adam(cfg["learning_rate"]),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    return net


def hardware_name():
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            return tf.config.experimental.get_device_details(gpus[0]).get("device_name", "GPU")
    except Exception:
        pass
    return "CPU"


def peak_gpu_mb():
    try:
        import tensorflow as tf
        return tf.config.experimental.get_memory_info("GPU:0")["peak"] / 2 ** 20
    except Exception:
        return None


def run_trial(model, cfg, data, latent_dim, seed, epochs, batch_size, patience, save_path=None):
    """Train one probe. Epoch choice (best VAL loss) uses VAL only. Returns a metrics dict.

    If save_path is given, the trained probe weights (small) are saved there so the
    selected probe can be evaluated on TEST once, at the end, without retraining."""
    import tensorflow as tf
    from tensorflow import keras
    keras.utils.set_random_seed(seed)
    xtr, ytr, xva, yva = data
    net = build_probe(model, latent_dim, cfg)
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                         restore_best_weights=True)
    try:
        tf.config.experimental.reset_memory_stats("GPU:0")
    except Exception:
        pass
    t0 = time.time()
    hist = net.fit(xtr, ytr, validation_data=(xva, yva), epochs=epochs,
                   batch_size=batch_size, callbacks=[stop], verbose=0)
    train_sec = time.time() - t0
    t1 = time.time()
    pred = np.argmax(net.predict(xva, batch_size=1024, verbose=0), axis=1)
    infer_sec = time.time() - t1
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        net.save_weights(save_path)
    return {
        "metrics_val": {"accuracy": accuracy(yva, pred), "macro_f1": macro_f1(yva, pred),
                        "best_val_loss": float(min(hist.history["val_loss"]))},
        "history": {k: [float(v) for v in vs] for k, vs in hist.history.items()},
        "epochs_run": len(hist.history["loss"]),
        "training_time_sec": train_sec,
        "inference_time_sec_val": infer_sec,
        "peak_gpu_memory_mb": peak_gpu_mb(),
        "parameters": int(net.count_params()),
    }


# ---------- data ----------

def load_means(args):
    """Encode TRAIN and VAL once with the frozen encoder; cache the means (not for Git)."""
    cache = os.path.join(args.cache_dir, f"{os.path.basename(args.weights)}.means.npz")
    if os.path.exists(cache) and not args.recompute:
        d = np.load(cache)
        print(f"loaded cached means from {cache}")
        return d["xtr"], d["ytr"], d["xva"], d["yva"]
    from src.analysis import latent as L
    from src.analysis.data_utils import load_split
    from src.models.vae.vae import VAE
    vae = VAE(latent_dim=args.latent_dim)
    xtr_img, ytr = load_split(args.npz, args.train_csv)
    xva_img, yva = load_split(args.npz, args.val_csv)
    vae(xva_img[:1])                       # build the layers before loading weights
    vae.load_weights(args.weights)
    xtr = L.encode_means(vae.encode, xtr_img)
    xva = L.encode_means(vae.encode, xva_img)
    os.makedirs(args.cache_dir, exist_ok=True)
    np.savez_compressed(cache, xtr=xtr, ytr=ytr, xva=xva, yva=yva)
    print(f"encoded TRAIN {xtr.shape}, VAL {xva.shape}; cached to {cache}")
    return xtr, ytr, xva, yva


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["linear", "mlp"], required=True)
    ap.add_argument("--run_prefix", default=None, help="default: probe_<model>")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--latent_dim", type=int, required=True)
    ap.add_argument("--member", default="Member 3")
    ap.add_argument("--table_id", default="1.3",
                    help="report table these runs belong to (src.tools.make_tables groups by it)")
    ap.add_argument("--npz", default="data/processed/subset_64.npz")
    ap.add_argument("--train_csv", default="data/splits/train_indices.csv")
    ap.add_argument("--val_csv", default="data/splits/val_indices.csv")
    ap.add_argument("--runs_dir", default="results/runs")
    ap.add_argument("--selected_dir", default="results")
    ap.add_argument("--checkpoint_dir", default="checkpoints", help="probe weights go here (never commit)")
    ap.add_argument("--cache_dir", default="checkpoints/cache", help="never commit this folder")
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_trials", type=int, default=MAX_TRIALS)
    ap.add_argument("--label_csv", default=None,
                    help="10%% mode: CSV of the labelled subset (e.g. labelled10pct_indices.csv)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    ap.add_argument("--config_from", default=None,
                    help="10%% mode: *_selected.json whose config is reused (no new search)")
    return ap.parse_args(argv)


def run_label_efficiency(args):
    """Table 1.4: train the probe on a labelled subset of TRAIN only, fixed config."""
    from src.analysis.data_utils import read_split_csv
    if not args.config_from:
        raise SystemExit("--label_csv needs --config_from (config is fixed, chosen at 100%)")
    prefix = args.run_prefix or f"probe_{args.model}_10pct"
    os.makedirs(args.runs_dir, exist_ok=True)
    os.makedirs(args.selected_dir, exist_ok=True)
    with open(args.config_from) as f:
        src = json.load(f)
    cfg = src["config"]

    xtr, ytr, xva, yva = load_means(args)
    train_idx, train_lab = read_split_csv(args.train_csv)
    sub_idx, sub_lab = read_split_csv(args.label_csv)
    mask = np.isin(train_idx, sub_idx)
    if mask.sum() != len(sub_idx) or len(set(sub_idx.tolist())) != len(sub_idx):
        raise SystemExit("labelled subset must be unique and fully inside TRAIN")
    lab = dict(zip(train_idx.tolist(), train_lab.tolist()))
    if any(lab[i] != l for i, l in zip(sub_idx.tolist(), sub_lab.tolist())):
        raise SystemExit("labels in label_csv disagree with TRAIN")
    mu, sd = fit_standardizer(xtr)          # statistics from all TRAIN images (unlabelled use)
    data = (apply_standardizer(xtr[mask], mu, sd), ytr[mask],
            apply_standardizer(xva, mu, sd), yva)

    accs, f1s = [], []
    for seed in args.seeds:
        name = f"{prefix}_s{seed}"
        wname = f"{name}.weights.h5"
        res = run_trial(args.model, cfg, data, args.latent_dim, seed, args.epochs,
                        args.batch_size, args.patience,
                        save_path=os.path.join(args.checkpoint_dir, wname))
        rec = {"run_name": name, "study": f"probe_{args.model}_10pct",
               "model": f"{args.model}_probe", "table_id": "1.4", "member": args.member,
               "git_commit": git_commit(), "status": "completed",
               "config": {"probe": cfg, "encoder_weights": os.path.basename(args.weights),
                          "probe_weights": wname, "latent_dim": args.latent_dim,
                          "features": "latent mean, TRAIN-standardised",
                          "epochs_max": args.epochs, "batch_size": args.batch_size,
                          "patience": args.patience, "config_from": os.path.basename(args.config_from)},
               "experiment_metadata": {"label_fraction": 0.1, "num_train_labels": int(mask.sum()),
                                       "use_10pct": True},
               "seed": seed, "hardware": hardware_name(), "resumed": False, **res}
        with open(os.path.join(args.runs_dir, f"{name}.json"), "w") as f:
            json.dump(rec, f, indent=2)
        with open(os.path.join(args.selected_dir, f"{name}_selected.json"), "w") as f:
            json.dump({"selected_run": name, "criterion": "fixed config from 100% run",
                       "config": cfg, "probe_weights": wname,
                       "metrics_val": rec["metrics_val"], "n_trials": 1}, f, indent=2)
        m = rec["metrics_val"]
        accs.append(m["accuracy"]); f1s.append(m["macro_f1"])
        print(f"{name}: VAL acc {m['accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}")
    summ = {"seeds": args.seeds, "num_train_labels": int(mask.sum()),
            "val_accuracy_mean": float(np.mean(accs)), "val_accuracy_std": float(np.std(accs, ddof=1)),
            "val_macro_f1_mean": float(np.mean(f1s)), "val_macro_f1_std": float(np.std(f1s, ddof=1))}
    with open(os.path.join(args.selected_dir, f"{prefix}_summary.json"), "w") as f:
        json.dump(summ, f, indent=2)
    print(summ)
    return summ


def main(argv=None):
    args = parse_args(argv)
    if args.label_csv:
        return run_label_efficiency(args)
    prefix = args.run_prefix or f"probe_{args.model}"
    grid = trial_grid(args.model)[:min(args.max_trials, MAX_TRIALS)]
    os.makedirs(args.runs_dir, exist_ok=True)
    os.makedirs(args.selected_dir, exist_ok=True)

    xtr, ytr, xva, yva = load_means(args)
    mu, sd = fit_standardizer(xtr)                         # TRAIN statistics only
    data = (apply_standardizer(xtr, mu, sd), ytr, apply_standardizer(xva, mu, sd), yva)

    records = []
    for i, cfg in enumerate(grid, start=1):
        name = f"{prefix}_t{i}"
        weights_path = os.path.join(args.checkpoint_dir, f"{name}.weights.h5")
        res = run_trial(args.model, cfg, data, args.latent_dim, args.seed,
                        args.epochs, args.batch_size, args.patience, save_path=weights_path)
        rec = {
            "run_name": name,
            "study": f"probe_{args.model}",
            "model": f"{args.model}_probe",
            "table_id": args.table_id,
            "member": args.member,
            "git_commit": git_commit(),
            "status": "completed",
            "config": {"probe": cfg, "encoder_weights": os.path.basename(args.weights),
                       "probe_weights": f"{name}.weights.h5",
                       "latent_dim": args.latent_dim, "features": "latent mean, TRAIN-standardised",
                       "epochs_max": args.epochs, "batch_size": args.batch_size,
                       "patience": args.patience, "trial": i, "max_trials": MAX_TRIALS},
            "seed": args.seed,
            "hardware": hardware_name(),
            "resumed": False,
            **res,
        }
        with open(os.path.join(args.runs_dir, f"{name}.json"), "w") as f:
            json.dump(rec, f, indent=2)
        records.append(rec)
        m = rec["metrics_val"]
        print(f"{name}: VAL acc {m['accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}  "
              f"epochs {rec['epochs_run']}  {cfg}")

    best = select_best(records)
    sel = {"selected_run": best["run_name"], "criterion": "VAL macro-F1",
           "config": best["config"]["probe"], "probe_weights": best["config"]["probe_weights"],
           "metrics_val": best["metrics_val"],
           "n_trials": len(records)}
    with open(os.path.join(args.selected_dir, f"{prefix}_selected.json"), "w") as f:
        json.dump(sel, f, indent=2)
    print(f"selected: {best['run_name']}  VAL macro-F1 {best['metrics_val']['macro_f1']:.4f}")
    return sel


if __name__ == "__main__":
    main()
