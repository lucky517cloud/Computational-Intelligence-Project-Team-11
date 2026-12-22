"""VAE vs. VAE-GAN comparison and Table 2.4 (Member 3, Milestone 2).

The brief (Milestone 2, section 4) asks to compare the VAE and the VAE-GAN on
  * reconstructions of the SAME VAL images,
  * interpolations between the SAME pairs of images,
  * the linear-probe accuracy of each encoder (Table 2.4: accuracy and macro-F1 on VAL and TEST),
and to explain whether adversarial training changed the representation.

Both checkpoints have the same encoder/decoder layout, so the VAE-GAN generator weights
(`vaegan_adv10_dlr1e4.weights.h5`) load into the plain `VAE` class, exactly like
scripts/make_vaegan_rebuilds_fig.py does.

Run from the repository root. Three sub-commands:

1) figures  (TF, Colab)  - same reconstructions + same-pair interpolations + VAL MSE/active units
    python -m src.analysis.compare_vae_vaegan figures \
        --vae_weights "<drive>/vae_z256.weights.h5" \
        --vaegan_weights "<drive>/vaegan_adv10_dlr1e4.weights.h5"
   Dry run before the VAE-GAN exists: pass --dry_run (the plain VAE is used twice; both rows
   must be identical and the two MSE values equal - a check that the pipeline is deterministic).

2) probe    (TF, Colab)  - linear probe on the VAE-GAN encoder (VAL only)
    python -m src.analysis.compare_vae_vaegan probe \
        --vaegan_weights "<drive>/vaegan_adv10_dlr1e4.weights.h5"
   The probe settings are NOT searched again: the config of the selected VAE probe
   (results/probe_linear_selected.json, chosen on VAL in Milestone 1) is reused unchanged, so the
   only difference between the two rows of Table 2.4 is the encoder. Same seed, same epochs,
   same early stopping, same TRAIN standardisation. Writes results/runs/probe_linear_vaegan.json
   and results/probe_linear_vaegan_selected.json. TEST (once) then uses the existing script:
    python -m src.analysis.evaluate_test --final --test_csv data/splits/test_indices.csv \
        --weights "<drive>/vaegan_adv10_dlr1e4.weights.h5" --latent_dim 256 \
        --selected results/probe_linear_vaegan_selected.json

3) table    (pure Python, anywhere) - Table 2.4 from the run records and TEST files
    python -m src.analysis.compare_vae_vaegan table

Nothing in Table 2.4 is typed by hand: a number missing from the records stays empty.
"""
import argparse
import csv
import json
import os

import numpy as np

CLASS_NAMES = ["agama", "boa constrictor", "horned viper", "Chihuahua",
               "Japanese spaniel", "joystick", "monitor", "radio telescope",
               "stopwatch", "bubble"]
# Same class pairs as the Milestone 1 interpolation figure (src/analysis/run_latent_analysis.py).
DEFAULT_PAIRS = [(3, 4), (0, 1), (1, 2), (0, 3), (5, 6), (8, 9)]

VAE_PROBE_SELECTED = "results/probe_linear_selected.json"
VAEGAN_PROBE_NAME = "probe_linear_vaegan"
TABLE_COLUMNS = ["encoder", "encoder_run", "probe_run", "val_accuracy", "val_macro_f1",
                 "test_accuracy", "test_macro_f1", "active_units", "val_mse_01", "notes"]


# ---------------------------------------------------------------------------
# Pure helpers (no TensorFlow; unit-tested)
# ---------------------------------------------------------------------------
def pick_val_examples(labels, per_class=1, seed=0):
    """Fixed VAL indices, `per_class` per class, the same for every model.

    Chosen from the labels only (never from a model), so the VAE and the VAE-GAN are shown
    exactly the same images."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    out = []
    for c in range(len(CLASS_NAMES)):
        idx = np.flatnonzero(labels == c)
        if len(idx) == 0:
            continue
        out.extend(sorted(rng.choice(idx, size=min(per_class, len(idx)), replace=False).tolist()))
    return out


def pick_pair_indices(means, labels, pairs=DEFAULT_PAIRS):
    """Image pairs for the interpolations: for each class pair, the most typical image of each
    class (closest to the class centre in the REFERENCE model's latent space, as in Milestone 1).
    The indices are computed once (on the VAE) and reused unchanged for the VAE-GAN."""
    means, labels = np.asarray(means), np.asarray(labels)
    out = []
    for a, b in pairs:
        ids = []
        for c in (a, b):
            idx = np.flatnonzero(labels == c)
            centre = means[idx].mean(axis=0)
            ids.append(int(idx[np.argmin(np.linalg.norm(means[idx] - centre, axis=1))]))
        out.append(tuple(ids))
    return out


def mse_01(x, x_hat):
    """Mean squared error per pixel with images mapped from [-1, 1] to [0, 1]."""
    a = np.clip((np.asarray(x) + 1.0) / 2.0, 0.0, 1.0)
    b = np.clip((np.asarray(x_hat) + 1.0) / 2.0, 0.0, 1.0)
    return float(np.mean((a - b) ** 2))


def active_units(means, threshold=0.01):
    """Number of latent dimensions whose posterior-mean variance over the images exceeds 0.01."""
    return int((np.var(np.asarray(means), axis=0) > threshold).sum())


def _val_metrics(record):
    d = (record.get("metrics") or {}).get("best_val_detailed") or record.get("metrics_val") or {}
    return d.get("accuracy"), d.get("macro_f1")


def _read_json(path):
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def _fmt(x, nd=4):
    return "" if x is None else f"{x:.{nd}f}"


def build_table_rows(runs_dir="results/runs", test_dir="results/test", selected_dir="results",
                     summary_path="results/vae_vs_vaegan_summary.json"):
    """Two rows (VAE encoder, VAE-GAN encoder) for Table 2.4, read from the records."""
    vae_sel = _read_json(os.path.join(selected_dir, "probe_linear_selected.json")) or {}
    gan_sel = _read_json(os.path.join(selected_dir, f"{VAEGAN_PROBE_NAME}_selected.json")) or {}
    summary = _read_json(summary_path) or {}
    vae_run = (_read_json(os.path.join(selected_dir, "vae_selected.json")) or {}).get("selected_run", "vae_z256")
    gan_run = (_read_json(os.path.join(selected_dir, "vaegan_selected.json")) or {}).get(
        "selected_run", "vaegan_adv10_dlr1e4")
    specs = [("VAE (Milestone 1)", vae_run, vae_sel.get("selected_run"), "vae",
              "probe reused from Milestone 1 (Table 1.3), not retrained"),
             ("VAE-GAN (Milestone 2)", gan_run, gan_sel.get("selected_run"), "vaegan",
              "same probe settings as the VAE row (no new search), only the encoder changes")]
    rows, warnings = [], []
    for title, enc_run, probe_run, key, note in specs:
        row = {"encoder": title, "encoder_run": enc_run, "probe_run": probe_run or "",
               "val_accuracy": "", "val_macro_f1": "", "test_accuracy": "", "test_macro_f1": "",
               "active_units": "", "val_mse_01": "", "notes": note}
        if not probe_run:
            warnings.append(f"{title}: no selected linear probe yet")
        else:
            rec = _read_json(os.path.join(runs_dir, f"{probe_run}.json"))
            if rec is None:
                warnings.append(f"{probe_run}: run record missing")
            else:
                acc, f1 = _val_metrics(rec)
                row["val_accuracy"], row["val_macro_f1"] = _fmt(acc), _fmt(f1)
            test = _read_json(os.path.join(test_dir, f"{probe_run}_test.json"))
            if test is None:
                warnings.append(f"{probe_run}: TEST not run yet (results/test/{probe_run}_test.json)")
            else:
                row["test_accuracy"] = _fmt(test["metrics_test"].get("accuracy"))
                row["test_macro_f1"] = _fmt(test["metrics_test"].get("macro_f1"))
        model_summary = summary.get(key) or {}
        if model_summary.get("active_units") is not None:
            row["active_units"] = str(model_summary["active_units"])
        if model_summary.get("val_mse_01") is not None:
            row["val_mse_01"] = _fmt(model_summary["val_mse_01"], 5)
        rows.append(row)
    if summary.get("dry_run"):
        warnings.append("the summary file comes from a DRY RUN (VAE used twice): rerun `figures` "
                        "with the real VAE-GAN checkpoint before submitting")
    return rows, warnings


def write_table(rows, csv_path, md_path):
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TABLE_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    heads = ["Encoder", "Encoder run", "Probe run", "VAL acc", "VAL F1", "TEST acc", "TEST F1",
             "Active units", "VAL MSE [0,1]"]
    lines = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    lines += ["| " + " | ".join(str(r[k]) for k in TABLE_COLUMNS[:-1]) + " |" for r in rows]
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# TensorFlow parts (Colab)
# ---------------------------------------------------------------------------
def load_vae(weights, latent_dim):
    import tensorflow as tf
    from src.models.vae.vae import VAE
    vae = VAE(latent_dim=latent_dim)
    vae(tf.zeros((1, 64, 64, 3), dtype=tf.float32), training=False)   # build before loading
    vae.load_weights(weights)
    return vae


def encode_means(vae, images, batch_size=256):
    out = []
    for i in range(0, len(images), batch_size):
        mu, _ = vae.encoder(images[i:i + batch_size], training=False)
        out.append(np.asarray(mu))
    return np.concatenate(out)


def decode(vae, z, batch_size=256):
    out = []
    for i in range(0, len(z), batch_size):
        out.append(np.asarray(vae.decoder(np.asarray(z[i:i + batch_size], dtype="float32"),
                                          training=False)))
    return np.concatenate(out)


def _show(ax, img):
    ax.imshow(np.clip((img + 1.0) / 2.0, 0.0, 1.0))
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def plot_reconstructions(images, rec_a, rec_b, labels, names, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(images)
    fig, axes = plt.subplots(3, n, figsize=(n * 1.25 + 1.6, 4.4), squeeze=False)
    for r, (row_name, imgs) in enumerate(zip(["VAL image"] + list(names), [images, rec_a, rec_b])):
        for c in range(n):
            _show(axes[r, c], imgs[c])
            if r == 0:
                axes[r, c].set_title(CLASS_NAMES[int(labels[c])], fontsize=7)
        axes[r, 0].text(-0.1, 0.5, row_name, transform=axes[r, 0].transAxes, ha="right",
                        va="center", fontsize=8)
    fig.suptitle("Same VAL images reconstructed by the VAE and by the VAE-GAN (posterior mean)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_interpolations(images, pair_idx, paths_a, paths_b, names, steps, out_png):
    """For every pair two rows: model A then model B, each original A | path | original B."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = 2 * len(pair_idx)
    cols = steps + 2
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.05 + 2.6, rows * 1.05 + 0.8), squeeze=False)
    alphas = np.linspace(0, 1, steps)
    for p, (ia, ib) in enumerate(pair_idx):
        for m, (name, path) in enumerate(zip(names, (paths_a[p], paths_b[p]))):
            r = 2 * p + m
            row = [images[ia]] + list(path) + [images[ib]]
            for c, img in enumerate(row):
                _show(axes[r, c], img)
                if r == 0:
                    axes[r, c].set_title("original" if c in (0, cols - 1) else f"{alphas[c - 1]:.2f}",
                                         fontsize=7)
            axes[r, 0].text(-0.1, 0.5, name, transform=axes[r, 0].transAxes, ha="right",
                            va="center", fontsize=7)
    fig.suptitle("Interpolations between the same image pairs: VAE vs. VAE-GAN")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_figures(args):
    from src.analysis.data_utils import load_split
    vaegan_weights = args.vae_weights if args.dry_run else args.vaegan_weights
    if not vaegan_weights:
        raise SystemExit("--vaegan_weights is required (or pass --dry_run to use the VAE twice)")
    names = ["VAE", "VAE (dry run copy)" if args.dry_run else "VAE-GAN"]
    x_val, y_val = load_split(args.npz, args.val_csv)                 # VAL only, never TEST
    models = [load_vae(args.vae_weights, args.latent_dim), load_vae(vaegan_weights, args.latent_dim)]
    means = [encode_means(m, x_val) for m in models]
    recs = [decode(m, mu) for m, mu in zip(models, means)]

    os.makedirs(args.out_dir, exist_ok=True)
    show = pick_val_examples(y_val, per_class=args.per_class, seed=args.seed)
    rec_png = os.path.join(args.out_dir, "vae_vs_vaegan_reconstructions.png")
    plot_reconstructions(x_val[show], recs[0][show], recs[1][show], y_val[show], names, rec_png)

    pairs = pick_pair_indices(means[0], y_val, DEFAULT_PAIRS)          # chosen on the VAE, reused
    from src.analysis.latent import interpolate_latents
    paths = [[decode(m, interpolate_latents(mu[a], mu[b], args.steps)) for a, b in pairs]
             for m, mu in zip(models, means)]
    int_png = os.path.join(args.out_dir, "vae_vs_vaegan_interpolations.png")
    plot_interpolations(x_val, pairs, paths[0], paths[1], names, args.steps, int_png)

    summary = {"dry_run": bool(args.dry_run), "split": "VAL", "n_images": int(len(x_val)),
               "reconstruction": "decoder(posterior mean), images scaled to [0, 1]",
               "shown_val_positions": [int(i) for i in show],
               "interpolation_pairs": [{"classes": [CLASS_NAMES[a], CLASS_NAMES[b]],
                                        "val_positions": [int(ia), int(ib)]}
                                       for (a, b), (ia, ib) in zip(DEFAULT_PAIRS, pairs)],
               "figures": [rec_png, int_png]}
    for key, w, mu, rec in zip(("vae", "vaegan"), (args.vae_weights, vaegan_weights), means, recs):
        summary[key] = {"weights": os.path.basename(w), "val_mse_01": mse_01(x_val, rec),
                        "active_units": active_units(mu), "latent_dim": int(mu.shape[1])}
    # How much did the representation move? Linear CKA between the two sets of VAL means.
    summary["linear_cka_val_means"] = linear_cka(means[0], means[1])
    with open(args.summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: summary[k] for k in ("vae", "vaegan", "linear_cka_val_means")}, indent=2))
    if args.dry_run:
        same = np.allclose(recs[0], recs[1], atol=1e-4)  # float32 GPU noise; 1e-4 on [-1,1] images is invisible
        print("DRY RUN: both rows identical ->", same)
        if not same:
            raise SystemExit("dry run failed: the same weights gave different reconstructions")
    print(f"saved {rec_png}, {int_png} and {args.summary}")
    return summary


def linear_cka(a, b):
    """Linear centred kernel alignment (Kornblith et al., 2019) between two representations of
    the same images: 1 = same geometry up to rotation/scale, near 0 = unrelated."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    hsic = np.linalg.norm(a.T @ b, "fro") ** 2
    return float(hsic / (np.linalg.norm(a.T @ a, "fro") * np.linalg.norm(b.T @ b, "fro")))


def run_probe(args):
    """Linear probe on the frozen VAE-GAN encoder with the VAE probe's settings (VAL only)."""
    from src.analysis import probes as P
    sel = _read_json(args.config_from)
    if sel is None:
        raise SystemExit(f"{args.config_from} not found: the VAE probe must be selected first")
    cfg = sel["config"]
    os.makedirs(args.runs_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    # load_means caches by weights file name, so the VAE-GAN means never mix with the VAE ones
    ns = argparse.Namespace(weights=args.vaegan_weights, latent_dim=args.latent_dim, npz=args.npz,
                            train_csv=args.train_csv, val_csv=args.val_csv,
                            cache_dir=args.cache_dir, recompute=args.recompute)
    xtr, ytr, xva, yva = P.load_means(ns)
    mu, sd = P.fit_standardizer(xtr)                                   # TRAIN statistics only
    data = (P.apply_standardizer(xtr, mu, sd), ytr, P.apply_standardizer(xva, mu, sd), yva)
    name = args.run_name
    wname = f"{name}.weights.h5"
    res = P.run_trial("linear", cfg, data, args.latent_dim, args.seed, args.epochs,
                      args.batch_size, args.patience, save_path=os.path.join(args.checkpoint_dir, wname))
    rec = {"run_name": name, "study": "vae_vs_vaegan_probe", "model": "linear_probe",
           "table_id": "2.4", "member": args.member, "git_commit": P.git_commit(),
           "status": "completed",
           "config": {"probe": cfg, "encoder_weights": os.path.basename(args.vaegan_weights),
                      "probe_weights": wname, "latent_dim": args.latent_dim,
                      "features": "latent mean, TRAIN-standardised", "epochs_max": args.epochs,
                      "batch_size": args.batch_size, "patience": args.patience,
                      "config_from": os.path.basename(args.config_from),
                      "note": "settings reused from the Milestone 1 VAE probe; not a new trial"},
           "seed": args.seed, "hardware": P.hardware_name(), "resumed": False, **res}
    with open(os.path.join(args.runs_dir, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
    with open(os.path.join(args.selected_dir, f"{name}_selected.json"), "w", encoding="utf-8") as f:
        json.dump({"selected_run": name, "criterion": "fixed config reused from probe_linear_selected.json",
                   "config": cfg, "probe_weights": wname, "metrics_val": rec["metrics_val"],
                   "n_trials": 1}, f, indent=2)
    m = rec["metrics_val"]
    print(f"{name}: VAL acc {m['accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}  (VAE probe: "
          f"acc {sel['metrics_val']['accuracy']:.4f}, F1 {sel['metrics_val']['macro_f1']:.4f})")
    return rec


def run_table(args):
    rows, warnings = build_table_rows(args.runs_dir, args.test_dir, args.selected_dir, args.summary)
    write_table(rows, args.csv, args.md)
    print(open(args.md, encoding="utf-8").read())
    for w in warnings:
        print("WARNING:", w)
    print(f"saved {args.csv} and {args.md}")
    return rows


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--latent_dim", type=int, default=256)
    common.add_argument("--npz", default="data/processed/subset_64.npz")
    common.add_argument("--train_csv", default="data/splits/train_indices.csv")
    common.add_argument("--val_csv", default="data/splits/val_indices.csv")
    common.add_argument("--runs_dir", default="results/runs")
    common.add_argument("--selected_dir", default="results")
    common.add_argument("--summary", default="results/vae_vs_vaegan_summary.json")
    common.add_argument("--member", default="Member 3")

    f = sub.add_parser("figures", parents=[common])
    f.add_argument("--vae_weights", required=True)
    f.add_argument("--vaegan_weights", default=None)
    f.add_argument("--dry_run", action="store_true", help="use the VAE twice (pipeline check)")
    f.add_argument("--per_class", type=int, default=1)
    f.add_argument("--steps", type=int, default=8)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--out_dir", default="results/figures")

    p = sub.add_parser("probe", parents=[common])
    p.add_argument("--vaegan_weights", required=True)
    p.add_argument("--config_from", default=VAE_PROBE_SELECTED)
    p.add_argument("--run_name", default=VAEGAN_PROBE_NAME)
    p.add_argument("--checkpoint_dir", default="checkpoints")
    p.add_argument("--cache_dir", default="checkpoints/cache")
    p.add_argument("--recompute", action="store_true")
    p.add_argument("--epochs", type=int, default=200)       # same as the M1 probe trials
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)

    t = sub.add_parser("table", parents=[common])
    t.add_argument("--test_dir", default="results/test")
    t.add_argument("--csv", default="results/tables/table_2_4_representation.csv")
    t.add_argument("--md", default="results/tables/table_2_4_representation.md")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    return {"figures": run_figures, "probe": run_probe, "table": run_table}[args.cmd](args)


if __name__ == "__main__":
    main()
