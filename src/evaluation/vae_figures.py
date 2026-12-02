"""Figures for the VAE settings study (Member 2).

    python -m src.evaluation.vae_figures curves          # training/validation curves from the run records
    python -m src.evaluation.vae_figures reconstructions # real VAL images next to the chosen VAE's reconstructions

curves needs only the JSON run records. reconstructions needs the data, the index files and the saved weights,
so run it in Colab (see the options below).
"""
import argparse  # reads command-line options
import json  # reads run records and vae_selected.json
import os  # file paths

import matplotlib  # plotting library
matplotlib.use("Agg")  # draws to files, no window needed
import matplotlib.pyplot as plt  # plotting functions
import numpy as np  # arrays

RUN_ORDER = ["vae_default", "vae_z64", "vae_z256", "vae_beta0.5", "vae_beta4", "vae_nowarm"]  # order of the panels
CLASS_NAMES = ["agama", "boa constrictor", "horned viper", "Chihuahua", "Japanese spaniel",
               "joystick", "monitor", "radio telescope", "stopwatch", "bubble"]  # labels 0..9 from the ICD


def load_records(runs_dir):  # reads every VAE run record in a folder
    records = {}  # run name -> record
    for name in os.listdir(runs_dir):  # looks at every file
        if name.startswith("vae_") and name.endswith(".json") and name != "vae_selected.json":  # run records only
            with open(os.path.join(runs_dir, name)) as f:  # opens the record
                rec = json.load(f)  # reads it
            if rec.get("status") == "completed" and "history" in rec:  # skips failed or unfinished runs
                records[rec["run_name"]] = rec  # stores it under its run name
    return records  # returns all usable records


def plot_curves(runs_dir, selected_json, out_path):  # one panel per run: training vs validation negative ELBO
    records = load_records(runs_dir)  # reads the records
    selected = json.load(open(selected_json))["selected_run"] if os.path.exists(selected_json) else None  # chosen run
    names = [n for n in RUN_ORDER if n in records] + [n for n in sorted(records) if n not in RUN_ORDER]  # panel order
    ncols = 3  # panels per row
    nrows = int(np.ceil(len(names) / ncols))  # number of rows
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4.2 * nrows), sharex=True, sharey=True)  # shared axes for easy comparison
    axes = np.atleast_1d(axes).ravel()  # flat list of axes
    for ax, name in zip(axes, names):  # draws each run
        h = records[name]["history"]  # per-epoch curves
        epochs = np.arange(1, len(h["neg_elbo"]) + 1)  # epoch numbers start at 1
        if records[name]["config"]["model"]["kl_warmup"]:  # shades the warm-up epochs
            ax.axvspan(0.5, records[name]["config"]["model"]["kl_warmup_epochs"] + 0.5, color="0.92", zorder=0)  # light grey band
        ax.plot(epochs, h["neg_elbo"], color="tab:blue", label="training")  # training curve
        ax.plot(epochs, h["val_neg_elbo"], color="tab:orange", linestyle="--", label="validation")  # validation curve
        title = f"{name}\nfinal VAL neg. ELBO = {records[name]['metrics_val']['neg_elbo']:.1f}"  # panel title
        if name == selected:  # marks the chosen run
            title += "  (selected)"  # label
        ax.set_title(title, fontsize=10, fontweight="bold" if name == selected else "normal")  # draws the title
        ax.set_ylim(700, 1300)  # zooms in on the converged part
        ax.set_xlim(0.5, len(epochs) + 0.5)  # all epochs
        ax.grid(alpha=0.3)  # light grid
    for ax in axes[len(names):]:  # hides unused panels
        ax.axis("off")  # nothing to draw
    for ax in axes[:len(names)]:  # axis labels on every drawn panel
        ax.set_xlabel("epoch")  # x label
    for r in range(nrows):  # y label on the first panel of each row
        axes[r * ncols].set_ylabel("negative ELBO (beta = 1)")  # y label
    axes[0].legend(loc="upper right")  # one legend for the figure
    fig.suptitle("VAE settings study: training and validation negative ELBO per run\n"
                 "(grey band = KL warm-up epochs; the first epochs are above the plotted range)", fontsize=12)  # figure title
    fig.tight_layout()  # avoids overlaps
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)  # makes sure the folder exists
    fig.savefig(out_path, dpi=200)  # saves the PNG
    plt.close(fig)  # frees memory
    print("saved", out_path)  # confirms


def plot_reconstructions(selected_json, config_path, out_path, weights=None):  # real VAL images next to reconstructions
    import tensorflow as tf  # needed only for this figure
    import yaml  # reads the config
    from src.experiments.run_vae import read_index_file, find_images_key, to_minus1_1  # same loading code as training
    from src.models.vae.vae import VAE  # the model class
    sel = json.load(open(selected_json))  # which VAE was chosen
    cfg = yaml.safe_load(open(config_path))  # data locations
    d = cfg["data"]  # data section
    val_idx = read_index_file(os.path.join(d["splits_dir"], d["val_indices"]))  # VAL indices only (never TEST)
    with np.load(d["dataset_path"]) as npz:  # opens the dataset
        key = find_images_key(npz, d.get("images_key"))  # image array name
        images = npz[key]  # all images
        label_key = next((k for k in ("y", "labels") if k in npz.files), None)  # label array name, if any
        labels = npz[label_key] if label_key else None  # labels
    if labels is not None:  # one VAL image per class, always the first one found (fixed, not cherry-picked)
        chosen = [int(val_idx[np.where(labels[val_idx] == c)[0][0]]) for c in range(10)]  # first VAL index of each class
        names = CLASS_NAMES  # column titles
    else:  # no labels: first 10 VAL images
        chosen = [int(i) for i in val_idx[:10]]  # first ten
        names = [f"VAL #{i}" for i in chosen]  # column titles
    x = to_minus1_1(images[chosen]).astype("float32")  # selected images in [-1, 1]
    del images  # frees memory
    latent_dim = sel["model_settings"]["latent_dim"]  # latent size of the chosen VAE
    model = VAE(latent_dim=latent_dim)  # builds the model
    model(x[:1])  # builds its weights before loading
    model.load_weights(weights or sel["checkpoint"]["full_vae_weights"])  # loads the frozen weights
    mean, _ = model.encode(x)  # posterior mean (no sampling noise)
    recon = model.decode(mean).numpy()  # reconstructions from the mean
    mse01 = ((x - recon) ** 2).mean(axis=(1, 2, 3)) / 4.0  # per-image MSE on the [0, 1] scale
    show = lambda a: np.clip((a + 1.0) / 2.0, 0.0, 1.0)  # maps [-1, 1] back to [0, 1] for display
    n = len(chosen)  # number of columns
    fig, axes = plt.subplots(2, n, figsize=(1.6 * n, 4.0))  # top: real, bottom: reconstruction
    for j in range(n):  # one column per image
        axes[0, j].imshow(show(x[j])); axes[0, j].axis("off")  # real image
        axes[1, j].imshow(show(recon[j])); axes[1, j].axis("off")  # reconstruction
        axes[0, j].set_title(names[j], fontsize=7)  # class name
        axes[1, j].text(0.5, -0.08, f"MSE {mse01[j]:.4f}", transform=axes[1, j].transAxes, ha="center", va="top", fontsize=6)  # error
    fig.text(0.005, 0.72, "VAL image", rotation=90, va="center", fontsize=8)  # row label
    fig.text(0.005, 0.30, "reconstruction", rotation=90, va="center", fontsize=8)  # row label
    fig.suptitle(f"{sel['selected_run']} (latent {latent_dim}): real VAL images (top) and reconstructions "
                 f"from the posterior mean (bottom)", fontsize=9)  # figure title
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.94))  # leaves room for labels and title
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)  # makes sure the folder exists
    fig.savefig(out_path, dpi=200)  # saves the PNG
    plt.close(fig)  # frees memory
    print("saved", out_path)  # confirms


def main():  # command-line entry point
    p = argparse.ArgumentParser(description="VAE study figures")  # parser
    p.add_argument("figure", choices=["curves", "reconstructions"])  # which figure
    p.add_argument("--runs_dir", default="results/runs")  # folder with the run records
    p.add_argument("--selected", default="results/vae_selected.json")  # chosen VAE
    p.add_argument("--config", default="configs/vae.yaml")  # data locations (reconstructions only)
    p.add_argument("--weights", default=None)  # weights file override (reconstructions only)
    p.add_argument("--out", default=None)  # output file
    a = p.parse_args()  # reads the options
    if a.figure == "curves":  # curves figure
        plot_curves(a.runs_dir, a.selected, a.out or "results/figures/vae_curves.png")  # draws it
    else:  # reconstructions figure
        plot_reconstructions(a.selected, a.config, a.out or "results/figures/reconstructions_val.png", a.weights)  # draws it


if __name__ == "__main__":  # runs only when started from the command line
    main()  # starts
