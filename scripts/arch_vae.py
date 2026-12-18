"""Parameter counts and block diagram of the VAE (Member 2), built from the real model code.

    python scripts/arch_vae.py                      # chosen VAE (latent size from results/vae_selected.json)
    python scripts/arch_vae.py --latent_dim 128     # any latent size

Writes results/tables/vae_param_counts.csv and results/figures/arch_vae.png.
"""
import argparse  # reads command-line options
import csv  # writes the table
import json  # reads vae_selected.json
import os  # file paths
import sys  # lets the script import the repo's src package

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root (this file lives in scripts/)
sys.path.insert(0, ROOT)  # makes "import src..." work when started as a script

import matplotlib  # plotting library
matplotlib.use("Agg")  # draws to files, no window needed
import matplotlib.pyplot as plt  # plotting functions
from matplotlib.patches import FancyBboxPatch  # rounded boxes

from src.models.vae.decoder import build_decoder  # decoder builder
from src.models.vae.encoder import build_encoder  # encoder builder


def layer_rows(model, part):  # one row per layer that has weights: name, output shape, parameter count
    rows = []  # collects the rows
    for layer in model.layers:  # goes through the layers in order
        n = layer.count_params()  # number of weights in this layer
        shape = layer.output.shape if hasattr(layer, "output") else None  # output shape, e.g. (None, 32, 32, 32)
        rows.append({"part": part, "layer": layer.name, "output_shape": str(tuple(shape[1:])) if shape is not None else "",
                     "params": n})  # row
    return rows  # returns all rows


def counts(latent_dim):  # builds both networks and counts their parameters
    enc, dec = build_encoder(latent_dim), build_decoder(latent_dim)  # the real models
    rows = layer_rows(enc, "encoder") + layer_rows(dec, "decoder")  # per-layer table
    return enc.count_params(), dec.count_params(), rows  # totals and rows


def box(ax, x, y, title, shape, params, color, w=1.75, h=1.3):  # draws one labelled box
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec="0.25", lw=1.0))  # the box
    ax.text(x, y + 0.27, title, ha="center", va="center", fontsize=8.5, fontweight="bold", linespacing=1.15)  # layer name (can be two lines)
    ax.text(x, y - 0.10, shape, ha="center", va="center", fontsize=8)  # output shape
    if params is not None:  # parameter count line
        ax.text(x, y - 0.40, f"{params:,} params", ha="center", va="center", fontsize=7.5, color="0.25")  # count


def arrow(ax, x0, y0, x1, y1, **kw):  # draws an arrow between two points
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color="0.3", lw=1.2, **kw))  # arrow


def draw(latent_dim, enc_total, dec_total, rows, out_path):  # the block diagram
    p = {r["layer"]: r["params"] for r in rows}  # parameters by layer name
    d = latent_dim  # shorthand
    blue, orange, green = "#cfe3f7", "#fde2b8", "#d4efd0"  # encoder, latent, decoder colours
    fig, ax = plt.subplots(figsize=(17, 7.2))  # canvas
    ax.set_xlim(-1.2, 15.2); ax.set_ylim(-0.2, 7.0); ax.axis("off")  # coordinate system without axes
    xs = [0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]  # box positions along a row
    y1, y2 = 5.4, 1.6  # encoder row and decoder row
    ax.text(-1.1, 6.55, "Encoder", fontsize=11, fontweight="bold", color="#1f5f99")  # row title
    ax.text(-1.1, 2.55, "Decoder", fontsize=11, fontweight="bold", color="#2a7a2a")  # row title
    enc = [("Input image\n(VAL or TRAIN)", "64 x 64 x 3", None),  # input
           ("Conv 3x3\nstride 2, ReLU", "32 x 32 x 32", p["conv1"]),  # conv1
           ("Conv 3x3\nstride 2, ReLU", "16 x 16 x 64", p["conv2"]),  # conv2
           ("Conv 3x3\nstride 2, ReLU", "8 x 8 x 128", p["conv3"]),  # conv3
           ("Conv 3x3\nstride 2, ReLU", "4 x 4 x 256", p["conv4"]),  # conv4
           ("Flatten\n", "4096", None)]  # flatten
    for x, (t, s, n) in zip(xs, enc):  # draws the encoder boxes
        box(ax, x, y1, t, s, n, blue)  # one box
    for x0, x1 in zip(xs[:5], xs[1:6]):  # arrows between encoder boxes
        arrow(ax, x0 + 0.9, y1, x1 - 0.9, y1)  # arrow
    box(ax, 12.0, y1 + 0.72, "Dense\nmean", f"{d}", p["z_mean"], blue, h=1.2)  # mean head
    box(ax, 12.0, y1 - 0.72, "Dense\nlog-variance", f"{d}", p["z_log_var"], blue, h=1.2)  # log-variance head
    arrow(ax, 10.9, y1, 11.1, y1 + 0.55); arrow(ax, 10.9, y1, 11.1, y1 - 0.55)  # flatten feeds both heads
    box(ax, 14.2, y1, "Sample z\n", f"{d}", None, orange, w=1.7)  # reparameterisation box
    ax.text(14.2, y1 - 0.95, r"$z=\mu+e^{\ell/2}\,\varepsilon$", ha="center", fontsize=9)  # formula
    arrow(ax, 12.9, y1 + 0.72, 13.35, y1 + 0.3); arrow(ax, 12.9, y1 - 0.72, 13.35, y1 - 0.3)  # heads feed the sampler
    ax.plot([14.2, 14.2, 0.0], [y1 - 1.3, 3.55, 3.55], color="0.3", lw=1.2)  # z goes down and across to the decoder
    arrow(ax, 0.0, 3.55, 0.0, y2 + 0.68)  # and into the first decoder box
    ax.text(7.0, 3.68, "z", fontsize=9, ha="center", color="0.3")  # label on the connection
    dec = [("Dense\nReLU", "4096", p["dense"], green),  # dense
           ("Reshape\n", "4 x 4 x 256", None, green),  # reshape
           ("Deconv 3x3\nstride 2, ReLU", "8 x 8 x 128", p["deconv1"], green),  # deconv1
           ("Deconv 3x3\nstride 2, ReLU", "16 x 16 x 64", p["deconv2"], green),  # deconv2
           ("Deconv 3x3\nstride 2, ReLU", "32 x 32 x 32", p["deconv3"], green),  # deconv3
           ("Deconv 3x3\nstride 2, tanh", "64 x 64 x 3", p["output"], green)]  # output layer
    for x, (t, s, n, c) in zip(xs, dec):  # draws the decoder boxes
        box(ax, x, y2, t, s, n, c)  # one box
    for x0, x1 in zip(xs[:5], xs[1:6]):  # arrows between decoder boxes
        arrow(ax, x0 + 0.9, y2, x1 - 0.9, y2)  # arrow
    box(ax, 12.4, y2, "Reconstruction\n", "64 x 64 x 3, in [-1, 1]", None, green, w=2.1)  # final output
    arrow(ax, 10.9, y2, 11.3, y2)  # to the output box
    ax.text(7.0, 0.1, f"Latent size {d}.  Encoder {enc_total:,} parameters, decoder {dec_total:,}, total {enc_total + dec_total:,}.  "
            "Every layer is trained from scratch (no pretrained weights).", ha="center", fontsize=9.5)  # summary line
    fig.suptitle(f"Convolutional VAE architecture (latent size {d})", fontsize=13, y=0.98)  # title
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)  # makes sure the folder exists
    fig.savefig(out_path, dpi=200, bbox_inches="tight")  # saves the PNG
    plt.close(fig)  # frees memory
    print("saved", out_path)  # confirms


def main():  # command-line entry point
    ap = argparse.ArgumentParser(description="VAE parameter counts and block diagram")  # parser
    ap.add_argument("--latent_dim", type=int, default=None)  # latent size
    ap.add_argument("--selected", default=os.path.join(ROOT, "results", "vae_selected.json"))  # chosen VAE file
    ap.add_argument("--out_fig", default=os.path.join(ROOT, "results", "figures", "arch_vae.png"))  # diagram path
    ap.add_argument("--out_csv", default=os.path.join(ROOT, "results", "tables", "vae_param_counts.csv"))  # table path
    a = ap.parse_args()  # reads the options
    d = a.latent_dim or json.load(open(a.selected))["model_settings"]["latent_dim"]  # latent size to use
    enc_total, dec_total, rows = counts(d)  # counts
    os.makedirs(os.path.dirname(a.out_csv), exist_ok=True)  # makes sure the folder exists
    with open(a.out_csv, "w", newline="") as f:  # writes the per-layer table
        w = csv.DictWriter(f, fieldnames=["latent_dim", "part", "layer", "output_shape", "params"])  # CSV writer
        w.writeheader()  # header
        for r in rows:  # one line per layer
            w.writerow({"latent_dim": d, **r})  # row
    print(f"latent {d}: encoder {enc_total:,}  decoder {dec_total:,}  total {enc_total + dec_total:,}")  # totals
    for dd in (64, 128, 256):  # totals for all three latent sizes in the study
        e, de, _ = counts(dd)  # counts
        print(f"  latent {dd:3d}: encoder {e:>9,}  decoder {de:>9,}  total {e + de:>9,}")  # prints
    draw(d, enc_total, dec_total, rows, a.out_fig)  # draws the diagram


if __name__ == "__main__":  # runs only when started from the command line
    main()  # starts
