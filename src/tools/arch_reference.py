"""Draw the block diagram of the pretrained reference network (report Figure 1).

    python src/tools/arch_reference.py            -> results/figures/arch_reference.png
Colours: blue = pretrained on ImageNet-1k and fine-tuned, orange = trained from scratch,
grey = no parameters. The numbers are the ones of build_reference(backbone="ResNet50"); a test
checks them against the Keras model.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
# (title, output size, parameters, kind)
BLOCKS = [
    ("Input image", "64 x 64 x 3\n(uint8 0..255)", 0, "none"),
    ("Resizing", "S x S x 3\n(S = 64 or 128)", 0, "none"),
    ("preprocess_input", "S x S x 3", 0, "none"),
    ("ResNet50\n(+ global avg pool)", "2,048", 23_587_712, "pretrained"),
    ("Dropout 0.2", "2,048", 0, "none"),
    ("Dense head", "10 logits", 20_490, "scratch"),
]
COLORS = {"pretrained": "#bfdbfe", "scratch": "#fed7aa", "none": "#e5e7eb"}


def draw(out):
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.set_xlim(0, len(BLOCKS) * 2.0)
    ax.set_ylim(0, 3)
    ax.axis("off")
    for i, (title, size, params, kind) in enumerate(BLOCKS):
        x = i * 2.0 + 0.1
        ax.add_patch(FancyBboxPatch((x, 0.8), 1.5, 1.5, boxstyle="round,pad=0.03",
                                    fc=COLORS[kind], ec="#374151", lw=1.2))
        ax.text(x + 0.75, 1.85, title, ha="center", va="center", fontsize=8.5, fontweight="bold")
        ax.text(x + 0.75, 1.3, size, ha="center", va="center", fontsize=8)
        ax.text(x + 0.75, 0.55, f"{params:,} params" if params else "no parameters",
                ha="center", va="center", fontsize=7.5, color="#4b5563")
        if i < len(BLOCKS) - 1:
            ax.annotate("", xy=(x + 1.95, 1.55), xytext=(x + 1.6, 1.55),
                        arrowprops=dict(arrowstyle="->", color="#374151"))
    total = sum(b[2] for b in BLOCKS)
    ax.text(len(BLOCKS), 2.75, f"Pretrained reference: total {total:,} parameters, all trainable (nothing frozen)",
            ha="center", fontsize=10, fontweight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=COLORS[k], ec="#374151") for k in ("pretrained", "scratch", "none")]
    ax.legend(handles, ["pretrained on ImageNet-1k, fine-tuned", "trained from scratch", "no parameters"],
              loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.05))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return total


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "figures" / "arch_reference.png"))
    print("total parameters:", f"{draw(ap.parse_args().out):,}")
