"""Block diagram of the best ViT (vit_t04_patch4) -> results/figures/arch_vit.png (run from the repo root).
Parameter counts come from build_vit_classifier(patch_size=4).count_params() = 835,722."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

C = {"io": "#E6E8EB", "emb": "#CFE8E4", "blk": "#FBE3C2", "head": "#E1D7F0", "norm": "#F2F2F2",
     "edge": "#3B4552", "text": "#1F2933", "muted": "#5B6773"}

fig, ax = plt.subplots(figsize=(11.5, 13))
ax.set_xlim(0, 11.5); ax.set_ylim(0, 13.4); ax.axis("off")

def box(cx, cy, w, h, title, sub=None, color="io", fs=10.5, lw=1.3, ls="-"):
    ax.add_patch(FancyBboxPatch((cx - w/2, cy - h/2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=C[color], ec=C["edge"], lw=lw, ls=ls, zorder=2))
    if sub:
        ax.text(cx, cy + h*0.17, title, ha="center", va="center", fontsize=fs, color=C["text"], weight="bold", zorder=3)
        ax.text(cx, cy - h*0.2, sub, ha="center", va="center", fontsize=fs-1.8, color=C["muted"], zorder=3)
    else:
        ax.text(cx, cy, title, ha="center", va="center", fontsize=fs, color=C["text"], weight="bold", zorder=3)

def arrow(x1, y1, x2, y2, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
                                 lw=1.3, color=C["edge"], connectionstyle=f"arc3,rad={rad}", ls=ls, zorder=1))

def shape(cy, text, x=2.75):  # tensor-shape label between boxes
    ax.text(x + 0.12, cy, text, ha="left", va="center", fontsize=8.6, color=C["muted"], style="italic")

ax.text(5.75, 13.05, "ViT classifier (best trial: vit_t04_patch4) — 64×64 images, 10 classes",
        ha="center", fontsize=14, weight="bold", color=C["text"])
ax.text(5.75, 12.7, "Total 835,722 parameters  ·  all trained from scratch (random init)  ·  nothing pretrained, nothing frozen",
        ha="center", fontsize=9.6, color=C["muted"])

X, W, H = 2.75, 4.7, 0.82
ys = [11.75 - 1.22*i for i in range(9)]
items = [
    ("Input image", "(N, 64, 64, 3)  ·  float32 in [-1, 1]", "io"),
    ("Patch embedding", "Conv2D 4×4, stride 4, 128 filters  ·  6,272 params", "emb"),
    ("Flatten to tokens", "16×16 grid → 256 tokens of dim 128", "emb"),
    ("Prepend [CLS] token", "learnable vector  ·  128 params", "emb"),
    ("+ Position embedding, Dropout 0.1", "learnable (257×128)  ·  32,896 params", "emb"),
    ("Transformer block  ×  6", "6 × 132,480 = 794,880 params  (details →)", "blk"),
    ("Final LayerNorm", "256 params", "norm"),
    ("Take [CLS] token", "(N, 257, 128) → (N, 128)", "head"),
    ("Dense (linear head)", "128 → 10  ·  1,290 params  ·  output = raw logits (N, 10)", "head"),
]
for (t, s, col), y in zip(items, ys):
    box(X, y, W, H, t, s, col, lw=2.0 if col == "blk" else 1.3)
shapes = ["(N, 64, 64, 3)", "(N, 16, 16, 128)", "(N, 256, 128)", "(N, 257, 128)", "(N, 257, 128)",
          "(N, 257, 128)", "(N, 257, 128)", "(N, 128)"]
for i in range(8):
    arrow(X, ys[i] - H/2 - 0.02, X, ys[i+1] + H/2 + 0.02)
    shape((ys[i] + ys[i+1]) / 2, shapes[i], x=X + 0.05)
box(X, 0.55, 3.3, 0.6, "Softmax is applied only at inference/loss", None, "io", fs=8.6, ls="--", lw=1.0)
arrow(X, ys[8] - H/2 - 0.02, X, 0.55 + 0.32)

# ---- detail panel: one Transformer block
px0, px1, py0, py1 = 7.55, 11.25, 2.45, 11.75
ax.add_patch(FancyBboxPatch((px0, py0), px1-px0, py1-py0, boxstyle="round,pad=0.02,rounding_size=0.15",
                            fc="#FFFBF3", ec="#C98A2B", lw=1.6, ls="--", zorder=0))
ax.text((px0+px1)/2, py1 - 0.3, "Inside one Transformer block (pre-LN)", ha="center", fontsize=10.5,
        weight="bold", color=C["text"])
ax.plot([X + W/2, px0], [ys[5], ys[5]], color="#C98A2B", lw=1.4, ls="--", zorder=1)

dx, dw, dh = 9.2, 2.35, 0.56
dy = [10.25, 9.38, 8.6, 7.85, 6.95, 6.05, 5.28, 4.5, 3.7]
box(dx, dy[0], dw, dh, "LayerNorm", "256 params", "norm", fs=9.2)
box(dx, dy[1], dw, dh+0.1, "Multi-head self-attention", "4 heads, key dim 32 · 66,048", "blk", fs=9.2)
box(dx, dy[2], dw, dh-0.1, "Dropout 0.1", None, "norm", fs=9.0)
ax.add_patch(Circle((dx, dy[3]), 0.2, fc="white", ec=C["edge"], lw=1.3, zorder=2))
ax.text(dx, dy[3], "+", ha="center", va="center", fontsize=13, weight="bold", zorder=3)
box(dx, dy[4], dw, dh, "LayerNorm", "256 params", "norm", fs=9.2)
box(dx, dy[5], dw, dh+0.1, "Dense 128 → 256, GELU", "33,024 params", "blk", fs=9.2)
box(dx, dy[6], dw, dh-0.1, "Dropout 0.1", None, "norm", fs=9.0)
box(dx, dy[7], dw, dh+0.1, "Dense 256 → 128", "32,896 params", "blk", fs=9.2)
ax.add_patch(Circle((dx, dy[8]), 0.2, fc="white", ec=C["edge"], lw=1.3, zorder=2))
ax.text(dx, dy[8], "+", ha="center", va="center", fontsize=13, weight="bold", zorder=3)
tops = [dh/2, (dh+0.1)/2, (dh-0.1)/2, 0.2, dh/2, (dh+0.1)/2, (dh-0.1)/2, (dh+0.1)/2, 0.2]
for i in range(8):
    arrow(dx, dy[i] - tops[i] - 0.02, dx, dy[i+1] + tops[i+1] + 0.02)
# entry arrow + residual (skip) connections drawn as clean elbows on the right
OR = "#C98A2B"
xr = dx + dw/2 + 0.28
ax.plot([dx, dx], [py1 - 0.75, dy[0] + dh/2 + 0.02], color=C["edge"], lw=1.3, zorder=1)
ax.add_patch(FancyArrowPatch((dx, dy[0] + dh/2 + 0.2), (dx, dy[0] + dh/2 + 0.02), arrowstyle="-|>",
                             mutation_scale=13, lw=1.3, color=C["edge"], zorder=1))
def skip(y_from, y_to):
    ax.plot([dx, xr, xr], [y_from, y_from, y_to], color=OR, lw=1.5, zorder=1)
    ax.add_patch(FancyArrowPatch((xr, y_to), (dx + 0.21, y_to), arrowstyle="-|>", mutation_scale=12,
                                 lw=1.5, color=OR, zorder=1))
skip(dy[0] + dh/2 + 0.2, dy[3])
skip(dy[3] - 0.5, dy[8])
ax.text(xr + 0.1, (dy[0] + dy[3]) / 2, "skip", fontsize=8, color=OR, ha="left", va="center", rotation=90)
ax.text(xr + 0.1, (dy[3] + dy[8]) / 2, "skip", fontsize=8, color=OR, ha="left", va="center", rotation=90)
ax.add_patch(FancyArrowPatch((dx, dy[8] - 0.22), (dx, py0 + 0.95), arrowstyle="-|>", mutation_scale=13,
                             lw=1.3, color=C["edge"], zorder=1))
ax.text(dx, py0 + 0.78, "block output (N, 257, 128)", ha="center", fontsize=8.2, color=C["muted"], style="italic")
ax.text((px0+px1)/2, py0 + 0.3, "block total = 512 (LN) + 66,048 (attention)\n+ 65,920 (MLP) = 132,480 params",
        ha="center", va="center", fontsize=8.2, color=C["muted"])

# legend
lx, ly = 7.55, 1.75
for i, (col, lab) in enumerate([("emb", "input embedding"), ("blk", "Transformer layers"), ("head", "classification head"), ("norm", "norm / dropout")]):
    ax.add_patch(FancyBboxPatch((lx + (i % 2) * 1.9, ly - (i // 2) * 0.42), 0.28, 0.24, boxstyle="round,pad=0.01",
                                fc=C[col], ec=C["edge"], lw=1))
    ax.text(lx + (i % 2) * 1.9 + 0.38, ly - (i // 2) * 0.42 + 0.12, lab, fontsize=8.4, va="center", color=C["text"])
ax.text(lx, 0.75, "Settings: patch 4×4 · embed dim 128 · depth 6 · 4 heads\n"
        "MLP ratio 2 · dropout 0.1 · AdamW (lr 5e-4, wd 0.05)\n"
        "cosine schedule · 4,500-step ceiling",
        fontsize=8.2, color=C["muted"], va="center", linespacing=1.5)
fig.savefig("results/figures/arch_vit.png", dpi=200, bbox_inches="tight", facecolor="white")
