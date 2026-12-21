"""Generate the block diagram for Member 4's Efficient CNN (results/figures/arch_effnet.png)."""

from __future__ import annotations

from pathlib import Path
import matplotlib.patches as patches
import matplotlib.pyplot as plt


def generate_arch_effnet(output_path: Path = Path("results/figures/arch_effnet.png")) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13, 5.2), dpi=300)
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    NAVY = "#102A43"
    BLUE = "#1D4ED8"
    CYAN = "#0284C7"
    TEAL = "#0D9488"
    AMBER = "#D97706"
    BG_LIGHT = "#F8FAFC"
    BORDER = "#CBD5E1"

    def draw_box(x, y, w, h, title, sub1="", sub2="", fill="#EFF6FF", edge=BLUE):
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fill, edgecolor=edge, linewidth=1.8,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
                fontsize=9.5, fontweight="bold", color=NAVY)
        if sub1:
            ax.text(x + w / 2, y + h * 0.38, sub1, ha="center", va="center",
                    fontsize=8.0, color="#334155")
        if sub2:
            ax.text(x + w / 2, y + h * 0.16, sub2, ha="center", va="center",
                    fontsize=7.5, fontweight="bold", color=edge)

    def draw_arrow(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.35", color="#475569", lw=1.6),
        )

    ax.text(6.5, 4.88, "Efficient CNN Architecture (Built from Scratch for 64×64×3 Input)",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color=NAVY)
    ax.text(6.5, 4.56, "Inverted Residual (MBConv) Blocks with Depthwise Separable Convolutions & Squeeze-and-Excitation",
            ha="center", va="center", fontsize=9.2, color="#475569")

    y_top, h_top = 2.65, 1.45
    blocks = [
        (0.25, 1.35, "Input", "64×64×3", "[-1, 1] float32", "#F1F5F9", "#475569"),
        (1.90, 1.45, "Stem Conv", "3×3, s=2, BN", "32×32×24", "#EFF6FF", BLUE),
        (3.65, 1.55, "Stage 1", "1× MBConv1 (3×3)", "32×32×24", "#ECFEFF", CYAN),
        (5.50, 1.60, "Stage 2", "2× MBConv4 (3×3)", "16×16×40", "#ECFEFF", CYAN),
        (7.40, 1.60, "Stage 3", "2× MBConv4 (5×5)", "8×8×80", "#F0FDFA", TEAL),
        (9.30, 1.60, "Stage 4", "2× MBConv6 (3×3)", "4×4×128", "#F0FDFA", TEAL),
        (11.20, 1.55, "Head + Logits", "1×1→GAP→FC", "10 raw logits", "#FFFBEB", AMBER),
    ]

    for idx, (bx, bw, t, s1, s2, fl, ed) in enumerate(blocks):
        draw_box(bx, y_top, bw, h_top, t, s1, s2, fill=fl, edge=ed)
        if idx < len(blocks) - 1:
            draw_arrow(bx + bw + 0.06, y_top + h_top / 2, blocks[idx + 1][0] - 0.06, y_top + h_top / 2)

    inset = patches.FancyBboxPatch(
        (0.55, 0.22), 11.9, 1.92,
        boxstyle="round,pad=0.08,rounding_size=0.14",
        facecolor=BG_LIGHT, edgecolor=BORDER, linewidth=1.3, linestyle="--",
    )
    ax.add_patch(inset)
    ax.text(6.5, 1.94, "Inside One MBConv Block (with Residual Skip Connection when stride = 1 & C_in = C_out)",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color=NAVY)

    y_sub, h_sub = 0.42, 1.05
    sub_blocks = [
        (0.85, 1.50, "Block Input", "H×W×C_in", "", "#FFFFFF", "#64748B"),
        (2.70, 1.85, "1. Expand 1×1", "C_in → e·C_in", "BN + Swish", "#EFF6FF", BLUE),
        (4.90, 1.95, "2. Depthwise k×k", "Per-channel filter", "BN + Swish", "#ECFEFF", CYAN),
        (7.20, 1.85, "3. Squeeze-Excite", "GAP → FC → Sigmoid", "Channel attention", "#F0FDFA", TEAL),
        (9.40, 1.85, "4. Project 1×1", "e·C_in → C_out", "BN (Linear, no act.)", "#EFF6FF", BLUE),
        (11.55, 0.70, "+", "Add", "Skip", "#FFFBEB", AMBER),
    ]

    for idx, (bx, bw, t, s1, s2, fl, ed) in enumerate(sub_blocks):
        draw_box(bx, y_sub, bw, h_sub, t, s1, s2, fill=fl, edge=ed)
        if idx < len(sub_blocks) - 1:
            draw_arrow(bx + bw + 0.05, y_sub + h_sub / 2, sub_blocks[idx + 1][0] - 0.05, y_sub + h_sub / 2)

    ax.annotate(
        "", xy=(11.90, y_sub + h_sub + 0.06), xytext=(1.60, y_sub + h_sub + 0.06),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.22,head_length=0.3",
            color=AMBER, lw=1.6, ls="--",
            connectionstyle="arc3,rad=-0.13",
        ),
    )
    ax.text(6.75, 1.66, "Residual Skip Connection (stride = 1)", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=AMBER)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    print(f"Saved {generate_arch_effnet()}")
