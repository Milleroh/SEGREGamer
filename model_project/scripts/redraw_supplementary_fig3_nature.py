"""Redraw Supplementary Fig. 3A-B as a single Nature-style composite.

The panel content is a deterministic schematic of the frozen-model candidate
workflow and the random-library generation rule described in the SI text.
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_BASE = ROOT / "model_project/outputs/viz/supplementary_fig3_candidate_workflow"

INK = "#1F2933"
MUTED = "#637381"
BLUE = "#2B6CB0"
BLUE_FILL = "#E8F0F8"
TEAL = "#2F856F"
TEAL_FILL = "#E7F3EE"
ORANGE = "#C66A16"
ORANGE_FILL = "#FFF0DE"
SLATE = "#72808C"
SLATE_FILL = "#F2F5F7"
LIGHT_BORDER = "#B7C2CC"


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 8,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.linewidth": 0.8,
        "savefig.facecolor": "white",
    }
)


def rounded_box(ax, x, y, width, height, face, edge, title, subtitle, title_size=11.0, subtitle_size=8.4):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.25,
        edgecolor=edge,
        facecolor=face,
        transform=ax.transAxes,
        clip_on=False,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height * 0.62,
        title,
        ha="center",
        va="center",
        color=INK,
        fontsize=title_size,
        fontweight="bold",
        transform=ax.transAxes,
    )
    ax.text(
        x + width / 2,
        y + height * 0.28,
        subtitle,
        ha="center",
        va="center",
        color=MUTED,
        fontsize=subtitle_size,
        linespacing=1.2,
        transform=ax.transAxes,
    )


def arrow(ax, start, end, color=SLATE, mutation_scale=10, linewidth=1.3):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=mutation_scale,
            linewidth=linewidth,
            color=color,
            transform=ax.transAxes,
            clip_on=False,
        )
    )


def draw_panel_a(ax):
    ax.set_axis_off()
    ax.text(0.015, 0.975, "a", ha="left", va="top", fontsize=12, fontweight="bold", color=INK, transform=ax.transAxes)
    ax.text(
        0.08,
        0.975,
        "Blind candidate generation and frozen-model selection",
        ha="left",
        va="top",
        fontsize=12.5,
        fontweight="bold",
        color=INK,
        transform=ax.transAxes,
    )
    ax.text(
        0.08,
        0.925,
        "Model parameters and selection rules are fixed before sequence nomination",
        ha="left",
        va="top",
        fontsize=8.5,
        color=MUTED,
        transform=ax.transAxes,
    )

    x, width, height = 0.105, 0.80, 0.105
    centers = [0.805, 0.665, 0.525, 0.385, 0.245]
    boxes = [
        (BLUE_FILL, BLUE, "Freeze physics + RF", "86 non-precipitate sequences → four-feature model"),
        (BLUE_FILL, BLUE, "Generate random library", "500,000 sequences; length 18–25 nt; A/C/G/T"),
        (TEAL_FILL, TEAL, "Compute physical features", "Delta-epsilon · Delta-stack · stack_mean · C_markov"),
        (TEAL_FILL, TEAL, "Score every candidate", "P(multiphase) and prediction uncertainty"),
        (ORANGE_FILL, ORANGE, "Filter, rank and select", "probability · uncertainty · range · novelty → six representatives"),
    ]
    for center, (face, edge, title, subtitle) in zip(centers, boxes):
        rounded_box(ax, x, center - height / 2, width, height, face, edge, title, subtitle)
    for upper, lower in zip(centers[:-1], centers[1:]):
        arrow(ax, (0.505, upper - height / 2 - 0.008), (0.505, lower + height / 2 + 0.008), color=SLATE)

    note = FancyBboxPatch(
        (0.105, 0.075),
        0.80,
        0.075,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        linewidth=0.8,
        edgecolor=LIGHT_BORDER,
        facecolor=SLATE_FILL,
        transform=ax.transAxes,
    )
    ax.add_patch(note)
    ax.text(
        0.505,
        0.112,
        "Generation is independent of model scores, thresholds,\nmotif rules and mutation",
        ha="center",
        va="center",
        fontsize=7.3,
        color=MUTED,
        transform=ax.transAxes,
    )


def draw_panel_b(ax):
    ax.set_axis_off()
    ax.text(0.015, 0.975, "b", ha="left", va="top", fontsize=12, fontweight="bold", color=INK, transform=ax.transAxes)
    ax.text(
        0.08,
        0.975,
        "Random-library generation rule",
        ha="left",
        va="top",
        fontsize=12.5,
        fontweight="bold",
        color=INK,
        transform=ax.transAxes,
    )
    ax.text(
        0.08,
        0.925,
        "Each record is sampled independently before scoring",
        ha="left",
        va="top",
        fontsize=8.5,
        color=MUTED,
        transform=ax.transAxes,
    )

    y, height = 0.47, 0.30
    xs = [0.035, 0.275, 0.515, 0.755]
    width = 0.205
    cards = [
        (SLATE_FILL, LIGHT_BORDER, "1  RNG", "default_rng()\nno seed specified\nsystem entropy"),
        (BLUE_FILL, BLUE, "2  Length", "L in {18, ..., 25}\nP(L) = 1/8\nfor each length"),
        (TEAL_FILL, TEAL, "3  Bases", "A / C / G / T\n25% each\nindependent\ndraws"),
        (ORANGE_FILL, ORANGE, "4  Write library", "repeat 500,000\ntimes\none sequence\nper line"),
    ]
    for x, (face, edge, title, subtitle) in zip(xs, cards):
        rounded_box(ax, x, y, width, height, face, edge, title, subtitle, title_size=9.7, subtitle_size=7.8)
    for left, right in zip(xs[:-1], xs[1:]):
        arrow(ax, (left + width + 0.012, y + height / 2), (right - 0.012, y + height / 2), color=SLATE, mutation_scale=9)

    ax.text(
        0.50,
        0.295,
        r"$X_i \sim \mathrm{Uniform}\{A,C,G,T\},\quad i=1,\ldots,L$",
        ha="center",
        va="center",
        fontsize=11.5,
        color=INK,
        transform=ax.transAxes,
    )
    ax.text(
        0.50,
        0.225,
        "No model scoring, filtering or mutation occurs during generation",
        ha="center",
        va="center",
        fontsize=8.4,
        color=MUTED,
        transform=ax.transAxes,
    )

    bottom = FancyBboxPatch(
        (0.12, 0.075),
        0.76,
        0.085,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        linewidth=0.9,
        edgecolor=ORANGE,
        facecolor=ORANGE_FILL,
        transform=ax.transAxes,
    )
    ax.add_patch(bottom)
    ax.text(
        0.50,
        0.117,
        "Output: 500,000 random DNA sequences of length 18–25 nt",
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color=INK,
        transform=ax.transAxes,
    )


def main():
    # Keep enough physical width for both panels while preserving readable text
    # when the composite is placed at the DOCX body width.
    fig = plt.figure(figsize=(10.0, 4.35), dpi=220, facecolor="white")
    grid = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.06, left=0.025, right=0.985, top=0.97, bottom=0.055)
    draw_panel_a(fig.add_subplot(grid[0, 0]))
    draw_panel_b(fig.add_subplot(grid[0, 1]))

    OUTPUT_BASE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_BASE.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(OUTPUT_BASE.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(OUTPUT_BASE.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(OUTPUT_BASE.with_suffix(".tiff"), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUTPUT_BASE)


if __name__ == "__main__":
    main()
