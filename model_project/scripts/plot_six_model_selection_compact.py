"""Create a compact core-model comparison for Panel C of the main figure.

Out-of-fold balanced accuracy and ROC-AUC are shown as point estimates with
horizontal 95% bootstrap confidence intervals. The selected Physics +
C_markov random forest is highlighted without claiming significance, because
the bootstrap intervals overlap.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs" / "six_model_selection_figure" / "six_model_grouped_cv_summary.csv"
OUT = ROOT / "outputs" / "six_model_selection_figure"
OUT.mkdir(parents=True, exist_ok=True)

MODEL_ORDER = [
    "physics_rf",
    "physics_grammar_rf",
    "physics_markov_rf",
    "physics_embedding_rf",
    "sequence_cnn",
]
LABELS = {
    "physics_rf": "Physics-only RF",
    "physics_grammar_rf": "Physics + sticker\ncontinuity RF",
    "physics_markov_rf": "Physics + sequence\ngrammar RF",
    "physics_embedding_rf": "Physics + CNN\nfeatures RF",
    "sequence_cnn": "CNN",
}
SELECTED = "physics_markov_rf"

# Restrained colors matched to the existing blue/orange statistical panels.
BA = "#D86F3D"
AUC = "#2E76A8"
INK = "#20262D"
MID = "#66717B"
GRID = "#D8E0E6"
SELECT_BG = "#EAF3F8"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 5.0,
    "axes.titlesize": 5.7,
    "axes.labelsize": 4.8,
    "xtick.labelsize": 4.4,
    "ytick.labelsize": 4.5,
    "legend.fontsize": 4.4,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.55,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.0,
    "xtick.major.size": 2.0,
    "ytick.major.size": 0.0,
})


def make_panel() -> Path:
    df = pd.read_csv(INPUT).set_index("model").loc[MODEL_ORDER]

    # Exact aspect ratio of the provided Panel C interior (165 x 225 pixels).
    fig, ax = plt.subplots(figsize=(1.65, 2.25), facecolor="none")
    fig.patch.set_visible(False)
    ax.patch.set_visible(False)
    fig.subplots_adjust(left=0.47, right=0.965, top=0.82, bottom=0.15)

    y = np.arange(len(MODEL_ORDER))[::-1].astype(float)
    selected_y = y[MODEL_ORDER.index(SELECTED)]
    ax.axhspan(selected_y - 0.43, selected_y + 0.43, color=SELECT_BG, zorder=0)

    specs = [
        ("Balanced accuracy", "balanced_accuracy", "balanced_accuracy_ci_low", "balanced_accuracy_ci_high", +0.12, "o", BA),
        ("ROC-AUC", "roc_auc", "roc_auc_ci_low", "roc_auc_ci_high", -0.12, "D", AUC),
    ]

    for _, value_col, low_col, high_col, offset, marker, color in specs:
        values = df[value_col].to_numpy(float)
        lows = df[low_col].to_numpy(float)
        highs = df[high_col].to_numpy(float)
        for i, model in enumerate(MODEL_ORDER):
            selected = model == SELECTED
            ax.errorbar(
                values[i], y[i] + offset,
                xerr=[[values[i] - lows[i]], [highs[i] - values[i]]],
                fmt=marker,
                markersize=3.2 if selected else 2.7,
                markerfacecolor=color,
                markeredgecolor="white",
                markeredgewidth=0.45,
                ecolor=color,
                elinewidth=0.9 if selected else 0.65,
                capsize=1.4,
                capthick=0.65,
                alpha=1.0 if selected else 0.82,
                zorder=4,
            )

    ax.set_yticks(y)
    ax.set_yticklabels([LABELS[m] for m in MODEL_ORDER])
    for label, model in zip(ax.get_yticklabels(), MODEL_ORDER):
        if model == SELECTED:
            label.set_color(AUC)
            label.set_fontweight("bold")
        else:
            label.set_color(INK)

    ax.set_xlim(0.60, 0.98)
    ax.set_xticks([0.6, 0.7, 0.8, 0.9])
    ax.set_xlabel("CV score (95% CI)", color=INK, labelpad=2.0)
    ax.set_ylim(-0.55, len(MODEL_ORDER) - 0.45)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.45)
    ax.grid(axis="y", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(MID)
    ax.tick_params(axis="x", colors=MID, pad=1.5)
    ax.tick_params(axis="y", pad=2.0)

    ax.set_title("Cross-validation", color=INK, fontweight="normal", fontsize=5.2, pad=13.0)
    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=3.0,
               markerfacecolor=BA, markeredgecolor="white", markeredgewidth=0.4,
               label="BA"),
        Line2D([0], [0], marker="D", linestyle="none", markersize=2.8,
               markerfacecolor=AUC, markeredgecolor="white", markeredgewidth=0.4,
               label="ROC–AUC"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 1.115),
              ncol=2, columnspacing=0.75, handletextpad=0.25, borderaxespad=0.0,
              frameon=False)


    stem = OUT / "panel_c_model_comparison"
    fig.savefig(stem.with_suffix(".svg"), transparent=True, facecolor="none")
    fig.savefig(stem.with_suffix(".pdf"), transparent=True, facecolor="none")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, transparent=True, facecolor="none")
    fig.savefig(stem.with_suffix(".png"), dpi=600, transparent=True, facecolor="none")
    plt.close(fig)
    return stem.with_suffix(".svg")


if __name__ == "__main__":
    print(make_panel())
