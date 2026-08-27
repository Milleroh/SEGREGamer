"""Plot GAA-context enrichment without unsupervised clustering.

Rows are ordered by the experimental phase label: all core-shell sequences are
shown first, followed by all single-phase sequences. Each phase block is
randomized independently with a recorded seed. The five columns use the same
log2 enrichment relative to the uniform 64-trimer baseline as the cluster
figure.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from .plot_gaa_context_clustering import (
    CATEGORY_SIZES,
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    INPUT_FILE,
    JEFFREYS_ALPHA,
    N_TRIMER_TYPES,
    PHASE_COLORS,
)


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "gaa_clustering_figure"
RANDOM_SEED = 20260730

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7.5,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)


def load_ordered_data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    frame = pd.read_csv(INPUT_FILE)
    frame = frame.loc[frame["Label"].isin(["Yes", "No"])].copy()
    frame["phase_order"] = frame["Label"].map({"Yes": 0, "No": 1})
    frame = frame.sort_values(["phase_order", "ID"]).reset_index(drop=True)
    rng = np.random.default_rng(RANDOM_SEED)
    core_shell_indices = frame.index[frame["Label"] == "Yes"].to_numpy(copy=True)
    single_phase_indices = frame.index[frame["Label"] == "No"].to_numpy(copy=True)
    rng.shuffle(core_shell_indices)
    rng.shuffle(single_phase_indices)
    row_order = np.concatenate([core_shell_indices, single_phase_indices])
    frame = frame.iloc[row_order].reset_index(drop=True)

    raw_features = frame.loc[:, FEATURE_COLUMNS].to_numpy(dtype=float)
    n_windows = frame["GAA_n_trimer_windows"].to_numpy(dtype=float)[:, None]
    observed_counts = raw_features * n_windows
    smoothed_rates = (observed_counts + JEFFREYS_ALPHA * CATEGORY_SIZES) / (
        n_windows + JEFFREYS_ALPHA * N_TRIMER_TYPES
    )
    enrichment_features = np.log2(
        smoothed_rates / (CATEGORY_SIZES / N_TRIMER_TYPES)
    )
    return frame, raw_features, enrichment_features


def save_source_data(
    frame: pd.DataFrame,
    raw_features: np.ndarray,
    enrichment_features: np.ndarray,
) -> None:
    source = frame[["ID", "Name", "Label", "phase_order", "GAA_n_trimer_windows"]].copy()
    source["row_order"] = np.arange(len(source))
    source["shuffle_seed"] = RANDOM_SEED
    for index, label in enumerate(FEATURE_LABELS):
        source[f"{label}_rate"] = raw_features[:, index]
        source[f"{label}_log2_enrichment"] = enrichment_features[:, index]
    source.to_csv(
        OUTPUT_DIR / "gaa_context_ordered_heatmap_source_data.csv",
        index=False,
    )


def create_figure(
    frame: pd.DataFrame,
    raw_features: np.ndarray,
    enrichment_features: np.ndarray,
) -> None:
    n_rows = len(frame)
    n_core_shell = int((frame["Label"] == "Yes").sum())
    n_single_phase = int((frame["Label"] == "No").sum())

    fig = plt.figure(figsize=(5.35, 6.35))
    grid = fig.add_gridspec(
        nrows=1,
        ncols=3,
        width_ratios=(1.10, 0.12, 3.85),
        left=0.06,
        right=0.94,
        top=0.875,
        bottom=0.12,
        wspace=0.04,
    )
    ax_labels = fig.add_subplot(grid[0, 0])
    ax_phase = fig.add_subplot(grid[0, 1])
    ax_heat = fig.add_subplot(grid[0, 2])

    norm = TwoSlopeNorm(vmin=-2.5, vcenter=0.0, vmax=3.75)
    image = ax_heat.imshow(
        enrichment_features,
        aspect="auto",
        interpolation="nearest",
        cmap="RdBu_r",
        norm=norm,
    )
    ax_heat.set_xticks(np.arange(len(FEATURE_LABELS)))
    ax_heat.set_xticklabels(FEATURE_LABELS, fontsize=8)
    ax_heat.xaxis.tick_top()
    ax_heat.tick_params(axis="x", length=0, pad=4)
    ax_heat.set_yticks([])
    ax_heat.set_xlabel("GAA-centered trimer window", labelpad=8, fontsize=8)
    ax_heat.xaxis.set_label_position("bottom")
    ax_heat.axhline(n_core_shell - 0.5, color="#4D5358", linewidth=1.0)
    for spine in ax_heat.spines.values():
        spine.set_visible(False)

    phase_rgb = np.array(
        [
            mpl.colors.to_rgb(PHASE_COLORS["Core-shell"])
            if label == "Yes"
            else mpl.colors.to_rgb(PHASE_COLORS["Single-phase"])
            for label in frame["Label"]
        ]
    )
    ax_phase.imshow(phase_rgb[:, None, :], aspect="auto", interpolation="nearest")
    ax_phase.set_xticks([])
    ax_phase.set_yticks([])
    ax_phase.axhline(n_core_shell - 0.5, color="white", linewidth=1.0)
    for spine in ax_phase.spines.values():
        spine.set_visible(False)

    ax_labels.set_xlim(0, 1)
    ax_labels.set_ylim(n_rows - 0.5, -0.5)
    ax_labels.axhline(n_core_shell - 0.5, color="#4D5358", linewidth=1.0)
    ax_labels.text(
        1.0,
        (n_core_shell - 1) / 2,
        f"Core-shell\n(n = {n_core_shell})",
        ha="right",
        va="center",
        color=PHASE_COLORS["Core-shell"],
        fontsize=8,
        fontweight="bold",
    )
    ax_labels.text(
        1.0,
        n_core_shell + (n_single_phase - 1) / 2,
        f"Single-phase\n(n = {n_single_phase})",
        ha="right",
        va="center",
        color=PHASE_COLORS["Single-phase"],
        fontsize=8,
        fontweight="bold",
    )
    ax_labels.axis("off")

    colorbar = fig.colorbar(image, ax=ax_heat, fraction=0.045, pad=0.03)
    colorbar.set_label(
        "log2 enrichment vs 64-trimer baseline",
        fontsize=7.5,
        labelpad=5,
    )
    colorbar.ax.tick_params(labelsize=6.5, width=0.5, length=2)
    colorbar.outline.set_linewidth(0.5)

    fig.suptitle(
        "GAA-centered trimer context enrichment by phase",
        x=0.06,
        y=0.975,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    fig.text(
        0.06,
        0.925,
        f"n = {n_rows} non-precipitate sequences; rows ordered by phase only; "
        f"within-group order randomized with seed {RANDOM_SEED}; 0 = uniform 64-trimer baseline",
        ha="left",
        va="top",
        fontsize=6.8,
        color="#5C636A",
    )

    base = OUTPUT_DIR / "gaa_context_ordered_heatmap"
    fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{base}.svg", bbox_inches="tight")
    fig.savefig(f"{base}.pdf", bbox_inches="tight")
    fig.savefig(f"{base}.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)
    save_source_data(frame, raw_features, enrichment_features)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frame, raw_features, enrichment_features = load_ordered_data()
    create_figure(frame, raw_features, enrichment_features)
    print(f"Wrote phase-ordered GAA heatmap to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
