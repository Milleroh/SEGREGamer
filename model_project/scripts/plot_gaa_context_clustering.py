"""Plot an unsupervised cluster heatmap of the five GAA-context features.

Each row is one non-precipitate sequence. The clustered features are the
fractions of overlapping trimer windows in the five wildcard positions around
GAA: XXG, XGA, GAA, AAX and AXX. The heatmap and clustering use log2
enrichment relative to the uniform 64-trimer baseline; the experimental phase
label is shown only as an annotation.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.metrics import silhouette_score


PROJECT_DIR = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_DIR / "outputs" / "gaa_neighborhood_analysis" / "sequence_metrics.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "gaa_clustering_figure"

FEATURE_COLUMNS = (
    "GAA_position_minus2_rate",
    "GAA_position_minus1_rate",
    "GAA_position_center_rate",
    "GAA_position_plus1_rate",
    "GAA_position_plus2_rate",
)
FEATURE_LABELS = ("XXG", "XGA", "GAA", "AAX", "AXX")
CATEGORY_SIZES = np.array((16, 4, 1, 4, 16), dtype=float)
N_TRIMER_TYPES = 64.0
JEFFREYS_ALPHA = 0.5
N_CLUSTERS = 2
PHASE_COLORS = {"Single-phase": "#4C78A8", "Core-shell": "#D55E5E"}
CLUSTER_COLORS = {1: "#E6AB02", 2: "#59A14F", 3: "#8C6BB1", 4: "#F28E2B", 5: "#76B7B2"}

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


def load_cluster_data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, int, float]:
    frame = pd.read_csv(INPUT_FILE)
    missing = [column for column in FEATURE_COLUMNS if column not in frame]
    if missing:
        raise ValueError(f"Missing GAA-context columns: {missing}")
    if not set(frame["Label"]).issubset({"Yes", "No"}):
        raise ValueError("The clustering input must exclude precipitate sequences")

    raw_features = frame.loc[:, FEATURE_COLUMNS].to_numpy(dtype=float)
    n_windows = frame["GAA_n_trimer_windows"].to_numpy(dtype=float)[:, None]
    observed_counts = raw_features * n_windows
    # Smooth each concrete trimer with a 0.5 Jeffreys pseudocount so that
    # zero-count GAA windows have finite log2 enrichment values.
    smoothed_rates = (observed_counts + JEFFREYS_ALPHA * CATEGORY_SIZES) / (
        n_windows + JEFFREYS_ALPHA * N_TRIMER_TYPES
    )
    enrichment_features = np.log2(
        smoothed_rates / (CATEGORY_SIZES / N_TRIMER_TYPES)
    )
    tree = linkage(enrichment_features, method="ward", optimal_ordering=True)
    cluster_labels = fcluster(tree, t=N_CLUSTERS, criterion="maxclust")
    silhouette = float(silhouette_score(enrichment_features, cluster_labels))
    frame = frame.copy()
    frame["cluster"] = cluster_labels
    frame["cluster_order"] = np.nan
    return frame, raw_features, enrichment_features, N_CLUSTERS, silhouette


def save_source_data(
    frame: pd.DataFrame,
    raw_features: np.ndarray,
    enrichment_features: np.ndarray,
    row_order: np.ndarray,
    cluster_count: int,
    silhouette: float,
) -> None:
    source = frame[["ID", "Name", "Label", "family_group", "cluster"]].copy()
    for index, label in enumerate(FEATURE_LABELS):
        source[f"{label}_rate"] = raw_features[:, index]
        source[f"{label}_log2_enrichment"] = enrichment_features[:, index]
    source["dendrogram_order"] = np.nan
    source.loc[row_order, "dendrogram_order"] = np.arange(len(row_order))
    source = source.sort_values("dendrogram_order").reset_index(drop=True)
    source.to_csv(OUTPUT_DIR / "gaa_context_clustering_source_data.csv", index=False)

    summary = (
        source.groupby(["cluster", "Label"], dropna=False)
        .size()
        .rename("n_sequences")
        .reset_index()
        .sort_values(["cluster", "Label"])
    )
    summary["n_clusters"] = cluster_count
    summary["silhouette_score"] = silhouette
    summary.to_csv(OUTPUT_DIR / "gaa_context_cluster_summary.csv", index=False)


def create_figure(
    frame: pd.DataFrame,
    enrichment_features: np.ndarray,
    cluster_count: int,
    silhouette: float,
) -> None:
    dendrogram_data = dendrogram(
        linkage(enrichment_features, method="ward", optimal_ordering=True),
        no_plot=True,
        orientation="left",
    )
    row_order = np.asarray(dendrogram_data["leaves"], dtype=int)
    ordered_features = enrichment_features[row_order]
    ordered_frame = frame.iloc[row_order].copy()

    fig = plt.figure(figsize=(5.35, 6.65))
    grid = fig.add_gridspec(
        nrows=1,
        ncols=4,
        width_ratios=(1.35, 0.12, 0.12, 3.65),
        left=0.06,
        right=0.94,
        top=0.875,
        bottom=0.12,
        wspace=0.04,
    )
    ax_dend = fig.add_subplot(grid[0, 0])
    ax_phase = fig.add_subplot(grid[0, 1])
    ax_cluster = fig.add_subplot(grid[0, 2])
    ax_heat = fig.add_subplot(grid[0, 3])

    tree = linkage(enrichment_features, method="ward", optimal_ordering=True)
    dendrogram(
        tree,
        ax=ax_dend,
        orientation="left",
        no_labels=True,
        color_threshold=0,
        above_threshold_color="#73787D",
        link_color_func=lambda _: "#73787D",
    )
    ax_dend.invert_yaxis()
    ax_dend.set_xticks([])
    ax_dend.set_yticks([])
    for spine in ax_dend.spines.values():
        spine.set_visible(False)

    phase_values = ordered_frame["Label"].map({"No": 0, "Yes": 1}).to_numpy()
    phase_rgb = np.array(
        [
            [0.298, 0.471, 0.659] if value == 0 else [0.835, 0.369, 0.369]
            for value in phase_values
        ]
    )
    ax_phase.imshow(phase_rgb[:, None, :], aspect="auto", interpolation="nearest")
    ax_phase.set_xticks([])
    ax_phase.set_yticks([])
    for spine in ax_phase.spines.values():
        spine.set_visible(False)

    cluster_values = ordered_frame["cluster"].to_numpy(dtype=int)
    cluster_rgb = np.array(
        [mpl.colors.to_rgb(CLUSTER_COLORS.get(value, "#808080")) for value in cluster_values]
    )
    ax_cluster.imshow(cluster_rgb[:, None, :], aspect="auto", interpolation="nearest")
    ax_cluster.set_xticks([])
    ax_cluster.set_yticks([])
    for spine in ax_cluster.spines.values():
        spine.set_visible(False)

    image = ax_heat.imshow(
        ordered_features,
        aspect="auto",
        interpolation="nearest",
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-2.5, vcenter=0.0, vmax=3.75),
    )
    ax_heat.set_xticks(np.arange(len(FEATURE_LABELS)))
    ax_heat.set_xticklabels(FEATURE_LABELS, fontsize=8)
    ax_heat.xaxis.tick_top()
    ax_heat.tick_params(axis="x", length=0, pad=4)
    ax_heat.set_yticks([])
    ax_heat.set_xlabel("GAA-centered trimer window", labelpad=8, fontsize=8)
    ax_heat.xaxis.set_label_position("bottom")
    ax_heat.grid(False)
    for spine in ax_heat.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(image, ax=ax_heat, fraction=0.045, pad=0.03)
    colorbar.set_label("log2 enrichment vs 64-trimer baseline", fontsize=7.5, labelpad=5)
    colorbar.ax.tick_params(labelsize=6.5, width=0.5, length=2)
    colorbar.outline.set_linewidth(0.5)

    phase_handles = [
        Patch(facecolor=PHASE_COLORS["Core-shell"], edgecolor="none", label="Core-shell"),
        Patch(facecolor=PHASE_COLORS["Single-phase"], edgecolor="none", label="Single-phase"),
    ]
    cluster_handles = [
        Patch(facecolor=CLUSTER_COLORS[index], edgecolor="none", label=f"Cluster {index}")
        for index in range(1, cluster_count + 1)
    ]
    fig.legend(
        handles=phase_handles + cluster_handles,
        loc="lower left",
        bbox_to_anchor=(0.06, 0.015),
        ncol=cluster_count + 2,
        frameon=False,
        fontsize=7,
        handlelength=0.9,
        columnspacing=0.9,
        handletextpad=0.35,
    )
    fig.suptitle(
        "Unsupervised clustering of GAA-centered trimer contexts",
        x=0.06,
        y=0.975,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    fig.text(
        0.06,
        0.925,
        f"n = {len(frame)} non-precipitate sequences; Ward linkage with k = {cluster_count} on five "
        f"log2-enrichment features; "
        f"0 = uniform 64-trimer baseline; silhouette = {silhouette:.2f}",
        ha="left",
        va="top",
        fontsize=6.8,
        color="#5C636A",
    )

    base = OUTPUT_DIR / "gaa_context_clustering"
    fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{base}.svg", bbox_inches="tight")
    fig.savefig(f"{base}.pdf", bbox_inches="tight")
    fig.savefig(f"{base}.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)

    frame.loc[row_order, "cluster_order"] = np.arange(len(row_order))
    save_source_data(
        frame,
        frame.loc[:, FEATURE_COLUMNS].to_numpy(dtype=float),
        enrichment_features,
        row_order,
        cluster_count,
        silhouette,
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frame, raw_features, enrichment_features, cluster_count, silhouette = load_cluster_data()
    create_figure(frame, enrichment_features, cluster_count, silhouette)
    print(
        f"Wrote GAA context clustering figure to {OUTPUT_DIR} "
        f"(k={cluster_count}, silhouette={silhouette:.3f})"
    )


if __name__ == "__main__":
    main()
