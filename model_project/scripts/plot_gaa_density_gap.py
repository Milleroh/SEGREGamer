"""Plot GAA density against mean inter-GAA gap length for all phase states."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "sequences_data_fig1_fig4b.csv"
OUTPUT_DIR = ROOT / "outputs" / "gaa_density_gap_figure"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PHASE_ORDER = ["Single-phase", "Core-shell"]
PHASE_LABELS = {
    "No": "Single-phase",
    "Yes": "Core-shell",
}
COLORS = {
    "Single-phase": "#4C78A8",
    "Core-shell": "#D55E5E",
}

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8.5,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)


def sequence_metrics(sequence: str) -> dict[str, float | int]:
    """Return exact GAA density and inter-motif spacer statistics."""
    starts = [
        index
        for index in range(max(len(sequence) - 2, 0))
        if sequence[index : index + 3] == "GAA"
    ]
    gap_lengths = [
        next_start - start - 3
        for start, next_start in zip(starts, starts[1:])
    ]
    return {
        "sequence_length": len(sequence),
        "GAA_count": len(starts),
        "GAA_density": len(starts) / max(len(sequence) - 2, 1),
        "inter_GAA_gap_count": len(gap_lengths),
        "mean_inter_GAA_gap_nt": (
            float(np.mean(gap_lengths)) if gap_lengths else np.nan
        ),
        "total_inter_GAA_gap_nt": int(sum(gap_lengths)),
    }


def load_data() -> pd.DataFrame:
    frame = pd.read_csv(DATA_FILE)
    frame = frame.loc[frame["Label"].isin(PHASE_LABELS)].copy()
    metrics = pd.DataFrame(
        [sequence_metrics(sequence) for sequence in frame["Sequence"]],
        index=frame.index,
    )
    frame = pd.concat([frame, metrics], axis=1)
    frame["phase"] = frame["Label"].map(PHASE_LABELS)
    frame["gap_defined"] = frame["inter_GAA_gap_count"] > 0
    return frame.reset_index(drop=True)


def plot(frame: pd.DataFrame) -> None:
    plotted = frame.loc[frame["gap_defined"]].copy()
    source_columns = [
        "ID",
        "Name",
        "Sequence",
        "Label",
        "phase",
        "sequence_length",
        "GAA_count",
        "GAA_density",
        "inter_GAA_gap_count",
        "mean_inter_GAA_gap_nt",
        "total_inter_GAA_gap_nt",
    ]
    frame[source_columns].to_csv(
        OUTPUT_DIR / "gaa_density_gap_source_data.csv", index=False
    )

    fig, ax = plt.subplots(figsize=(3.75, 3.35))
    for phase in PHASE_ORDER:
        subset = plotted.loc[plotted["phase"] == phase]
        ax.scatter(
            subset["GAA_density"],
            subset["mean_inter_GAA_gap_nt"],
            s=34,
            color=COLORS[phase],
            alpha=0.82,
            edgecolor="white",
            linewidth=0.45,
            label=f"{phase} (n={len(subset)})",
            zorder=3,
        )

    annotations = {
        "[GAA]8": (8, 8),
        "TERRA_M2": (-5, 6),
        "NARS_M2": (5, -11),
        "TERRA_M2_mut3": (6, -14),
    }
    for name, (dx, dy) in annotations.items():
        rows = plotted.loc[plotted["Name"] == name]
        if rows.empty:
            continue
        row = rows.iloc[0]
        ax.annotate(
            name,
            (row["GAA_density"], row["mean_inter_GAA_gap_nt"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7,
            color="#30343B",
            arrowprops={
                "arrowstyle": "-",
                "color": "#9AA2AA",
                "linewidth": 0.55,
                "shrinkA": 2,
                "shrinkB": 2,
            },
            zorder=5,
        )

    ax.set_xlabel("GAA density")
    ax.set_ylabel("Mean inter-GAA gap (nt)")
    ax.set_xlim(left=-0.01)
    ax.set_ylim(bottom=-0.25)
    ax.grid(axis="both", color="#E3E7EA", linewidth=0.55, alpha=0.75)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.02), ncol=1)
    ax.text(
        1.0,
        -0.18,
        "Each point is one sequence; mean gap is defined for sequences with >=2 GAA sites.",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.6,
        color="#68737D",
    )
    fig.tight_layout(pad=0.8)

    base = OUTPUT_DIR / "gaa_density_vs_inter_GAA_gap"
    fig.savefig(f"{base}.svg", bbox_inches="tight")
    fig.savefig(f"{base}.pdf", bbox_inches="tight")
    fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{base}.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot(load_data())
