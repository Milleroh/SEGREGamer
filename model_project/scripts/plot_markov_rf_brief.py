"""Create a compact publication-style schematic of physics_markov_rf."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "outputs" / "viz"


COLORS = {
    "ink": "#18323F",
    "muted": "#5E7480",
    "line": "#A9B8C0",
    "input": "#EAF3F8",
    "input_edge": "#2F6B9A",
    "physics": "#EAF5EF",
    "physics_edge": "#3B8D64",
    "markov": "#FFF4DE",
    "markov_edge": "#C48A2C",
    "merge": "#F1ECF8",
    "merge_edge": "#7A5EA8",
    "rf": "#E8EFF3",
    "rf_edge": "#344E5C",
    "positive": "#DCEFE5",
    "negative": "#F4E5E2",
}


def rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    facecolor: str,
    edgecolor: str,
    radius: float = 0.018,
    linewidth: float = 1.6,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        transform=ax.transAxes,
        clip_on=False,
    )
    ax.add_patch(patch)
    return patch


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    connectionstyle: str = "arc3,rad=0",
    color: str | None = None,
    linewidth: float = 1.7,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=linewidth,
            color=color or COLORS["muted"],
            connectionstyle=connectionstyle,
            transform=ax.transAxes,
            clip_on=False,
        )
    )


def label(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    size: float,
    weight: str = "normal",
    color: str | None = None,
    ha: str = "center",
    va: str = "center",
    family: str = "DejaVu Sans",
) -> None:
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=size,
        fontweight=weight,
        color=color or COLORS["ink"],
        fontfamily=family,
    )


def draw_forest(ax: plt.Axes, x: float, y: float) -> None:
    """Draw a restrained three-tree glyph inside the RF block."""
    for offset, height in ((-0.022, 0.055), (0.0, 0.072), (0.022, 0.050)):
        trunk_x = x + offset
        ax.plot(
            [trunk_x, trunk_x],
            [y - 0.036, y + height - 0.015],
            color=COLORS["rf_edge"],
            linewidth=1.2,
            transform=ax.transAxes,
            clip_on=False,
        )
        for dx, dy in ((-0.012, 0.01), (0.012, 0.025), (-0.009, 0.041)):
            ax.plot(
                [trunk_x, trunk_x + dx],
                [y + dy - 0.01, y + dy],
                color=COLORS["rf_edge"],
                linewidth=1.0,
                transform=ax.transAxes,
                clip_on=False,
            )
            ax.scatter(
                [trunk_x + dx],
                [y + dy],
                s=12,
                color=COLORS["rf_edge"],
                transform=ax.transAxes,
                clip_on=False,
                zorder=5,
            )


def build_figure() -> plt.Figure:
    fig, ax = plt.subplots(figsize=(15.5, 6.8), dpi=180)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    label(
        ax,
        0.045,
        0.935,
        "physics_markov_rf: sequence-to-phase prediction",
        21,
        weight="bold",
        ha="left",
    )
    label(
        ax,
        0.045,
        0.885,
        "Physics-informed interaction descriptors and second-order sequence context are integrated by a frozen random forest.",
        10.5,
        color=COLORS["muted"],
        ha="left",
    )

    # Input sequence.
    rounded_box(ax, 0.045, 0.34, 0.145, 0.30, COLORS["input"], COLORS["input_edge"])
    label(ax, 0.1175, 0.585, "Sequence", 14, weight="bold")
    label(
        ax,
        0.1175,
        0.515,
        "ACTGAAATGGAATC...",
        10.5,
        family="DejaVu Sans Mono",
    )
    label(ax, 0.1175, 0.455, "overlapping local windows", 8.8, color=COLORS["muted"])
    for index, trimer in enumerate(("ACT", "CTG", "TGA", "GAA")):
        x = 0.065 + index * 0.028
        rounded_box(ax, x, 0.375, 0.025, 0.042, "#FFFFFF", COLORS["input_edge"], radius=0.006, linewidth=0.8)
        label(ax, x + 0.0125, 0.396, trimer, 6.8, family="DejaVu Sans Mono")

    # Parallel feature branches.
    rounded_box(ax, 0.265, 0.545, 0.255, 0.245, COLORS["physics"], COLORS["physics_edge"])
    label(ax, 0.288, 0.747, "PHYSICS", 8.5, weight="bold", color=COLORS["physics_edge"], ha="left")
    label(ax, 0.3925, 0.702, "Interaction descriptors", 13.2, weight="bold")
    label(ax, 0.292, 0.645, r"$\Delta\varepsilon$", 14, weight="bold", ha="left")
    label(ax, 0.355, 0.645, "heterotypic PLL–RNA/DNA drive", 9.3, color=COLORS["muted"], ha="left")
    label(ax, 0.292, 0.600, r"$\Delta stack$", 13, weight="bold", ha="left")
    label(ax, 0.375, 0.600, "homotypic stacking contrast", 9.3, color=COLORS["muted"], ha="left")
    label(ax, 0.292, 0.558, r"$stack_{mean}$", 12.5, weight="bold", ha="left")
    label(ax, 0.390, 0.558, "local stacking background", 9.3, color=COLORS["muted"], ha="left")

    rounded_box(ax, 0.265, 0.205, 0.255, 0.245, COLORS["markov"], COLORS["markov_edge"])
    label(ax, 0.288, 0.407, "SEQUENCE CONTEXT", 8.5, weight="bold", color=COLORS["markov_edge"], ha="left")
    label(ax, 0.3925, 0.362, "Second-order Markov", 13.2, weight="bold")
    label(ax, 0.292, 0.310, r"$P(b_i\mid b_{i-2},b_{i-1},phase)$", 10.2, ha="left")
    label(ax, 0.292, 0.268, r"$\ell_i=\log(P_{core}/P_{single})$", 10.2, ha="left")
    label(ax, 0.292, 0.226, r"$C_{markov}=mean(\ell_i)$", 11.3, weight="bold", ha="left")

    arrow(ax, (0.19, 0.49), (0.26, 0.665), connectionstyle="arc3,rad=0.12")
    arrow(ax, (0.19, 0.49), (0.26, 0.325), connectionstyle="arc3,rad=-0.12")

    # Feature merge.
    rounded_box(ax, 0.595, 0.315, 0.135, 0.35, COLORS["merge"], COLORS["merge_edge"])
    label(ax, 0.6625, 0.610, "Feature vector", 12.8, weight="bold")
    label(ax, 0.6625, 0.515, r"$\Delta\varepsilon$", 12.5, weight="bold")
    label(ax, 0.6625, 0.465, r"$\Delta stack$", 11.7, weight="bold")
    label(ax, 0.6625, 0.415, r"$stack_{mean}$", 11.2, weight="bold")
    label(ax, 0.6625, 0.365, r"$C_{markov}$", 11.7, weight="bold")
    arrow(ax, (0.52, 0.665), (0.595, 0.565), connectionstyle="arc3,rad=0.07")
    arrow(ax, (0.52, 0.325), (0.595, 0.415), connectionstyle="arc3,rad=-0.07")

    # Random forest.
    rounded_box(ax, 0.790, 0.345, 0.125, 0.29, COLORS["rf"], COLORS["rf_edge"])
    draw_forest(ax, 0.8525, 0.515)
    label(ax, 0.8525, 0.590, "Random Forest", 12.8, weight="bold")
    label(ax, 0.8525, 0.405, "nonlinear decision boundary", 8.5, color=COLORS["muted"])
    arrow(ax, (0.73, 0.49), (0.79, 0.49))

    # Output probability and phase decision.
    rounded_box(ax, 0.945, 0.345, 0.045, 0.29, "#FFFFFF", COLORS["line"], radius=0.014)
    label(ax, 0.9675, 0.592, "Output", 10.5, weight="bold")
    label(ax, 0.9675, 0.535, r"$P_{core}$", 11.5, weight="bold")
    ax.add_patch(
        Rectangle(
            (0.957, 0.405),
            0.021,
            0.095,
            facecolor=COLORS["positive"],
            edgecolor=COLORS["physics_edge"],
            linewidth=1.0,
            transform=ax.transAxes,
        )
    )
    ax.plot([0.952, 0.983], [0.4525, 0.4525], color=COLORS["ink"], linewidth=1.0, transform=ax.transAxes)
    label(ax, 0.9675, 0.380, "0.50", 7.7, color=COLORS["muted"])
    arrow(ax, (0.915, 0.49), (0.943, 0.49))

    # Compact interpretation bar.
    rounded_box(ax, 0.265, 0.080, 0.650, 0.070, "#F7F9FA", "#D4DEE3", radius=0.012, linewidth=1.0)
    label(
        ax,
        0.590,
        0.115,
        "P(core-shell) ≥ 0.50  →  core-shell     |     P(core-shell) < 0.50  →  single-phase",
        10.2,
        weight="bold",
    )

    label(
        ax,
        0.045,
        0.025,
        "Model frozen after family-grouped cross-validation; external sequences are scored without using their experimental labels.",
        8.8,
        color=COLORS["muted"],
        ha="left",
    )

    return fig


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig = build_figure()
    stem = OUTPUT_DIR / "physics_markov_rf_brief_schematic"
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.png/.svg/.pdf")


if __name__ == "__main__":
    main()
