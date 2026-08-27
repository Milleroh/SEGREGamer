"""Create a concise paper-style schematic for C_local_phys."""

from __future__ import annotations

from pathlib import Path


def main() -> None:
    import math

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "viz"
    output_dir.mkdir(parents=True, exist_ok=True)

    navy = "#173F5F"
    blue = "#2166AC"
    light_blue = "#DCEAF7"
    red = "#B2182B"
    light_red = "#F8D9DD"
    green = "#2E7D5B"
    light_green = "#E2F1E9"
    ink = "#20252B"
    muted = "#5F6B76"
    border = "#B8C2CC"
    pale = "#F5F7F9"
    base_colors = {
        "A": "#4C78A8",
        "C": "#59A14F",
        "G": "#F28E2B",
        "T": "#E15759",
    }

    fig = plt.figure(figsize=(14.4, 6.7), facecolor="white")
    grid = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.18, 1.60, 1.20],
        left=0.035,
        right=0.965,
        bottom=0.13,
        top=0.84,
        wspace=0.16,
    )
    axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    for axis in axes:
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.axis("off")

    fig.text(
        0.5,
        0.95,
        "A label-independent local physical context correction",
        ha="center",
        va="center",
        fontsize=17,
        fontweight="bold",
        color=ink,
    )
    fig.text(
        0.5,
        0.905,
        "C_local_phys converts overlapping local interaction windows into a signed sequence-level correction",
        ha="center",
        va="center",
        fontsize=10.5,
        color=muted,
    )

    def panel_title(axis, label, title):
        axis.text(0.02, 0.975, label, fontsize=12, fontweight="bold", color=navy, va="top")
        axis.text(0.105, 0.975, title, fontsize=12, fontweight="bold", color=ink, va="top")

    def rounded_box(axis, x, y, width, height, facecolor, edgecolor=border, radius=0.018, lw=1.2):
        patch = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle=f"round,pad=0.008,rounding_size={radius}",
            linewidth=lw,
            edgecolor=edgecolor,
            facecolor=facecolor,
        )
        axis.add_patch(patch)
        return patch

    def arrow(axis, start, end, color=muted, lw=1.8, mutation_scale=16):
        axis.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=mutation_scale,
                linewidth=lw,
                color=color,
                shrinkA=0,
                shrinkB=0,
            )
        )

    # Panel A: local physical windows.
    axis = axes[0]
    panel_title(axis, "A", "Local physical windows")
    axis.text(0.5, 0.875, "5'-TCGAAG-3'", ha="center", va="center", fontsize=14, color=ink)

    bases = list("TCGAAG")
    x0, y0, bw, gap = 0.08, 0.66, 0.115, 0.012
    for index, base in enumerate(bases):
        x = x0 + index * (bw + gap)
        axis.add_patch(
            FancyBboxPatch(
                (x, y0),
                bw,
                0.13,
                boxstyle="round,pad=0.004,rounding_size=0.012",
                linewidth=1.0,
                edgecolor=base_colors[base],
                facecolor="white",
            )
        )
        axis.text(x + bw / 2, y0 + 0.065, base, ha="center", va="center", fontsize=14, fontweight="bold", color=base_colors[base])

    axis.text(0.08, 0.585, "Overlapping windows retain local order", fontsize=9.8, color=ink)
    windows = ["TCG", "CGA", "GAA", "AAG"]
    window_colors = [blue, red, green, blue]
    window_faces = [light_blue, light_red, light_green, light_blue]
    for index, (window, edge, face) in enumerate(zip(windows, window_colors, window_faces)):
        x = 0.08 + index * 0.205
        axis.add_patch(Rectangle((x, 0.40), 0.18, 0.105, linewidth=1.0, edgecolor=edge, facecolor=face))
        axis.text(x + 0.09, 0.452, window, ha="center", va="center", fontsize=11, fontweight="bold", color=ink)
    axis.text(0.08, 0.34, "Each window uses fixed physical tables:", fontsize=9.3, color=muted)

    physical_rows = [
        ("H", "PLL RNA/DNA preference", blue),
        ("B", "DNA homotypic stacking", red),
        ("dB", "RNA-DNA stacking contrast", green),
    ]
    for index, (symbol, label, color) in enumerate(physical_rows):
        y = 0.25 - index * 0.075
        rounded_box(axis, 0.08, y, 0.12, 0.050, "white", color, radius=0.010, lw=1.1)
        axis.text(0.14, y + 0.025, symbol, ha="center", va="center", fontsize=10.5, fontweight="bold", color=color)
        axis.text(0.235, y + 0.025, label, ha="left", va="center", fontsize=8.8, color=ink)

    arrow(axis, (0.98, 0.60), (1.04, 0.60), color=navy, lw=2.1, mutation_scale=18)

    # Panel B: class-conditional local score.
    axis = axes[1]
    panel_title(axis, "B", "Context correction")
    axis.text(0.04, 0.89, "Compare each physical window with the two training-class distributions", fontsize=10.0, color=ink)
    axis.text(0.04, 0.845, "c_i = log density(core-shell | x_i) - log density(single | x_i)", fontsize=10.2, color=navy)

    x_values = [i / 100 for i in range(101)]
    core = [math.exp(-((value - 0.68) / 0.15) ** 2 / 2) for value in x_values]
    single = [math.exp(-((value - 0.38) / 0.14) ** 2 / 2) for value in x_values]
    max_density = max(max(core), max(single))
    origin_x, origin_y, width, height = 0.12, 0.59, 0.74, 0.16
    axis.plot([origin_x + width * i / 100 for i in range(101)], [origin_y + height * value / max_density for value in single], color=red, linewidth=2.0, linestyle="--")
    axis.plot([origin_x + width * i / 100 for i in range(101)], [origin_y + height * value / max_density for value in core], color=blue, linewidth=2.0)
    axis.plot([origin_x, origin_x + width], [origin_y, origin_y], color=border, linewidth=0.9)
    axis.text(origin_x + width - 0.02, origin_y + height * 0.88, "core-shell", ha="right", va="center", fontsize=9.2, color=blue)
    axis.text(origin_x + width - 0.02, origin_y + height * 0.10, "single phase", ha="right", va="center", fontsize=9.2, color=red)
    axis.text(origin_x, origin_y - 0.045, "local physical vector x_i", ha="left", va="center", fontsize=8.8, color=muted)

    rows = [
        ("TCG", "+", blue, light_blue, "core-shell-like local context"),
        ("CGA", "-", red, light_red, "single-phase-like local context"),
        ("GAA", "+/-", green, light_green, "context depends on the full window"),
    ]
    for index, (window, sign, edge, face, label) in enumerate(rows):
        y = 0.34 - index * 0.095
        rounded_box(axis, 0.04, y, 0.16, 0.062, face, edge, radius=0.012, lw=1.2)
        axis.text(0.12, y + 0.031, window, ha="center", va="center", fontsize=11, fontweight="bold", color=ink)
        arrow(axis, (0.24, y + 0.031), (0.34, y + 0.031), color=edge, lw=1.5, mutation_scale=12)
        rounded_box(axis, 0.38, y, 0.12, 0.062, "white", edge, radius=0.012, lw=1.2)
        axis.text(0.44, y + 0.031, sign, ha="center", va="center", fontsize=12, fontweight="bold", color=edge)
        axis.text(0.54, y + 0.031, label, ha="left", va="center", fontsize=9.0, color=ink)

    axis.text(0.04, 0.055, "The model uses physical values, not GAA count, A fraction or trimer labels.", fontsize=9.0, color=muted)
    arrow(axis, (0.98, 0.60), (1.04, 0.60), color=navy, lw=2.1, mutation_scale=18)

    # Panel C: aggregation and RF prediction.
    axis = axes[2]
    panel_title(axis, "C", "Sequence-level correction")
    rounded_box(axis, 0.08, 0.72, 0.84, 0.14, pale, border, radius=0.018, lw=1.2)
    axis.text(0.50, 0.805, "C_local_phys = sum of local c_i", ha="center", va="center", fontsize=15, fontweight="bold", color=navy)
    axis.text(0.50, 0.755, "signed local physical context score", ha="center", va="center", fontsize=9.8, color=muted)

    bar_x, bar_y, bar_w, bar_h = 0.12, 0.54, 0.76, 0.09
    segments = [(blue, 0.18), (red, 0.14), (green, 0.24), (blue, 0.20), (red, 0.12), (green, 0.12)]
    cursor = bar_x
    for color, fraction in segments:
        seg_width = bar_w * fraction
        axis.add_patch(Rectangle((cursor, bar_y), seg_width, bar_h, facecolor=color, edgecolor="white", linewidth=1.0))
        cursor += seg_width
    axis.text(0.12, 0.66, "local window contributions", fontsize=9.2, color=muted)
    axis.text(0.50, 0.49, "aggregation across the full sequence", ha="center", va="center", fontsize=9.2, color=muted)

    rounded_box(axis, 0.08, 0.27, 0.84, 0.14, light_green, green, radius=0.018, lw=1.3)
    axis.text(0.50, 0.355, "global physics + local physical context", ha="center", va="center", fontsize=10.7, fontweight="bold", color=green)
    axis.text(0.50, 0.31, "Delta-epsilon, Delta-stack, stack_mean, C_local_phys", ha="center", va="center", fontsize=9.0, color=ink)

    arrow(axis, (0.50, 0.23), (0.50, 0.14), color=navy, lw=1.8, mutation_scale=15)
    rounded_box(axis, 0.19, 0.04, 0.62, 0.08, light_blue, blue, radius=0.015, lw=1.3)
    axis.text(0.50, 0.08, "Random Forest  ->  P(core-shell)", ha="center", va="center", fontsize=10.6, fontweight="bold", color=navy)

    fig.text(
        0.5,
        0.035,
        "C_local_phys is an interpretable physical correction: local arrangement can promote or suppress the same global interaction state.",
        ha="center",
        va="center",
        fontsize=9.2,
        color=muted,
    )

    for suffix in ("png", "svg", "pdf"):
        path = output_dir / f"c_local_phys_schematic.{suffix}"
        if suffix == "png":
            fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        else:
            fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved schematic files to {output_dir}")


if __name__ == "__main__":
    main()
