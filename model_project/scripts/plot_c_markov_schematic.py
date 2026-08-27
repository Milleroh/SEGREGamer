"""Create a paper-style schematic for the second-order Markov feature."""

from __future__ import annotations

from pathlib import Path


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "viz"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Paper-friendly palette: blue for core-shell-like context, red for
    # single-phase-like context, and neutral gray for the sequence itself.
    navy = "#173F5F"
    blue = "#2166AC"
    light_blue = "#DCEAF7"
    red = "#B2182B"
    light_red = "#F8D9DD"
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

    fig = plt.figure(figsize=(14.2, 6.6), facecolor="white")
    grid = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.12, 1.55, 1.18],
        left=0.035,
        right=0.965,
        bottom=0.12,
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
        "Extracting sequence-order information with a second-order Markov score",
        ha="center",
        va="center",
        fontsize=17,
        fontweight="bold",
        color=ink,
    )
    fig.text(
        0.5,
        0.905,
        "The model converts overlapping trimer contexts into a single interpretable sequence feature",
        ha="center",
        va="center",
        fontsize=10.5,
        color=muted,
    )

    def panel_title(axis, label, title):
        axis.text(0.02, 0.975, label, fontsize=12, fontweight="bold", color=navy, va="top")
        axis.text(0.105, 0.975, title, fontsize=12, fontweight="bold", color=ink, va="top")

    def rounded_box(axis, x, y, width, height, facecolor, edgecolor=border, radius=0.02, lw=1.2):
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

    def arrow(axis, start, end, color=muted, lw=1.8, style="-|>", mutation_scale=16):
        axis.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle=style,
                mutation_scale=mutation_scale,
                linewidth=lw,
                color=color,
                shrinkA=0,
                shrinkB=0,
            )
        )

    # Panel A: sequence input and overlapping windows.
    axis = axes[0]
    panel_title(axis, "A", "DNA sequence")
    axis.text(0.5, 0.86, "5′–TCGAAG–3′", ha="center", va="center", fontsize=14, color=ink)

    bases = list("TCGAAG")
    x0, y0, bw, gap = 0.08, 0.62, 0.115, 0.012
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

    axis.text(0.08, 0.54, "Local order is retained", fontsize=10.5, color=ink)
    axis.text(0.08, 0.49, "rather than reduced to base composition", fontsize=9.2, color=muted)

    # Show the overlapping windows under the sequence.
    trimer_y = 0.29
    for index in range(len(bases) - 2):
        x = x0 + index * (bw + gap)
        width = 3 * bw + 2 * gap
        axis.add_patch(
            Rectangle(
                (x, trimer_y),
                width,
                0.10,
                linewidth=1.0,
                edgecolor=blue if index % 2 == 0 else red,
                facecolor=light_blue if index % 2 == 0 else light_red,
                alpha=0.95,
            )
        )
        axis.text(
            x + width / 2,
            trimer_y + 0.05,
            "".join(bases[index : index + 3]),
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=ink,
        )
    axis.text(0.08, 0.20, "Overlapping trimer windows", fontsize=9.5, color=muted)
    arrow(axis, (0.96, 0.58), (1.04, 0.58), color=navy, lw=2.1, mutation_scale=18)

    # Panel B: conditional context scores.
    axis = axes[1]
    panel_title(axis, "B", "Trimer context scoring")
    axis.text(0.04, 0.88, "Each trimer contributes one local log-ratio", fontsize=10.5, color=ink)
    axis.text(0.04, 0.835, r"$\ell_i = \log\left[ P_{\mathrm{core}}(z\mid xy) / P_{\mathrm{single}}(z\mid xy) \right]$", fontsize=11.2, color=navy)

    rows = [
        ("TCG", "G | TC", "ℓ₁", blue, light_blue),
        ("CGA", "A | CG", "ℓ₂", red, light_red),
        ("GAA", "A | GA", "ℓ₃", blue, light_blue),
        ("AAG", "G | AA", "ℓ₄", red, light_red),
    ]
    y_values = [0.66, 0.53, 0.40, 0.27]
    for (trimer, conditional, score, edge, face), y in zip(rows, y_values):
        rounded_box(axis, 0.04, y, 0.18, 0.085, face, edge, radius=0.012, lw=1.2)
        axis.text(0.13, y + 0.042, trimer, ha="center", va="center", fontsize=12, fontweight="bold", color=ink)
        axis.text(0.28, y + 0.042, conditional, ha="left", va="center", fontsize=10.5, color=muted)
        arrow(axis, (0.49, y + 0.042), (0.63, y + 0.042), color=edge, lw=1.6, mutation_scale=13)
        rounded_box(axis, 0.67, y, 0.20, 0.085, "white", edge, radius=0.012, lw=1.2)
        axis.text(0.77, y + 0.042, score, ha="center", va="center", fontsize=12, fontweight="bold", color=edge)
        axis.text(0.91, y + 0.042, "+ / −", ha="center", va="center", fontsize=9.5, color=edge)

    axis.text(0.04, 0.12, "The same dinucleotide can be interpreted differently", fontsize=9.5, color=ink)
    axis.text(0.04, 0.075, "depending on its local sequence context.", fontsize=9.5, color=muted)
    arrow(axis, (0.97, 0.58), (1.04, 0.58), color=navy, lw=2.1, mutation_scale=18)

    # Panel C: aggregation into the feature used by RF.
    axis = axes[2]
    panel_title(axis, "C", "Sequence-level feature")
    rounded_box(axis, 0.08, 0.70, 0.84, 0.16, pale, border, radius=0.018, lw=1.2)
    axis.text(
        0.50,
        0.785,
        r"$C_{\mathrm{markov}} = \frac{1}{N-2}\sum_{i=3}^{N}\ell_i$",
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
        color=navy,
    )
    axis.text(0.50, 0.735, "mean local context preference", ha="center", va="center", fontsize=10, color=muted)

    # A compact aggregation bar, intentionally schematic rather than numeric.
    bar_x, bar_y, bar_w, bar_h = 0.12, 0.51, 0.76, 0.09
    segments = [(blue, 0.20), (red, 0.16), (blue, 0.28), (red, 0.18), (blue, 0.18)]
    cursor = bar_x
    for color, fraction in segments:
        width = bar_w * fraction
        axis.add_patch(Rectangle((cursor, bar_y), width, bar_h, facecolor=color, edgecolor="white", linewidth=1.0))
        cursor += width
    axis.text(0.12, 0.63, "local contributions", fontsize=9.5, color=muted)
    axis.text(0.50, 0.46, "aggregation across the full sequence", ha="center", va="center", fontsize=9.5, color=muted)

    rounded_box(axis, 0.10, 0.21, 0.80, 0.15, light_blue, blue, radius=0.018, lw=1.3)
    axis.text(0.50, 0.30, r"$C_{\mathrm{markov}}>0$", ha="center", va="center", fontsize=13, fontweight="bold", color=blue)
    axis.text(0.50, 0.255, "context is more core-shell-like", ha="center", va="center", fontsize=10, color=ink)
    axis.text(0.50, 0.225, "(negative values indicate the opposite tendency)", ha="center", va="center", fontsize=8.8, color=muted)

    arrow(axis, (0.50, 0.18), (0.50, 0.09), color=navy, lw=1.8, mutation_scale=15)
    axis.text(0.50, 0.045, "one interpretable sequence feature → Random Forest", ha="center", va="center", fontsize=9.5, color=navy, fontweight="bold")

    # Small footer clarifying what the score does and does not mean.
    fig.text(
        0.5,
        0.035,
        "C_markov captures class-conditional sequence-order information; it is a context descriptor, not a trimer free energy.",
        ha="center",
        va="center",
        fontsize=9.2,
        color=muted,
    )

    for suffix in ("png", "svg", "pdf"):
        path = output_dir / f"c_markov_schematic.{suffix}"
        if suffix == "png":
            fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        else:
            fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved schematic files to {output_dir}")


if __name__ == "__main__":
    main()
