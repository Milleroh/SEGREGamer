"""Create a minimal vertical schematic for extracting C_markov."""

from __future__ import annotations

from pathlib import Path


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "viz"
    output_dir.mkdir(parents=True, exist_ok=True)

    ink = "#20252B"
    muted = "#68737D"
    navy = "#173F5F"
    colors = ["#6BAED6", "#74C476", "#FDAE6B", "#9E9AC8"]
    light_colors = ["#E5F1F8", "#E5F5E0", "#FEEDDE", "#EFECF7"]
    border = "#B8C2CC"

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(7.2, 8.0),
        gridspec_kw={"height_ratios": [1.3, 1.0, 1.0]},
    )
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.09, right=0.91, top=0.90, bottom=0.08, hspace=0.42)

    for axis in axes:
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.axis("off")

    fig.suptitle(
        "Sequence-order information extracted as $C_{\\mathrm{markov}}$",
        fontsize=16,
        fontweight="bold",
        color=ink,
        y=0.965,
    )

    def section(axis, label, title):
        axis.text(0.0, 1.0, label, transform=axis.transAxes, ha="left", va="top", fontsize=12, fontweight="bold", color=navy)
        axis.text(0.07, 1.0, title, transform=axis.transAxes, ha="left", va="top", fontsize=12, fontweight="bold", color=ink)

    def arrow(axis, y0, y1):
        axis.add_patch(
            FancyArrowPatch(
                (0.50, y0),
                (0.50, y1),
                arrowstyle="-|>",
                mutation_scale=16,
                linewidth=1.7,
                color=navy,
                clip_on=False,
            )
        )

    # 1. One sequence with overlapping, differently colored trimer windows.
    axis = axes[0]
    section(axis, "1", "Sliding trimer windows")
    bases = list("TCGAAG")
    x0, width, gap, y = 0.19, 0.095, 0.018, 0.48
    for index, base in enumerate(bases):
        x = x0 + index * (width + gap)
        axis.add_patch(
            FancyBboxPatch(
                (x, y), width, 0.16,
                boxstyle="round,pad=0.004,rounding_size=0.012",
                linewidth=1.0,
                edgecolor=border,
                facecolor="white",
            )
        )
        axis.text(x + width / 2, y + 0.08, base, ha="center", va="center", fontsize=15, fontweight="bold", color=ink)

    # The windows overlap by construction; each colored band is one trimer.
    band_y = 0.25
    trimers = ["TCG", "CGA", "GAA", "AAG"]
    for index, (trimer, color, light) in enumerate(zip(trimers, colors, light_colors)):
        x = x0 + index * (width + gap)
        band_width = 3 * width + 2 * gap
        axis.add_patch(Rectangle((x, band_y), band_width, 0.10, facecolor=light, edgecolor=color, linewidth=1.1))
        axis.text(x + band_width / 2, band_y + 0.05, trimer, ha="center", va="center", fontsize=10, fontweight="bold", color=ink)
    axis.text(0.50, 0.06, "Each colored band is one overlapping context", ha="center", va="center", fontsize=9.5, color=muted)
    arrow(axis, 0.03, -0.16)

    # 2. Local context scores.
    axis = axes[1]
    section(axis, "2", "Local context scores")
    score_y = 0.52
    for index, (trimer, color, light) in enumerate(zip(trimers, colors, light_colors)):
        x = 0.11 + index * 0.205
        axis.add_patch(FancyBboxPatch((x, score_y), 0.15, 0.18, boxstyle="round,pad=0.006,rounding_size=0.012", facecolor=light, edgecolor=color, linewidth=1.1))
        axis.text(x + 0.075, score_y + 0.12, trimer, ha="center", va="center", fontsize=10.5, fontweight="bold", color=ink)
        axis.text(x + 0.075, score_y + 0.055, rf"$\ell_{{{index + 1}}}$", ha="center", va="center", fontsize=13, color=color, fontweight="bold")
    axis.text(0.50, 0.27, r"$\ell_i = \log\left[P_{\rm core}(z|xy)/P_{\rm single}(z|xy)\right]$", ha="center", va="center", fontsize=12, color=navy)
    axis.text(0.50, 0.10, "The score records how the local order resembles either phase", ha="center", va="center", fontsize=9.5, color=muted)
    arrow(axis, 0.03, -0.16)

    # 3. Aggregate score.
    axis = axes[2]
    section(axis, "3", "Sequence-level feature")
    axis.add_patch(FancyBboxPatch((0.11, 0.46), 0.78, 0.27, boxstyle="round,pad=0.012,rounding_size=0.018", facecolor="#F5F7F9", edgecolor=border, linewidth=1.2))
    axis.text(0.50, 0.61, r"$C_{\mathrm{markov}} = \frac{1}{N-2}\sum_i \ell_i$", ha="center", va="center", fontsize=18, color=navy, fontweight="bold")
    axis.text(0.50, 0.51, "one scalar feature describing sequence context", ha="center", va="center", fontsize=10, color=muted)
    axis.text(0.50, 0.23, r"$C_{\mathrm{markov}}>0$  core-shell-like context", ha="center", va="center", fontsize=10.5, color="#2166AC")
    axis.text(0.50, 0.13, r"$C_{\mathrm{markov}}<0$  single-phase-like context", ha="center", va="center", fontsize=10.5, color="#B2182B")

    for suffix in ("png", "svg", "pdf"):
        path = output_dir / f"c_markov_simple.{suffix}"
        if suffix == "png":
            fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        else:
            fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {output_dir / 'c_markov_simple.png'}")


if __name__ == "__main__":
    main()
