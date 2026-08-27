"""Create a simple paper-style flowchart for blind candidate generation."""

from __future__ import annotations

from pathlib import Path


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "viz"
    output_dir.mkdir(parents=True, exist_ok=True)

    navy = "#173F5F"
    blue = "#2166AC"
    light_blue = "#DCEAF7"
    green = "#2E7D5B"
    light_green = "#E2F1E9"
    orange = "#C76B16"
    light_orange = "#FCE8D1"
    ink = "#20252B"
    muted = "#5F6B76"
    border = "#B8C2CC"

    fig, axis = plt.subplots(figsize=(8.0, 10.5), facecolor="white")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")

    fig.text(
        0.5,
        0.965,
        "Blind generation and selection of model-designed sequences",
        ha="center",
        va="center",
        fontsize=17,
        fontweight="bold",
        color=ink,
    )
    fig.text(
        0.5,
        0.935,
        "A frozen physics-informed Random Forest scores a library sampled from the training length distribution",
        ha="center",
        va="center",
        fontsize=10.0,
        color=muted,
    )

    def box(y, title, subtitle, face, edge, height=0.067):
        patch = FancyBboxPatch(
            (0.14, y),
            0.72,
            height,
            boxstyle="round,pad=0.008,rounding_size=0.018",
            linewidth=1.5,
            edgecolor=edge,
            facecolor=face,
        )
        axis.add_patch(patch)
        axis.text(0.50, y + height * 0.63, title, ha="center", va="center", fontsize=12.0, fontweight="bold", color=ink)
        axis.text(0.50, y + height * 0.27, subtitle, ha="center", va="center", fontsize=9.2, color=muted)

    def arrow(y_start, y_end):
        axis.add_patch(
            FancyArrowPatch(
                (0.50, y_start),
                (0.50, y_end),
                arrowstyle="-|>",
                mutation_scale=17,
                linewidth=1.8,
                color=navy,
                shrinkA=0,
                shrinkB=0,
            )
        )

    # The vertical positions leave enough room for arrows and a compact legend.
    positions = [0.855, 0.765, 0.675, 0.585, 0.495, 0.405, 0.315, 0.225, 0.135]
    boxes = [
        ("Training data", "86 non-precipitate sequences", light_blue, blue),
        ("Freeze physics and RF", "Delta-epsilon + Delta-stack + stack_mean + C_markov", light_blue, blue),
        ("Generate 500,000 sequences", "Sample lengths from the training distribution; sample A/C/G/T", light_blue, blue),
        ("Compute physical features", "Evaluate the frozen feature pipeline for every candidate", light_green, green),
        ("Batch RF prediction", "P(core-shell) and prediction uncertainty", light_green, green),
        ("Filter and rank", "Probability + uncertainty + physical range + novelty", light_green, green),
        ("Define design classes", "Separate distinct interaction-design regions", light_orange, orange),
        ("Select six representatives", "Choose diverse, model-supported candidates", light_orange, orange),
        ("Experimental validation", "Test the predicted phase behavior", light_orange, orange),
    ]

    for index, (position, values) in enumerate(zip(positions, boxes)):
        box(position, *values)
        if index < len(positions) - 1:
            arrow(position - 0.008, positions[index + 1] + 0.067 + 0.008)

    # Side labels clarify the three conceptual stages without adding a second panel.
    axis.text(0.055, 0.78, "DATA\nAND\nGENERATION", ha="center", va="center", fontsize=8.2, fontweight="bold", color=blue, linespacing=1.25)
    axis.text(0.055, 0.49, "PHYSICAL\nSCORING", ha="center", va="center", fontsize=8.2, fontweight="bold", color=green, linespacing=1.25)
    axis.text(0.055, 0.255, "DESIGN\nAND\nTEST", ha="center", va="center", fontsize=8.2, fontweight="bold", color=orange, linespacing=1.25)

    # Bottom note: the held-out sequences are not used to train or tune the model.
    fig.text(
        0.5,
        0.045,
        "Seg1-Seg6 remain held-out references and are scored only after the model and selection rules are frozen.",
        ha="center",
        va="center",
        fontsize=9.0,
        color=muted,
    )

    for suffix in ("png", "svg", "pdf"):
        path = output_dir / f"candidate_generation_flow.{suffix}"
        if suffix == "png":
            fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        else:
            fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved flowchart files to {output_dir}")


if __name__ == "__main__":
    main()
