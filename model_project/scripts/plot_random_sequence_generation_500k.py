"""Draw a compact schematic of unseeded random sequence generation."""

from __future__ import annotations

from pathlib import Path
import sys


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial Unicode MS",
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "sans-serif",
            ],
            "font.size": 9,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )

    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "viz"
    output_dir.mkdir(parents=True, exist_ok=True)
    english = "--english" in sys.argv
    output_stem = output_dir / ("random_sequence_generation_500k_EN" if english else "random_sequence_generation_500k")

    ink = "#20252B"
    muted = "#66717B"
    navy = "#24506A"
    blue = "#DCEAF3"
    green = "#DDEFE5"
    orange = "#F8E6D2"
    gray = "#EFF2F4"
    border = "#AAB5BD"
    base_colors = {
        "A": "#4C9B71",
        "C": "#4E79A7",
        "G": "#E39C46",
        "T": "#C85C5C",
    }

    fig, axis = plt.subplots(figsize=(8.2, 3.5), facecolor="white")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    fig.subplots_adjust(left=0.025, right=0.975, top=0.88, bottom=0.14)

    fig.suptitle(
        "Generation of 500,000 random DNA sequences" if english else "500,000 条随机 DNA 序列的生成",
        y=0.96,
        fontsize=14,
        fontweight="bold",
        color=ink,
    )

    def stage_box(x: float, width: float, facecolor: str) -> None:
        axis.add_patch(
            FancyBboxPatch(
                (x, 0.24),
                width,
                0.58,
                boxstyle="round,pad=0.008,rounding_size=0.018",
                linewidth=1.1,
                edgecolor=border,
                facecolor=facecolor,
            )
        )

    def arrow(x_start: float, x_end: float) -> None:
        axis.add_patch(
            FancyArrowPatch(
                (x_start, 0.53),
                (x_end, 0.53),
                arrowstyle="-|>",
                mutation_scale=14,
                linewidth=1.4,
                color=navy,
                shrinkA=0,
                shrinkB=0,
            )
        )

    x_positions = [0.015, 0.265, 0.505, 0.785]
    widths = [0.19, 0.18, 0.22, 0.20]
    faces = [gray, blue, green, orange]
    for x, width, face in zip(x_positions, widths, faces):
        stage_box(x, width, face)

    arrow(0.215, 0.255)
    arrow(0.455, 0.495)
    arrow(0.735, 0.775)

    # Step 1: initialize an unseeded pseudorandom-number generator.
    axis.text(0.110, 0.735, "1  Initialize RNG" if english else "1  初始化随机数发生器", ha="center", va="center", fontsize=9.5, fontweight="bold", color=ink)
    axis.text(0.110, 0.575, "default_rng()", ha="center", va="center", fontsize=12, fontweight="bold", color=navy, family="monospace")
    axis.text(0.110, 0.405, "No seed specified\ninitialized from system entropy" if english else "不指定种子\n由操作系统提供初始随机状态", ha="center", va="center", fontsize=8.2, color=muted, linespacing=1.35)

    # Step 2: draw one of the eight allowed lengths with equal probability.
    axis.text(0.355, 0.735, "2  Sample sequence length" if english else "2  随机选择长度", ha="center", va="center", fontsize=9.5, fontweight="bold", color=ink)
    axis.text(0.355, 0.585, r"$L \sim U\{18,19,20,21,22,23,24,25\}$", ha="center", va="center", fontsize=10.2, color=navy)
    axis.text(0.355, 0.405, "Eight lengths, equal probability\n1/8 for each length" if english else "八种长度等概率\n每种概率为 1/8", ha="center", va="center", fontsize=8.1, color=muted, linespacing=1.35)

    # Step 3: sample every nucleotide independently from A/C/G/T.
    axis.text(0.615, 0.735, "3  Sample bases independently" if english else "3  逐位随机选择碱基", ha="center", va="center", fontsize=9.5, fontweight="bold", color=ink)
    base_x = [0.545, 0.592, 0.639, 0.686]
    for x, base in zip(base_x, "ACGT"):
        axis.add_patch(
            FancyBboxPatch(
                (x - 0.018, 0.545),
                0.036,
                0.105,
                boxstyle="round,pad=0.004,rounding_size=0.008",
                linewidth=0.9,
                edgecolor=base_colors[base],
                facecolor="white",
            )
        )
        axis.text(x, 0.602, base, ha="center", va="center", fontsize=11, fontweight="bold", color=base_colors[base])
        axis.text(x, 0.517, "25%", ha="center", va="center", fontsize=6.8, color=muted)
    axis.text(0.615, 0.390, r"$X_i \sim \{A,C,G,T\}$, $i=1,\ldots,L$", ha="center", va="center", fontsize=9.0, color=navy)
    axis.text(0.615, 0.305, "Independent draw at each position" if english else "各位点独立抽取", ha="center", va="center", fontsize=8.2, color=muted)

    # Step 4: repeat the same procedure and write one sequence per line.
    axis.text(0.885, 0.735, "4  Repeat and write to file" if english else "4  重复并写入文件", ha="center", va="center", fontsize=9.5, fontweight="bold", color=ink)
    axis.text(0.885, 0.595, "Repeat 500,000 times" if english else "重复 500,000 次", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#9A5A14")
    axis.text(0.885, 0.475, "One sequence per line" if english else "每行 1 条序列", ha="center", va="center", fontsize=8.8, color=ink)
    axis.text(0.885, 0.355, "18–25 nt\nA / C / G / T only" if english else "18–25 nt\n仅含 A / C / G / T", ha="center", va="center", fontsize=8.2, color=muted, linespacing=1.35)

    fig.text(
        0.5,
        0.055,
        "Random generation only: no model scoring, filtering, or mutation; reruns generally produce different sequences." if english else "仅随机生成：不进行模型评分、筛选或突变；重新运行通常得到不同序列。",
        ha="center",
        va="center",
        fontsize=8.5,
        color=muted,
    )

    fig.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved schematic to {output_stem}.[png|svg|pdf]")


if __name__ == "__main__":
    main()
