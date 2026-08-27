#!/usr/bin/env python3
"""Build the four-feature SHAP beeswarm panel from the saved source points."""

from __future__ import annotations

from pathlib import Path
import re
import xml.etree.ElementTree as ET

import cairosvg
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs" / "physics_markov_rf_figures" / "source_data" / "09_shap_beeswarm_source_data.csv"
OUTPUT_DIR = ROOT / "outputs" / "three_factor_rf_main_figures"
SVG_OUTPUT = OUTPUT_DIR / "04_four_feature_shap_beeswarm.svg"
PDF_OUTPUT = OUTPUT_DIR / "04_four_feature_shap_beeswarm.pdf"
PNG_OUTPUT = OUTPUT_DIR / "04_four_feature_shap_beeswarm.png"

SVG_NS = "http://www.w3.org/2000/svg"
TEXT_TAGS = {f"{{{SVG_NS}}}text", f"{{{SVG_NS}}}tspan"}
FONT_SIZE_RE = re.compile(r"font-size\s*:\s*[^;]+", re.IGNORECASE)
FONT_FAMILY_RE = re.compile(r"font-family\s*:\s*[^;]+", re.IGNORECASE)
PPT_FONT_SIZE = "10pt"
MPL_FONT_SIZE = 10 * 96 / 72
SEED = 20260714

INK = "#1F2933"
GRID = "#DDE3E8"
FEATURE_LABELS = {
    "delta_eps": r"$\Delta\epsilon$",
    "delta_stack": r"$\Delta$stack",
    "stack_mean": "DNA stacking mean",
    "C_markov": r"$C_{\mathrm{markov}}$",
}
ORDERED_FEATURES = ("stack_mean", "delta_eps", "C_markov", "delta_stack")

mpl.rcParams.update(
    {
        "font.family": "Arial",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": MPL_FONT_SIZE,
        "axes.titlesize": MPL_FONT_SIZE,
        "axes.labelsize": MPL_FONT_SIZE,
        "xtick.labelsize": MPL_FONT_SIZE,
        "ytick.labelsize": MPL_FONT_SIZE,
        "legend.fontsize": MPL_FONT_SIZE,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "legend.frameon": False,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)


def draw_panel() -> None:
    source = pd.read_csv(SOURCE)
    missing = set(ORDERED_FEATURES) - set(source["feature"].unique())
    if missing:
        raise ValueError(f"Missing SHAP features in {SOURCE}: {sorted(missing)}")

    fig, ax = plt.subplots(figsize=(6.7, 4.8))
    cmap = mpl.colormaps["coolwarm"]
    rng = np.random.default_rng(SEED + 7)

    for yi, feature in enumerate(ORDERED_FEATURES):
        data = source.loc[source["feature"] == feature]
        shap_values = data["shap_value"].to_numpy(dtype=float)
        feature_values = data["feature_value"].to_numpy(dtype=float)
        ranks = pd.Series(feature_values).rank(pct=True).to_numpy()
        jitter = rng.uniform(-0.20, 0.20, len(shap_values))
        ax.scatter(
            shap_values,
            yi + jitter,
            c=ranks,
            cmap=cmap,
            vmin=0,
            vmax=1,
            s=25,
            alpha=0.82,
            linewidth=0,
        )

    ax.axvline(0, color=INK, linewidth=0.9)
    ax.set_yticks(np.arange(len(ORDERED_FEATURES)), [FEATURE_LABELS[f] for f in ORDERED_FEATURES])
    ax.invert_yaxis()
    ax.set_xlabel(r"SHAP value (impact on $P$(multiphase))")
    ax.set_title("Cross-fitted SHAP distribution")
    ax.tick_params(colors=INK)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)
    ax.grid(axis="x", color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)

    scalar = mpl.cm.ScalarMappable(norm=Normalize(0, 1), cmap=cmap)
    colorbar = fig.colorbar(scalar, ax=ax, fraction=0.05, pad=0.03)
    colorbar.set_ticks([0, 1])
    colorbar.set_ticklabels(["Low", "High"])
    colorbar.set_label("Feature value")
    fig.savefig(SVG_OUTPUT, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def normalize_svg_fonts() -> None:
    tree = ET.parse(SVG_OUTPUT)
    root = tree.getroot()
    for element in root.iter():
        if element.tag not in TEXT_TAGS:
            continue
        element.set("font-family", "Arial")
        element.set("font-size", PPT_FONT_SIZE)
        style = element.attrib.get("style", "")
        if style:
            style = FONT_SIZE_RE.sub(f"font-size: {PPT_FONT_SIZE}", style)
            style = FONT_FAMILY_RE.sub("font-family: Arial", style)
            element.set("style", style)
    ET.indent(root, space="  ")
    tree.write(SVG_OUTPUT, encoding="utf-8", xml_declaration=True)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    draw_panel()
    normalize_svg_fonts()
    cairosvg.svg2pdf(url=str(SVG_OUTPUT), write_to=str(PDF_OUTPUT))
    cairosvg.svg2png(
        url=str(SVG_OUTPUT),
        write_to=str(PNG_OUTPUT),
        output_width=1400,
        background_color="white",
    )
    for path in (SVG_OUTPUT, PDF_OUTPUT, PNG_OUTPUT):
        print(path)


if __name__ == "__main__":
    main()
