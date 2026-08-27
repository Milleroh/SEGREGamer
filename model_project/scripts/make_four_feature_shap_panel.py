#!/usr/bin/env python3
"""Build the four-feature SHAP importance panel used in the main figure."""

from __future__ import annotations

from pathlib import Path
import re
import xml.etree.ElementTree as ET

import cairosvg
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs" / "physics_markov_rf_figures" / "source_data" / "06_grouped_cv_shap_importance.csv"
OUTPUT_DIR = ROOT / "outputs" / "three_factor_rf_main_figures"
SVG_OUTPUT = OUTPUT_DIR / "04_four_feature_shap_importance.svg"
PDF_OUTPUT = OUTPUT_DIR / "04_four_feature_shap_importance.pdf"
PNG_OUTPUT = OUTPUT_DIR / "04_four_feature_shap_importance.png"

SVG_NS = "http://www.w3.org/2000/svg"
TEXT_TAGS = {f"{{{SVG_NS}}}text", f"{{{SVG_NS}}}tspan"}
FONT_SIZE_RE = re.compile(r"font-size\s*:\s*[^;]+", re.IGNORECASE)
FONT_FAMILY_RE = re.compile(r"font-family\s*:\s*[^;]+", re.IGNORECASE)
PPT_FONT_SIZE = "10pt"
MPL_FONT_SIZE = 10 * 96 / 72

INK = "#1F2933"
GRID = "#DDE3E8"
FEATURE_LABELS = {
    "delta_eps": "Δε",
    "delta_stack": "Δstack",
    "stack_mean": "DNA stacking mean",
    "C_markov": "C_markov",
}

mpl.rcParams.update(
    {
        "font.family": "Arial",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": MPL_FONT_SIZE,
        "axes.titlesize": MPL_FONT_SIZE,
        "axes.labelsize": MPL_FONT_SIZE,
        "xtick.labelsize": MPL_FONT_SIZE,
        "ytick.labelsize": MPL_FONT_SIZE,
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
    importance = pd.read_csv(SOURCE).sort_values("mean_abs_shap", ascending=True)
    labels = importance["feature"].map(FEATURE_LABELS)
    y = np.arange(len(importance))
    x = importance["mean_abs_shap"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(6.0, 4.3))
    ax.barh(y, x, color="#6F9DBD", height=0.62)
    ax.errorbar(
        x,
        y,
        xerr=np.vstack(
            [x - importance["ci_low"].to_numpy(), importance["ci_high"].to_numpy() - x]
        ),
        fmt="none",
        ecolor=INK,
        linewidth=0.9,
        capsize=2,
    )
    ax.set_yticks(y, labels)
    ax.set_xlabel("Mean |SHAP value| on P(multiphase)")
    ax.set_title("Cross-fitted SHAP importance")
    ax.tick_params(colors=INK)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)
    ax.grid(axis="x", color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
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
    cairosvg.svg2png(url=str(SVG_OUTPUT), write_to=str(PNG_OUTPUT), output_width=1200, background_color="white")
    for path in (SVG_OUTPUT, PDF_OUTPUT, PNG_OUTPUT):
        print(path)


if __name__ == "__main__":
    main()
