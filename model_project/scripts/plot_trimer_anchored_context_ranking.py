"""Rank all trimers by phase difference in motif-anchored window coverage.

For each exact trimer occurrence, the two upstream, center, and two downstream
trimer windows are collected. Overlapping window positions are deduplicated
within each sequence. The plotted effect is the difference in mean covered
fraction between core-shell and single-phase sequences.
"""

from __future__ import annotations

from copy import deepcopy
from io import BytesIO
from itertools import product
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .data import load_training_data, sequence_family_groups


PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "outputs" / "gaa_motif_ranking_figure"
TRIMERS = tuple("".join(parts) for parts in product("ACGT", repeat=3))
RANDOM_SEED = 20260730
N_BOOTSTRAP = 20_000

POSITIVE_COLOR = "#D55E5E"
NEGATIVE_COLOR = "#4C78A8"
NEUTRAL_COLOR = "#8A9299"
GAA_COLOR = "#E69F00"
CI_COLOR = "#AEB7BE"
SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"

ET.register_namespace("", SVG_NS)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7.5,
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)


def _parse_svg_style(style: str) -> dict[str, str]:
    properties: dict[str, str] = {}
    for declaration in style.split(";"):
        if ":" not in declaration:
            continue
        name, value = declaration.split(":", 1)
        properties[name.strip()] = value.strip()
    return properties


def _flatten_plain_svg_groups(root: ET.Element) -> None:
    while True:
        parent_map = {child: parent for parent in root.iter() for child in parent}
        plain_groups = [
            group
            for group in root.iter(f"{{{SVG_NS}}}g")
            if not group.attrib
        ]
        if not plain_groups:
            return
        for group in plain_groups:
            parent = parent_map.get(group)
            if parent is None:
                continue
            index = list(parent).index(group)
            parent.remove(group)
            for offset, child in enumerate(list(group)):
                parent.insert(index + offset, child)


def save_powerpoint_editable_svg(fig: plt.Figure, output_path: Path) -> None:
    """Export basic SVG objects that PowerPoint can convert and ungroup."""
    buffer = BytesIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    root = ET.fromstring(buffer.getvalue())

    id_map = {
        element_id: element
        for element in root.iter()
        if (element_id := element.get("id"))
    }
    parent_map = {child: parent for parent in root.iter() for child in parent}
    for use in list(root.iter(f"{{{SVG_NS}}}use")):
        href = use.get(f"{{{XLINK_NS}}}href") or use.get("href")
        source = id_map.get(href.removeprefix("#")) if href else None
        parent = parent_map.get(use)
        if source is None or parent is None:
            raise ValueError("PowerPoint SVG export could not resolve a reused object")

        replacement = deepcopy(source)
        replacement.attrib.pop("id", None)
        source_style = _parse_svg_style(replacement.attrib.pop("style", ""))
        source_style.update(_parse_svg_style(use.get("style", "")))
        if source_style:
            replacement.set(
                "style",
                "; ".join(f"{name}: {value}" for name, value in source_style.items()),
            )

        transforms: list[str] = []
        x = use.get("x", "0")
        y = use.get("y", "0")
        if x != "0" or y != "0":
            transforms.append(f"translate({x} {y})")
        if use.get("transform"):
            transforms.append(use.get("transform", ""))
        if replacement.get("transform"):
            transforms.append(replacement.get("transform", ""))
        if transforms:
            replacement.set("transform", " ".join(transforms))

        skipped = {"x", "y", "transform", "style", "href", f"{{{XLINK_NS}}}href"}
        for name, value in use.attrib.items():
            if name not in skipped:
                replacement.set(name, value)

        index = list(parent).index(use)
        parent.remove(use)
        parent.insert(index, replacement)

    removable_tags = {
        f"{{{SVG_NS}}}clipPath",
        f"{{{SVG_NS}}}metadata",
    }
    parent_map = {child: parent for parent in root.iter() for child in parent}
    for element in list(root.iter()):
        element.attrib.pop("clip-path", None)
        if element.tag in removable_tags:
            parent = parent_map.get(element)
            if parent is not None:
                parent.remove(element)

    graphic_tags = {
        f"{{{SVG_NS}}}circle",
        f"{{{SVG_NS}}}ellipse",
        f"{{{SVG_NS}}}line",
        f"{{{SVG_NS}}}path",
        f"{{{SVG_NS}}}polygon",
        f"{{{SVG_NS}}}polyline",
        f"{{{SVG_NS}}}rect",
    }
    for element in root.iter():
        properties = _parse_svg_style(element.attrib.pop("style", ""))
        if element.tag == f"{{{SVG_NS}}}text":
            properties["font-family"] = "Arial"
            transform = element.get("transform", "")
            if re.fullmatch(r"rotate\(-?0(?:\.0+)? [^)]+\)", transform):
                element.attrib.pop("transform", None)
        elif element.tag in graphic_tags:
            properties.setdefault("stroke-linejoin", "round")
            properties.setdefault("stroke-linecap", "butt")
        for name, value in properties.items():
            element.set(name, value)
        element.attrib.pop("id", None)

    parent_map = {child: parent for parent in root.iter() for child in parent}
    for definitions in list(root.iter(f"{{{SVG_NS}}}defs")):
        parent = parent_map.get(definitions)
        if parent is not None:
            parent.remove(definitions)

    _flatten_plain_svg_groups(root)
    root.set("xmlns:xlink", XLINK_NS)
    root.set("preserveAspectRatio", "xMidYMid meet")
    ET.indent(root, space="  ")
    svg_body = ET.tostring(root, encoding="utf-8")
    svg_header = (
        b'<?xml version="1.0" encoding="utf-8"?>\n'
        b'<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" '
        b'"http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd">\n'
    )
    output_path.write_bytes(svg_header + svg_body)


def anchored_window_metrics(sequence: str, motif: str) -> tuple[int, float]:
    """Return exact motif count and deduplicated +/-2-window coverage."""
    n_windows = len(sequence) - 2
    if n_windows <= 0:
        raise ValueError("Sequences must contain at least one trimer window")
    starts = [
        index
        for index in range(n_windows)
        if sequence[index : index + 3] == motif
    ]
    covered: set[int] = set()
    for start in starts:
        covered.update(range(max(0, start - 2), min(n_windows, start + 3)))
    return len(starts), len(covered) / n_windows


def sequence_matrices(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    coverage = np.zeros((len(frame), len(TRIMERS)), dtype=float)
    exact_counts = np.zeros((len(frame), len(TRIMERS)), dtype=int)
    for row_index, sequence in enumerate(frame["Sequence"]):
        for motif_index, motif in enumerate(TRIMERS):
            count, fraction = anchored_window_metrics(sequence, motif)
            exact_counts[row_index, motif_index] = count
            coverage[row_index, motif_index] = fraction
    return coverage, exact_counts


def family_cluster_bootstrap_ci(
    frame: pd.DataFrame,
    coverage: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return percentile CIs for class mean differences by family bootstrap."""
    groups = np.sort(frame["family_group"].unique())
    group_index = {group: index for index, group in enumerate(groups)}
    yes_sums = np.zeros((len(groups), len(TRIMERS)), dtype=float)
    no_sums = np.zeros((len(groups), len(TRIMERS)), dtype=float)
    yes_counts = np.zeros(len(groups), dtype=float)
    no_counts = np.zeros(len(groups), dtype=float)

    for group, subset in frame.groupby("family_group"):
        index = group_index[group]
        row_indices = subset.index.to_numpy(dtype=int)
        labels = subset["Label"].to_numpy()
        yes_rows = row_indices[labels == "Yes"]
        no_rows = row_indices[labels == "No"]
        if len(yes_rows):
            yes_sums[index] = coverage[yes_rows].sum(axis=0)
            yes_counts[index] = len(yes_rows)
        if len(no_rows):
            no_sums[index] = coverage[no_rows].sum(axis=0)
            no_counts[index] = len(no_rows)

    rng = np.random.default_rng(RANDOM_SEED)
    weights = rng.multinomial(
        len(groups),
        np.repeat(1.0 / len(groups), len(groups)),
        size=N_BOOTSTRAP,
    )
    bootstrap_yes_counts = weights @ yes_counts
    bootstrap_no_counts = weights @ no_counts
    valid = (bootstrap_yes_counts > 0) & (bootstrap_no_counts > 0)
    bootstrap_differences = (
        (weights[valid] @ yes_sums) / bootstrap_yes_counts[valid, None]
        - (weights[valid] @ no_sums) / bootstrap_no_counts[valid, None]
    )
    lower, upper = np.quantile(bootstrap_differences, [0.025, 0.975], axis=0)
    return lower, upper


def build_ranking() -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = load_training_data()
    frame["family_group"] = sequence_family_groups(frame["Sequence"].to_numpy())
    coverage, exact_counts = sequence_matrices(frame)
    yes_mask = frame["Label"].to_numpy() == "Yes"
    no_mask = frame["Label"].to_numpy() == "No"

    yes_mean = coverage[yes_mask].mean(axis=0)
    no_mean = coverage[no_mask].mean(axis=0)
    difference = yes_mean - no_mean
    ci_low, ci_high = family_cluster_bootstrap_ci(frame, coverage)

    ranking = pd.DataFrame(
        {
            "trimer": TRIMERS,
            "core_shell_mean_coverage": yes_mean,
            "single_phase_mean_coverage": no_mean,
            "mean_difference": difference,
            "family_cluster_bootstrap_ci_low": ci_low,
            "family_cluster_bootstrap_ci_high": ci_high,
            "core_shell_exact_count": exact_counts[yes_mask].sum(axis=0),
            "single_phase_exact_count": exact_counts[no_mask].sum(axis=0),
            "total_exact_count": exact_counts.sum(axis=0),
        }
    )
    ranking["rank_descending"] = (
        ranking["mean_difference"].rank(method="min", ascending=False).astype(int)
    )
    ranking = ranking.sort_values("rank_descending").reset_index(drop=True)

    sequence_columns: dict[str, np.ndarray] = {}
    for motif_index, motif in enumerate(TRIMERS):
        sequence_columns[f"{motif}_exact_count"] = exact_counts[:, motif_index]
        sequence_columns[f"{motif}_anchored_coverage"] = coverage[:, motif_index]
    sequence_data = pd.concat(
        [
            frame[["ID", "Name", "Label", "family_group"]].reset_index(drop=True),
            pd.DataFrame(sequence_columns),
        ],
        axis=1,
    )
    return ranking, sequence_data


def create_figure(ranking: pd.DataFrame) -> None:
    data = ranking.sort_values("mean_difference", ascending=True).reset_index(drop=True)
    y = np.arange(len(data))
    values = data["mean_difference"].to_numpy(float)
    ci_low = data["family_cluster_bootstrap_ci_low"].to_numpy(float)
    ci_high = data["family_cluster_bootstrap_ci_high"].to_numpy(float)
    total_counts = data["total_exact_count"].to_numpy(float)

    colors = np.where(
        values > 0,
        POSITIVE_COLOR,
        np.where(values < 0, NEGATIVE_COLOR, NEUTRAL_COLOR),
    ).astype(object)
    gaa_index = int(data.index[data["trimer"] == "GAA"][0])
    line_colors = colors.copy()
    line_colors[gaa_index] = GAA_COLOR
    max_count = max(float(total_counts.max()), 1.0)
    sizes = 12.0 + 30.0 * np.sqrt(total_counts / max_count)

    fig, ax = plt.subplots(figsize=(5.1, 8.4))
    ax.axhspan(
        gaa_index - 0.46,
        gaa_index + 0.46,
        color="#FFF3D6",
        zorder=0,
    )
    ax.axvline(0, color="#5F676D", linewidth=0.75, zorder=0)
    ax.hlines(y, 0, values, color=line_colors, linewidth=1.15, alpha=0.9, zorder=1)
    ax.errorbar(
        values,
        y,
        xerr=np.vstack(
            [np.maximum(values - ci_low, 0), np.maximum(ci_high - values, 0)]
        ),
        fmt="none",
        ecolor=CI_COLOR,
        elinewidth=0.65,
        alpha=0.82,
        zorder=2,
    )
    ax.scatter(
        values,
        y,
        s=sizes,
        color=colors,
        edgecolor="white",
        linewidth=0.45,
        zorder=3,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(data["trimer"], fontsize=5.4)
    for label in ax.get_yticklabels():
        if label.get_text() == "GAA":
            label.set_color(GAA_COLOR)
            label.set_fontweight("bold")
            label.set_fontsize(6.6)

    x_span = float(ci_high.max() - ci_low.min())
    margin = max(0.025, 0.06 * x_span)
    ax.set_xlim(float(ci_low.min() - margin), float(ci_high.max() + margin))
    ax.set_ylim(-0.8, len(data) - 0.2)
    ax.set_xlabel("Core-shell - single-phase mean anchored-window coverage")
    ax.set_title(
        "GAA ranks highest in motif-anchored five-window coverage",
        loc="left",
        fontsize=10,
        fontweight="bold",
        pad=24,
    )
    ax.text(
        0.0,
        1.012,
        "Each exact trimer anchors the XXabcXX five-window context; overlapping windows are deduplicated.",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.5,
        color="#5C636A",
    )
    ax.grid(axis="x", color="#E3E7EA", linewidth=0.5, alpha=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.tick_params(axis="x", labelsize=7)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=POSITIVE_COLOR, markeredgecolor="none", label="Higher in core-shell", markersize=5),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=NEGATIVE_COLOR, markeredgecolor="none", label="Higher in single-phase", markersize=5),
    ]
    ax.legend(
        handles=handles,
        loc="lower right",
        fontsize=6.5,
        ncol=1,
        handletextpad=0.4,
        borderaxespad=0.2,
    )
    fig.text(
        0.99,
        0.012,
        "n = 47 core-shell and 39 single-phase sequences; horizontal intervals are 95% family-cluster bootstrap CIs.",
        ha="right",
        va="bottom",
        fontsize=6.2,
        color="#5C636A",
    )
    fig.tight_layout(rect=(0.02, 0.035, 0.99, 0.99))

    base = OUTPUT_DIR / "trimer_anchored_five_window_ranking"
    fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
    save_powerpoint_editable_svg(fig, Path(f"{base}.svg"))
    fig.savefig(f"{base}.pdf", bbox_inches="tight")
    fig.savefig(f"{base}.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ranking, sequence_data = build_ranking()
    ranking.to_csv(
        OUTPUT_DIR / "trimer_anchored_five_window_ranking_source_data.csv",
        index=False,
    )
    sequence_data.to_csv(
        OUTPUT_DIR / "trimer_anchored_five_window_sequence_data.csv",
        index=False,
    )
    create_figure(ranking)
    gaa = ranking.loc[ranking["trimer"] == "GAA"].iloc[0]
    print(
        f"Wrote motif ranking figure to {OUTPUT_DIR}; "
        f"GAA rank={int(gaa['rank_descending'])}, difference={gaa['mean_difference']:.3f}"
    )


if __name__ == "__main__":
    main()
