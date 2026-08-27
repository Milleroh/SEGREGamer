#!/usr/bin/env python3
"""Assemble panels A-J from a supplied scientific SVG as independent objects."""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path


SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def serialize_children(element: ET.Element) -> str:
    return "".join(ET.tostring(child, encoding="unicode") for child in list(element))


def load_source_parts(source: Path) -> tuple[str, str]:
    root = ET.parse(source).getroot()
    source_defs = next(child for child in root if local_name(child.tag) == "defs")
    source_art = next(child for child in root if local_name(child.tag) == "g")
    return serialize_children(source_defs), ET.tostring(source_art, encoding="unicode")


def panel_viewport(
    name: str,
    x: int,
    y: int,
    width: int,
    height: int,
    crop: tuple[int, int, int, int],
) -> tuple[str, str]:
    crop_x, crop_y, crop_width, crop_height = crop
    scale = min(width / crop_width, height / crop_height)
    drawn_width = crop_width * scale
    drawn_height = crop_height * scale
    drawn_x = x + (width - drawn_width) / 2
    drawn_y = y + (height - drawn_height) / 2
    translate_x = drawn_x - crop_x * scale
    translate_y = drawn_y - crop_y * scale

    clip = (
        f'<clipPath id="crop-{name}" clipPathUnits="userSpaceOnUse">'
        f'<rect x="{drawn_x:.5f}" y="{drawn_y:.5f}" '
        f'width="{drawn_width:.5f}" height="{drawn_height:.5f}"/>'
        "</clipPath>"
    )
    group = (
        f'<g id="panel-{name}" clip-path="url(#crop-{name})">'
        '<use href="#source-art" xlink:href="#source-art" '
        f'transform="translate({translate_x:.5f} {translate_y:.5f}) '
        f'scale({scale:.8f})"/>'
        "</g>"
    )
    return clip, group


def build_svg(source: Path) -> str:
    source_defs, source_art = load_source_parts(source)

    # Every tuple is one complete lettered panel with an independent crop and scale.
    placements = [
        # Top asymmetric block: A and B stack beside a full-height C.
        ("A", 30, 20, 1520, 530, (140, 20, 3700, 1280)),
        ("B", 30, 590, 1520, 560, (120, 1300, 3820, 1430)),
        # Tighten the left side of C while keeping the model labels intact.
        ("C", 1580, 20, 790, 1090, (4140, 40, 1950, 2690)),
        # Quantitative panels are cropped to their axes, not their source labels.
        ("D", 30, 1160, 658, 598, (200, 3040, 1430, 1300)),
        ("E", 743, 1186, 616, 547, (2310, 3125, 1340, 1190)),
        ("F", 1394, 1169, 990, 580, (4150, 3145, 2000, 1180)),
        # One bottom band: G | H | (I above J).
        ("G", 30, 1793, 660, 935, (280, 4660, 1200, 1700)),
        ("I", 1445, 1800, 900, 200, (3930, 4500, 1630, 440)),
        ("J", 1400, 1970, 990, 760, (3880, 5090, 2250, 1720)),
    ]

    crop_defs: list[str] = []
    panels: list[str] = []
    for placement in placements:
        clip, group = panel_viewport(*placement)
        crop_defs.append(clip)
        panels.append(group)

    # H is rebuilt around the causal comparison requested by the author:
    # single-phase parent + spacer -> core-shell condensate.
    h_components = [
        ("H-sequence-1", 700, 1920, 670, 65, (1700, 6260, 1160, 130)),
        ("H-single-1", 700, 2000, 270, 270, (1720, 6390, 420, 400)),
        ("H-single-profile-1", 867, 2008, 95, 75, (2190, 6400, 180, 180)),
        ("H-core-shell-1", 1100, 2000, 270, 270, (2440, 6390, 420, 400)),
        ("H-core-shell-profile-1", 1267, 2008, 95, 75, (2880, 6400, 180, 180)),
        ("H-sequence-2", 700, 2340, 670, 65, (1700, 6830, 1160, 130)),
        ("H-single-2", 700, 2440, 270, 270, (1710, 6950, 420, 398)),
        ("H-single-profile-2", 867, 2448, 95, 75, (2190, 6980, 190, 190)),
        ("H-core-shell-2", 1100, 2440, 270, 270, (2430, 6950, 420, 398)),
        ("H-core-shell-profile-2", 1267, 2448, 95, 75, (2880, 6980, 190, 190)),
    ]
    h_groups: list[str] = []
    for component in h_components:
        clip, group = panel_viewport(*component)
        crop_defs.append(clip)
        h_groups.append(group)

    h_annotations = (
        '<text x="1025" y="1850" text-anchor="middle" '
        'font-family="Arial, Helvetica, sans-serif" font-size="27" '
        'font-weight="700" fill="#20262d">'
        'Spacer addition induces core-shell organization</text>'
        '<text x="835" y="1900" text-anchor="middle" '
        'font-family="Arial, Helvetica, sans-serif" font-size="24" '
        'font-weight="700" fill="#4d5964">Single phase</text>'
        '<text x="1235" y="1900" text-anchor="middle" '
        'font-family="Arial, Helvetica, sans-serif" font-size="24" '
        'font-weight="700" fill="#0f4d92">Core-shell</text>'
        '<path d="M990 2140 H1075" stroke="#b64342" stroke-width="5" '
        'fill="none" marker-end="url(#spacer-arrow)"/>'
        '<text x="1032" y="2105" text-anchor="middle" '
        'font-family="Arial, Helvetica, sans-serif" font-size="23" '
        'font-weight="700" fill="#b64342">+ spacer</text>'
        '<path d="M990 2580 H1075" stroke="#b64342" stroke-width="5" '
        'fill="none" marker-end="url(#spacer-arrow)"/>'
        '<text x="1032" y="2545" text-anchor="middle" '
        'font-family="Arial, Helvetica, sans-serif" font-size="23" '
        'font-weight="700" fill="#b64342">+ spacer</text>'
        '<path d="M690 2315 H1380" stroke="#d8dde2" stroke-width="2"/>'
    )
    panels.append('<g id="panel-H">' + "".join(h_groups) + h_annotations + "</g>")

    # These letters are absent or intentionally cropped from the supplied artwork.
    labels = [
        '<text x="8" y="1190" font-family="Arial, Helvetica, sans-serif" '
        'font-size="33" font-weight="700" fill="#20262d">D</text>',
        '<text x="715" y="1190" font-family="Arial, Helvetica, sans-serif" '
        'font-size="33" font-weight="700" fill="#20262d">E</text>',
        '<text x="1366" y="1190" font-family="Arial, Helvetica, sans-serif" '
        'font-size="33" font-weight="700" fill="#20262d">F</text>',
        '<text x="8" y="1850" font-family="Arial, Helvetica, sans-serif" '
        'font-size="33" font-weight="700" fill="#20262d">G</text>',
        '<text x="650" y="1850" font-family="Arial, Helvetica, sans-serif" '
        'font-size="33" font-weight="700" fill="#20262d">H</text>',
        '<text x="1380" y="1850" font-family="Arial, Helvetica, sans-serif" '
        'font-size="33" font-weight="700" fill="#20262d">I</text>',
        '<text x="1380" y="2023" font-family="Arial, Helvetica, sans-serif" '
        'font-size="33" font-weight="700" fill="#20262d">J</text>',
    ]
    alignment_rules = (
        '<g id="panel-I-alignment-rules" fill="none" stroke="#101010">'
        '<path d="M1400 1821 H2390" stroke-width="6"/>'
        '<path d="M1400 1873 H2390" stroke-width="3"/>'
        '<path d="M1400 1926 H2390" stroke-width="3"/>'
        '<path d="M1400 1979 H2390" stroke-width="6"/>'
        '</g>'
    )
    source_artifact_cleanup = (
        '<rect x="1425" y="1982" width="48" height="52" fill="#ffffff"/>'
    )

    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<svg xmlns="http://www.w3.org/2000/svg" '
        'xmlns:xlink="http://www.w3.org/1999/xlink" '
        'width="240mm" height="280mm" viewBox="0 0 2400 2800" '
        'overflow="hidden" style="background:#ffffff;shape-rendering:geometricPrecision">'
        '<title>Panel-wise assembled scientific figure</title>'
        '<desc>Panels A through J independently cropped, scaled and aligned.</desc>'
        '<defs>'
        f'{source_defs}'
        + "".join(crop_defs)
        + '<marker id="spacer-arrow" markerWidth="10" markerHeight="10" '
        'refX="8" refY="5" orient="auto" markerUnits="strokeWidth">'
        '<path d="M0 0 L10 5 L0 10 Z" fill="#b64342"/></marker>'
        + f'<g id="source-art">{source_art}</g>'
        "</defs>"
        '<rect width="2400" height="2800" fill="#ffffff"/>'
        + "".join(panels)
        + alignment_rules
        + source_artifact_cleanup
        + "".join(labels)
        + "</svg>"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(build_svg(args.source), encoding="utf-8")


if __name__ == "__main__":
    main()
