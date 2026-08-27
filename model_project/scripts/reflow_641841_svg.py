#!/usr/bin/env python3
"""Reflow a PowerPoint-exported scientific SVG into a readable journal layout."""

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


def viewport(
    index: int,
    x: int,
    y: int,
    width: int,
    height: int,
    viewbox: tuple[int, int, int, int],
) -> tuple[str, str]:
    vx, vy, vw, vh = viewbox
    scale = min(width / vw, height / vh)
    drawn_width = vw * scale
    drawn_height = vh * scale
    drawn_x = x + (width - drawn_width) / 2
    drawn_y = y + (height - drawn_height) / 2
    tx = drawn_x - vx * scale
    ty = drawn_y - vy * scale
    clip = (
        f'<clipPath id="crop-{index}" clipPathUnits="userSpaceOnUse">'
        f'<rect x="{drawn_x:.5f}" y="{drawn_y:.5f}" '
        f'width="{drawn_width:.5f}" height="{drawn_height:.5f}"/></clipPath>'
    )
    group = (
        f'<g clip-path="url(#crop-{index})">'
        f'<use href="#source-art" xlink:href="#source-art" '
        f'transform="translate({tx:.5f} {ty:.5f}) scale({scale:.8f})"/>'
        '</g>'
    )
    return clip, group


def build_svg(source: Path) -> str:
    source_defs, source_art = load_source_parts(source)

    # Coordinates refer to the final visible coordinate system of the source SVG.
    # Each crop keeps the original vector text, paths, and embedded image data.
    crop_defs = []
    crops = []
    for index, args in enumerate([
        # A/B and C: clean split after the probability bar in panel B.
        (30, 20, 1110, 680, (80, 70, 3920, 2740)),
        (1160, 20, 610, 680, (4070, 70, 2180, 2740)),
        # D, E and F: whitespace-trimmed analytic panels.
        (30, 735, 500, 440, (50, 2860, 1600, 1480)),
        (550, 735, 530, 440, (1840, 2780, 1820, 1530)),
        (1100, 735, 670, 440, (3970, 2960, 2180, 1380)),
        # G and H: H is reflowed as a main block plus two validation examples.
        (30, 1210, 590, 880, (260, 4650, 1250, 1700)),
        (650, 1210, 1120, 650, (1690, 4680, 2020, 1570)),
        (650, 1880, 550, 210, (1700, 6260, 1370, 530)),
        (1220, 1880, 550, 210, (1700, 6830, 1360, 517)),
        # I and J: compact sequence key beside a larger microscopy validation plate.
        (30, 2125, 780, 240, (3940, 4510, 1620, 420)),
        (840, 2125, 930, 750, (3860, 5100, 2300, 1680)),
    ]):
        clip, group = viewport(index, *args)
        crop_defs.append(clip)
        crops.append(group)

    labels = [
        '<text x="8" y="1240" font-family="Arial, Helvetica, sans-serif" '
        'font-size="28" font-weight="700" fill="#20262d">G</text>',
        '<text x="628" y="1240" font-family="Arial, Helvetica, sans-serif" '
        'font-size="28" font-weight="700" fill="#20262d">H</text>',
        '<text x="8" y="2155" font-family="Arial, Helvetica, sans-serif" '
        'font-size="28" font-weight="700" fill="#20262d">I</text>',
    ]

    return (
        '<svg xmlns="http://www.w3.org/2000/svg" '
        'xmlns:xlink="http://www.w3.org/1999/xlink" width="183mm" height="294mm" '
        'viewBox="0 0 1800 2890" overflow="hidden" '
        'style="background:#ffffff;shape-rendering:geometricPrecision">'
        '<title>Reflowed scientific figure</title>'
        '<desc>Readable four-tier layout assembled from the supplied vector figure.</desc>'
        '<defs>'
        f'{source_defs}'
        + "".join(crop_defs)
        + f'<g id="source-art">{source_art}</g>'
        '</defs>'
        '<rect width="1800" height="2890" fill="#ffffff"/>'
        + "".join(crops)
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
