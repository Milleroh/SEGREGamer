#!/usr/bin/env python3
"""Extract panel-only SVGs from the final figure PDF for PowerPoint editing.

The assembled SVG uses <use> and clip paths to reuse the full source artwork.
PowerPoint expands those references when an SVG is converted to shapes.  This
script crops the rendered PDF first, then converts each crop back to SVG so
each asset contains only the visible elements from its own panel.
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.generic import RectangleObject

from svg_mask_utils import (
    expand_vector_compositing_filters,
    flatten_masked_svg_images,
)


SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)

CANVAS_W = 2400
CANVAS_H = 2800


PANELS: dict[str, tuple[int, int, int, int]] = {
    "panel-A": (0, 0, 1560, 570),
    "panel-B": (0, 570, 1560, 600),
    "panel-C": (1570, 0, 830, 1120),
    "panel-D": (0, 1140, 700, 630),
    "panel-E": (700, 1140, 680, 630),
    "panel-F": (1350, 1140, 1050, 630),
    "panel-G": (0, 1780, 710, 980),
    "panel-I": (1360, 1780, 1040, 230),
    "panel-J": (1360, 2010, 1040, 770),
}

H_COMPONENTS: dict[str, tuple[int, int, int, int]] = {
    "H-sequence-1": (700, 1920, 670, 65),
    "H-single-1": (700, 2000, 270, 270),
    "H-single-profile-1": (867, 2008, 95, 75),
    "H-core-shell-1": (1100, 2000, 270, 270),
    "H-core-shell-profile-1": (1267, 2008, 95, 75),
    "H-sequence-2": (700, 2340, 670, 65),
    "H-single-2": (700, 2440, 270, 270),
    "H-single-profile-2": (867, 2448, 95, 75),
    "H-core-shell-2": (1100, 2440, 270, 270),
    "H-core-shell-profile-2": (1267, 2448, 95, 75),
}


def crop_to_svg(pdf: Path, output_dir: Path, name: str, box: tuple[int, int, int, int]) -> None:
    x, y, width, height = box
    page = PdfReader(str(pdf)).pages[0]
    pdf_width_pt = float(page.mediabox.width)
    pdf_height_pt = float(page.mediabox.height)
    scale_x = pdf_width_pt / CANVAS_W
    scale_y = pdf_height_pt / CANVAS_H
    left = x * scale_x
    right = (x + width) * scale_x
    bottom = pdf_height_pt - (y + height) * scale_y
    top = pdf_height_pt - y * scale_y
    crop_width = right - left
    crop_height = top - bottom

    # Crop the PDF page itself. Passing -x/-y/-W/-H to pdftocairo leaves the
    # page coordinate system intact, which makes a local SVG viewBox hide the
    # visible artwork. A cropped PDF produces a genuinely local SVG tree.
    with tempfile.TemporaryDirectory(
        dir=output_dir, prefix=f".{name}-pdf-crop-"
    ) as temp_dir:
        temp_path = Path(temp_dir)
        cropped_pdf = temp_path / f"{name}.pdf"
        cropped_svg = temp_path / f"{name}.svg"

        page.add_transformation(Transformation().translate(-left, -bottom))
        crop_box = RectangleObject((0, 0, crop_width, crop_height))
        page.mediabox = crop_box
        page.cropbox = crop_box
        page.trimbox = crop_box
        page.bleedbox = crop_box
        page.artbox = crop_box

        writer = PdfWriter()
        writer.add_page(page)
        with cropped_pdf.open("wb") as handle:
            writer.write(handle)

        subprocess.run(
            ["pdftocairo", "-svg", "-r", "72", str(cropped_pdf), str(cropped_svg)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        root = ET.parse(cropped_svg).getroot()
        flatten_masked_svg_images(root)
        expand_vector_compositing_filters(root)
        root.attrib.update(
            {
                "width": f"{crop_width:g}pt",
                "height": f"{crop_height:g}pt",
                "viewBox": f"0 0 {crop_width:g} {crop_height:g}",
                "preserveAspectRatio": "none",
                "overflow": "hidden",
            }
        )
        root.attrib.pop("style", None)
        ET.ElementTree(root).write(
            output_dir / f"{name}.svg", encoding="utf-8", xml_declaration=True
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--only", nargs="*", help="Regenerate only these named assets")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    assets = {**PANELS, **H_COMPONENTS}
    selected = assets if not args.only else {name: assets[name] for name in args.only}
    for name, box in selected.items():
        crop_to_svg(args.pdf, args.output_dir, name, box)


if __name__ == "__main__":
    main()
