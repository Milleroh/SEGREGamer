#!/usr/bin/env python3
"""Legacy entry point for isolated PowerPoint panel assets.

This name is kept for compatibility with older commands, but it deliberately
uses the same PDF-page crop pipeline as the final deliverable builder.  It
must never copy panel groups or ``<use href="#source-art">`` from the source
SVG into a PowerPoint asset.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from export_641841_isolated_pptx_assets import H_COMPONENTS, PANELS, crop_to_svg
from make_641841_deliverables import write_render_pdf


CANVAS_W = 2400
CANVAS_H = 2800
ASSETS = {**PANELS, **H_COMPONENTS}


def build_assets(source: Path, output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, list[int]] = {}
    with tempfile.TemporaryDirectory(prefix=".641841-legacy-pdf-") as temp_dir:
        pdf_path = Path(temp_dir) / "source.pdf"
        write_render_pdf(source, pdf_path)
        for name, box in ASSETS.items():
            crop_to_svg(pdf_path, output_dir, name, box)
            manifest[name] = list(box)

    payload = {
        "canvas": [CANVAS_W, CANVAS_H],
        "assets": manifest,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    build_assets(args.source, args.output_dir)


if __name__ == "__main__":
    main()
