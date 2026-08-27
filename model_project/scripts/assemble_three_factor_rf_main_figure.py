#!/usr/bin/env python3
"""Assemble the four RF diagnostic panels into one main figure."""

from copy import deepcopy
from dataclasses import dataclass
import base64
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import cairosvg

try:
    from .make_four_feature_shap_beeswarm_panel import main as make_four_feature_shap_panel
except ImportError:
    from make_four_feature_shap_beeswarm_panel import main as make_four_feature_shap_panel


SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "outputs" / "three_factor_rf_main_figures"
SVG_OUTPUT = INPUT_DIR / "three_factor_rf_main_figure.svg"
PDF_OUTPUT = INPUT_DIR / "three_factor_rf_main_figure.pdf"
PNG_OUTPUT = INPUT_DIR / "three_factor_rf_main_figure.png"
PPT_PX_PER_PT = 96 / 72
TARGET_TEXT_FONT_SIZE = "10pt"

CANVAS_WIDTH = 720
CANVAS_HEIGHT = 645
OUTPUT_WIDTH_PT = 518.4  # 7.2 in / 182.9 mm. Font-size uses "pt" unit for correct PPT rendering.
OUTPUT_HEIGHT_PT = OUTPUT_WIDTH_PT * CANVAS_HEIGHT / CANVAS_WIDTH
PNG_WIDTH_PX = 2400


@dataclass(frozen=True)
class PanelSpec:
    label: str
    filename: str
    x: float
    y: float
    width: float
    height: float
    label_y: float


# ROC and PR form a matched top row. The supporting confusion matrix is narrower
# below, leaving the more information-dense SHAP panel enough horizontal space.
PANELS = (
    PanelSpec("a", "01_three_factor_rf_roc.svg",  40,  14, 320, 289,  7),
    PanelSpec("b", "02_three_factor_rf_pr.svg",  399,  14, 320, 289,  7),
    PanelSpec("c", "03_three_factor_rf_confusion_matrix.svg", 8, 360, 288, 267, 353),
    PanelSpec(
        "d",
        "04_four_feature_shap_beeswarm.svg",
        300,
        360,
        412,
        267,
        353,
    ),
)

URL_REFERENCE_RE = re.compile(r"url\(\s*#([^\s)]+)\s*\)")
TEXT_TAGS = {f"{{{SVG_NS}}}text", f"{{{SVG_NS}}}tspan"}
PANEL_LABEL_FONT_SIZE = "10pt"


def load_svg(path: Path) -> ET.Element:
    root = ET.parse(path).getroot()
    if root.tag != f"{{{SVG_NS}}}svg":
        raise ValueError(f"Expected an SVG root in {path}")
    if "viewBox" not in root.attrib:
        raise ValueError(f"SVG has no viewBox: {path}")
    return root


def add_raster_panel(figure: ET.Element, path: Path, spec: PanelSpec) -> None:
    """Embed a raster panel so the assembled SVG remains self-contained."""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    ET.SubElement(
        figure,
        f"{{{SVG_NS}}}image",
        {
            f"{{{XLINK_NS}}}href": f"data:image/png;base64,{encoded}",
            "x": str(spec.x),
            "y": str(spec.y),
            "width": str(spec.width),
            "height": str(spec.height),
            "preserveAspectRatio": "xMidYMid meet",
        },
    )


def namespace_ids(panel: ET.Element, prefix: str) -> None:
    """Make IDs and their references unique within one imported SVG panel."""
    id_map = {
        element.attrib["id"]: f"{prefix}_{element.attrib['id']}"
        for element in panel.iter()
        if "id" in element.attrib
    }

    for element in panel.iter():
        old_id = element.attrib.get("id")
        if old_id is not None:
            element.attrib["id"] = id_map[old_id]

        for attribute, value in tuple(element.attrib.items()):
            def replace_url(match: re.Match[str]) -> str:
                referenced_id = match.group(1)
                return f"url(#{id_map.get(referenced_id, referenced_id)})"

            rewritten = URL_REFERENCE_RE.sub(replace_url, value)
            if rewritten.startswith("#") and rewritten[1:] in id_map:
                rewritten = f"#{id_map[rewritten[1:]]}"
            element.attrib[attribute] = rewritten


def normalize_panel_fonts(panel: ET.Element) -> None:
    """Make imported text explicit for PowerPoint's SVG importer."""
    for element in panel.iter():
        if element.tag not in TEXT_TAGS:
            continue

        value = element.attrib.get("font-size")
        if value is not None:
            element.attrib["font-size"] = TARGET_TEXT_FONT_SIZE

        if "font-family" in element.attrib:
            element.attrib["font-family"] = "Arial"

        style = element.attrib.get("style")
        if not style:
            element.attrib["font-family"] = "Arial"
            element.attrib["font-size"] = TARGET_TEXT_FONT_SIZE
            continue

        declarations = []
        for declaration in style.split(";"):
            if not declaration.strip() or ":" not in declaration:
                continue
            property_name, value = declaration.split(":", 1)
            property_name = property_name.strip()
            value = value.strip()
            if property_name == "font-size":
                value = TARGET_TEXT_FONT_SIZE
            elif property_name == "font-family":
                value = "Arial"
            declarations.append(f"{property_name}: {value}")

        element.attrib["style"] = "; ".join(declarations)
        element.attrib["font-family"] = "Arial"
        element.attrib["font-size"] = TARGET_TEXT_FONT_SIZE


def build_figure() -> ET.Element:
    figure = ET.Element(
        f"{{{SVG_NS}}}svg",
        {
            "width": f"{OUTPUT_WIDTH_PT:.1f}pt",
            "height": f"{OUTPUT_HEIGHT_PT:.1f}pt",
            "viewBox": f"0 0 {CANVAS_WIDTH} {CANVAS_HEIGHT}",
            "version": "1.1",
        },
    )
    ET.SubElement(
        figure,
        f"{{{SVG_NS}}}rect",
        {
            "x": "0",
            "y": "0",
            "width": str(CANVAS_WIDTH),
            "height": str(CANVAS_HEIGHT),
            "fill": "white",
        },
    )

    for spec in PANELS:
        panel_path = INPUT_DIR / spec.filename
        if panel_path.suffix.lower() == ".svg":
            panel = deepcopy(load_svg(panel_path))
            namespace_ids(panel, spec.label)
            normalize_panel_fonts(panel)
            panel.attrib.update(
                {
                    "x": str(spec.x),
                    "y": str(spec.y),
                    "width": str(spec.width),
                    "height": str(spec.height),
                    "preserveAspectRatio": "xMidYMid meet",
                }
            )
            figure.append(panel)
        else:
            add_raster_panel(figure, panel_path, spec)

        ET.SubElement(
            figure,
            f"{{{SVG_NS}}}text",
            {
                "x": str(spec.x),
                "y": str(spec.label_y),
                "font-family": "Arial, Helvetica, sans-serif",
                "font-size": PANEL_LABEL_FONT_SIZE,
                "font-weight": "bold",
                "fill": "black",
            },
        ).text = spec.label

    return figure


def write_outputs(figure: ET.Element) -> None:
    ET.indent(figure, space="  ")
    ET.ElementTree(figure).write(SVG_OUTPUT, encoding="utf-8", xml_declaration=True)

    cairosvg.svg2pdf(url=str(SVG_OUTPUT), write_to=str(PDF_OUTPUT))
    cairosvg.svg2png(
        url=str(SVG_OUTPUT),
        write_to=str(PNG_OUTPUT),
        output_width=PNG_WIDTH_PX,
        background_color="#FFFFFF",
    )


def main() -> None:
    make_four_feature_shap_panel()
    write_outputs(build_figure())
    for output in (SVG_OUTPUT, PDF_OUTPUT, PNG_OUTPUT):
        print(output)


if __name__ == "__main__":
    main()
