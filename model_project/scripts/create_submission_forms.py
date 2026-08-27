"""Create native-XFA and static completed copies of the software checklist."""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.generic import NameObject
from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph


AUTHOR = "Ho Cheung Shum"
LICENSE_TEXT = "BSD 3-Clause License; see LICENSE in the public repository."
REPOSITORY_TEXT = "https://github.com/Milleroh/SEGREGamer"
FUNCTIONALITY_TEXT = "Supplementary Information, Section 1; README.md."


def _child(parent: ET.Element, name: str) -> ET.Element:
    for element in parent:
        if element.tag.rsplit("}", 1)[-1] == name:
            return element
    raise KeyError(f"Missing XFA element: {name}")


def _children_by_local_name(parent: ET.Element, name: str) -> list[ET.Element]:
    return [
        element
        for element in parent.iter()
        if element.tag.rsplit("}", 1)[-1] == name
    ]


def _xfa_streams(writer: PdfWriter) -> dict[str, object]:
    acroform = writer.root_object[NameObject("/AcroForm")].get_object()
    xfa = acroform[NameObject("/XFA")]
    return {
        str(xfa[index]): xfa[index + 1].get_object()
        for index in range(0, len(xfa), 2)
    }


def _set_dataset_values(stream: object) -> None:
    root = ET.fromstring(stream.get_data())
    data = _child(root, "data")
    form = _child(data, "form1")
    _child(_child(form, "Header"), "author").text = AUTHOR

    page = _child(form, "Page1")
    data_avail = _child(page, "DataAvail")
    for checkbox in _children_by_local_name(data_avail, "DAScheck"):
        checkbox.text = "1"

    images = _child(_child(page, "DataPres"), "Images")
    descriptions = _children_by_local_name(images, "descriptionsample")
    descriptions[0].text = LICENSE_TEXT
    descriptions[1].text = REPOSITORY_TEXT

    structural = _child(page, "StructuralData")
    _child(structural, "submission").text = "3"
    _children_by_local_name(structural, "descriptionsample")[0].text = FUNCTIONALITY_TEXT
    stream.set_data(ET.tostring(root, encoding="utf-8"))


def _set_form_values(stream: object) -> None:
    root = ET.fromstring(stream.get_data())
    final_fields = [
        element
        for element in root.iter()
        if element.tag.rsplit("}", 1)[-1] == "field"
        and element.attrib.get("name") == "final"
    ]
    if len(final_fields) != 2:
        raise ValueError("Expected Methods and Elsewhere radio fields in XFA form")
    for field in final_fields:
        value = _child(field, "value")
        for text in list(value):
            if text.tag.rsplit("}", 1)[-1] == "text":
                value.remove(text)
    value = _child(final_fields[1], "value")
    text = ET.SubElement(value, "text")
    text.text = "3"
    stream.set_data(ET.tostring(root, encoding="utf-8"))


def create_native_xfa(source: Path, output: Path) -> None:
    reader = PdfReader(source)
    writer = PdfWriter()
    writer.clone_document_from_reader(reader)
    streams = _xfa_streams(writer)
    _set_dataset_values(streams["datasets"])
    _set_form_values(streams["form"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        writer.write(handle)


def _paragraph(
    canvas: Canvas,
    text: str,
    x: float,
    y: float,
    width: float,
    style: ParagraphStyle,
) -> float:
    paragraph = Paragraph(text, style)
    _, height = paragraph.wrap(width, 1000)
    paragraph.drawOn(canvas, x, y - height)
    return y - height


def _checkbox_row(
    canvas: Canvas,
    text: str,
    x: float,
    y: float,
    width: float,
    style: ParagraphStyle,
) -> float:
    size = 7.5
    canvas.setStrokeColor(HexColor("#1E4D73"))
    canvas.rect(x, y - size - 1, size, size, stroke=1, fill=0)
    canvas.setFillColor(HexColor("#1E4D73"))
    canvas.setFont("Helvetica-Bold", 7)
    canvas.drawCentredString(x + size / 2, y - size + 0.3, "X")
    canvas.setFillColor(colors.black)
    return _paragraph(canvas, text, x + 14, y + 1, width - 14, style) - 2


def _line(canvas: Canvas, y: float) -> float:
    canvas.setStrokeColor(HexColor("#B8C7D2"))
    canvas.setLineWidth(0.5)
    canvas.line(42, y, 570, y)
    return y - 7


def create_static_form(output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas = Canvas(str(output), pagesize=letter)
    canvas.setTitle("Completed SEGREGamer software submission checklist")
    canvas.setAuthor(AUTHOR)
    canvas.setSubject("Static completion of the Nature Research software checklist")
    width, height = letter
    margin = 42.0
    content_width = width - 2 * margin
    body = ParagraphStyle(
        "body",
        fontName="Helvetica",
        fontSize=7.55,
        leading=9.2,
        alignment=TA_LEFT,
        textColor=colors.black,
    )
    section = ParagraphStyle(
        "section",
        fontName="Helvetica-Bold",
        fontSize=8.45,
        leading=10.5,
        textColor=HexColor("#1E4D73"),
    )
    subsection = ParagraphStyle(
        "subsection",
        fontName="Helvetica-Bold",
        fontSize=7.55,
        leading=9.25,
        textColor=HexColor("#1E4D73"),
    )

    y = height - 42
    canvas.setFillColor(HexColor("#1E4D73"))
    canvas.setFont("Helvetica-Bold", 17)
    canvas.drawString(margin, y, "Nature Research")
    canvas.setFont("Helvetica", 8)
    canvas.drawRightString(width - margin, y + 2, "Completed software submission checklist")
    y -= 22
    canvas.setFillColor(colors.black)
    canvas.setFont("Helvetica-Bold", 12)
    canvas.drawString(margin, y, "Code and Software Submission Checklist")
    y -= 14
    canvas.setFont("Helvetica", 8)
    canvas.drawString(margin, y, f"Corresponding author: {AUTHOR}")
    y = _line(canvas, y - 6)

    y = _paragraph(
        canvas,
        "This static document completes the attached dynamic XFA checklist for the "
        "SEGREGamer sequence-to-phase prediction software. The source package contains "
        "all required code, data, documentation, and frozen artifacts for review.",
        margin,
        y,
        content_width,
        body,
    ) - 5

    y = _paragraph(canvas, "Required content", margin, y, content_width, section) - 2
    y = _checkbox_row(
        canvas,
        "Source code and frozen model artifacts required for review.",
        margin,
        y,
        content_width,
        body,
    )
    y = _checkbox_row(
        canvas,
        "Small real demonstration dataset: the six held-out Seg1-Seg6 sequences.",
        margin,
        y,
        content_width,
        body,
    )

    y = _paragraph(canvas, "README file includes", margin, y + 1, content_width, section) - 2
    sections = [
        (
            "1. System requirements",
            [
                "Dependencies and version pins in <b>requirements.txt</b>; Python 3.14.6 tested on macOS 27.0.",
                "Tested environment and versions are documented in <b>README.md</b>.",
                "No non-standard hardware is required for installation, the demo, or frozen-model inference.",
            ],
        ),
        (
            "2. Installation guide",
            [
                "Step-by-step virtual-environment and dependency-installation commands.",
                "Typical installation time: 5-15 minutes on a standard desktop with internet access.",
            ],
        ),
        (
            "3. Demo",
            [
                "Command for scoring the Seg1-Seg6 demonstration dataset with the frozen model.",
                "Expected CSV output: observed labels, P(core-shell), phase call, features, and uncertainty.",
                "Expected runtime: under one minute on a standard desktop.",
            ],
        ),
        (
            "4. Instructions for use",
            [
                "Command-line prediction for a new DNA or RNA sequence.",
                "Full analysis and reproduction commands, including tests and model training.",
            ],
        ),
    ]
    for label, rows in sections:
        y = _paragraph(canvas, label, margin, y, content_width, subsection) - 1
        for row in rows:
            y = _checkbox_row(canvas, row, margin, y, content_width, body)

    y = _paragraph(canvas, "Additional information", margin, y, content_width, section) - 2
    y = _paragraph(canvas, f"<b>Software license:</b> {LICENSE_TEXT}", margin, y, content_width, body) - 2
    y = _paragraph(canvas, f"<b>Code repository:</b> {REPOSITORY_TEXT}", margin, y, content_width, body) - 2
    y = _paragraph(
        canvas,
        "<b>Code functionality / pseudocode location:</b>",
        margin,
        y,
        content_width,
        body,
    ) - 1
    _checkbox_row(
        canvas,
        f"Elsewhere (specify): {FUNCTIONALITY_TEXT}",
        margin,
        y,
        content_width,
        body,
    )

    canvas.setStrokeColor(HexColor("#B8C7D2"))
    canvas.line(margin, 37, width - margin, 37)
    canvas.setFillColor(HexColor("#4C5A64"))
    canvas.setFont("Helvetica", 6.3)
    footer = f"Static completion of attached XFA template | Prepared {date.today().isoformat()}"
    canvas.drawString(margin, 26, footer)
    canvas.drawRightString(width - margin, 26, "SEGREGamer software submission")
    canvas.save()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original dynamic XFA PDF.")
    parser.add_argument("native_output", type=Path, help="Completed dynamic XFA PDF.")
    parser.add_argument("static_output", type=Path, help="Completed static PDF.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    create_native_xfa(args.source, args.native_output)
    create_static_form(args.static_output)
    print(f"Wrote {args.native_output}")
    print(f"Wrote {args.static_output}")


if __name__ == "__main__":
    main()
