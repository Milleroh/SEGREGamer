#!/usr/bin/env python3
"""Build the final 641841 figure bundle, including an SVG-backed PPTX."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

from PIL import Image
from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.generic import RectangleObject
from assemble_641841_panels import build_svg
from svg_mask_utils import (
    expand_vector_compositing_filters,
    flatten_masked_svg_images,
)


SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)


ROOT = Path(__file__).resolve().parents[1]
SOURCE_SVG = Path("/Users/ou/Downloads/641841.svg")
OUTPUT_DIR = ROOT / "outputs" / "figure_layout"
FORMAL_STEM = OUTPUT_DIR / "641841_panelwise"
TEMPLATE_PPTX = ROOT / "7_8.pptx"

VIEWBOX_WIDTH = 2400
VIEWBOX_HEIGHT = 2800
FIGURE_WIDTH_MM = 240
FIGURE_HEIGHT_MM = 280
EMU_PER_INCH = 914400


def run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def render_png(pdf_path: Path, png_path: Path, density: int) -> None:
    """Rasterize the PDF with Poppler at a declared output density."""
    output_base = png_path.with_suffix("")
    run(
        [
            "pdftocairo",
            "-png",
            "-singlefile",
            "-r",
            str(density),
            str(pdf_path),
            str(output_base),
        ]
    )


def make_local_previews(preview_path: Path) -> None:
    """Write focused previews for the quantitative and microscopy regions."""
    image = Image.open(preview_path).convert("RGB")
    scale = image.width / VIEWBOX_WIDTH
    regions = {
        "641841_panelwise_DEF_preview.png": (0, 1120, 2400, 680),
        "641841_panelwise_H_preview.png": (680, 1800, 720, 1000),
        "641841_panelwise_IJ_preview.png": (1370, 1780, 1030, 1020),
    }
    for filename, (x, y, width, height) in regions.items():
        left = round(x * scale)
        top = round(y * scale)
        right = round((x + width) * scale)
        bottom = round((y + height) * scale)
        image.crop((left, top, right, bottom)).save(OUTPUT_DIR / filename)


def slide_xml(width_emu: int, height_emu: int) -> str:
    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
       xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
       xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
       xmlns:asvg="http://schemas.microsoft.com/office/drawing/2016/SVG/main">
  <p:cSld>
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/>
        <a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
      <p:pic>
        <p:nvPicPr>
          <p:cNvPr id="2" name="641841 panelwise SVG" descr="Editable SVG scientific figure"/>
          <p:cNvPicPr preferRelativeResize="0"><a:picLocks noChangeAspect="1"/></p:cNvPicPr>
          <p:nvPr/>
        </p:nvPicPr>
        <p:blipFill>
          <a:blip r:embed="rId2">
            <a:extLst>
              <a:ext uri="{{96DAC541-7B7A-43D3-8B79-37D633B846F1}}">
                <asvg:svgBlip r:embed="rId3"/>
              </a:ext>
            </a:extLst>
          </a:blip>
          <a:srcRect/>
          <a:stretch><a:fillRect/></a:stretch>
        </p:blipFill>
        <p:spPr bwMode="auto">
          <a:xfrm><a:off x="0" y="0"/><a:ext cx="{width_emu}" cy="{height_emu}"/></a:xfrm>
          <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
          <a:noFill/>
        </p:spPr>
      </p:pic>
    </p:spTree>
  </p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sld>
'''


SLIDE_RELS = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/641841_panelwise.png"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/641841_panelwise.svg"/>
</Relationships>
'''


def update_content_types(content_types: bytes) -> bytes:
    text = content_types.decode("utf-8")
    if 'Extension="svg"' not in text:
        text = text.replace(
            "</Types>",
            '<Default Extension="svg" ContentType="image/svg+xml"/></Types>',
        )
    return text.encode("utf-8")


def update_presentation(presentation: bytes, width_emu: int, height_emu: int) -> bytes:
    text = presentation.decode("utf-8")
    text = re.sub(
        r'<p:sldSz\s+cx="[0-9]+"\s+cy="[0-9]+"\s*/>',
        f'<p:sldSz cx="{width_emu}" cy="{height_emu}"/>',
        text,
        count=1,
    )
    return text.encode("utf-8")


def make_pptx(svg_path: Path, png_path: Path, output_path: Path) -> None:
    """Create a one-slide PPTX with a native SVG image and a PNG fallback."""
    width_emu = round(FIGURE_WIDTH_MM / 25.4 * EMU_PER_INCH)
    height_emu = round(FIGURE_HEIGHT_MM / 25.4 * EMU_PER_INCH)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(TEMPLATE_PPTX) as source_zip, zipfile.ZipFile(
        output_path, "w", compression=zipfile.ZIP_DEFLATED
    ) as target_zip:
        for info in source_zip.infolist():
            name = info.filename
            if name.startswith("ppt/media/") or name == "docProps/thumbnail.jpeg":
                continue
            if name == "[Content_Types].xml":
                data = update_content_types(source_zip.read(name))
            elif name == "ppt/presentation.xml":
                data = update_presentation(source_zip.read(name), width_emu, height_emu)
            elif name == "ppt/slides/slide1.xml":
                data = slide_xml(width_emu, height_emu).encode("utf-8")
            elif name == "ppt/slides/_rels/slide1.xml.rels":
                data = SLIDE_RELS.encode("utf-8")
            else:
                data = source_zip.read(name)
            target_zip.writestr(name, data)

        target_zip.write(png_path, "ppt/media/641841_panelwise.png")
        target_zip.write(svg_path, "ppt/media/641841_panelwise.svg")


PANEL_ASSET_SPECS: dict[str, tuple[int, int, int, int]] = {
    # Each crop includes its panel letter where the final layout adds one.
    # The small gaps keep adjacent panels out of the isolated SVG trees.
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

H_COMPONENT_SPECS: dict[str, tuple[int, int, int, int]] = {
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

ASSET_SPECS = {
    **{name: PANEL_ASSET_SPECS[name] for name in (
        "panel-A",
        "panel-B",
        "panel-C",
        "panel-D",
        "panel-E",
        "panel-F",
        "panel-G",
    )},
    **H_COMPONENT_SPECS,
    "panel-I": PANEL_ASSET_SPECS["panel-I"],
    "panel-J": PANEL_ASSET_SPECS["panel-J"],
}


def write_isolated_svg(
    pdf_path: Path,
    asset_name: str,
    box: tuple[int, int, int, int],
    output_path: Path,
) -> None:
    """Crop a PDF page, then convert only that cropped page to SVG.

    Cropping the PDF page itself is important: changing only an SVG viewBox
    would leave off-panel objects in the SVG tree for PowerPoint to expose
    when the asset is converted to shapes.
    """
    x, y, width, height = box
    page = PdfReader(str(pdf_path)).pages[0]
    page_width_pt = float(page.mediabox.width)
    page_height_pt = float(page.mediabox.height)
    scale_x = page_width_pt / VIEWBOX_WIDTH
    scale_y = page_height_pt / VIEWBOX_HEIGHT
    left = x * scale_x
    right = (x + width) * scale_x
    bottom = page_height_pt - (y + height) * scale_y
    top = page_height_pt - y * scale_y
    crop_width = right - left
    crop_height = top - bottom

    with tempfile.TemporaryDirectory(
        dir=output_path.parent, prefix=f".{asset_name}-isolation-"
    ) as temp_dir:
        temp_path = Path(temp_dir)
        cropped_pdf = temp_path / f"{asset_name}.pdf"
        cropped_svg = temp_path / f"{asset_name}.svg"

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

        run(["pdftocairo", "-svg", "-r", "72", str(cropped_pdf), str(cropped_svg)])
        root = ET.parse(cropped_svg).getroot()
        flatten_masked_svg_images(root)
        expand_vector_compositing_filters(root)
        root.attrib.update(
            {
                "width": f"{crop_width:g}pt",
                "height": f"{crop_height:g}pt",
                # pdftocairo emits child coordinates in PDF points; keep that
                # local coordinate system and let the PPT box set the final size.
                "viewBox": f"0 0 {crop_width:g} {crop_height:g}",
                "preserveAspectRatio": "none",
                "overflow": "hidden",
            }
        )
        root.attrib.pop("style", None)
        ET.ElementTree(root).write(
            output_path, encoding="utf-8", xml_declaration=True
        )


def write_panel_assets(
    pdf_path: Path, png_path: Path, assets_dir: Path
) -> dict[str, list[int]]:
    """Build truly isolated SVGs and matching PNG fallbacks for each panel."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    expected_files = {
        f"{asset_name}.{suffix}"
        for asset_name in ASSET_SPECS
        for suffix in ("svg", "png")
    }
    expected_files.add("manifest.json")
    # Keep stale legacy panel exports from being mistaken for current assets.
    for stale_path in assets_dir.iterdir():
        if (
            stale_path.is_file()
            and stale_path.suffix in {".svg", ".png"}
            and stale_path.name not in expected_files
        ):
            stale_path.unlink()
    full_raster = Image.open(png_path).convert("RGB")
    scale_x = full_raster.width / VIEWBOX_WIDTH
    scale_y = full_raster.height / VIEWBOX_HEIGHT
    manifest: dict[str, list[int]] = {}
    for asset_name, (x, y, width, height) in ASSET_SPECS.items():
        write_isolated_svg(
            pdf_path,
            asset_name,
            (x, y, width, height),
            assets_dir / f"{asset_name}.svg",
        )
        left = round(x * scale_x)
        top = round(y * scale_y)
        right = round((x + width) * scale_x)
        bottom = round((y + height) * scale_y)
        full_raster.crop((left, top, right, bottom)).save(
            assets_dir / f"{asset_name}.png"
        )
        manifest[asset_name] = [x, y, width, height]

    (assets_dir / "manifest.json").write_text(
        json.dumps({"canvas": [VIEWBOX_WIDTH, VIEWBOX_HEIGHT], "assets": manifest}, indent=2),
        encoding="utf-8",
    )
    return manifest


def panel_picture_xml(
    object_id: int,
    object_name: str,
    png_rel: str,
    svg_rel: str,
    x: int,
    y: int,
    width: int,
    height: int,
) -> str:
    return f'''<p:pic>
  <p:nvPicPr><p:cNvPr id="{object_id}" name="{object_name} SVG" descr="Editable SVG panel"/>
    <p:cNvPicPr preferRelativeResize="0"><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>
  <p:blipFill><a:blip r:embed="{png_rel}"><a:extLst><a:ext uri="{{96DAC541-7B7A-43D3-8B79-37D633B846F1}}"><asvg:svgBlip r:embed="{svg_rel}"/></a:ext></a:extLst></a:blip>
    <a:srcRect/><a:stretch><a:fillRect/></a:stretch></p:blipFill>
  <p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{width}" cy="{height}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>
</p:pic>'''


def native_text_xml(
    object_id: int,
    name: str,
    text: str,
    x: int,
    y: int,
    width: int,
    height: int,
    font_size: float,
    color: str,
    width_emu: int,
    height_emu: int,
    *,
    bold: bool = False,
    align: str = "center",
    anchor: str = "ctr",
) -> str:
    x_emu = round(x / VIEWBOX_WIDTH * width_emu)
    y_emu = round(y / VIEWBOX_HEIGHT * height_emu)
    w_emu = round(width / VIEWBOX_WIDTH * width_emu)
    h_emu = round(height / VIEWBOX_HEIGHT * height_emu)
    size = round(font_size * 100)
    bold_attr = ' b="1"' if bold else ""
    return f'''<p:sp>
  <p:nvSpPr><p:cNvPr id="{object_id}" name="{name}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>
  <p:spPr><a:xfrm><a:off x="{x_emu}" y="{y_emu}"/><a:ext cx="{w_emu}" cy="{h_emu}"/></a:xfrm>
    <a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></p:spPr>
  <p:txBody><a:bodyPr lIns="0" rIns="0" tIns="0" bIns="0" wrap="none" anchor="{anchor}"/>
    <a:lstStyle/><a:p><a:pPr algn="{align}"/><a:r><a:rPr lang="en-US" sz="{size}"{bold_attr}>
      <a:solidFill><a:srgbClr val="{color}"/></a:solidFill><a:latin typeface="Arial"/></a:rPr>
      <a:t>{escape(text)}</a:t></a:r><a:endParaRPr lang="en-US" sz="{size}"/></a:p>
  </p:txBody>
</p:sp>'''


def native_line_xml(
    object_id: int,
    name: str,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: str,
    line_width_pt: float,
    width_emu: int,
    height_emu: int,
    *,
    arrow: bool = False,
) -> str:
    x_emu = round(x1 / VIEWBOX_WIDTH * width_emu)
    y_emu = round(y1 / VIEWBOX_HEIGHT * height_emu)
    w_emu = round((x2 - x1) / VIEWBOX_WIDTH * width_emu)
    h_emu = round((y2 - y1) / VIEWBOX_HEIGHT * height_emu)
    line_width = round(line_width_pt * 12700)
    tail = '<a:tailEnd type="triangle" w="med" len="med"/>' if arrow else '<a:tailEnd type="none"/>'
    return f'''<p:sp>
  <p:nvSpPr><p:cNvPr id="{object_id}" name="{name}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
  <p:spPr><a:xfrm><a:off x="{x_emu}" y="{y_emu}"/><a:ext cx="{w_emu}" cy="{h_emu}"/></a:xfrm>
    <a:prstGeom prst="line"><a:avLst/></a:prstGeom>
    <a:ln w="{line_width}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill><a:headEnd type="none"/>{tail}</a:ln>
  </p:spPr>
</p:sp>'''


def native_h_annotations_xml(
    start_id: int, width_emu: int, height_emu: int
) -> str:
    parts = [
        native_text_xml(
            start_id,
            "H panel label",
            "H",
            650,
            1860,
            45,
            44,
            9.35,
            "20262D",
            width_emu,
            height_emu,
            bold=True,
            align="left",
            anchor="t",
        ),
        native_text_xml(
            start_id + 1,
            "H title",
            "Spacer addition induces core-shell organization",
            690,
            1828,
            690,
            42,
            7.65,
            "20262D",
            width_emu,
            height_emu,
            bold=True,
        ),
        native_text_xml(
            start_id + 2,
            "H single phase label",
            "Single phase",
            700,
            1880,
            270,
            38,
            6.8,
            "4D5964",
            width_emu,
            height_emu,
            bold=True,
        ),
        native_text_xml(
            start_id + 3,
            "H core-shell label",
            "Core-shell",
            1100,
            1880,
            270,
            38,
            6.8,
            "0F4D92",
            width_emu,
            height_emu,
            bold=True,
        ),
        native_text_xml(
            start_id + 4,
            "H spacer label 1",
            "+ spacer",
            960,
            2072,
            145,
            38,
            6.5,
            "B64342",
            width_emu,
            height_emu,
            bold=True,
        ),
        native_text_xml(
            start_id + 5,
            "H spacer label 2",
            "+ spacer",
            960,
            2512,
            145,
            38,
            6.5,
            "B64342",
            width_emu,
            height_emu,
            bold=True,
        ),
        native_line_xml(
            start_id + 6,
            "H spacer arrow 1",
            990,
            2140,
            1075,
            2140,
            "B64342",
            1.4,
            width_emu,
            height_emu,
            arrow=True,
        ),
        native_line_xml(
            start_id + 7,
            "H spacer arrow 2",
            990,
            2580,
            1075,
            2580,
            "B64342",
            1.4,
            width_emu,
            height_emu,
            arrow=True,
        ),
        native_line_xml(
            start_id + 8,
            "H row separator",
            690,
            2315,
            1380,
            2315,
            "D8DDE2",
            0.6,
            width_emu,
            height_emu,
        ),
    ]
    return "".join(parts)


def panel_slide_xml(
    objects: list[tuple[str, Path, Path, tuple[int, int, int, int]]],
    width_emu: int,
    height_emu: int,
) -> tuple[str, str]:
    pictures: list[str] = []
    relationships = [
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
    ]
    for index, (name, _, _, box) in enumerate(objects):
        png_rid = f"rId{2 + index * 2}"
        svg_rid = f"rId{3 + index * 2}"
        x, y, width, height = box
        pictures.append(panel_picture_xml(index + 2, name, png_rid, svg_rid, x, y, width, height))
        relationships.append(
            f'<Relationship Id="{png_rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/{name}.png"/>'
        )
        relationships.append(
            f'<Relationship Id="{svg_rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/{name}.svg"/>'
        )
    annotations = native_h_annotations_xml(len(objects) + 2, width_emu, height_emu)
    slide = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:asvg="http://schemas.microsoft.com/office/drawing/2016/SVG/main">
  <p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>{''.join(pictures)}{annotations}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sld>
'''
    rels = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' + "".join(relationships) + "</Relationships>"
    return slide, rels


def make_panel_pptx(assets_dir: Path, manifest: dict[str, list[int]], output_path: Path) -> None:
    """Create a panel-wise PPTX with an SVG and valid PNG fallback per object."""
    width_emu = round(FIGURE_WIDTH_MM / 25.4 * EMU_PER_INCH)
    height_emu = round(FIGURE_HEIGHT_MM / 25.4 * EMU_PER_INCH)
    objects = []
    for name, box in manifest.items():
        x, y, width, height = box
        objects.append(
            (
                name,
                assets_dir / f"{name}.svg",
                assets_dir / f"{name}.png",
                (
                    round(x / VIEWBOX_WIDTH * width_emu),
                    round(y / VIEWBOX_HEIGHT * height_emu),
                    round(width / VIEWBOX_WIDTH * width_emu),
                    round(height / VIEWBOX_HEIGHT * height_emu),
                ),
            )
        )
    slide, rels = panel_slide_xml(objects, width_emu, height_emu)
    with zipfile.ZipFile(TEMPLATE_PPTX) as source_zip, zipfile.ZipFile(
        output_path, "w", compression=zipfile.ZIP_DEFLATED
    ) as target_zip:
        for info in source_zip.infolist():
            name = info.filename
            if name.startswith("ppt/media/") or name == "docProps/thumbnail.jpeg":
                continue
            if name == "[Content_Types].xml":
                data = update_content_types(source_zip.read(name))
            elif name == "ppt/presentation.xml":
                data = update_presentation(source_zip.read(name), width_emu, height_emu)
            elif name == "ppt/slides/slide1.xml":
                data = slide.encode("utf-8")
            elif name == "ppt/slides/_rels/slide1.xml.rels":
                data = rels.encode("utf-8")
            else:
                data = source_zip.read(name)
            target_zip.writestr(name, data)
        for name, svg_path, png_path, _ in objects:
            target_zip.write(png_path, f"ppt/media/{name}.png")
            target_zip.write(svg_path, f"ppt/media/{name}.svg")


def write_render_pdf(svg_path: Path, pdf_path: Path) -> None:
    """Convert the complete SVG to a physically sized PDF via LibreOffice."""
    soffice = shutil.which("soffice")
    if soffice is None:
        raise RuntimeError("LibreOffice (soffice) is required for SVG-to-PDF export")

    target_width_pt = FIGURE_WIDTH_MM / 25.4 * 72
    target_height_pt = FIGURE_HEIGHT_MM / 25.4 * 72
    with tempfile.TemporaryDirectory(dir=OUTPUT_DIR, prefix=".641841-render-") as temp_dir:
        temp_path = Path(temp_dir)
        profile_path = temp_path / "lo-profile"
        profile_path.mkdir()
        env = os.environ.copy()
        env["SAL_USE_VCLPLUGIN"] = "svp"
        subprocess.run(
            [
                soffice,
                f"-env:UserInstallation=file://{profile_path}",
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(temp_path),
                str(svg_path),
            ],
            check=True,
            env=env,
        )

        converted_pdf = temp_path / f"{svg_path.stem}.pdf"
        page = PdfReader(str(converted_pdf)).pages[0]
        source_width_pt = float(page.mediabox.width)
        source_height_pt = float(page.mediabox.height)
        page.add_transformation(
            Transformation().scale(
                target_width_pt / source_width_pt,
                target_height_pt / source_height_pt,
            )
        )
        target_box = RectangleObject(
            (0, 0, target_width_pt, target_height_pt)
        )
        page.mediabox = target_box
        page.cropbox = target_box
        page.trimbox = target_box
        page.bleedbox = target_box
        page.artbox = target_box
        writer = PdfWriter()
        writer.add_page(page)
        with pdf_path.open("wb") as handle:
            writer.write(handle)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    svg_text = build_svg(SOURCE_SVG)
    svg_path = FORMAL_STEM.with_suffix(".svg")
    svg_path.write_text(svg_text, encoding="utf-8")

    pdf_path = FORMAL_STEM.with_suffix(".pdf")
    write_render_pdf(svg_path, pdf_path)

    preview_path = FORMAL_STEM.with_name(FORMAL_STEM.name + "_preview.png")
    render_png(pdf_path, preview_path, density=200)

    png_path = FORMAL_STEM.with_name(FORMAL_STEM.name + "_600dpi.png")
    render_png(pdf_path, png_path, density=600)
    make_local_previews(preview_path)

    assets_dir = OUTPUT_DIR / "641841_pptx_assets"
    asset_manifest = write_panel_assets(pdf_path, png_path, assets_dir)
    pptx_path = FORMAL_STEM.with_name(FORMAL_STEM.name + "_editable.pptx")
    make_panel_pptx(assets_dir, asset_manifest, pptx_path)
    panel_pptx_path = FORMAL_STEM.with_name(FORMAL_STEM.name + "_panels_editable.pptx")
    make_panel_pptx(assets_dir, asset_manifest, panel_pptx_path)
    isolated_pptx_path = FORMAL_STEM.with_name(
        FORMAL_STEM.name + "_isolated_editable.pptx"
    )
    make_panel_pptx(assets_dir, asset_manifest, isolated_pptx_path)

    print(f"SVG: {svg_path}")
    print(f"PDF: {pdf_path}")
    print(f"Preview: {preview_path}")
    print(f"600 dpi PNG: {png_path}")
    print(f"Editable PPTX: {pptx_path}")
    print(f"Panel-wise editable PPTX: {panel_pptx_path}")
    print(f"Isolated panel PPTX: {isolated_pptx_path}")


if __name__ == "__main__":
    main()
