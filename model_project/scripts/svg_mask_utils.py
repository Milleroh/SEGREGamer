"""Utilities for making masked raster images portable across SVG renderers."""

from __future__ import annotations

import base64
import copy
import io
import re
import xml.etree.ElementTree as ET

from PIL import Image


SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
XLINK_HREF = f"{{{XLINK_NS}}}href"


def _href(element: ET.Element) -> str | None:
    return element.get(XLINK_HREF) or element.get("href")


def _decode_embedded_image(element: ET.Element) -> Image.Image | None:
    href = _href(element)
    if not href:
        return None
    match = re.match(r"data:image/[^;]+;base64,(.*)", href, re.DOTALL)
    if not match:
        return None
    return Image.open(io.BytesIO(base64.b64decode(match.group(1)))).convert("RGB")


def _encode_png(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{payload}"


def flatten_masked_svg_images(root: ET.Element) -> None:
    """Replace SVG mask/image pairs with white-backed embedded PNGs.

    Poppler emits microscopy and schematic images as a color image plus a
    grayscale mask. PowerPoint and LibreOffice do not render that mask pair
    consistently, so compositing the pair keeps the visible result stable
    while leaving surrounding text and vector artwork as SVG objects.
    """
    defs = next(
        child for child in root if child.tag.rsplit("}", 1)[-1] == "defs"
    )
    image_nodes = {
        element.get("id"): element
        for element in defs.iter()
        if element.tag.rsplit("}", 1)[-1] == "image" and element.get("id")
    }
    masks = [
        element
        for element in defs
        if element.tag.rsplit("}", 1)[-1] == "mask" and element.get("id")
    ]
    remove_image_ids: set[str] = set()
    remove_mask_ids: set[str] = set()

    for mask in masks:
        mask_id = mask.get("id")
        mask_use = next(
            (
                element
                for element in mask.iter()
                if element.tag.rsplit("}", 1)[-1] == "use"
            ),
            None,
        )
        if not mask_id or mask_use is None:
            continue
        mask_source_id = (_href(mask_use) or "").lstrip("#")
        mask_source = image_nodes.get(mask_source_id)
        mask_image = _decode_embedded_image(mask_source) if mask_source is not None else None
        if mask_image is None:
            continue

        mask_ref = f"url(#{mask_id})"
        targets = [
            element
            for element in root.iter()
            if element.get("mask") == mask_ref
        ]
        replaced_target = False
        for target in targets:
            target_use = next(
                (
                    element
                    for element in target.iter()
                    if element.tag.rsplit("}", 1)[-1] == "use"
                ),
                None,
            )
            if target_use is None:
                continue
            color_source_id = (_href(target_use) or "").lstrip("#")
            color_source = image_nodes.get(color_source_id)
            color_image = (
                _decode_embedded_image(color_source)
                if color_source is not None
                else None
            )
            if color_image is None:
                continue

            alpha = mask_image.convert("L")
            if alpha.size != color_image.size:
                alpha = alpha.resize(color_image.size, Image.Resampling.LANCZOS)
            composite = Image.new("RGB", color_image.size, "white")
            composite.paste(color_image, mask=alpha)

            flattened_id = f"{color_source_id}-white-backed"
            flat_attrs = {
                key: value
                for key, value in color_source.attrib.items()
                if key not in {"id", "href", XLINK_HREF}
            }
            flat_attrs["id"] = flattened_id
            flattened = ET.Element(f"{{{SVG_NS}}}image", flat_attrs)
            flattened.set(XLINK_HREF, _encode_png(composite))
            defs.append(flattened)

            replacement = copy.deepcopy(target_use)
            replacement.set(XLINK_HREF, f"#{flattened_id}")
            replacement.attrib.pop("href", None)
            target.attrib.pop("mask", None)
            for child in list(target):
                if child is target_use:
                    target.remove(child)
                    target.append(replacement)
                    replaced_target = True
                    break

            remove_image_ids.update({mask_source_id, color_source_id})
        if replaced_target:
            remove_mask_ids.add(mask_id)

    for mask in masks:
        if mask.get("id") in remove_mask_ids and mask in list(defs):
            defs.remove(mask)
    for image_id in remove_image_ids:
        image = image_nodes.get(image_id)
        if image is not None and image in list(defs):
            defs.remove(image)


def expand_vector_compositing_filters(root: ET.Element) -> None:
    """Replace Poppler's black-rectangle transparency composites with paths.

    ``pdftocairo -svg`` represents some vector transparency groups as a black
    rectangle processed by an ``feImage``/``feComposite`` filter. LibreOffice
    does not evaluate that filter reliably when the SVG is imported into a
    presentation, so the rectangle becomes a black square. The source and
    mask groups already contain the actual geometry and its color; copying the
    masked geometry into a direct path preserves the vector editability while
    avoiding the unsupported filter.
    """
    defs = next(
        child for child in root if child.tag.rsplit("}", 1)[-1] == "defs"
    )
    by_id = {
        element.get("id"): element
        for element in defs.iter()
        if element.get("id")
    }

    def clone_direct_shape(filter_element: ET.Element, user: ET.Element) -> ET.Element | None:
        image_refs = [
            (_href(child) or "").lstrip("#")
            for child in filter_element
            if child.tag.rsplit("}", 1)[-1] == "feImage"
        ]
        if not image_refs:
            return None
        color_group = by_id.get(image_refs[0])
        if color_group is None:
            return None
        color_rect = next(
            (
                element
                for element in color_group.iter()
                if element.tag.rsplit("}", 1)[-1] == "rect"
                and element.get("fill")
                and element.get("fill-opacity", "1") != "0"
            ),
            None,
        )
        if color_rect is None:
            return None

        mask_ref = color_group.get("mask", "")
        mask_id = mask_ref.removeprefix("url(#").removesuffix(")")
        mask = by_id.get(mask_id)
        mask_use = (
            next(
                (
                    element
                    for element in mask.iter()
                    if element.tag.rsplit("}", 1)[-1] == "use"
                ),
                None,
            )
            if mask is not None
            else None
        )
        base_id = (_href(mask_use) or "").lstrip("#") if mask_use is not None else ""
        base_group = by_id.get(base_id)
        if base_group is None:
            return None
        shape_group = next(
            (
                element
                for element in base_group
                if element.tag.rsplit("}", 1)[-1] == "g"
                and element.get("clip-path")
            ),
            None,
        )
        if shape_group is None:
            return None

        replacement = ET.Element(f"{{{SVG_NS}}}g")
        if user.get("transform"):
            replacement.set("transform", user.get("transform"))
        inner = ET.SubElement(replacement, f"{{{SVG_NS}}}g")
        if base_group.get("transform"):
            inner.set("transform", base_group.get("transform"))
        shape = copy.deepcopy(shape_group)
        source_fill = color_rect.get("fill")
        source_opacity = color_rect.get("fill-opacity")
        for element in shape.iter():
            tag = element.tag.rsplit("}", 1)[-1]
            if tag not in {"path", "rect", "ellipse", "circle", "polygon", "polyline"}:
                continue
            if element.get("fill") and element.get("fill") != "none":
                element.set("fill", source_fill)
                if source_opacity is not None:
                    element.set("fill-opacity", source_opacity)
            if element.get("stroke") and element.get("stroke") != "none":
                element.set("stroke", source_fill)
                if source_opacity is not None:
                    element.set("stroke-opacity", source_opacity)
        inner.append(shape)
        return replacement

    parent_map = {
        child: parent
        for parent in root.iter()
        for child in parent
    }
    replacements: list[tuple[ET.Element, ET.Element, ET.Element]] = []
    for user in root.iter():
        filter_ref = user.get("filter", "")
        if not filter_ref.startswith("url(#filter-"):
            continue
        filter_id = filter_ref.removeprefix("url(#").removesuffix(")")
        if filter_id in {
            "filter-remove-color",
            "filter-remove-color-and-invert-alpha",
            "filter-color-to-alpha",
        }:
            continue
        filter_element = by_id.get(filter_id)
        parent = parent_map.get(user)
        if filter_element is None or parent is None:
            continue
        replacement = clone_direct_shape(filter_element, user)
        if replacement is not None:
            replacements.append((parent, user, replacement))

    for parent, old, replacement in replacements:
        children = list(parent)
        parent.remove(old)
        parent.insert(children.index(old), replacement)
