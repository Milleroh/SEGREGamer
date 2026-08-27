#!/usr/bin/env node
/* Export page-level isolated SVG assets as editable PowerPoint objects. */

const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const [sourceSvg, assetsDir, fullOutput, panelsOutput] = process.argv.slice(2);
if (!sourceSvg || !assetsDir || !fullOutput || !panelsOutput) {
  throw new Error("Usage: export_641841_editable_pptx.js SOURCE_SVG ASSETS_DIR FULL_PPTX PANEL_PPTX");
}

const CANVAS_W = 2400;
const CANVAS_H = 2800;
const SLIDE_W = 240 / 25.4;
const SLIDE_H = 280 / 25.4;
const SVG_TO_IN_X = SLIDE_W / CANVAS_W;
const SVG_TO_IN_Y = SLIDE_H / CANVAS_H;

const panels = {
  A: [0, 0, 1560, 570],
  B: [0, 570, 1560, 600],
  C: [1570, 0, 830, 1120],
  D: [0, 1140, 700, 630],
  E: [700, 1140, 680, 630],
  F: [1350, 1140, 1050, 630],
  G: [0, 1780, 710, 980],
  I: [1360, 1780, 1040, 230],
  J: [1360, 2010, 1040, 770],
};

const hComponents = [
  ["H-sequence-1", 700, 1920, 670, 65],
  ["H-single-1", 700, 2000, 270, 270],
  ["H-single-profile-1", 867, 2008, 95, 75],
  ["H-core-shell-1", 1100, 2000, 270, 270],
  ["H-core-shell-profile-1", 1267, 2008, 95, 75],
  ["H-sequence-2", 700, 2340, 670, 65],
  ["H-single-2", 700, 2440, 270, 270],
  ["H-single-profile-2", 867, 2448, 95, 75],
  ["H-core-shell-2", 1100, 2440, 270, 270],
  ["H-core-shell-profile-2", 1267, 2448, 95, 75],
];

function definePresentation() {
  const pptx = new pptxgen();
  pptx.defineLayout({ name: "FIGURE_240x280MM", width: SLIDE_W, height: SLIDE_H });
  pptx.layout = "FIGURE_240x280MM";
  pptx.author = "Codex";
  pptx.company = "";
  pptx.subject = "Editable scientific figure";
  pptx.title = "641841 panelwise scientific figure";
  pptx.lang = "zh-CN";
  pptx.theme = {
    headFontFace: "Arial",
    bodyFontFace: "Arial",
    lang: "zh-CN",
  };
  return pptx;
}

function boxToPpt(box) {
  const [x, y, w, h] = box;
  return { x: x * SVG_TO_IN_X, y: y * SVG_TO_IN_Y, w: w * SVG_TO_IN_X, h: h * SVG_TO_IN_Y };
}

function addSvgAsset(slide, assetName, box) {
  const p = boxToPpt(box);
  slide.addImage({
    path: path.join(assetsDir, `${assetName}.svg`),
    ...p,
    altText: `${assetName} SVG vector object`,
    objectName: `${assetName} - convert to shape to edit`,
  });
}

function addText(slide, text, x, y, w, h, fontSize, color = "20262D", options = {}) {
  const p = boxToPpt([x, y, w, h]);
  slide.addText(text, {
    ...p,
    fontFace: "Arial",
    fontSize,
    color,
    margin: 0,
    breakLine: false,
    fit: "shrink",
    valign: "mid",
    ...options,
  });
}

function addLine(slide, x1, y1, x2, y2, color, width, endArrowType = null) {
  const p1 = boxToPpt([x1, y1, x2 - x1, y2 - y1]);
  slide.addShape("line", {
    x: p1.x,
    y: p1.y,
    w: p1.w,
    h: p1.h,
    line: {
      color,
      width,
      endArrowType,
    },
  });
}

function addNativeAnnotations(slide) {
  // The panel letters are deliberately native PowerPoint text boxes.
  const labels = [
    ["G", 8, 1860, 45, 44],
    ["H", 650, 1860, 45, 44],
    ["I", 1380, 1800, 45, 44],
    ["J", 1380, 2010, 45, 44],
  ];
  for (const [text, x, y, w, h] of labels) {
    addText(slide, text, x, y, w, h, 9.35, "20262D", { bold: true, valign: "top" });
  }

  addText(
    slide,
    "Spacer addition induces core-shell organization",
    690,
    1828,
    690,
    42,
    7.65,
    "20262D",
    { bold: true, align: "center" },
  );
  addText(slide, "Single phase", 700, 1880, 270, 38, 6.8, "4D5964", {
    bold: true,
    align: "center",
  });
  addText(slide, "Core-shell", 1100, 1880, 270, 38, 6.8, "0F4D92", {
    bold: true,
    align: "center",
  });
  addText(slide, "+ spacer", 960, 2072, 145, 38, 6.5, "B64342", {
    bold: true,
    align: "center",
  });
  addText(slide, "+ spacer", 960, 2512, 145, 38, 6.5, "B64342", {
    bold: true,
    align: "center",
  });

  addLine(slide, 990, 2140, 1075, 2140, "B64342", 1.4, "triangle");
  addLine(slide, 990, 2580, 1075, 2580, "B64342", 1.4, "triangle");
  addLine(slide, 690, 2315, 1380, 2315, "D8DDE2", 0.6);

  // Native rules make the I/J shared-column alignment easy to edit.
  addLine(slide, 1400, 1821, 2390, 1821, "101010", 1.7);
  addLine(slide, 1400, 1873, 2390, 1873, "101010", 0.9);
  addLine(slide, 1400, 1926, 2390, 1926, "101010", 0.9);
  addLine(slide, 1400, 1979, 2390, 1979, "101010", 1.7);

  const cleanup = boxToPpt([1425, 2022, 48, 52]);
  slide.addShape("rect", {
    ...cleanup,
    fill: { color: "FFFFFF" },
    line: { color: "FFFFFF", transparency: 100 },
  });
}

function addPanelSlide(pptx) {
  const slide = pptx.addSlide();
  slide.background = { color: "FFFFFF" };
  for (const [name, box] of Object.entries(panels)) {
    addSvgAsset(slide, `panel-${name}`, box);
  }
  for (const [name, x, y, w, h] of hComponents) {
    addSvgAsset(slide, name, [x, y, w, h]);
  }
  addNativeAnnotations(slide);
}

async function writeDeck(output, addSlideFn) {
  const pptx = definePresentation();
  addSlideFn(pptx);
  await pptx.writeFile({ fileName: output });
}

async function main() {
  // Keep both output names panel-isolated; neither deck embeds the raw source SVG.
  await writeDeck(fullOutput, addPanelSlide);
  await writeDeck(panelsOutput, addPanelSlide);
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
