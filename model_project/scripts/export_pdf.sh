#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
root_dir="$(cd "${project_dir}/.." && pwd)"
html_path="${project_dir}/.base_mathjax.html"

pandoc_bin="${PANDOC_BIN:-/opt/homebrew/bin/pandoc}"
playwright_bin="${PLAYWRIGHT_BIN:-/opt/homebrew/bin/playwright}"

cd "${project_dir}"

# Keep the generated HTML so it can also be opened directly for a MathJax
# preview of base.md.
"${pandoc_bin}" base.md \
  --standalone \
  --mathjax \
  --css pdf_style.css \
  --metadata pagetitle="SEGREGamer Sequence-to-Phase Prediction" \
  -o "${html_path}"

"${playwright_bin}" pdf \
  --paper-format A4 \
  --wait-for-selector mjx-container \
  --wait-for-timeout 1500 \
  --timeout 30000 \
  "file://${html_path}" \
  base.pdf

cp base.md "${root_dir}/base.md"
cp base.pdf "${root_dir}/base.pdf"
