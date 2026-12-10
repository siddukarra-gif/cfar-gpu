#!/usr/bin/env bash
# make_report.sh - builds the report twice so the contents pages carry real page numbers.
# Needs node (docx package), LibreOffice (soffice) and poppler (pdftotext).
set -euo pipefail
cd "$(dirname "$0")"
NAME=CFAR_GPU_Final_Report_Karra_Sai_Siddartha
TMP=$(mktemp -d)
node build_report.js "$TMP/pass1.docx" >/dev/null
soffice --headless --convert-to pdf --outdir "$TMP" "$TMP/pass1.docx" >/dev/null 2>&1
python3 page_numbers.py "$TMP/pass1.pdf" "$TMP/pass1.ids.json" > "$TMP/pages.json"
node build_report.js "$NAME.docx" "$TMP/pages.json"
rm -f "$NAME.ids.json"
echo "done: $NAME.docx"
