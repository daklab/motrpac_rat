#!/bin/sh
# Build the manuscript with a minimal TeX Live (latex-base, latex-recommended, fonts-recommended).
set -e
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode -recorder main.tex > /dev/null
bibtex main > /dev/null
pdflatex -interaction=nonstopmode -recorder main.tex > /dev/null
pdflatex -interaction=nonstopmode -recorder main.tex > /dev/null
pdflatex -interaction=nonstopmode -recorder main.tex > /dev/null
grep -E "^! |undefined" main.log || true
