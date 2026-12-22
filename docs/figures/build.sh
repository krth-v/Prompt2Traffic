#!/bin/sh
# Rebuild the figures. Needs LaTeX (pdflatex), pdftocairo and an installed prompt2traffic.
set -e
cd "$(dirname "$0")"
python data.py ../../examples/taxi-in-the-rain.json d
for name in overview sketching results; do
    pdflatex -interaction=nonstopmode -halt-on-error "$name.tex" > /dev/null
    pdftocairo -png -r 220 -singlefile "$name.pdf" "$name"
done
rm -rf d ./*.aux ./*.log ./*.pdf
