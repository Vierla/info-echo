#!/bin/sh
set -eu
cd "$(dirname "$0")"
run_latex() { pdflatex -recorder -no-shell-escape -halt-on-error -interaction=nonstopmode main.tex > build.log || { tail -35 build.log; exit 1; }; }
run_latex
bibtex main
run_latex
run_latex
if grep -E 'undefined references|undefined citations|Rerun to get|Label\(s\) may have changed' main.log; then run_latex; fi
if grep -E 'undefined references|undefined citations|Overfull|multiply defined|Rerun to get|Label\(s\) may have changed' main.log; then exit 1; fi
