#!/bin/bash
set -e
mkdir -p /tmp/texcoord
export XDG_CACHE_HOME=/tmp/texcoord TEXMFVAR=/tmp/texcoord
xelatex -halt-on-error -interaction=nonstopmode -output-directory=/tmp/texcoord "$1.tex" >/tmp/texcoord/logrun || { tail -22 /tmp/texcoord/logrun;exit 1; }
grep -E 'Overfull|Missing character|Output written' /tmp/texcoord/logrun|head
cp /tmp/texcoord/"$1.pdf" results/"$1.pdf"
pdftoppm -scale-to 650 -png results/"$1.pdf" /tmp/texcoord/"$1"
