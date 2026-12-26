#!/usr/bin/env bash
# Prepare a Linux machine without a GPU: TeX Live for the figure text and the CPU packages.
set -euo pipefail

SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi

$SUDO apt-get update -qq
$SUDO apt-get install -y -qq --no-install-recommends \
    texlive-latex-base texlive-latex-recommended texlive-latex-extra \
    texlive-publishers texlive-science texlive-fonts-recommended texlive-fonts-extra \
    cm-super dvipng latexmk

python3 -m pip install --quiet --upgrade pip
python3 -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install --quiet -r "$(dirname "$0")/../requirements.txt"
