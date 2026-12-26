"""Folders of the v6 bundle and the device choice.

All code lives flat in this directory. ``results/`` holds raw outputs and
``figures/`` holds exactly the figures the manuscript includes.
"""
from __future__ import annotations

from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
CONFIG = ROOT / "config"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def result_root(cfg):
    """``results/`` for the paper seed, ``results/seeds/seed<k>/`` otherwise."""
    if int(cfg["seed"]) == int(cfg.get("paper_seed", cfg["seed"])):
        return RESULTS
    return RESULTS / "seeds" / f"seed{int(cfg['seed'])}"


def device_name(name=None):
    """``name`` if given, otherwise CUDA when it is available."""
    if name:
        return name
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"
