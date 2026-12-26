"""Redraw every data figure of the manuscripts from the saved results.

No simulation and no training: reads ``results/`` and writes ``figures/``.

    python replot.py
"""
from __future__ import annotations

import json

import compare_policies
import holdout
import mimo_simulate
import plot_figures
import plot_geometry
import plot_tifs
import regime_sweep
import coherence_sweep
from paths import RESULTS


def _json(*parts):
    return json.loads(RESULTS.joinpath(*parts).read_text(encoding="utf-8"))


def main():
    plot_geometry.main()
    plot_figures.main()
    compare_policies.plot(_json("policy_comparison.json"))
    regime_sweep.plot(_json("regime_sweep.json"))
    coherence_sweep.plot(_json("coherence", "summary.json"))
    holdout.plot(_json("holdout.json"))
    mimo_simulate.plot(_json("mimo", "seed_sweep.json"))
    plot_tifs.main()


if __name__ == "__main__":
    main()
