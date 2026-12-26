"""Plot the three analysis figures from saved data only.

Reads ``results/figure_data/*.npz`` (written by ``figure_data.py``) and imports
no simulation, channel, EC, or learning module.

    python plot_figures.py
"""
from __future__ import annotations

import numpy as np

from plotting import COL_W, COLORS, MK, MUTED, PROPOSED, REFERENCE, panel_label, save
import matplotlib.pyplot as plt

from paths import RESULTS

DATA = RESULTS / "figure_data"


def _load(figure_name):
    path = DATA / f"result_{figure_name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing figure data: {path}. Run figure_data.py first.")
    return np.load(path, allow_pickle=False)


def plot_vulnerability():
    d = _load("fig_vulnerability")
    pair = d["pair"]
    width = .38
    exposure = d["exposure"]
    xi = d["analytical_vulnerability"]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.3), constrained_layout=True)
    axes[0].bar(pair - width / 2, xi, width, color=PROPOSED, label="Analytical")
    axes[0].bar(pair + width / 2, d["monte_carlo_vulnerability"], width, color=MUTED, label="Monte Carlo")
    axes[0].set(xlabel="Pair index $n$", ylabel=r"Vulnerability $\Xi_n$")
    axes[1].bar(pair - width / 2, xi / max(xi.sum(), 1e-12), width, color=COLORS["tnd_blue"], label="Selection")
    axes[1].bar(pair + width / 2, exposure / max(exposure.sum(), 1e-12), width,
                color=COLORS["tnd_red"], label="Exposure")
    axes[1].set(xlabel="Pair index $n$", ylabel="Normalized share")
    for axis, tag in zip(axes, ("(a)", "(b)")):
        axis.set_xticks(pair)
        axis.grid(False, axis="x")
        axis.tick_params(axis="x", which="both", length=0)
        axis.set_ylim(0, 1.32 * axis.get_ylim()[1])
        axis.legend(loc="upper right", ncol=1)
        panel_label(axis, tag)
    save(fig, "fig_vulnerability")


def plot_sum_ergodic_capacity():
    d = _load("fig_sum_ergodic_capacity")
    blue, gold = COLORS["tnd_blue"], COLORS["tnd_gold"]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.55), constrained_layout=True)
    axes[0].fill_between(d["p_dbm"], d["jammed_theory"], d["unjammed_theory"],
                         color=gold, alpha=.25, lw=0, label="Jamming loss")
    axes[0].plot(d["p_dbm"], d["unjammed_theory"], "-", color=blue, label="Unjammed")
    axes[0].plot(d["p_dbm"], d["unjammed_monte_carlo"], "o", color=blue, **MK)
    axes[0].plot(d["p_dbm"], d["jammed_theory"], "-", color=PROPOSED, label="Theorem 1")
    axes[0].plot(d["p_dbm"], d["jammed_monte_carlo"], "s", color=PROPOSED, **MK)
    axes[0].plot(d["p_dbm"], d["erasure_theory"], ":", color=MUTED, label="Erasure model")
    axes[0].plot([], [], "s", color=REFERENCE, label="Monte Carlo", **MK)
    axes[0].set(xlabel="Transmit power (dBm)", ylabel="Sum EC (b/s/Hz)")
    axes[0].legend(loc="upper left")
    axes[0].set_ylim(0, 1.45 * max(d["unjammed_theory"]))
    # Panel (b) shares the colors of panel (a); only the nominal power is new.
    axes[1].plot(d["jammer_power_dbm"], d["jammer_sweep_theory"], "-", color=PROPOSED)
    axes[1].plot(d["jammer_power_dbm"], d["jammer_sweep_monte_carlo"], "s", color=PROPOSED, **MK)
    zero_index = int(np.argmin(np.abs(d["p_dbm"])))
    axes[1].axhline(d["unjammed_theory"][zero_index], color=blue)
    axes[1].axhline(d["erasure_theory"][zero_index], color=MUTED, linestyle=":")
    axes[1].axvline(float(d["nominal_jammer_power_dbm"]), color=REFERENCE, linestyle="--",
                    linewidth=.7, label=r"Nominal $P_{\mathrm{J}}$")
    axes[1].set(xlabel=r"Jammer power $P_{\mathrm{J}}$ (dBm)")
    axes[1].legend(loc="lower left")
    low, high = axes[1].get_ylim()
    axes[1].set_ylim(low, high + 0.14 * (high - low))
    panel_label(axes[0], "(a)", loc="lower right")
    panel_label(axes[1], "(b)", loc="right")
    save(fig, "fig_sum_ergodic_capacity")


def plot_multi_imperfect():
    """(a) J-band jammer, (b) reactive avoid-the-report policy under detection errors."""
    multi = _load("fig_multijammer_ec")
    det = _load("fig_imperfect_detection")
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.4), constrained_layout=True)
    ax = axes[0]
    ax.plot(multi["jammed_bands"], multi["theory"], "-", color=PROPOSED, label="Analytical")
    ax.plot(multi["jammed_bands"], multi["monte_carlo"], "s", color=PROPOSED, label="Monte Carlo", **MK)
    ax.plot(multi["jammed_bands"], multi["erasure_theory"], ":", color=MUTED, label="Erasure model")
    ax.set(xlabel="Jammed bands $J$", ylabel="Sum EC (b/s/Hz)")
    ax.set_xticks(multi["jammed_bands"])
    ax.legend(loc="lower left")
    ax = axes[1]
    ax.plot(det["probability"], det["false_alarm_rate"], "-o", color=COLORS["tnd_blue"], label="False alarm", **MK)
    ax.plot(det["probability"], det["miss_rate"], "-s", color=COLORS["tnd_red"], label="Miss", **MK)
    ax.plot(det["probability"], det["rejected_scalar"], "--", color=MUTED, label="Scalar factor")
    ax.set(xlabel="Detection error probability", ylabel="Sum rate (b/s/Hz)")
    ax.legend(loc="lower left")
    for axis, tag in zip(axes, ("(a)", "(b)")):
        low, high = axis.get_ylim()
        axis.set_ylim(low, high + 0.16 * (high - low))
        panel_label(axis, tag, loc="right")
    save(fig, "fig_multi_imperfect")


PLOTTERS = (
    plot_vulnerability,
    plot_sum_ergodic_capacity,
    plot_multi_imperfect,
)


def main():
    for plotter in PLOTTERS:
        plotter()
    print(f"Plotted {len(PLOTTERS)} figures from {DATA}", flush=True)


if __name__ == "__main__":
    main()
