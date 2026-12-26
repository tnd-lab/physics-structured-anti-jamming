"""Figures of the TIFS version: wide, short panels drawn from saved results.

    python plot_tifs.py

Main paper
  fig_tifs_regimes      sum EC against Monte Carlo; loss of the rate map and its
                        bounds over the jammer power and the jammed bands
  fig_tifs_csi          loss of the rate map under a CSI estimation error
  fig_tifs_mimo         loss of the rate map and its bounds on square arrays
  fig_tifs_benefit      distribution of the sum rate; gap closed against the cost
  fig_tifs_split        three parts of the loss of the rate map
Supplement
  fig_tifs_s_analysis   closed forms of Section IV against Monte Carlo
  fig_tifs_s_training   training curves, held-out test, coherence sweep
  fig_tifs_s_bands_mimo loss and bounds versus the number of bands and on every array size

No simulation and no training: reads ``results/`` and writes ``figures/``.
The figures of the earlier version, ``backup/manuscript_v8.tex``, are left as they are.
"""
from __future__ import annotations

import json

import numpy as np

from plotting import (BOUND_SERIES, COL_W, COLOR, COLORS, LABEL, LEGEND_SIZE, MK, MUTED, PROPOSED,
                      REFERENCE, STYLE, TEXT_W, panel_label, save)
import matplotlib.pyplot as plt

from complexity_table import cost_rows
from paths import RESULTS

DATA = RESULTS / "figure_data"
CURVES = RESULTS / "training_curves"
STAT_COLOR = COLORS["tnd_orange"]
BOUND_LABEL = {
    "bound_inr": r"Bound: $p_{\mathrm{on}}\log_2(1+\mathrm{INR})$",
    "bound_damage": "Bound: damage on the map",
    "bound_gap": "Bound: damage spread",
    "regret": "Loss of the rate map",
}
YLABEL = "Below full CSI (b/s/Hz)"
YLABEL_2 = "Below full CSI\n(b/s/Hz)"
# One style per learner in the training panels; the PPO family is blue, the
# actor-critic and factored cuts purple, the Q-learners red.
CURVE_STYLE = {
    "physics": dict(color=COLORS["tnd_blue"], ls="-"),
    "categorical": dict(color=COLORS["tnd_blue"], ls="--"),
    "embedding": dict(color=COLORS["tnd_blue"], ls=":"),
    "factored": dict(color=COLORS["tnd_purple"], ls="--"),
    "sac": dict(color=COLORS["tnd_purple"], ls="-"),
    "auxddqn": dict(color=COLORS["tnd_red"], ls=":"),
    "ddqn": dict(color=COLORS["tnd_red"], ls="-"),
    "atrtr": dict(color=COLORS["tnd_red"], ls="--"),
}


def _json(*parts):
    return json.loads(RESULTS.joinpath(*parts).read_text(encoding="utf-8"))


def _npz(name):
    return np.load(DATA / f"result_{name}.npz", allow_pickle=False)


def _band(ax, x, rows, key, color, **style):
    mean = np.asarray([row[key]["mean"] for row in rows])
    half = np.asarray([row[key]["ci95"] for row in rows])
    ax.plot(x, mean, color=color, **style)
    ax.fill_between(x, mean - half, mean + half, color=color, alpha=0.15, lw=0)


def _headroom(ax, fraction=0.16):
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + fraction * (high - low))


def _smooth(values, window):
    """Trailing moving average; the first ``window - 1`` points average what exists."""
    values = np.asarray(values, dtype=float)
    total = np.cumsum(values)
    out = total.copy()
    out[window:] = total[window:] - total[:-window]
    return out / np.minimum(np.arange(1, values.size + 1), window)


# ---------------------------------------------------------------- main paper

ROW_H = 1.1          # height of the panels in the row of Figs. 2 to 4 (in)
STAT_LABEL = "Gain of statistical CSI"


def plot_regimes():
    """Theorem 1 against Monte Carlo, then the loss of the rate map and its bounds."""
    summary = _json("regime_sweep.json")
    ec = _npz("fig_sum_ergodic_capacity")
    fig, axes = plt.subplots(1, 3, figsize=(0.6 * TEXT_W, ROW_H + 0.3), constrained_layout=True)

    ax = axes[0]
    zero = int(np.argmin(np.abs(ec["p_dbm"])))
    unjammed, erasure = ec["unjammed_theory"][zero], ec["erasure_theory"][zero]
    ax.axhline(unjammed, color=COLORS["tnd_blue"])
    ax.axhline(erasure, color=MUTED, ls=":")
    ax.plot(ec["jammer_power_dbm"], ec["jammer_sweep_theory"], "-", color=PROPOSED)
    ax.plot(ec["jammer_power_dbm"], ec["jammer_sweep_monte_carlo"], "s", color=PROPOSED, **MK)
    span = unjammed - erasure
    ax.set_ylim(erasure - 0.08 * span, unjammed + 0.3 * span)
    ax.annotate("Unjammed", (60, unjammed), xytext=(0, 2), textcoords="offset points",
                ha="right", va="bottom", color=COLORS["tnd_blue"])
    ax.annotate("Erasure", (0, erasure), xytext=(0, 2), textcoords="offset points",
                ha="left", va="bottom", color=MUTED)
    ax.set(xlabel=r"Jammer power $P_{\mathrm{J}}$ (dBm)", ylabel="Sum EC (b/s/Hz)")
    ax.set_xticks(np.arange(0, 61, 20))
    panel_label(ax, "(a)", loc="left")

    sweeps = (
        ("jammer_power", r"Jammer power $P_{\mathrm{J}}$ (dBm)", "(b)", "left"),
        ("jammed_bands", "Jammed bands $J$", "(c)", "left"),
    )
    for ax, (key, xlabel, tag, loc) in zip(axes[1:3], sweeps):
        rows = summary[key]
        x = [row["x"] for row in rows]
        for name, color, ls, marker in BOUND_SERIES:
            _band(ax, x, rows, name, color, ls=ls, marker=marker, label=BOUND_LABEL[name], **MK)
        gain = [row["stat_gain"]["mean"] for row in rows]
        ax.plot(x, gain, color=STAT_COLOR, ls="-", marker="*", label=STAT_LABEL, **MK)
        ax.set_xlabel(xlabel)
        ax.set_xticks(x[::2] if key == "jammer_power" else x)
        panel_label(ax, tag, loc=loc)
    axes[1].set_ylabel("Loss (b/s/Hz)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, columnspacing=1.2)
    save(fig, "fig_tifs_regimes")


def plot_csi():
    """Loss of the rate map when the Hub reads an estimate of the legitimate channel."""
    summary = _json("regime_sweep.json")
    fig, ax = plt.subplots(figsize=(0.195 * TEXT_W, ROW_H), constrained_layout=True)
    rows = summary["csi_error"]
    x = [row["x"] for row in rows]
    _band(ax, x, rows, "regret", PROPOSED, ls="-", marker="o", label="Estimated CSI", **MK)
    ax.axhline(summary["csi_error_perfect"]["mean"], color=PROPOSED, ls=":", lw=0.9,
               label="Perfect CSI")
    _band(ax, x, rows, "estimation_loss", COLORS["tnd_red"], ls="--", marker="x",
          label="Estimation loss", **MK)
    ax.set(xlabel="CSI NMSE (dB)", ylabel="Loss (b/s/Hz)")
    ax.set_xticks([-30, -20, -10, 0])
    ax.set_ylim(-0.08, 2.5)
    ax.legend(loc="upper left", handlelength=1.3, borderaxespad=0.2)
    save(fig, "fig_tifs_csi")


def plot_mimo():
    """Loss of the rate map and its bounds on square arrays; styles of fig_tifs_regimes."""
    fig, ax = plt.subplots(figsize=(0.195 * TEXT_W, ROW_H), constrained_layout=True)
    rows = [row for row in _json("mimo", "seed_sweep.json") if row["mt"] == row["mr"]]
    x = [row["mt"] for row in rows]
    for name, color, ls, marker in BOUND_SERIES:
        ax.plot(x, [row[name]["mean"] for row in rows], color=color, ls=ls, marker=marker, **MK)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in x])
    ax.minorticks_off()
    ax.set_ylim(0.008, 30.0)
    ax.set(xlabel=r"Antennas $M_{\mathrm{t}}=M_{\mathrm{r}}$", ylabel="Loss (b/s/Hz)")
    save(fig, "fig_tifs_mimo")


REFERENCE_STYLE = {"causal_csi": ("Causal full CSI", REFERENCE, "--"),
                   "rate_map": (LABEL["rate_map"], PROPOSED, "-"),
                   "identity": ("Identity allocation", MUTED, ":")}


UNSTRUCTURED = ("embedding", "categorical", "sac", "factored", "auxddqn", "ddqn", "atrtr")
COST_NAME = {"rate_map": "Rate map", "physics": "Physics PPO", "embedding": "Embedding PPO",
             "categorical": "Categorical PPO", "sac": "Discrete SAC", "factored": "Factored PPO",
             "auxddqn": "Auxiliary DDQN", "ddqn": "DDQN", "atrtr": "AT--RTR"}


def plot_benefit():
    """(a) Empirical CDF of the per-block sum rate. (b) Gap closed against the cost of a trace."""
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.7), constrained_layout=True)
    traces = np.load(RESULTS / "policy_comparison.npz")
    red, blue = COLORS["tnd_red"], COLORS["tnd_blue"]

    ax = axes[0]

    def cdf(name, **style):
        values = np.sort(traces[name].mean(axis=1))
        return ax.plot(values, np.arange(1, values.size + 1) / values.size, **style)[0]

    for name in UNSTRUCTURED:
        learner = cdf(name, color=red, lw=0.6, alpha=0.7)
    handles = [cdf("oracle", color=REFERENCE, ls="--", lw=0.9),
               cdf("rate_map", color=PROPOSED, ls="-", lw=1.6),
               cdf("physics", color=blue, ls=(0, (2.5, 2.0)), lw=1.0),
               cdf("identity", color=MUTED, ls=":", lw=1.1), learner]
    labels = ["Full CSI", LABEL["rate_map"], LABEL["physics"], "Identity", "Unstructured learners"]
    ax.set(xlabel="Sum rate (b/s/Hz)", ylabel="CDF")
    ax.set_ylim(0, 1)
    panel_label(ax, "(a)", loc="left")

    ax = axes[1]
    cost = {name: total for name, _one, _batch, total in cost_rows()}
    gap = _json("policy_comparison.json")["across_seeds"]
    for name in UNSTRUCTURED:
        ax.plot(cost[COST_NAME[name]], gap[name]["gap_closed"]["mean"], "o", color=red, **MK)
    ax.plot(cost["Full CSI"], 1.0, "*", color=REFERENCE, ms=5.5, mfc="none", mew=0.6)
    ax.plot(cost["Physics PPO"], gap["physics"]["gap_closed"]["mean"], "s", color=blue, ms=4.2)
    ax.plot(cost["Rate map"], gap["rate_map"]["gap_closed"]["mean"], "o", color=PROPOSED, ms=4.6)
    note = dict(textcoords="offset points", fontsize=LEGEND_SIZE)
    ax.annotate("No training", (cost["Rate map"], gap["rate_map"]["gap_closed"]["mean"]),
                xytext=(5, -9), color=PROPOSED, ha="left", va="top", **note)
    ax.annotate("Trained", (cost["Physics PPO"], gap["physics"]["gap_closed"]["mean"]),
                xytext=(0, -6), color=blue, ha="center", va="top", **note)
    ax.annotate("Trained", (cost["DDQN"], 0.0), xytext=(0, 7), color=red, ha="center",
                va="bottom", **note)
    ax.set_xscale("log")
    ax.set_xlim(1e5, 1e12)
    ax.set_xticks([1e6, 1e8, 1e10, 1e12])
    ax.minorticks_off()
    ax.set_ylim(-0.12, 1.15)
    ax.set(xlabel="Multiply-adds per trace", ylabel="Gap closed")
    panel_label(ax, "(b)", loc="right")
    fig.legend(handles, labels, loc="outside upper center", ncol=3, columnspacing=1.0,
               handlelength=1.8)
    save(fig, "fig_tifs_benefit")


def plot_split():
    """Three parts of the loss of the rate map (Proposition 7) in six jammer regimes."""
    points = _json("learning_regimes.json")["points"]
    nominal = points[0]["jammer_power_dbm"]
    labels = [(rf"${p['jammer_power_dbm']}$" if p["jammed"] == 1 else rf"$J={p['jammed']}$")
              for p in points]
    rate_map = np.asarray([p["loss_rate_map"]["mean"] for p in points])
    stat = np.asarray([p["loss_stat_map"]["mean"] for p in points])
    causal = np.asarray([p["loss_causal_csi"]["mean"] for p in points])
    parts = (("Activity bit", causal, MUTED),
             ("Jammer-link fading", stat - causal, COLORS["tnd_blue"]),
             ("Jammer statistics", rate_map - stat, STAT_COLOR))
    fig, ax = plt.subplots(figsize=(COL_W, 1.3), constrained_layout=True)
    x = np.arange(len(points))
    base = np.zeros(len(points))
    for label, values, color in parts:
        ax.bar(x, values, 0.6, bottom=base, color=color, label=label)
        base = base + values
    ax.set_xticks(x, labels)
    ax.grid(False, axis="x")
    ax.tick_params(axis="x", which="both", length=0)
    ax.set_ylim(0, 1.3 * base.max())
    one_band = sum(p["jammed"] == 1 for p in points)
    ax.axvline(one_band - 0.5, color=MUTED, lw=0.6, ls=":")
    ax.set(xlabel=rf"Jammer power $P_{{\mathrm{{J}}}}$ (dBm) for $J=1$, and $J$ bands at ${nominal}$ dBm",
           ylabel="Loss (b/s/Hz)")
    handles, names = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], names[::-1], loc="upper left", ncol=3, columnspacing=1.0,
              handlelength=1.2)
    save(fig, "fig_tifs_split")


# ---------------------------------------------------------------- supplement

def plot_s_analysis():
    """Closed forms of Section IV against Monte Carlo at the operating point."""
    ec = _npz("fig_sum_ergodic_capacity")
    vul = _npz("fig_vulnerability")
    multi = _npz("fig_multijammer_ec")
    det = _npz("fig_imperfect_detection")
    blue = COLORS["tnd_blue"]
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_W, 1.45), constrained_layout=True)

    ax = axes[0]
    ax.plot(ec["p_dbm"], ec["unjammed_theory"], "-", color=blue, label="Unjammed")
    ax.plot(ec["p_dbm"], ec["unjammed_monte_carlo"], "o", color=blue, **MK)
    ax.plot(ec["p_dbm"], ec["jammed_theory"], "-", color=PROPOSED, label="Theorem 1")
    ax.plot(ec["p_dbm"], ec["jammed_monte_carlo"], "s", color=PROPOSED, **MK)
    ax.plot(ec["p_dbm"], ec["erasure_theory"], ":", color=MUTED, label="Erasure model")
    ax.plot([], [], "s", color=REFERENCE, label="Monte Carlo", **MK)
    ax.set(xlabel="Transmit power (dBm)", ylabel="Sum EC (b/s/Hz)")
    ax.legend(loc="upper left")
    panel_label(ax, "(a)", loc="lower right")

    ax = axes[1]
    pair, width = vul["pair"], 0.27
    xi, exposure = vul["analytical_vulnerability"], vul["exposure"]
    ax.bar(pair - width, xi, width, color=PROPOSED, label=r"$\Xi_n$, analytical")
    ax.bar(pair, vul["monte_carlo_vulnerability"], width, color=MUTED, label=r"$\Xi_n$, Monte Carlo")
    ax.bar(pair + width, exposure / max(exposure.sum(), 1e-12), width, color=COLORS["tnd_red"],
           label="Exposure share")
    ax.set(xlabel="Pair index $n$", ylabel="Probability or share")
    ax.set_xticks(pair)
    ax.grid(False, axis="x")
    ax.tick_params(axis="x", which="both", length=0)
    ax.set_ylim(0, 1.0)
    ax.legend(loc="upper center")
    panel_label(ax, "(b)", loc="right")

    ax = axes[2]
    ax.plot(multi["jammed_bands"], multi["theory"], "-", color=PROPOSED, label="Proposition 3")
    ax.plot(multi["jammed_bands"], multi["monte_carlo"], "s", color=PROPOSED, label="Monte Carlo", **MK)
    ax.plot(multi["jammed_bands"], multi["erasure_theory"], ":", color=MUTED, label="Erasure model")
    ax.set(xlabel="Jammed bands $J$", ylabel="Sum EC (b/s/Hz)")
    ax.set_xticks(multi["jammed_bands"])
    ax.legend(loc="lower left")
    _headroom(ax)
    panel_label(ax, "(c)", loc="right")

    ax = axes[3]
    ax.plot(det["probability"], det["false_alarm_rate"], "-o", color=blue, label="False alarm", **MK)
    ax.plot(det["probability"], det["miss_rate"], "-s", color=COLORS["tnd_red"], label="Miss", **MK)
    ax.plot(det["probability"], det["rejected_scalar"], "--", color=MUTED, label="Scalar factor")
    ax.set(xlabel="Detection error probability", ylabel="Sum rate (b/s/Hz)")
    ax.legend(loc="lower left")
    _headroom(ax)
    panel_label(ax, "(d)", loc="right")
    save(fig, "fig_tifs_s_analysis")


def plot_s_training():
    """(a) loss against full CSI during training, (b) held-out test, (c) coherence
    sweep, (d) loss function of every learner."""
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_W, 1.6), constrained_layout=True)
    traces = np.load(RESULTS / "policy_comparison.npz")
    full_csi = traces["oracle"].mean(axis=1)
    window = 100
    blocks = np.arange(1, full_csi.size + 1)
    reference = REFERENCE_STYLE

    ax = axes[0]
    for name, (label, color, ls) in reference.items():
        ax.plot(blocks, _smooth(full_csi - traces[name].mean(axis=1), window), color=color, ls=ls,
                lw=0.9, label=label)
    for name, style in CURVE_STYLE.items():
        greedy = np.load(CURVES / name / "rewards.npz")["rtr"].mean(axis=1)
        ax.plot(blocks, _smooth(full_csi - greedy, window), lw=0.9, label=LABEL[name], **style)
    ax.set(xlabel="Coherence block", ylabel=YLABEL_2)
    handles, labels = ax.get_legend_handles_labels()

    ax = axes[1]
    holdout = _json("holdout.json")
    refs = holdout["references"]
    for name, (_label, color, ls) in reference.items():
        ax.axhline(refs[name]["loss"]["mean"], color=color, ls=ls, lw=0.9)
    for name in ("physics", "categorical", "ddqn", "atrtr"):
        rows = holdout["learners"][name]
        x = np.asarray([row["steps"] for row in rows]) / 1e4
        mean = np.asarray([row["loss"]["mean"] for row in rows])
        ax.plot(x, mean, lw=0.9, marker=STYLE[name]["marker"], **CURVE_STYLE[name], **MK)
    ax.set_xlabel(r"Training steps ($\times 10^4$)")

    ax = axes[2]
    rows = _json("coherence", "summary.json")["lambdas"]
    x = [row["coherence_ms"] for row in rows]
    for name, (_label, color, ls) in reference.items():
        ax.plot(x, [row[f"loss_{name}"]["mean"] for row in rows], color=color, ls=ls, lw=0.9)
    for name in ("physics", "categorical", "ddqn", "atrtr"):
        ax.plot(x, [row[f"loss_{name}"]["mean"] for row in rows], lw=0.9,
                marker=STYLE[name]["marker"], **CURVE_STYLE[name], **MK)
    ax.set_xscale("log")
    ax.set_xlabel(r"Coherence time $T_{\mathrm{c}}$ (ms)")

    for ax, tag in zip(axes[:3], ("(a)", "(b)", "(c)")):
        ax.set_yscale("log")
        ax.set_ylim(0.01, 10.0)
        panel_label(ax, tag, loc="lower right")

    ax = axes[3]
    for name, style in CURVE_STYLE.items():
        losses = np.load(CURVES / name / "rewards.npz")["losses"]
        progress = 100.0 * np.arange(1, losses.size + 1) / losses.size
        ax.plot(progress, _smooth(losses, max(1, losses.size // 40)), lw=0.9, **style)
    ax.set_yscale("log")
    percent = r"\%" if plt.rcParams["text.usetex"] else "%"
    ax.set(xlabel=f"Training progress ({percent})", ylabel="Loss function")
    panel_label(ax, "(d)", loc="lower right")

    fig.legend(handles, labels, loc="outside upper center", ncol=6)
    save(fig, "fig_tifs_s_training")


def plot_s_bands_mimo():
    """(a) Loss and bounds versus the number of bands. (b) The same on every array size."""
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 1.55), constrained_layout=True,
                             gridspec_kw={"width_ratios": (1.0, 2.6)})
    ax = axes[0]
    rows = _json("regime_sweep.json")["bands"]
    x = [row["x"] for row in rows]
    for name, color, ls, marker in BOUND_SERIES:
        _band(ax, x, rows, name, color, ls=ls, marker=marker, label=BOUND_LABEL[name], **MK)
    ax.plot(x, [row["stat_gain"]["mean"] for row in rows], color=STAT_COLOR, ls="-", marker="*",
            label=STAT_LABEL, **MK)
    ax.set(xlabel="Bands $K$ for $N=4$ pairs", ylabel=YLABEL)
    ax.set_xticks(x)
    ax.set_ylim(0, 1.2 * ax.get_ylim()[1])
    panel_label(ax, "(a)", loc="left")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=5, columnspacing=1.2)

    ax = axes[1]
    rows = _json("mimo", "seed_sweep.json")
    labels = [row["label"].replace("x", r"$\times$") for row in rows]
    x = np.arange(len(rows))
    for name, color, ls, marker in BOUND_SERIES:
        mean = np.asarray([row[name]["mean"] for row in rows])
        half = np.asarray([row[name]["ci95"] for row in rows])
        ax.errorbar(x, mean, yerr=half, color=color, ls=ls, marker=marker, capsize=1.2,
                    elinewidth=0.5, capthick=0.5, **MK)
    ax.set_yscale("log")
    ax.set_xticks(x, labels)
    ax.set_xlabel(r"Transmit antennas $\times$ receive antennas")
    panel_label(ax, "(b)", loc="left")
    save(fig, "fig_tifs_s_bands_mimo")


PLOTTERS = (plot_regimes, plot_csi, plot_mimo, plot_benefit, plot_split,
            plot_s_analysis, plot_s_training, plot_s_bands_mimo)


def main():
    for plotter in PLOTTERS:
        plotter()


if __name__ == "__main__":
    main()
