"""Where the legitimate-rate map stops being enough.

Learning-free sweep of four regimes on the scalar model, averaged over
independent seeds of the trajectories, the fading, the shadowing, and the
jammer activity (the paper seed replays the stored trajectories, every other
seed draws its own):

  jammer power   P_J from 0 to 60 dBm
  jammed bands   the jammer attacks its J best-heard pairs, J = 1..N
  spare bands    K = N..N+4 bands for N pairs
  CSI error      the Hub sees h + e, e ~ CN(0, NMSE E|h|^2), and maps that

Each point reports the realized identity allocation, the rate map, and the
per-step full-CSI benchmark, together with the map's regret and its bounds

    regret  <=  B (D(a_map) - min_a D(a))  <=  B D(a_map)  <=  B sum log2(1+INR),

and the gain of the statistical oracle over the map, which is the part of
the regret that knowing the jammer-link statistics recovers.

Writes ``results/regime_sweep.json`` and ``figures/fig_regime_sweep.pdf``.

    python regime_sweep.py
    python regime_sweep.py --seeds 4 --workers 1
"""
from __future__ import annotations

import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from plotting import BOUND_SERIES, COLORS, MK, PROPOSED, TEXT_W, panel_label, save
import matplotlib.pyplot as plt

from network_topology import NetworkEnv, NetworkTopology
from paths import RESULTS
from physics import unjammed_rates
from references import block_references, block_table, mean_ci, statistical_references
from shared_config import load_config

QUANTITIES = ("identity", "rate_map", "oracle", "stat_map", "causal_csi", "regret", "stat_gain",
              "bound_gap", "bound_damage", "bound_inr", "gap_closed", "hard_fraction")
NMSE_DB = (-30, -20, -15, -10, -5, 0)


def evaluate(cfg):
    """Trace means of the references and the regret bounds for one seed."""
    topo = NetworkTopology(cfg)
    activity = np.asarray(topo.activity, dtype=bool)
    sums = dict.fromkeys(("identity", "rate_map", "oracle", "bound_gap", "bound_damage", "bound_inr"), 0.0)
    hard = 0
    for block in range(activity.shape[0]):
        env = NetworkEnv(cfg, topo.h[block], topo.g[block], topo.q[block],
                         seed=0, activity_trace=activity[block])
        ref = block_references(env)
        on = float(activity[block].mean())
        for name in ("identity", "rate_map", "oracle"):
            key = "map" if name == "rate_map" else name
            sums[name] += on * ref[f"{key}_on"] + (1.0 - on) * ref[f"{key}_off"]
        for name in ("bound_gap", "bound_damage", "bound_inr"):
            sums[name] += on * ref[name]
        hard += ref["hard"]
    out = {name: value / activity.shape[0] for name, value in sums.items()}
    stat = statistical_references(cfg, topo, activity)
    out["stat_map"] = float(stat["stat_map"].mean())
    out["causal_csi"] = float(stat["causal_csi"].mean())
    out["regret"] = out["oracle"] - out["rate_map"]
    out["stat_gain"] = out["stat_map"] - out["rate_map"]
    out["gap_closed"] = (out["rate_map"] - out["identity"]) / (out["oracle"] - out["identity"])
    out["hard_fraction"] = hard / activity.shape[0]
    return out


def evaluate_csi(cfg, nmse_db=NMSE_DB):
    """Regret of the map built from estimated legitimate CSI, per NMSE."""
    topo = NetworkTopology(cfg)
    activity = np.asarray(topo.activity, dtype=bool)
    rng = np.random.default_rng(int(cfg["seed"]) + 11000)
    pairs = np.arange(topo.n)
    nmse = 10.0 ** (np.asarray(nmse_db, dtype=float) / 10.0)
    realized = np.zeros(len(nmse))
    perfect = oracle = 0.0
    for block in range(activity.shape[0]):
        env = NetworkEnv(cfg, topo.h[block], topo.g[block], topo.q[block],
                         seed=0, activity_trace=activity[block])
        unjammed, damage, _bound = block_table(env)
        on = float(activity[block].mean())
        rate = unjammed - on * damage                       # block mean of every allocation
        perfect += rate[int(np.argmax(unjammed))]
        oracle += on * float((unjammed - damage).max()) + (1.0 - on) * float(unjammed.max())
        mean_gain = (topo.avg_snr(block)[0] / topo.rho)[:, None] * np.ones((1, topo.k))
        phase = np.exp(2j * np.pi * rng.random((topo.n, topo.k)))
        unit = (rng.standard_normal((topo.n, topo.k)) + 1j * rng.standard_normal((topo.n, topo.k))) / np.sqrt(2.0)
        for index, value in enumerate(nmse):
            estimate = np.abs(topo.h[block] * phase + np.sqrt(value * mean_gain) * unit)
            seen = unjammed_rates(estimate, topo.rho)[pairs, topo.actions].sum(axis=1)
            realized[index] += rate[int(np.argmax(seen))]
    blocks = activity.shape[0]
    return {"oracle": oracle / blocks, "rate_map": perfect / blocks,
            "estimated": (realized / blocks).tolist()}


def _one(args):
    cfg, kind = args
    return evaluate_csi(cfg) if kind == "csi" else evaluate(cfg)


def _configs(base, seeds, jammer_power=None, jammed=None, bands=None):
    out = []
    for seed in seeds:
        cfg = copy.deepcopy(base)
        cfg["seed"] = int(seed)
        if jammer_power is not None:
            cfg["network"]["jammer_power_dbm"] = float(jammer_power)
        if jammed is not None:
            cfg["network"]["jammed_bands"] = int(jammed)
        if bands is not None:
            cfg["network"]["num_bands"] = int(bands)
        out.append(cfg)
    return out


def summarize(rows):
    point = {}
    for name in QUANTITIES:
        mean, half = mean_ci([row[name] for row in rows])
        point[name] = {"mean": mean, "ci95": half}
    # The bounds hold seed by seed, not only on average.
    point["bounds_hold"] = bool(all(
        row["regret"] <= row["bound_gap"] + 1e-9 <= row["bound_damage"] + 2e-9 <= row["bound_inr"] + 3e-9
        for row in rows))
    return point


def run(n_seeds, workers):
    base = load_config("paper")
    seeds = [base["seed"] + index for index in range(n_seeds)]
    n = base["network"]["num_pairs"]
    summary = {
        "seeds": seeds,
        "nominal": {"jammer_power_dbm": base["network"]["jammer_power_dbm"], "jammed": 1,
                    "bands": base["network"]["num_bands"]},
        "jammer_power": [], "jammed_bands": [], "bands": [], "csi_error": [],
    }
    plan = [("jammer_power", power, dict(jammer_power=power)) for power in (0, 10, 20, 30, 40, 50, 60)]
    plan += [("jammed_bands", jammed, dict(jammed=jammed)) for jammed in range(1, n + 1)]
    plan += [("bands", bands, dict(bands=bands)) for bands in range(n, n + 5)]
    with ProcessPoolExecutor(max_workers=max(1, int(workers))) as pool:
        for key, x, kwargs in plan:
            rows = list(pool.map(_one, [(cfg, "trace") for cfg in _configs(base, seeds, **kwargs)]))
            summary[key].append({"x": x, **summarize(rows)})
            print(f"[regime] {key}={x} done", flush=True)
        rows = list(pool.map(_one, [(cfg, "csi") for cfg in _configs(base, seeds)]))
    for index, nmse in enumerate(NMSE_DB):
        regret = [row["oracle"] - row["estimated"][index] for row in rows]
        extra = [row["rate_map"] - row["estimated"][index] for row in rows]
        mean, half = mean_ci(regret)
        mean_extra, half_extra = mean_ci(extra)
        summary["csi_error"].append({"x": nmse, "regret": {"mean": mean, "ci95": half},
                                     "estimation_loss": {"mean": mean_extra, "ci95": half_extra}})
    mean, half = mean_ci([row["oracle"] - row["rate_map"] for row in rows])
    summary["csi_error_perfect"] = {"mean": mean, "ci95": half}
    print("[regime] csi error done", flush=True)
    return summary


BOUND_LABEL = {
    "bound_inr": r"Bound: $\pi_{\mathrm{on}}\log_2(1+\mathrm{INR})$",
    "bound_damage": "Bound: damage on the map",
    "bound_gap": "Bound: damage spread",
    "regret": "Sum-rate loss of the rate map",
}
STAT_COLOR = COLORS["tnd_orange"]


def plot(summary):
    panels = (
        ("jammer_power", r"Jammer power $P_{\mathrm{J}}$ (dBm)"),
        ("jammed_bands", "Jammed bands $J$"),
        ("bands", "Bands $K$ for $N=4$ pairs"),
    )
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_W, 1.8), constrained_layout=True)
    for ax, (key, xlabel), tag in zip(axes, panels, ("(a)", "(b)", "(c)")):
        rows = summary[key]
        x = [row["x"] for row in rows]
        for name, color, ls, marker in BOUND_SERIES:
            mean = np.asarray([row[name]["mean"] for row in rows])
            half = np.asarray([row[name]["ci95"] for row in rows])
            ax.plot(x, mean, color=color, ls=ls, marker=marker, label=BOUND_LABEL[name], **MK)
            ax.fill_between(x, mean - half, mean + half, color=color, alpha=0.15, lw=0)
        gain = np.asarray([row["stat_gain"]["mean"] for row in rows])
        ax.plot(x, gain, color=STAT_COLOR, ls="-", marker="*", label="Gain of statistical CSI", **MK)
        ax.set_xlabel(xlabel)
        ax.set_xticks(x)
        panel_label(ax, tag, loc="left" if key == "jammed_bands" else "right")
    axes[0].set_ylabel("Below full CSI (b/s/Hz)")
    handles, labels = axes[0].get_legend_handles_labels()
    ax = axes[3]
    rows = summary["csi_error"]
    x = [row["x"] for row in rows]
    for key, color, ls, marker, label in (
            ("regret", PROPOSED, "-", "o", "Rate map, estimated CSI"),
            ("estimation_loss", COLORS["tnd_blue"], "-.", "^", "Loss to estimation")):
        mean = np.asarray([row[key]["mean"] for row in rows])
        half = np.asarray([row[key]["ci95"] for row in rows])
        ax.plot(x, mean, color=color, ls=ls, marker=marker, label=label, **MK)
        ax.fill_between(x, mean - half, mean + half, color=color, alpha=0.15, lw=0)
    ax.axhline(summary["csi_error_perfect"]["mean"], color=PROPOSED, ls=":", lw=0.9,
               label="Rate map, perfect CSI")
    more, names = ax.get_legend_handles_labels()
    handles, labels = handles + more[2:] + more[:1], labels + names[2:] + names[:1]
    handles.append(more[1])
    labels.append(names[1])
    fig.legend(handles, labels, loc="outside upper center", ncol=4)
    axes[2].set_ylim(0, 1.18 * axes[2].get_ylim()[1])
    ax.set_xlabel("CSI estimation NMSE (dB)")
    ax.set_xticks(x)
    panel_label(ax, "(d)", loc="left")
    save(fig, "fig_regime_sweep")


def main():
    parser = argparse.ArgumentParser(description="Learning-free regime sweep")
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    summary = run(args.seeds, args.workers)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "regime_sweep.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(summary)
    for key in ("jammer_power", "jammed_bands", "bands"):
        for row in summary[key]:
            print(f"[regime] {key} x={row['x']}: identity {row['identity']['mean']:.3f}  "
                  f"map {row['rate_map']['mean']:.3f}  stat {row['stat_map']['mean']:.3f}  "
                  f"causal {row['causal_csi']['mean']:.3f}  full CSI {row['oracle']['mean']:.3f}  "
                  f"regret {row['regret']['mean']:.3f}±{row['regret']['ci95']:.3f}  "
                  f"stat gain {row['stat_gain']['mean']:.4f}  "
                  f"bounds {row['bound_gap']['mean']:.3f} / {row['bound_damage']['mean']:.3f} / "
                  f"{row['bound_inr']['mean']:.3f}  gap closed {row['gap_closed']['mean']:.3f}  "
                  f"hold {row['bounds_hold']}", flush=True)
    for row in summary["csi_error"]:
        print(f"[regime] NMSE {row['x']} dB: regret {row['regret']['mean']:.3f}±{row['regret']['ci95']:.3f}  "
              f"estimation loss {row['estimation_loss']['mean']:.3f}", flush=True)
    print(f"[regime] perfect-CSI regret {summary['csi_error_perfect']['mean']:.3f}", flush=True)


if __name__ == "__main__":
    main()
