"""Place every allocator on the scalar trace between the two references.

The lower reference is the realized identity allocation and the upper one is
the per-step full-CSI rate. The rate map, the identity allocation, the
statistical oracle, and causal full CSI are replayed here; the learned
allocators are read from their saved greedy passes: ``ppo_<mode>/``,
``baseline_<method>/`` (DDQN among them), and ``coherence/lam<steps>/``
(AT--RTR).

The paper seed lives in ``results/``. Every extra seed found under
``results/seeds/`` is scored the same way, and the summary reports the mean
and the 95% interval over seeds.

Writes ``results/policy_comparison.{json,npz}`` and ``figures/fig_policies.pdf``.

    python compare_policies.py
"""
from __future__ import annotations

import json

import numpy as np

from plotting import COL_W, COLORS, LABEL, save
import matplotlib.pyplot as plt

from network_topology import NetworkEnv, NetworkTopology
from paths import RESULTS, result_root
from references import (block_references, flat_prior_matches_rate_map, identity_ec,
                        mean_ci, policy_summary, statistical_references, trace_references)
from shared_config import load_config

LEARNED = {
    "physics": "ppo_physics", "embedding": "ppo_embedding", "categorical": "ppo_categorical",
    "sac": "baseline_sac", "factored": "baseline_factored", "auxddqn": "baseline_auxddqn",
    "ddqn": "baseline_ddqn",
}
ORDER = ("identity", "rate_map", "stat_map", "physics", "embedding", "categorical",
         "sac", "factored", "auxddqn", "ddqn", "atrtr")
PLOTTED = tuple(name for name in ORDER if name != "stat_map")


def load_rates(root, steps, oracle):
    """Saved traces of the learned allocators for the seed stored in ``root``."""
    rates = {}
    for name, folder in LEARNED.items():
        archive = np.load(root / folder / "rewards.npz")
        if not np.allclose(archive["exhaustive"], oracle.mean(axis=1), atol=1e-3):
            raise RuntimeError(f"{root.name}/{name}: saved full-CSI trace does not match the replay")
        rates[name] = archive["rtr"].astype(float)
    archive = np.load(root / "coherence" / f"lam{steps}" / "rewards.npz")
    if not np.allclose(archive["oracle"], oracle, atol=1e-6):
        raise RuntimeError(f"{root.name}/atrtr: saved full-CSI trace does not match the replay")
    rates["atrtr"] = archive["atrtr"].astype(float)
    return rates


def map_bounds(cfg, topo, activity):
    """Trace means of the rate map's regret and of its three bounds."""
    out = dict.fromkeys(("bound_gap", "bound_damage", "bound_inr"), 0.0)
    for block in range(activity.shape[0]):
        env = NetworkEnv(cfg, topo.h[block], topo.g[block], topo.q[block],
                         seed=0, activity_trace=activity[block])
        ref = block_references(env)
        for name in out:
            out[name] += float(activity[block].mean()) * ref[name] / activity.shape[0]
    return out


def score_seed(seed):
    cfg = load_config("paper", seed)
    root = result_root(cfg)
    topo = NetworkTopology(cfg)
    activity = np.asarray(topo.activity, dtype=bool)
    rate_map, oracle, hard, identity = trace_references(cfg, topo, activity)
    stat = statistical_references(cfg, topo, activity)
    rates = {"identity": identity, "rate_map": rate_map, "stat_map": stat["stat_map"],
             **load_rates(root, activity.shape[1], oracle)}
    diff = rates["physics"].mean(axis=1) - rate_map.mean(axis=1)
    return {
        "seed": int(cfg["seed"]),
        "oracle_mean": float(oracle.mean()),
        "causal_csi_mean": float(stat["causal_csi"].mean()),
        "oracle_mean_on": float(oracle[activity].mean()),
        "oracle_mean_off": float(oracle[~activity].mean()),
        "ec_mean": float(identity_ec(topo).mean()),
        "active_fraction": float(activity.mean()),
        "n_hard_blocks": int(hard.sum()),
        "flat_prior_matches_rate_map": flat_prior_matches_rate_map(cfg, topo, activity),
        "map_bounds": map_bounds(cfg, topo, activity),
        "policies": {name: policy_summary(rates[name], oracle, identity, hard, activity) for name in ORDER},
        "physics_minus_map_per_block": [float(x) for x in diff],
    }, {"activity": activity, "oracle": oracle, "causal_csi": stat["causal_csi"], "hard": hard, **rates}


def available_seeds():
    paper = load_config("paper")["seed"]
    extra = sorted(int(path.name[4:]) for path in (RESULTS / "seeds").glob("seed*")
                   if (path / "baseline_ddqn").is_dir()) if (RESULTS / "seeds").is_dir() else []
    return [paper] + [seed for seed in extra if seed != paper]


def plot(summary):
    """Mean regret against per-step full CSI, by jammer state, over the seeds."""
    across = summary["across_seeds"]
    labels = [LABEL[name] for name in PLOTTED]
    x = np.arange(len(PLOTTED))
    width = 0.38
    fig, ax = plt.subplots(figsize=(COL_W, 1.65), constrained_layout=True)
    for offset, key, color, label in ((-width / 2, "regret_off", COLORS["tnd_blue"], "Jammer off"),
                                      (width / 2, "regret_on", COLORS["tnd_red"], "Jammer on")):
        ax.bar(x + offset, [across[name][key]["mean"] for name in PLOTTED],
               yerr=[across[name][key]["ci95"] for name in PLOTTED], width=width, color=color,
               label=label, capsize=1.2, error_kw=dict(lw=0.5, capthick=0.5))
    ax.set_xticks(x, labels, rotation=35, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", which="both", length=0)
    ax.grid(False, axis="x")
    ax.set_ylabel("Below full CSI (b/s/Hz)")
    ax.set_ylim(0, 1.22 * ax.get_ylim()[1])
    ax.legend(loc="upper left", ncol=2)
    save(fig, "fig_policies")


def main():
    seeds = available_seeds()
    rows, paper_traces = [], None
    for seed in seeds:
        row, traces = score_seed(seed)
        rows.append(row)
        if paper_traces is None:
            paper_traces = traces
    across = {}
    for name in ORDER:
        across[name] = {}
        for key in ("rate", "gap_closed", "regret", "regret_on", "regret_off", "agreement"):
            mean, half = mean_ci([row["policies"][name][key] for row in rows])
            across[name][key] = {"mean": mean, "ci95": half}
    for key in ("oracle_mean", "causal_csi_mean", "ec_mean"):
        mean, half = mean_ci([row[key] for row in rows])
        across[key.replace("_mean", "")] = {"mean": mean, "ci95": half}
    for key in ("bound_gap", "bound_damage", "bound_inr"):
        mean, half = mean_ci([row["map_bounds"][key] for row in rows])
        across[key] = {"mean": mean, "ci95": half}
    diff = np.concatenate([row["physics_minus_map_per_block"] for row in rows])
    summary = {
        "seeds": seeds,
        "paper_seed": rows[0],
        "across_seeds": across,
        # Physics PPO starts at the rate map: paired per-block difference, all seeds.
        "physics_minus_rate_map": {
            "mean": float(diff.mean()),
            "ci95": mean_ci(diff)[1],
            "blocks_above": int((diff > 1e-9).sum()),
            "blocks_below": int((diff < -1e-9).sum()),
            "blocks": int(diff.size),
        },
        "per_seed": rows[1:],
    }
    (RESULTS / "policy_comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez(RESULTS / "policy_comparison.npz", **paper_traces)
    plot(summary)
    print(f"seeds {seeds}; full CSI {across['oracle']['mean']:.3f}±{across['oracle']['ci95']:.3f}", flush=True)
    for name in ORDER:
        row, paper = across[name], rows[0]["policies"][name]
        print(f"{name:12s} paper seed {paper['rate']:.3f} (gap {paper['gap_closed']:+.3f})  "
              f"seeds {row['rate']['mean']:.3f}±{row['rate']['ci95']:.3f}  "
              f"gap {row['gap_closed']['mean']:+.3f}±{row['gap_closed']['ci95']:.3f}  "
              f"regret on/off {row['regret_on']['mean']:.3f}/{row['regret_off']['mean']:.3f}", flush=True)
    print("physics - map:", summary["physics_minus_rate_map"], flush=True)


if __name__ == "__main__":
    main()
