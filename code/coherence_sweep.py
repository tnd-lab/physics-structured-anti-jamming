"""Fading coherence sweep at a fixed geometry time scale.

An epoch of 1 s holds 500 decision steps of 2 ms. The fading coherence
block holds Λ steps (T_c = 2Λ ms), so an epoch holds 500/Λ independent
fading blocks; positions and shadowing change once per epoch. Every Λ uses
the same 20 epochs of geometry and the same on/off chain of 10,000 steps.
Λ = 10 (T_c = 20 ms) is the paper profile and Λ = 500 is the
single-time-scale model with one fading draw per epoch.

Policies, scored on the same trace:

  rate map       argmax of the unjammed sum rate, no learning
  stat_map       statistical oracle: knows the jammer-link statistics
  causal_csi     knows the realized jammer links, not the on/off bit
  physics        PPO with the SINR action map; frozen greedy pass
  categorical    PPO on the 120 allocations; frozen greedy pass
  ddqn           manuscript Double DQN kept across blocks; frozen greedy pass
  atrtr          manuscript AT--RTR; the greedy real-time pass

    python coherence_sweep.py                          # paper seed, every Λ
    python coherence_sweep.py --lambdas 25 --seed 14   # one point of one seed
    python coherence_sweep.py --collect                # table and figure over seeds
    python coherence_sweep.py --lambdas 5 --epochs 1 --device cpu
"""
from __future__ import annotations

import argparse
import copy
import json

import numpy as np

import plotting  # noqa: F401  (selects the Agg backend)
import matplotlib.pyplot as plt

from baseline_auxddqn import build_plain
from baseline_loop import run_method
from manuscript_agents import run_at_rtr
from network_topology import NetworkTopology
from paths import RESULTS, device_name, result_root
from plotting import COL_W, COLOR, LABEL, MK, MUTED, REFERENCE, STYLE, save
from ppo import PPOConfig, run as run_ppo
from references import identity_ec, mean_ci, statistical_references, trace_references
from shared_config import load_config


LAMBDAS = (5, 10, 25, 50, 100, 500)
LEARNERS = ("physics", "categorical", "ddqn", "atrtr")
ORDER = ("rate_map", "stat_map", "physics", "categorical", "ddqn", "atrtr")
REFERENCES = ("identity", "rate_map", "stat_map", "causal_csi", "oracle")


def slots_per_epoch(cfg):
    mob = cfg["mobility"]
    return int(mob["steps_per_block"]) * int(mob.get("blocks_per_epoch", 1))


def lambda_config(cfg, lam, epochs=None):
    """Profile with Λ steps per fading block and the same epochs of geometry."""
    lam = int(lam)
    slots = slots_per_epoch(cfg)
    if slots % lam:
        raise ValueError(f"Λ = {lam} does not divide the {slots} steps of an epoch")
    out = copy.deepcopy(cfg)
    epochs = int(cfg["mobility"]["num_blocks"]) // int(cfg["mobility"].get("blocks_per_epoch", 1)) \
        if epochs is None else int(epochs)
    out["mobility"].update(steps_per_block=lam, blocks_per_epoch=slots // lam,
                           num_blocks=epochs * (slots // lam))
    return out


def references(cfg, topo, activity):
    rate_map, oracle, hard, identity = trace_references(cfg, topo, activity)
    stat = statistical_references(cfg, topo, activity)
    return {"identity": identity, "rate_map": rate_map, "oracle": oracle,
            "stat_map": stat["stat_map"], "causal_csi": stat["causal_csi"],
            "hard": hard, "ec": identity_ec(topo, activity.shape[0])}


def _reuse(path, oracle):
    """Saved greedy trace of a nominal run, if it is this trace."""
    if not path.is_file():
        return None
    archive = np.load(path)
    if archive["rtr"].shape != oracle.shape:
        return None
    if not np.allclose(archive["exhaustive"], oracle.mean(axis=1), atol=1e-3):
        return None
    print(f"[coherence] reuse {path}", flush=True)
    return archive["rtr"].astype(np.float64)


def run_point(cfg, lam, device, root, learners=LEARNERS, epochs=None):
    """Train and score every learner at one Λ for the seed of ``cfg``."""
    cfg_lam = lambda_config(cfg, lam, epochs)
    topo = NetworkTopology(cfg_lam)
    activity = np.asarray(topo.activity, dtype=bool)
    print(f"[coherence] seed={cfg['seed']} lambda={lam} blocks={activity.shape[0]} "
          f"device={device}", flush=True)
    refs = references(cfg_lam, topo, activity)
    nominal = (lam == int(cfg["mobility"]["steps_per_block"]) and epochs is None)
    out = root / "coherence" / f"lam{lam}"
    out.mkdir(parents=True, exist_ok=True)
    rates = {name: refs[name] for name in REFERENCES}
    for mode in ("physics", "categorical"):
        if mode not in learners:
            continue
        saved = _reuse(root / f"ppo_{mode}" / "rewards.npz", refs["oracle"]) if nominal else None
        if saved is None:
            folder = out / f"ppo_{mode}"
            run_ppo(cfg_lam, mode, PPOConfig(), device=device, out_dir=folder)
            saved = np.load(folder / "rewards.npz")["rtr"].astype(np.float64)
        rates[mode] = saved
    if "ddqn" in learners:
        saved = _reuse(root / "baseline_ddqn" / "rewards.npz", refs["oracle"]) if nominal else None
        if saved is None:
            folder = out / "baseline_ddqn"
            run_method(cfg_lam, "ddqn", build_plain, lambda agent: agent.extra_metrics(),
                       device=device, out_dir=folder)
            saved = np.load(folder / "rewards.npz")["rtr"].astype(np.float64)
        rates["ddqn"] = saved
    record = {
        "lambda": int(lam),
        "coherence_ms": float(lam) * float(cfg["mobility"].get("slot_ms", 2.0)),
        "seed": int(cfg["seed"]),
        "blocks": int(activity.shape[0]),
        "ec_mean": float(refs["ec"].mean()),
        "hard_fraction": float(refs["hard"].mean()),
    }
    if "atrtr" in learners:
        atrtr, _actions, updates = run_at_rtr(cfg_lam, topo, activity, device)
        rates["atrtr"] = atrtr
        record["atrtr_updates"] = int(np.sum(updates))
    for name, trace in rates.items():
        record[name] = float(trace.mean())
    np.savez(out / "rewards.npz", activity=activity, hard=refs["hard"], ec=refs["ec"],
             **{name: trace for name, trace in rates.items()})
    (out / "summary.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"[coherence] seed={cfg['seed']} lambda={lam}  "
          + "  ".join(f"{name} {record[name]:.3f}" for name in rates), flush=True)
    return record


def refresh_point(cfg, lam, root, epochs=None):
    """Recompute the learning-free references of a saved point; keep the learners' traces."""
    cfg_lam = lambda_config(cfg, lam, epochs)
    topo = NetworkTopology(cfg_lam)
    activity = np.asarray(topo.activity, dtype=bool)
    out = root / "coherence" / f"lam{lam}"
    archive = dict(np.load(out / "rewards.npz"))
    if not np.array_equal(archive["activity"], activity):
        raise RuntimeError(f"{out}: saved activity is not this trace")
    refs = references(cfg_lam, topo, activity)
    record = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    for name in REFERENCES:
        archive[name] = refs[name]
        record[name] = float(refs[name].mean())
    np.savez(out / "rewards.npz", **archive)
    (out / "summary.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"[coherence] refreshed seed={cfg['seed']} lambda={lam}  "
          + "  ".join(f"{name} {record[name]:.3f}" for name in REFERENCES), flush=True)
    return record


def collect(base, lambdas):
    """Mean and 95% interval over every seed that has the point."""
    paper = int(base["seed"])
    roots = [RESULTS] + sorted((RESULTS / "seeds").glob("seed*")) if (RESULTS / "seeds").is_dir() else [RESULTS]
    rows = []
    for lam in lambdas:
        records = []
        for root in roots:
            path = root / "coherence" / f"lam{lam}" / "summary.json"
            if path.is_file():
                records.append(json.loads(path.read_text(encoding="utf-8")))
        if not records:
            continue
        row = {"lambda": int(lam), "coherence_ms": records[0]["coherence_ms"],
               "seeds": [r["seed"] for r in records]}
        for name in REFERENCES + LEARNERS:
            values = [r[name] for r in records if name in r]
            if len(values) == len(records):
                mean, half = mean_ci(values)
                row[name] = {"mean": mean, "ci95": half}
        # Loss against per-step full CSI, paired by seed.
        for name in ORDER + ("identity", "causal_csi"):
            if name in row:
                mean, half = mean_ci([r["oracle"] - r[name] for r in records])
                row[f"loss_{name}"] = {"mean": mean, "ci95": half}
        rows.append(row)
    summary = {"paper_seed": paper, "lambdas": rows}
    dest = RESULTS / "coherence" / "summary.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[coherence] wrote {dest}", flush=True)
    for row in rows:
        print(f"[coherence] T_c={row['coherence_ms']:g} ms seeds={len(row['seeds'])}  "
              + "  ".join(f"{name} {row[name]['mean']:.3f}" for name in REFERENCES + LEARNERS if name in row),
              flush=True)
    return summary


def plot(summary):
    """Sum-rate loss against per-step full CSI versus the coherence time."""
    rows = summary["lambdas"]
    x = [row["coherence_ms"] for row in rows]
    fig, ax = plt.subplots(figsize=(COL_W, 2.3), constrained_layout=True)
    series = [("causal_csi", "Causal full CSI", REFERENCE, dict(ls="--", marker=None))]
    for name in ("rate_map", "physics", "categorical", "ddqn", "atrtr"):
        series.append((name, LABEL[name], COLOR[name], STYLE[name]))
    series.append(("identity", "Identity allocation", MUTED, dict(ls=":", marker=None)))
    for name, label, color, style in series:
        key = f"loss_{name}"
        if not all(key in row for row in rows):
            continue
        mean = np.asarray([row[key]["mean"] for row in rows])
        half = np.asarray([row[key]["ci95"] for row in rows])
        marker = {**MK, "ms": 5.6} if name == "rate_map" else MK
        ax.plot(x, mean, color=color, label=label, **style, **(marker if style.get("marker") else {}))
        ax.fill_between(x, mean - half, mean + half, color=color, alpha=0.12, lw=0)
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:g}" for v in x])
    ax.minorticks_off()
    ax.set_yscale("log")
    ax.set_xlabel(r"Fading coherence time $T_{\mathrm{c}}$ (ms)")
    ax.set_ylabel("Below full CSI (b/s/Hz)")
    fig.legend(loc="outside upper center", ncol=2)
    ax.set_ylim(0.01, 10.0)
    save(fig, "fig_coherence")


def main():
    parser = argparse.ArgumentParser(description="Fading coherence sweep")
    parser.add_argument("--config", default="paper")
    parser.add_argument("--lambdas", default=",".join(str(x) for x in LAMBDAS))
    parser.add_argument("--learners", default=",".join(LEARNERS))
    parser.add_argument("--epochs", type=int, default=None, help="fewer epochs, for a quick test")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--collect", action="store_true", help="summarize the saved points and plot")
    parser.add_argument("--refresh-references", action="store_true",
                        help="recompute the references of saved points without retraining")
    args = parser.parse_args()
    lambdas = tuple(int(piece) for piece in args.lambdas.split(",") if piece)
    cfg = load_config(args.config, args.seed)
    if args.collect:
        plot(collect(cfg, lambdas))
        return
    if args.refresh_references:
        for lam in lambdas:
            refresh_point(cfg, lam, result_root(cfg), args.epochs)
        return
    learners = tuple(piece for piece in args.learners.split(",") if piece)
    for lam in lambdas:
        run_point(cfg, lam, device_name(args.device), result_root(cfg), learners, args.epochs)


if __name__ == "__main__":
    main()
