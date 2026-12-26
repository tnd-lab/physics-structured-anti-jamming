"""Learning in the strong and multi-band jamming regimes.

The regime sweep shows that the rate map's regret grows with the jammer
power and with the number of jammed bands. This stage asks how much of that
regret a learner recovers. At each point it trains the physics PPO and the
categorical PPO on the paper profile with that jammer and scores them,
on the same trace, against

  rate map            no learning
  statistical oracle  the best allocation given the jammer-link statistics
  causal full CSI     the realized jammer links, not the on/off bit
  per-step full CSI   the realized jammer links and the on/off bit

Points: P_J in {30, 40, 50, 60} dBm with J = 1, and J in {2, 3} at 30 dBm.
The nominal point (30 dBm, J = 1) reuses the paper-profile runs.

    python learning_regimes.py --point 60,1 --seed 14       # one point, one seed
    python learning_regimes.py --point 30,2 --learners physics   # retrain one learner
    python learning_regimes.py --collect                    # table over seeds

A learner left out of ``--learners`` is not retrained; its saved run is reused.
"""
from __future__ import annotations

import argparse
import copy
import json

import numpy as np

from network_topology import NetworkTopology
from paths import RESULTS, device_name, result_root
from ppo import PPOConfig, run as run_ppo
from references import mean_ci, statistical_references, trace_references
from shared_config import load_config

POINTS = ((30, 1), (40, 1), (50, 1), (60, 1), (30, 2), (30, 3))
LEARNERS = ("physics", "categorical")
REFERENCES = ("identity", "rate_map", "stat_map", "causal_csi", "oracle")


def point_config(cfg, power, jammed):
    out = copy.deepcopy(cfg)
    out["network"]["jammer_power_dbm"] = float(power)
    out["network"]["jammed_bands"] = int(jammed)
    return out


def point_name(power, jammed):
    return f"pj{int(power)}_j{int(jammed)}"


def is_nominal(cfg, power, jammed):
    net = cfg["network"]
    return float(power) == float(net["jammer_power_dbm"]) and int(jammed) == int(net.get("jammed_bands", 1))


def run_point(cfg, power, jammed, device, root, learners=LEARNERS):
    cfg_point = point_config(cfg, power, jammed)
    topo = NetworkTopology(cfg_point)
    activity = np.asarray(topo.activity, dtype=bool)
    rate_map, oracle, hard, identity = trace_references(cfg_point, topo, activity)
    stat = statistical_references(cfg_point, topo, activity)
    rates = {"identity": identity, "rate_map": rate_map, "oracle": oracle, **stat}
    out = root / "regimes" / point_name(power, jammed)
    for mode in LEARNERS:
        folder = (root / f"ppo_{mode}") if is_nominal(cfg, power, jammed) else (out / f"ppo_{mode}")
        if mode in learners and not is_nominal(cfg, power, jammed):
            run_ppo(cfg_point, mode, PPOConfig(), device=device, out_dir=folder)
        archive = np.load(folder / "rewards.npz")
        if not np.allclose(archive["exhaustive"], oracle.mean(axis=1), atol=1e-3):
            raise RuntimeError(f"{folder}: saved full-CSI trace does not match this point")
        rates[mode] = archive["rtr"].astype(np.float64)
    record = {"jammer_power_dbm": float(power), "jammed": int(jammed), "seed": int(cfg["seed"]),
              "hard_fraction": float(hard.mean()),
              **{name: float(trace.mean()) for name, trace in rates.items()}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"[regimes] seed={cfg['seed']} P_J={power} J={jammed}  "
          + "  ".join(f"{name} {record[name]:.3f}" for name in rates), flush=True)
    return record


def collect():
    roots = [RESULTS] + (sorted((RESULTS / "seeds").glob("seed*")) if (RESULTS / "seeds").is_dir() else [])
    rows = []
    for power, jammed in POINTS:
        records = [json.loads(path.read_text(encoding="utf-8"))
                   for path in (root / "regimes" / point_name(power, jammed) / "summary.json" for root in roots)
                   if path.is_file()]
        if not records:
            continue
        row = {"jammer_power_dbm": power, "jammed": jammed, "seeds": [r["seed"] for r in records]}
        for name in REFERENCES + LEARNERS:
            mean, half = mean_ci([r[name] for r in records])
            row[name] = {"mean": mean, "ci95": half}
            mean, half = mean_ci([r["oracle"] - r[name] for r in records])
            row[f"loss_{name}"] = {"mean": mean, "ci95": half}
        # Share of the map's regret recovered, on the seed means.
        regret = row["loss_rate_map"]["mean"]
        for name in ("stat_map", "physics", "categorical", "causal_csi"):
            row[f"recovered_{name}"] = (regret - row[f"loss_{name}"]["mean"]) / regret if regret > 0 else float("nan")
        rows.append(row)
    summary = {"points": rows}
    dest = RESULTS / "learning_regimes.json"
    dest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for row in rows:
        print(f"[regimes] P_J={row['jammer_power_dbm']} J={row['jammed']} seeds={len(row['seeds'])}  "
              + "  ".join(f"{name} {row[name]['mean']:.3f}" for name in REFERENCES + LEARNERS)
              + f"  recovered: stat {row['recovered_stat_map']:.3f} physics {row['recovered_physics']:.3f}"
              + f" causal {row['recovered_causal_csi']:.3f}", flush=True)
    print(f"[regimes] wrote {dest}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Learning in the strong and multi-band regimes")
    parser.add_argument("--config", default="paper")
    parser.add_argument("--point", default=None, help="P_J,J; default every point")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--learners", default=",".join(LEARNERS),
                        help="learners to retrain, comma-separated; the others are reloaded")
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        collect()
        return
    cfg = load_config(args.config, args.seed)
    points = POINTS if args.point is None else (tuple(int(x) for x in args.point.split(",")),)
    for power, jammed in points:
        run_point(cfg, power, jammed, device_name(args.device), result_root(cfg),
                  tuple(args.learners.split(",")))


if __name__ == "__main__":
    main()
