"""Training curves of the learners on the paper seed (supplement).

    python training_curves.py --learner physics   # one logging run
    python training_curves.py --check             # compare the runs with the stored results

A logging run repeats the paper-seed training of one learner with the same
seed and settings as the main pipeline and also stores the loss of every
update. The runs go to ``results/training_curves/<learner>/`` and leave the
stored results of the manuscript untouched. ``--check`` reports how closely
the greedy rewards of each run reproduce the stored ones.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from baseline_loop import run_method
from manuscript_agents import run_at_rtr
from network_topology import NetworkTopology
from paths import RESULTS, device_name
from ppo import PPOConfig, run as run_ppo
from shared_config import load_config
from train_baselines import METHODS

ROOT = RESULTS / "training_curves"
PPO_MODES = ("physics", "embedding", "categorical")
LEARNERS = (*PPO_MODES, "sac", "factored", "auxddqn", "ddqn", "atrtr")


def stored_rewards(cfg, learner):
    """Greedy rewards (blocks, steps) that the manuscript cites for ``learner``."""
    if learner == "atrtr":
        steps = int(cfg["mobility"]["steps_per_block"])
        return np.load(RESULTS / "coherence" / f"lam{steps}" / "rewards.npz")["atrtr"]
    folder = f"ppo_{learner}" if learner in PPO_MODES else f"baseline_{learner}"
    return np.load(RESULTS / folder / "rewards.npz")["rtr"]


def train(learner, device):
    cfg = load_config("paper")
    out = ROOT / learner
    if learner in PPO_MODES:
        run_ppo(cfg, learner, PPOConfig(), device=device, out_dir=out)
    elif learner == "atrtr":
        topo = NetworkTopology(cfg)
        activity = np.asarray(topo.activity, dtype=bool)
        losses = []
        rewards, _actions, _updates = run_at_rtr(cfg, topo, activity, device, losses=losses)
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "rewards.npz", rtr=rewards.astype(np.float32),
                 losses=np.asarray(losses, dtype=np.float32))
    else:
        builder, meta = METHODS[learner]
        run_method(cfg, learner, builder,
                   lambda agent, meta=meta: {**meta, **agent.extra_metrics()},
                   device=device, out_dir=out)
    print(f"[curves] {learner}: wrote {out / 'rewards.npz'}", flush=True)


def check():
    """Mean greedy reward of each logging run against the stored run."""
    cfg = load_config("paper")
    report = {}
    for learner in LEARNERS:
        path = ROOT / learner / "rewards.npz"
        if not path.exists():
            continue
        archive = np.load(path)
        new = archive["rtr"].astype(float)
        old = stored_rewards(cfg, learner).astype(float)
        report[learner] = {
            "stored_mean": float(old.mean()),
            "rerun_mean": float(new.mean()),
            "max_abs_difference": float(np.abs(new - old).max()),
            "updates": int(archive["losses"].size),
        }
        print(f"[curves] {learner:12s} stored {old.mean():.4f}  rerun {new.mean():.4f}  "
              f"max |diff| {np.abs(new - old).max():.2e}  updates {archive['losses'].size}",
              flush=True)
    (ROOT / "check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Training curves on the paper seed")
    parser.add_argument("--learner", choices=LEARNERS, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.learner:
        train(args.learner, device_name(args.device))
    if args.check:
        check()


if __name__ == "__main__":
    main()
