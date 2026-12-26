"""Train the three literature baselines on the scalar jammer environment.

    python train_baselines.py
    python train_baselines.py --method sac --blocks 1 --steps 64

Methods
  ddqn      manuscript Double DQN, one network kept across blocks
  sac       discrete SAC, one agent, 120 allocations (Jing et al., TIFS 2025)
  factored  NK logits, bands without replacement, same PPO (Li et al., TCOM 2025)
  auxddqn   manuscript DDQN plus a next-report head (Zhang et al., TVT 2025)

The operational number is the real-time greedy average for every method: the
epsilon-greedy pass only trains. Metrics go to ``results/baseline_<method>/``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from baseline_auxddqn import build as build_aux, build_plain as build_ddqn
from baseline_factored import build as build_factored
from baseline_sac import build as build_sac
from baseline_loop import run_method
from paths import device_name, result_root
from shared_config import load_config


METHODS = {
    "ddqn": (
        build_ddqn,
        {
            "source": "manuscript Double DQN",
            "cut": "Two layers of 64 (ReLU), discount 0.99, replay 512, batch 128, target copy every 50 updates, epsilon from 1 to 0.1 over 95% of the trace. One network for the whole trace, scored by its greedy pass.",
        },
    ),
    "sac": (
        build_sac,
        {
            "source": "Jing, Wang, Lei, Liu, Chen, IEEE TIFS 2025",
            "doi": "10.1109/TIFS.2025.3570160",
            "cut": "One discrete SAC agent on the 120 collision-free allocations. No power, modulation, or multi-agent critic.",
        },
    ),
    "factored": (
        build_factored,
        {
            "source": "Li, Xu, Li, Li, Feng, Liu, Du, Li, IEEE TCOM 2025",
            "doi": "10.1109/TCOMM.2025.3552297",
            "cut": "N categorical band choices without replacement, NK logits, same PPO as the categorical control. No spreading factor or hiding reward.",
        },
    ),
    "auxddqn": (
        build_aux,
        {
            "source": "Zhang, Wu, Hu, IEEE TVT 2025",
            "doi": "10.1109/TVT.2025.3646999",
            "cut": "Manuscript DDQN width and hyperparameters, plus cross-entropy on the next detection report (null or band).",
        },
    ),
}


def main():
    parser = argparse.ArgumentParser(description="Literature baselines on the scalar jammer environment")
    parser.add_argument("--config", default="paper")
    parser.add_argument("--method", choices=["all", *METHODS], default="all")
    parser.add_argument("--blocks", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--history", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=None, help="output directory when training one method")
    args = parser.parse_args()

    cfg = load_config(args.config, args.seed)
    device = device_name(args.device)
    names = list(METHODS) if args.method == "all" else [args.method]
    if args.out is not None and len(names) != 1:
        raise SystemExit("--out applies to a single --method")
    for name in names:
        builder, meta = METHODS[name]
        out = Path(args.out) if args.out else result_root(cfg) / f"baseline_{name}"
        run_method(
            cfg, name, builder,
            lambda agent, meta=meta: {**meta, **agent.extra_metrics()},
            blocks=args.blocks, steps=args.steps,
            device=device, out_dir=out, history=args.history,
        )


if __name__ == "__main__":
    main()
