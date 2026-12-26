"""Train the PPO allocators on the scalar (Nakagami) trace.

    python train_ppo.py                       # physics, categorical, embedding
    python train_ppo.py --mode categorical --blocks 2 --steps 64

``physics`` emits sensing scores and log-INRs that pass through the SINR law.
``categorical`` keeps the PPO optimizer and the 120-way head. ``embedding``
keeps the 2NK actor width and drops the SINR law. The operational number is
the real-time (RTR) average; the AT column is the pass that produces the next
block's weights.

The discount defaults to 0.3. Inside a coherence block the three channels are
constant, so a discount near 1 mostly rewards the channel for persisting.
Metrics go to ``results/ppo_<mode>/``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from paths import device_name, result_root
from policy import MODES
from ppo import PPOConfig, run
from shared_config import load_config


def main():
    parser = argparse.ArgumentParser(description="PPO anti-jamming allocation")
    parser.add_argument("--config", default="paper")
    parser.add_argument("--mode", choices=["all", *MODES], default="all")
    parser.add_argument("--blocks", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=0.3)
    parser.add_argument("--history", type=int, default=16)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--passes", type=int, default=1, help="repeat the blocks with the same weights")
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=None, help="output directory when training one mode")
    args = parser.parse_args()

    cfg = load_config(args.config, args.seed)
    ppo_cfg = PPOConfig(
        gamma=args.gamma, history=args.history, rollout_steps=args.rollout_steps,
        epochs=args.epochs, learning_rate=args.lr,
    )
    modes = list(MODES) if args.mode == "all" else [args.mode]
    if args.out is not None and len(modes) != 1:
        raise SystemExit("--out applies to a single --mode")
    for mode in modes:
        out = Path(args.out) if args.out else result_root(cfg) / f"ppo_{mode}"
        run(cfg, mode, ppo_cfg, blocks=args.blocks, steps=args.steps,
            device=device_name(args.device), out_dir=out, passes=args.passes)


if __name__ == "__main__":
    main()
