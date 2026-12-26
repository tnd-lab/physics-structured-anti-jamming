"""Train the PPO allocators on the Rayleigh MIMO draw.

The operational number is the frozen greedy pass. The rate map is scored on
the same channels and is the untrained allocator. Every array restarts the
weights from the paper seed. The blocks are repeated ``--passes`` times with
the same weights: the first pass is the paper-length run reported in the
table, and the later passes show whether more updates help. No raw-CSI network
is trained; that first layer relearns the SVD and is only timed in
``mimo_simulate.py``.

    python train_mimo.py                       # every array, three passes
    python train_mimo.py --shard 0/4           # one of four parallel shards
    python train_mimo.py --collect-only        # summary from saved runs
    python train_mimo.py --arrays 1x1 --modes physics --blocks 2 --steps 64

Outputs go to ``results/mimo/ppo/``; ``summary.json`` holds the rate and loss of every pass.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from belief import stationary_on
from mimo_env import MimoBlockEnv, block_references, build_tables, rate_scale_for
from mimo_policy import MimoActorCritic, zero_damage_matches_rate_map
from mimo_simulate import MIMO_SEED, OUT, unique_arrays
from network_topology import NetworkTopology
from paths import device_name
from policy import MODES
from ppo import History, PPOConfig, detector, greedy_pass, train_pass, new_chunk
from shared_config import load_config


def _parse_arrays(text):
    if not text or text == "all":
        return unique_arrays()
    rows = []
    for item in text.split(","):
        mt, mr = item.lower().split("x")
        rows.append((int(mt), int(mr)))
    return rows


def _gap(value, identity, full_csi):
    span = full_csi - identity
    return float("nan") if abs(span) < 1e-9 else (value - identity) / span


def train_one(cfg, topo, mt, mr, mode, ppo_cfg, device, blocks, steps, out_dir, passes=3):
    if not zero_damage_matches_rate_map():
        raise RuntimeError("zero damage output does not recover the rate map")
    label = f"{mt}x{mr}"
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    n_blocks = topo.h.shape[0] if blocks is None else min(int(blocks), topo.h.shape[0])
    n_steps = int(cfg["mobility"]["steps_per_block"] if steps is None else steps)
    activity = np.asarray(topo.activity[:n_blocks, :n_steps], dtype=bool)
    tables = build_tables(topo, mt, mr, MIMO_SEED)[:n_blocks]
    scale = rate_scale_for(mt, mr)
    det = detector(cfg)
    refs = [block_references(table, topo.actions, activity[block], topo.n)
            for block, table in enumerate(tables)]

    def env_for(block):
        return MimoBlockEnv(cfg, tables[block], topo.actions, activity[block], seed + block, scale)

    first = env_for(0)
    frame_dim = first.observation_size + 1
    policy = MimoActorCritic(
        frame_dim, ppo_cfg.history, first.n, first.k, len(first.actions), first.actions,
        1.0, mode, ppo_cfg.hidden, ppo_cfg.beta, ppo_cfg.logit_scale,
        rate_scale=scale,
    ).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=ppo_cfg.learning_rate)
    belief = stationary_on(det["p_stay_on"], det["p_stay_off"])
    operational = History(ppo_cfg.history, frame_dim)
    training = History(ppo_cfg.history, frame_dim)
    passes = max(1, int(passes))
    rtr_rows, train_rows, agree_rows, losses, pass_losses = [], [], [], [], []
    print(
        f"[mimo-ppo] mode={mode} array={label} gamma={ppo_cfg.gamma} device={device} "
        f"blocks={n_blocks} steps={n_steps} passes={passes} rate_scale={scale:g}",
        flush=True,
    )
    chunk = new_chunk()
    for pass_index in range(passes):
        this_pass = []
        for block in range(n_blocks):
            env = env_for(block)
            belief_block = belief
            belief, rtr_rewards, rtr_actions = greedy_pass(
                policy, env, operational, belief_block, n_steps, det)
            train_rewards, block_losses = train_pass(
                policy, optimizer, env, training, belief_block, n_steps, det, ppo_cfg, chunk)
            this_pass.extend(block_losses)
            rtr_rows.append(rtr_rewards)
            train_rows.append(train_rewards)
            agree_rows.append(float(np.mean(np.asarray(rtr_actions) == refs[block]["map_index"])))
        losses.extend(this_pass)
        pass_losses.append(float(np.mean(this_pass)) if this_pass else float("nan"))
        first_of_pass = pass_index * n_blocks
        print(
            f"[mimo-ppo] {label} {mode} pass {pass_index + 1}/{passes}  "
            f"RTR {np.mean(rtr_rows[first_of_pass:]):.4f}  mean loss {pass_losses[-1]:.3f}",
            flush=True,
        )
    rtr = np.asarray(rtr_rows, dtype=np.float64).reshape(passes, n_blocks, n_steps)
    trained = np.asarray(train_rows, dtype=np.float64).reshape(passes, n_blocks, n_steps)
    agree = np.asarray(agree_rows, dtype=np.float64).reshape(passes, n_blocks)
    rate_map = float(np.mean([row["rate_map"] for row in refs]))
    identity = float(np.mean([row["identity"] for row in refs]))
    full_csi = float(np.mean([row["full_csi"] for row in refs]))
    # The first pass is the paper-length run. Later passes repeat the same blocks.
    rtr_first = float(rtr[0].mean())
    summary = {
        "mode": mode,
        "label": label,
        "mt": int(mt),
        "mr": int(mr),
        "seed": seed,
        "mimo_seed": int(MIMO_SEED),
        "blocks": n_blocks,
        "steps_per_block": n_steps,
        "passes": passes,
        "rate_scale": scale,
        "rtr_average": rtr_first,
        "rtr_per_pass": [float(rtr[index].mean()) for index in range(passes)],
        "train_per_pass": [float(trained[index].mean()) for index in range(passes)],
        "agreement_per_pass": [float(agree[index].mean()) for index in range(passes)],
        "loss_mean_per_pass": pass_losses,
        "updates_per_pass": len(losses) // passes,
        "rate_map": rate_map,
        "identity": identity,
        "full_csi": full_csi,
        "rtr_gap_closed": _gap(rtr_first, identity, full_csi),
        "rate_map_gap_closed": _gap(rate_map, identity, full_csi),
        "rtr_minus_rate_map": rtr_first - rate_map,
        "n_hard_blocks": int(sum(row["hard"] for row in refs)),
        "update_loss": [float(x) for x in losses],
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        np.savez(
            out_dir / "rewards.npz",
            rtr=rtr.reshape(-1, n_steps).astype(np.float32),
            train=trained.reshape(-1, n_steps).astype(np.float32),
            rate_map=np.asarray([row["rate_map"] for row in refs], dtype=np.float32),
            full_csi=np.asarray([row["full_csi"] for row in refs], dtype=np.float32),
            identity=np.asarray([row["identity"] for row in refs], dtype=np.float32),
            update_loss=np.asarray(losses, dtype=np.float32),
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description="Train MIMO PPO actors")
    parser.add_argument("--arrays", default="all")
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--blocks", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--gamma", type=float, default=0.3)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--shard", default=None, metavar="I/N",
                        help="train every N-th array starting at I (0-based); skips the summary")
    parser.add_argument("--collect-only", action="store_true",
                        help="rebuild the summary from saved runs")
    args = parser.parse_args()
    if args.collect_only:
        collect(OUT / "ppo")
        return

    device = device_name(args.device)
    cfg = load_config("paper")
    topo = NetworkTopology(cfg)
    ppo_cfg = PPOConfig(gamma=args.gamma)
    arrays = _parse_arrays(args.arrays)
    if args.shard:
        index, count = (int(part) for part in args.shard.split("/"))
        arrays = arrays[index::count]
    modes = tuple(item.strip() for item in args.modes.split(",") if item.strip())
    for mode in modes:
        if mode not in MODES:
            raise SystemExit(f"unknown mode {mode}")
    full_run = args.blocks is None and args.steps is None
    root = OUT / "ppo"
    count = 0
    for mt, mr in arrays:
        for mode in modes:
            out_dir = root / f"{mt}x{mr}" / mode if full_run else None
            summary = train_one(cfg, topo, mt, mr, mode, ppo_cfg, device,
                                args.blocks, args.steps, out_dir, passes=args.passes)
            count += 1
            print(
                f"[mimo-ppo] DONE {summary['label']} {mode}  RTR first pass {summary['rtr_average']:.4f}  "
                f"last pass {summary['rtr_per_pass'][-1]:.4f}  rate_map {summary['rate_map']:.4f}  "
                f"full_csi {summary['full_csi']:.4f}  ({count}/{len(arrays) * len(modes)})",
                flush=True,
            )
    if full_run and not args.shard:
        collect(root)
    print("[mimo-ppo] TRAIN_DONE", flush=True)


def collect(root):
    """Rebuild ``summary.json`` from every saved run.

    Reading from disk lets several processes train disjoint ``--arrays``.
    """
    rows = []
    for mt, mr in unique_arrays():
        for mode in MODES:
            path = root / f"{mt}x{mr}" / mode / "metrics.json"
            if path.is_file():
                rows.append(json.loads(path.read_text(encoding="utf-8")))
    (root / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[mimo-ppo] summary of {len(rows)} runs: {root / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
