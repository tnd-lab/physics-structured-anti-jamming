"""Shared AT--RTR block loop for the three literature baselines.

The operational number is the frozen greedy pass. A second pass replays the
same channels and the same activity trace and is the only pass that updates
weights. The next block's greedy pass uses those weights. This is the same
order as ``ppo.py``, so the saved ``rtr`` rows are comparable.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from belief import stationary_on
from ppo import History, frame, next_belief, open_trace, save_trace, trace_summary


@dataclass
class LoopSpec:
    frame_dim: int
    history: int
    n_pairs: int
    n_bands: int
    n_actions: int
    actions: np.ndarray
    device: str
    total_steps: int
    learn: dict
    seed: int


def _play(agent, env, history, belief, steps, det, deterministic):
    env_obs = env.reset()
    history.push(frame(env_obs, belief))
    rewards = []
    losses = []
    for _step in range(steps):
        obs = history.vector()
        action = int(agent.act(obs, deterministic))
        env_obs, reward, _jammed = env.step(action)
        belief = next_belief(belief, env_obs, det)
        history.push(frame(env_obs, belief))
        rewards.append(float(reward))
        if not deterministic:
            loss = agent.observe(obs, action, float(reward), history.vector())
            if loss is not None:
                losses.append(float(loss))
    if not deterministic:
        loss = agent.finish(history.vector())
        if loss is not None:
            losses.append(float(loss))
    return belief, rewards, losses


def run_method(cfg, name, builder, summary_extra, blocks=None, steps=None,
               seed=None, device="cpu", out_dir=None, history=16, activity=None):
    """Train one baseline. ``builder(spec)`` returns an agent already on ``device``."""
    trace = open_trace(cfg, blocks, steps, seed, device, activity)
    first = trace.env(cfg, 0)
    frame_dim = first.observation_size + 1
    spec = LoopSpec(
        frame_dim=frame_dim,
        history=int(history),
        n_pairs=first.n,
        n_bands=first.k,
        n_actions=len(first.actions),
        actions=np.asarray(first.actions, dtype=np.int64),
        device=device,
        total_steps=trace.n_blocks * trace.n_steps,
        learn=dict(cfg["learning"]),
        seed=trace.seed,
    )
    agent = builder(spec)
    belief = stationary_on(trace.det["p_stay_on"], trace.det["p_stay_off"])
    operational = History(spec.history, frame_dim)
    training = History(spec.history, frame_dim)
    rtr_rows, train_rows, losses = [], [], []
    print(
        f"[baseline] method={name} device={device} blocks={trace.n_blocks} "
        f"steps={trace.n_steps} history={spec.history}",
        flush=True,
    )
    for block in range(trace.n_blocks):
        env = trace.env(cfg, block)
        belief_block = belief
        agent.eval()
        belief, rtr_rewards, _ = _play(
            agent, env, operational, belief_block, trace.n_steps, trace.det, True)
        agent.train()
        agent.begin()
        _belief, train_rewards, block_losses = _play(
            agent, env, training, belief_block, trace.n_steps, trace.det, False)
        losses.extend(block_losses)
        rtr_rows.append(rtr_rewards)
        train_rows.append(train_rewards)
        line = (
            f"[baseline] method={name} block {block + 1}/{trace.n_blocks}  "
            f"RTR {np.mean(rtr_rewards):.4f}  train {np.mean(train_rewards):.4f}  "
            f"exhaustive {trace.exhaustive[block]:.4f}  EC {trace.ec_ref[block]:.4f}"
        )
        status = agent.status()
        if status:
            line += f"  {status}"
        if trace.n_blocks <= 50 or (block + 1) % (trace.n_blocks // 20) == 0:
            print(line, flush=True)

    rtr = np.asarray(rtr_rows, dtype=np.float32)
    trained = np.asarray(train_rows, dtype=np.float32)
    summary = {
        "method": name, "device": device, "history": int(history),
        **trace_summary(trace, rtr, trained, losses),
        **summary_extra(agent),
    }
    print(
        f"[baseline] method={name} RTR average {summary['rtr_average']:.4f}  "
        f"exhaustive {summary['exhaustive_average']:.4f}  "
        f"({100 * summary['rtr_fraction_of_exhaustive']:.1f}% of R*)",
        flush=True,
    )
    if out_dir is not None:
        save_trace(out_dir, summary, trace, rtr, trained, losses)
    return summary
