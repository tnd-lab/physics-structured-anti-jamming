"""Block loop for the PPO allocators.

Each coherence block is handled in the AT--RTR order. The real-time pass acts
greedily with the weights available at the start of the block and records the
operational reward. A second pass replays the block from the same activity
belief, samples the stochastic policy, and applies clipped PPO updates. The
next block's real-time pass uses the updated weights. Neither pass reads the
other's actions. A rollout holds ``rollout_steps`` training samples and may
span several short blocks; an update runs as soon as it is full.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from belief import predict_belief, stationary_on
from network_topology import NetworkEnv, NetworkTopology, generate_jammer_activity
from policy import ActorCritic
from references import full_csi_block_means, identity_ec


@dataclass
class PPOConfig:
    gamma: float = 0.3
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    learning_rate: float = 1e-4
    epochs: int = 4
    batch_size: int = 128
    rollout_steps: int = 128
    max_grad_norm: float = 0.5
    hidden: int = 64
    history: int = 16
    beta: float = 5.0
    logit_scale: float = 1.0


class History:
    """Last ``length`` frames, zero-padded on the left, as one flat vector."""

    def __init__(self, length, frame_dim):
        self.length = int(length)
        self.frame_dim = int(frame_dim)
        self.frames = []

    def push(self, frame):
        self.frames.append(np.asarray(frame, dtype=np.float32).copy())
        extra = len(self.frames) - self.length
        if extra > 0:
            del self.frames[:extra]

    def vector(self):
        out = np.zeros(self.length * self.frame_dim, dtype=np.float32)
        if self.frames:
            stacked = np.concatenate(self.frames[-self.length:])
            out[-stacked.size:] = stacked
        return out


def frame(env_obs, belief):
    """Environment observation with the activity belief appended."""
    return np.concatenate([np.asarray(env_obs, dtype=np.float32), np.asarray([belief], dtype=np.float32)])


def detector(cfg):
    activity = cfg.get("jammer_activity", {})
    detect = cfg.get("detection", {})
    return {
        "p_stay_on": float(activity.get("p_stay_on", 1.0)),
        "p_stay_off": float(activity.get("p_stay_off", 0.0)),
        "p_miss": float(detect.get("miss_probability", 0.0)),
        "p_false_alarm": float(detect.get("false_alarm_probability", 0.0)),
    }


def next_belief(belief, env_obs, det):
    """Fold the report at the end of ``env_obs`` into the activity belief."""
    report_null = float(env_obs[-1]) == 0.0
    return predict_belief(
        belief, report_null, det["p_stay_on"], det["p_stay_off"],
        det["p_miss"], det["p_false_alarm"],
    )


def gae(rewards, values, last_value, gamma, lam):
    advantages = np.zeros(len(rewards), dtype=np.float32)
    running = 0.0
    next_value = float(last_value)
    for t in reversed(range(len(rewards))):
        delta = float(rewards[t]) + gamma * next_value - float(values[t])
        running = delta + gamma * lam * running
        advantages[t] = running
        next_value = float(values[t])
    returns = advantages + np.asarray(values, dtype=np.float32)
    return advantages, returns


def normalized(advantages):
    std = advantages.std(unbiased=False)
    if float(std) > 1e-6:
        return (advantages - advantages.mean()) / (std + 1e-8)
    return advantages - advantages.mean()


def ppo_update(policy, optimizer, batch, cfg: PPOConfig):
    """Clipped PPO on one rollout. Returns the loss of the last minibatch."""
    obs = torch.as_tensor(np.stack(batch["obs"]), dtype=torch.float32, device=policy.rho.device)
    actions = torch.as_tensor(np.asarray(batch["actions"]), dtype=torch.long, device=obs.device)
    old_logp = torch.as_tensor(np.asarray(batch["logp"]), dtype=torch.float32, device=obs.device)
    advantages = normalized(torch.as_tensor(batch["advantages"], dtype=torch.float32, device=obs.device))
    returns = torch.as_tensor(batch["returns"], dtype=torch.float32, device=obs.device)

    count = obs.shape[0]
    mb = min(cfg.batch_size, count)
    last_loss = 0.0
    for _epoch in range(cfg.epochs):
        order = torch.randperm(count, device=obs.device)
        for start in range(0, count, mb):
            idx = order[start:start + mb]
            dist, value = policy(obs[idx])
            logp = dist.log_prob(actions[idx])
            ratio = torch.exp(logp - old_logp[idx])
            unclipped = ratio * advantages[idx]
            clipped = torch.clamp(ratio, 1.0 - cfg.clip_range, 1.0 + cfg.clip_range) * advantages[idx]
            policy_loss = -torch.min(unclipped, clipped).mean()
            value_loss = nn.functional.mse_loss(value, returns[idx])
            entropy = dist.entropy().mean()
            loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            optimizer.step()
            last_loss = float(loss.detach())
    return last_loss


def greedy_pass(policy, env, history, belief, steps, det):
    """Frozen greedy pass on a block. Returns (belief, rewards, actions)."""
    env_obs = env.reset()
    history.push(frame(env_obs, belief))
    rewards, actions = [], []
    for _step in range(steps):
        action, _logp, _value = policy.act(history.vector(), True)
        env_obs, reward, _jammed = env.step(action)
        belief = next_belief(belief, env_obs, det)
        history.push(frame(env_obs, belief))
        rewards.append(float(reward))
        actions.append(int(action))
    return belief, rewards, actions


def new_chunk():
    return {"obs": [], "actions": [], "logp": [], "values": [], "rewards": []}


def train_pass(policy, optimizer, env, history, belief, steps, det, cfg: PPOConfig, chunk=None):
    """Sampling pass with a PPO update every ``rollout_steps`` samples.

    Without ``chunk`` the rollout also closes at the end of the block. With a
    ``chunk`` (see ``new_chunk``) the partial rollout is kept in it for the
    next block. Returns (rewards, losses); ``losses`` has one entry per update.
    """
    env_obs = env.reset()
    history.push(frame(env_obs, belief))
    rewards, losses = [], []
    carry = chunk is not None
    chunk = new_chunk() if chunk is None else chunk
    for step in range(steps):
        obs = history.vector()
        action, logp, value = policy.act(obs, False)
        env_obs, reward, _jammed = env.step(action)
        belief = next_belief(belief, env_obs, det)
        history.push(frame(env_obs, belief))
        chunk["obs"].append(obs)
        chunk["actions"].append(action)
        chunk["logp"].append(logp)
        chunk["values"].append(value)
        chunk["rewards"].append(float(reward))
        rewards.append(float(reward))
        if len(chunk["rewards"]) >= cfg.rollout_steps or (step == steps - 1 and not carry):
            _action, _logp, bootstrap = policy.act(history.vector(), True)
            advantages, returns = gae(
                chunk["rewards"], chunk["values"], bootstrap, cfg.gamma, cfg.gae_lambda,
            )
            losses.append(ppo_update(policy, optimizer, {**chunk, "advantages": advantages,
                                                         "returns": returns}, cfg))
            for values in chunk.values():
                values.clear()
    return rewards, losses


@dataclass
class Trace:
    """Seeded topology, activity, and references shared by every block loop."""
    topo: NetworkTopology
    activity: np.ndarray
    det: dict
    seed: int
    exhaustive: np.ndarray
    ec_ref: np.ndarray

    @property
    def n_blocks(self):
        return self.activity.shape[0]

    @property
    def n_steps(self):
        return self.activity.shape[1]

    def env(self, cfg, block):
        return NetworkEnv(
            cfg, self.topo.h[block], self.topo.g[block], self.topo.q[block],
            seed=self.seed + block, activity_trace=self.activity[block],
        )


def open_trace(cfg, blocks=None, steps=None, seed=None, device="cpu", activity=None):
    """Seed NumPy and PyTorch, then build the trace a learner is scored on."""
    seed = cfg["seed"] if seed is None else int(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    topo = NetworkTopology(cfg)
    n_blocks = topo.h.shape[0] if blocks is None else min(int(blocks), topo.h.shape[0])
    n_steps = cfg["mobility"]["steps_per_block"] if steps is None else int(steps)
    if activity is not None:
        activity = np.asarray(activity, dtype=bool)
        if tuple(activity.shape) != (n_blocks, n_steps):
            raise ValueError(f"activity shape {activity.shape} != {(n_blocks, n_steps)}")
    elif n_blocks == topo.activity.shape[0] and n_steps == topo.activity.shape[1]:
        activity = topo.activity
    else:
        # A shorter run still needs one continuous on/off chain, not a ragged
        # prefix of the paper trace (that prefix skips the rest of each block).
        activity = generate_jammer_activity(cfg, blocks=n_blocks, steps=n_steps)
    return Trace(
        topo=topo, activity=activity, det=detector(cfg), seed=seed,
        exhaustive=full_csi_block_means(topo, activity),
        ec_ref=identity_ec(topo, n_blocks),
    )


def trace_summary(trace, rtr, trained, losses):
    """Fields common to every learner's ``metrics.json``."""
    summary = {
        "seed": trace.seed,
        "blocks": trace.n_blocks,
        "steps_per_block": trace.n_steps,
        "rtr_mean_per_block": [float(x) for x in rtr.mean(axis=1)],
        "train_mean_per_block": [float(x) for x in trained.mean(axis=1)],
        "exhaustive_per_block": [float(x) for x in trace.exhaustive],
        "ec_ref_per_block": [float(x) for x in trace.ec_ref],
        "rtr_average": float(rtr.mean()),
        "train_average": float(trained.mean()),
        "exhaustive_average": float(trace.exhaustive.mean()),
        "ec_average": float(trace.ec_ref.mean()),
        "mean_update_loss": float(np.mean(losses)) if losses else None,
    }
    summary["rtr_fraction_of_exhaustive"] = summary["rtr_average"] / summary["exhaustive_average"]
    return summary


def save_trace(out_dir, summary, trace, rtr, trained, losses=None):
    """Write ``metrics.json`` and ``rewards.npz``; ``losses`` has one entry per update."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    extra = {} if losses is None else {"losses": np.asarray(losses, dtype=np.float32)}
    np.savez(
        out_dir / "rewards.npz",
        rtr=rtr, train=trained,
        exhaustive=trace.exhaustive.astype(np.float32),
        ec_ref=trace.ec_ref.astype(np.float32),
        **extra,
    )
    print(f"wrote {out_dir / 'metrics.json'}", flush=True)


def run(cfg, mode, ppo_cfg: PPOConfig, blocks=None, steps=None, seed=None,
        device="cpu", out_dir=None, activity=None, passes=1):
    """Train one PPO mode on the scalar trace. Returns the metrics dict.

    ``passes`` > 1 repeats the blocks with the same weights. The reported
    metrics are the first pass; ``rtr_per_pass`` tracks the later ones.
    """
    trace = open_trace(cfg, blocks, steps, seed, device, activity)
    first = trace.env(cfg, 0)
    frame_dim = first.observation_size + 1
    policy = ActorCritic(
        frame_dim, ppo_cfg.history, first.n, first.k, len(first.actions), first.actions,
        first.rho, mode, ppo_cfg.hidden, ppo_cfg.beta, ppo_cfg.logit_scale, first.jammed,
    ).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=ppo_cfg.learning_rate)

    belief = stationary_on(trace.det["p_stay_on"], trace.det["p_stay_off"])
    operational = History(ppo_cfg.history, frame_dim)
    training = History(ppo_cfg.history, frame_dim)
    rtr_rows, train_rows, losses = [], [], []
    chunk = new_chunk()
    print(
        f"[ppo] mode={mode} gamma={ppo_cfg.gamma} device={device} "
        f"blocks={trace.n_blocks} steps={trace.n_steps} history={ppo_cfg.history}",
        flush=True,
    )
    for visit in range(max(1, int(passes)) * trace.n_blocks):
        block = visit % trace.n_blocks
        env = trace.env(cfg, block)
        belief_block = belief
        belief, rtr_rewards, _actions = greedy_pass(
            policy, env, operational, belief_block, trace.n_steps, trace.det)
        train_rewards, block_losses = train_pass(
            policy, optimizer, env, training, belief_block, trace.n_steps, trace.det, ppo_cfg, chunk)
        losses.extend(block_losses)
        rtr_rows.append(rtr_rewards)
        train_rows.append(train_rewards)
        if trace.n_blocks > 50 and (block + 1) % (trace.n_blocks // 20):
            continue
        print(
            f"[ppo] pass {visit // trace.n_blocks + 1} block {block + 1}/{trace.n_blocks}  RTR {np.mean(rtr_rewards):.4f}  "
            f"AT {np.mean(train_rewards):.4f}  exhaustive {trace.exhaustive[block]:.4f}  "
            f"EC {trace.ec_ref[block]:.4f}",
            flush=True,
        )

    rtr_all = np.asarray(rtr_rows, dtype=np.float32)
    rtr = rtr_all[:trace.n_blocks]
    trained = np.asarray(train_rows, dtype=np.float32)[:trace.n_blocks]
    summary = {"mode": mode, "ppo": asdict(ppo_cfg), **trace_summary(trace, rtr, trained, losses)}
    summary["rtr_per_pass"] = [float(x) for x in rtr_all.reshape(-1, trace.n_blocks, trace.n_steps).mean(axis=(1, 2))]
    print(
        f"[ppo] RTR average {summary['rtr_average']:.4f}  "
        f"exhaustive {summary['exhaustive_average']:.4f}  "
        f"({100 * summary['rtr_fraction_of_exhaustive']:.1f}% of R*)",
        flush=True,
    )
    if out_dir is not None:
        save_trace(out_dir, summary, trace, rtr, trained, losses)
    return summary
