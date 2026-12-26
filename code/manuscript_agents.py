"""Manuscript AT--RTR, in PyTorch.

The earlier TensorFlow agents used this protocol and these hyperparameters.
This module follows that protocol without importing TensorFlow. The
environment is ``network_topology.NetworkEnv``.

AT--RTR keeps two LSTM Double DQNs. The real-time network copies the
augmented-training weights at the start of the block and then acts greedily.
The augmented-training network learns afterwards, on a replay buffer that
persists across blocks. The manuscript Double DQN is ``baseline_auxddqn``
without its report head (``train_baselines.py --method ddqn``): one network
kept across blocks and scored, like every learner, by its greedy pass.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from network_topology import NetworkEnv
from replay import Replay


def epsilon_at(step, total, learn):
    """Linear schedule of the manuscript, eq. decay over (1 - β)Λ."""
    decay_steps = max(1, int(total * (1.0 - float(learn["exploitation_fraction"]))))
    fraction = min(1.0, step / decay_steps)
    start = float(learn["epsilon_start"])
    floor = float(learn["epsilon_min"])
    return start + fraction * (floor - start)


def padded_sequence(history, length, obs_size):
    seq = np.zeros((length, obs_size), dtype=np.float32)
    if history:
        tail = np.stack(history[-length:]).astype(np.float32)
        seq[-len(tail):] = tail
    return seq


class LstmQ(nn.Module):
    """One Keras-style pass: the LSTM state starts at zero on every window."""

    def __init__(self, obs_size, n_actions, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(obs_size, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_actions)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, obs):
        output, _state = self.lstm(obs)
        return self.head(output[:, -1, :])


class DoubleQ(nn.Module):
    def __init__(self, online, n_actions, learn, device):
        super().__init__()
        self.online = online
        self.target = copy.deepcopy(online)
        for param in self.target.parameters():
            param.requires_grad_(False)
        self.n_actions = int(n_actions)
        self.gamma = float(learn["gamma"])
        self.batch_size = int(learn["batch_size"])
        self.period = int(learn["target_update_steps"])
        self.device = device
        self.to(device)
        self.optimizer = torch.optim.Adam(
            self.online.parameters(), lr=float(learn["learning_rate"]), eps=1e-7,
        )
        self.updates = 0

    @torch.no_grad()
    def act(self, state, epsilon, rng):
        if rng.random() < epsilon:
            return int(rng.integers(self.n_actions))
        obs = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        return int(self.online(obs).argmax(dim=-1).item())

    def train_batch(self, batch):
        obs_t = torch.as_tensor(batch["obs"], dtype=torch.float32, device=self.device)
        next_t = torch.as_tensor(batch["next_obs"], dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(batch["actions"], dtype=torch.long, device=self.device)
        rewards_t = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            selected = self.online(next_t).argmax(dim=-1)
            nxt = self.target(next_t).gather(1, selected[:, None]).squeeze(1)
            target = rewards_t + self.gamma * nxt
        taken = self.online(obs_t).gather(1, actions_t[:, None]).squeeze(1)
        loss = nn.functional.mse_loss(taken, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.period == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.detach())


def run_at_rtr(cfg, topo, activity, device="cpu", losses=None):
    """Greedy RTR with pre-block weights, then AT learns for the next block.

    A list passed as ``losses`` receives the loss of every AT update.
    """
    learn = cfg["learning"]
    n_blocks, n_steps = activity.shape
    length = int(learn["sequence_length"])
    first = NetworkEnv(
        cfg, topo.h[0], topo.g[0], topo.q[0],
        seed=int(cfg["seed"]), activity_trace=activity[0],
    )
    torch.manual_seed(int(cfg["seed"]) + 100)
    at = DoubleQ(
        LstmQ(first.observation_size, len(first.actions), int(learn["lstm_units"])),
        len(first.actions), learn, device,
    )
    rtr = DoubleQ(
        LstmQ(first.observation_size, len(first.actions), int(learn["lstm_units"])),
        len(first.actions), learn, device,
    )
    memory = Replay(
        int(learn["replay_size"]),
        (length, first.observation_size),
        int(cfg["seed"]) + 100,
    )
    rng = np.random.default_rng(int(cfg["seed"]) + 100)
    rewards = np.zeros((n_blocks, n_steps), dtype=np.float64)
    actions = np.zeros((n_blocks, n_steps), dtype=np.int64)
    eval_history, train_history = [], []
    updates = []
    for block in range(n_blocks):
        env = NetworkEnv(
            cfg, topo.h[block], topo.g[block], topo.q[block],
            seed=int(cfg["seed"]) + block, activity_trace=activity[block],
        )
        rtr.online.load_state_dict(at.online.state_dict())
        rtr.target.load_state_dict(at.target.state_dict())
        eval_history.append(np.asarray(env.reset(), dtype=np.float32))
        block_updates = 0
        for step in range(n_steps):
            state = padded_sequence(eval_history, length, env.observation_size)
            action = rtr.act(state, 0.0, rng)
            obs_next, reward, _jammed = env.step(action)
            eval_history.append(np.asarray(obs_next, dtype=np.float32))
            rewards[block, step] = float(reward)
            actions[block, step] = action
        train_history.append(np.asarray(env.reset(), dtype=np.float32))
        for step in range(n_steps):
            state = padded_sequence(train_history, length, env.observation_size)
            action = at.act(state, epsilon_at(step, n_steps, learn), rng)
            obs_next, reward, _jammed = env.step(action)
            train_history.append(np.asarray(obs_next, dtype=np.float32))
            next_state = padded_sequence(train_history, length, env.observation_size)
            memory.add(state, action, reward, next_state)
            if len(memory) >= at.batch_size:
                loss = at.train_batch(memory.sample(at.batch_size))
                if losses is not None:
                    losses.append(loss)
                block_updates += 1
        updates.append(block_updates)
        if n_blocks <= 50 or (block + 1) % (n_blocks // 20) == 0:
            print(
                f"[atrtr] block {block + 1}/{n_blocks}  "
                f"RTR {rewards[block].mean():.4f}  at_updates {block_updates}",
                flush=True,
            )
    return rewards, actions, updates
