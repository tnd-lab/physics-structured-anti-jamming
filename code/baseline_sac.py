"""Discrete soft actor-critic on the Hub's 120 collision-free actions.

Cut of Jing, Wang, Lei, Liu, and Chen, "Multi-agent discrete soft
actor-critic algorithm-based multi-user collaborative anti-jamming
strategy," IEEE Trans. Inf. Forensics Security, vol. 20, pp. 5025-5038,
2025, doi:10.1109/TIFS.2025.3570160.

One SAC agent selects an allocation. Power control, modulation, and the
multi-agent critic are left out. The update is the discrete SAC of
Christodoulou (2019): a softmax actor, two Q heads, and a learned
temperature. The entropy target is ``0.98 * log(|A|)``. The deployed
action is the mode of the actor.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from replay import Replay


def _mlp(in_dim, hidden, out_dim, out_gain):
    net = nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, out_dim),
    )
    for layer in net:
        if isinstance(layer, nn.Linear):
            gain = out_gain if layer.out_features == out_dim else np.sqrt(2.0)
            nn.init.orthogonal_(layer.weight, gain=gain)
            nn.init.zeros_(layer.bias)
    return net


class DiscreteSAC(nn.Module):
    def __init__(self, obs_dim, n_actions, seed, device, hidden=64,
                 gamma=0.99, lr=3e-4, batch_size=128, replay_size=10000,
                 warmup=256, tau=0.005, entropy_scale=0.98):
        super().__init__()
        self.n_actions = int(n_actions)
        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.warmup = int(warmup)
        self.tau = float(tau)
        self.device = device
        self.actor = _mlp(obs_dim, hidden, n_actions, 0.01)
        self.q1 = _mlp(obs_dim, hidden, n_actions, 1.0)
        self.q2 = _mlp(obs_dim, hidden, n_actions, 1.0)
        self.q1_t = _mlp(obs_dim, hidden, n_actions, 1.0)
        self.q2_t = _mlp(obs_dim, hidden, n_actions, 1.0)
        self.q1_t.load_state_dict(self.q1.state_dict())
        self.q2_t.load_state_dict(self.q2.state_dict())
        for net in (self.q1_t, self.q2_t):
            for param in net.parameters():
                param.requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.zeros(()))
        self.register_buffer(
            "target_entropy",
            torch.tensor(float(entropy_scale) * math.log(n_actions)),
        )
        self.to(device)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_q = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr,
        )
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=lr)
        self.replay = Replay(replay_size, obs_dim, seed)
        self.last_loss = None
        self.last_entropy = None
        self.updates = 0

    def begin(self):
        return None

    def finish(self, last_obs):
        return None

    def status(self):
        if self.last_entropy is None:
            return ""
        alpha = float(self.log_alpha.detach().exp())
        return f"alpha={alpha:.3f} H={self.last_entropy:.3f}"

    def _dist(self, obs):
        logits = self.actor(obs).clamp(-40.0, 40.0)
        log_probs = torch.log_softmax(logits, dim=-1)
        return log_probs, log_probs.exp()

    @torch.no_grad()
    def act(self, obs_np, deterministic):
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        log_probs, probs = self._dist(obs)
        if deterministic:
            return int(log_probs.argmax(dim=-1).item())
        return int(torch.distributions.Categorical(probs=probs).sample().item())

    def observe(self, obs, action, reward, next_obs):
        self.replay.add(obs, action, reward, next_obs, 0)
        if len(self.replay) < max(self.batch_size, self.warmup):
            return None
        return self._update()

    def _update(self):
        batch = self.replay.sample(self.batch_size)
        obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(batch["next_obs"], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch["actions"], dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=self.device)
        alpha = self.log_alpha.exp()

        with torch.no_grad():
            next_log, next_probs = self._dist(next_obs)
            next_q = torch.min(self.q1_t(next_obs), self.q2_t(next_obs))
            next_value = (next_probs * (next_q - alpha * next_log)).sum(dim=-1)
            target = rewards + self.gamma * next_value

        q1 = self.q1(obs).gather(1, actions[:, None]).squeeze(1)
        q2 = self.q2(obs).gather(1, actions[:, None]).squeeze(1)
        q_loss = nn.functional.mse_loss(q1, target) + nn.functional.mse_loss(q2, target)
        self.opt_q.zero_grad(set_to_none=True)
        q_loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.q1.parameters()) + list(self.q2.parameters()), 1.0,
        )
        self.opt_q.step()

        log_probs, probs = self._dist(obs)
        min_q = torch.min(self.q1(obs), self.q2(obs)).detach()
        actor_loss = (probs * (alpha.detach() * log_probs - min_q)).sum(dim=-1).mean()
        self.opt_actor.zero_grad(set_to_none=True)
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.opt_actor.step()

        entropy = -(probs * log_probs).sum(dim=-1).detach()
        alpha_loss = (self.log_alpha.exp() * (entropy - self.target_entropy)).mean()
        self.opt_alpha.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.opt_alpha.step()

        with torch.no_grad():
            for online, target_net in ((self.q1, self.q1_t), (self.q2, self.q2_t)):
                for param, target_param in zip(online.parameters(), target_net.parameters()):
                    target_param.mul_(1.0 - self.tau).add_(param, alpha=self.tau)

        self.updates += 1
        self.last_entropy = float(entropy.mean())
        self.last_loss = float(q_loss.detach())
        return self.last_loss

    def extra_metrics(self):
        return {
            "final_alpha": float(self.log_alpha.detach().exp()),
            "final_entropy": self.last_entropy,
            "updates": self.updates,
            "target_entropy": float(self.target_entropy),
        }


def build(spec):
    return DiscreteSAC(
        spec.frame_dim * spec.history,
        spec.n_actions,
        spec.seed,
        spec.device,
        gamma=float(spec.learn.get("gamma", 0.99)),
        batch_size=int(spec.learn.get("batch_size", 128)),
    )
