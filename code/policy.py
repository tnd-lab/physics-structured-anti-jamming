"""Actor-critic for the three PPO allocations.

``physics``    actor emits a sensing score and a log-INR per pair and band.
               The SINR / reactive-target map in ``physics.py`` converts them
               into one logit per collision-free allocation.
``categorical`` actor emits those logits directly. Same optimizer, no map.
``embedding``  actor emits the same 2NK numbers as ``physics`` and a linear
               layer mixes them into logits. Same width, no SINR law.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from physics import physics_logits


MODES = ("physics", "categorical", "embedding")


def _mlp(in_dim, hidden):
    net = nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.Tanh(),
        nn.Linear(hidden, hidden),
        nn.Tanh(),
    )
    for layer in net:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=np.sqrt(2.0))
            nn.init.zeros_(layer.bias)
    return net


class ActorCritic(nn.Module):
    def __init__(self, frame_dim, history, n_pairs, n_bands, n_actions, actions,
                 rho, mode, hidden=64, beta=5.0, logit_scale=1.0, jammed=1):
        super().__init__()
        self.jammed = int(jammed)
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode}")
        self.mode = mode
        self.frame_dim = int(frame_dim)
        self.history = int(history)
        self.n = int(n_pairs)
        self.k = int(n_bands)
        obs_dim = self.frame_dim * self.history
        self.actor = _mlp(obs_dim, hidden)
        self.critic = _mlp(obs_dim, hidden)
        self.critic_head = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)
        nn.init.zeros_(self.critic_head.bias)
        out_dim = n_actions if mode == "categorical" else 2 * self.n * self.k
        self.actor_head = nn.Linear(hidden, out_dim)
        nn.init.orthogonal_(self.actor_head.weight, gain=0.01)
        nn.init.zeros_(self.actor_head.bias)
        self.mix = None
        if mode == "embedding":
            self.mix = nn.Linear(out_dim, n_actions)
            nn.init.orthogonal_(self.mix.weight, gain=0.01)
            nn.init.zeros_(self.mix.bias)
        self.register_buffer("actions", torch.tensor(np.asarray(actions), dtype=torch.long))
        self.register_buffer("rho", torch.tensor(float(rho)))
        self.register_buffer("beta", torch.tensor(float(beta)))
        self.register_buffer("logit_scale", torch.tensor(float(logit_scale)))

    def forward(self, obs):
        logits = self._logits(obs)
        value = self.critic_head(self.critic(obs)).squeeze(-1)
        dist = torch.distributions.Categorical(logits=logits.clamp(-40.0, 40.0))
        return dist, value

    def _logits(self, obs):
        raw = self.actor_head(self.actor(obs))
        if self.mode == "categorical":
            return raw
        if self.mode == "embedding":
            return self.mix(raw)
        return self._physics_logits(obs, raw)

    def _physics_logits(self, obs, raw):
        batch = obs.shape[0]
        newest = obs.reshape(batch, self.history, self.frame_dim)[:, -1, :]
        nk = self.n * self.k
        magnitudes = newest[:, self.k:self.k + nk].reshape(batch, self.n, self.k)
        belief = newest[:, -1].clamp(0.0, 1.0)
        scores = raw[:, :nk].reshape(batch, self.n, self.k)
        log_inr = raw[:, nk:].reshape(batch, self.n, self.k)
        return physics_logits(
            magnitudes, scores, log_inr, belief, self.actions,
            self.rho, self.beta, self.logit_scale, self.jammed,
        )

    @torch.no_grad()
    def act(self, obs_np, deterministic):
        device = self.rho.device
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=device).unsqueeze(0)
        dist, value = self.forward(obs)
        action = torch.argmax(dist.logits, dim=-1) if deterministic else dist.sample()
        logp = dist.log_prob(action)
        return int(action.item()), float(logp.item()), float(value.item())
