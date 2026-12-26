"""PPO actor for the MIMO rate observation.

Physics mode reads the unjammed MIMO rates already stored in the frame.
Zero scores and zero log-damage add the same penalty to every allocation,
so the greedy action is the legitimate-rate map. Logits are centered on the
best allocation: a 64x64 sum rate would otherwise saturate the logit clamp.
"""
from __future__ import annotations

import itertools

import numpy as np
import torch

from physics import _gather
from policy import ActorCritic


def mimo_physics_logits(rates, scores, log_damage, belief, actions, beta, scale):
    """``rates`` are true unjammed rates, shape (B, N, K)."""
    log_damage = 20.0 * torch.tanh(log_damage / 20.0)
    damage = log_damage.exp()
    selected_rate = _gather(rates, actions)
    selected_score = _gather(scores, actions)
    selected_damage = _gather(damage, actions)
    z = beta * selected_score
    z = z - z.amax(dim=-1, keepdim=True)
    xi = torch.softmax(z, dim=-1)
    immediate = selected_rate.sum(dim=-1) - belief[:, None] * (xi * selected_damage).sum(dim=-1)
    return scale * (immediate - immediate.amax(dim=-1, keepdim=True))


class MimoActorCritic(ActorCritic):
    def __init__(self, *args, rate_scale, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("rate_scale", torch.tensor(float(rate_scale)))

    def _physics_logits(self, obs, raw):
        batch = obs.shape[0]
        newest = obs.reshape(batch, self.history, self.frame_dim)[:, -1, :]
        nk = self.n * self.k
        rates = newest[:, self.k:self.k + nk].reshape(batch, self.n, self.k) * self.rate_scale
        belief = newest[:, -1].clamp(0.0, 1.0)
        scores = raw[:, :nk].reshape(batch, self.n, self.k)
        log_damage = raw[:, nk:].reshape(batch, self.n, self.k)
        return mimo_physics_logits(
            rates, scores, log_damage, belief, self.actions, self.beta, self.logit_scale,
        )


def zero_damage_matches_rate_map(n=4, k=5, seed=3):
    """At zero actor output the greedy allocation is the unjammed rate map."""
    rng = np.random.default_rng(seed)
    rates_np = rng.random((n, k)) * 8.0
    actions_np = np.asarray(list(itertools.permutations(range(k), n)), dtype=np.int64)
    rates = torch.tensor(rates_np, dtype=torch.float32).unsqueeze(0)
    scores = torch.zeros(1, n, k)
    log_damage = torch.zeros(1, n, k)
    belief = torch.tensor([0.4])
    actions = torch.tensor(actions_np, dtype=torch.long)
    logits = mimo_physics_logits(rates, scores, log_damage, belief, actions, beta=5.0, scale=1.0)
    chosen = int(torch.argmax(logits, dim=-1))
    sums = rates_np[np.arange(n), actions_np].sum(axis=1)
    return chosen == int(np.argmax(sums))
