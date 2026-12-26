"""Immediate-rate map used as the actor's feasibility layer.

For an allocation a,

    r(a) = sum_n R_{n,a_n} - b * sum_n xi_n(a) * D_{n,a_n},

where R is the unjammed rate from the observed legitimate channel, D is the
SINR damage of a learned interference-to-noise ratio, xi is a soft reactive
target (softmax over the learned sensing scores of the chosen bands), and b
is the activity belief. With J jammed bands the soft target is the
probability that a pair is among the first J draws of a Plackett-Luce
ranking with the same weights, which sums to J over the pairs and tends to
the hard top-J indicator as beta grows. The environment still returns the
measured sum rate.
This layer only turns the actor's continuous scores into a distribution over
the collision-free allocations.

``hard_values`` is the same expression with a hard argmax and the true
sensing SNR and INR. It is the oracle used to check the map against
``NetworkEnv.evaluate``.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import permutations

import numpy as np
import torch


def unjammed_rates(magnitudes, rho):
    """R_{n,k} = log2(1 + rho |h_{n,k}|^2). magnitudes has shape (N, K)."""
    snr = float(rho) * np.square(np.asarray(magnitudes, dtype=float))
    return np.log2(1.0 + snr)


def _select(table, actions):
    """table (N, K), actions (A, N) -> (A, N) with entry (a, n) = table[n, actions[a, n]]."""
    pair = np.arange(table.shape[0])
    return table[pair, actions]


def hard_values(rates, sensed_snr, inr, active, actions):
    """Exact jammed sum rate of every allocation.

    ``rates``, ``sensed_snr`` and ``inr`` are (N, K). ``actions`` is (A, N).
    ``active`` is the true on/off bit. Ties in the overheard SNR break toward
    the lowest pair index, matching ``np.argmax``.
    """
    selected_rate = _select(rates, actions)
    selected_snr = np.exp2(selected_rate) - 1.0
    selected_inr = _select(inr, actions)
    jammed = np.log2(1.0 + selected_snr / (1.0 + selected_inr))
    out = selected_rate.copy()
    if active:
        target = np.argmax(_select(sensed_snr, actions), axis=1)
        rows = np.arange(actions.shape[0])
        out[rows, target] = jammed[rows, target]
    return out.sum(axis=1)


@lru_cache(maxsize=None)
def _rankings(n, jammed):
    """Ordered J-prefixes of a ranking of n pairs.

    Returns ``(prefixes, available, member)``: ``prefixes`` (P, J) lists the
    pairs drawn, ``available[p, t, m]`` is True if pair m can still be drawn at
    step t of prefix p, and ``member[p, m]`` is 1 if pair m is in prefix p.
    """
    prefixes = np.asarray(list(permutations(range(n), jammed)), dtype=np.int64)
    available = np.ones((len(prefixes), jammed, n), dtype=bool)
    member = np.zeros((len(prefixes), n))
    for index, prefix in enumerate(prefixes):
        for step in range(1, jammed):
            available[index, step:, prefix[step - 1]] = False
        member[index, prefix] = 1.0
    return prefixes, available, member


def top_j_inclusion(z, jammed):
    """Pr(pair n is among the first J draws without replacement), weights exp(z).

    NumPy reference. ``z`` has shape (..., N); the result has the same shape,
    sums to J over the last axis, and equals softmax(z) for J = 1.
    """
    z = np.asarray(z, dtype=float)
    n, jammed = z.shape[-1], int(jammed)
    if jammed >= n:
        return np.ones_like(z)
    prefixes, available, member = _rankings(n, jammed)
    masked = np.where(available, z[..., None, None, :], -np.inf)          # (..., P, J, N)
    top = masked.max(axis=-1, keepdims=True)
    log_norm = (top + np.log(np.exp(masked - top).sum(axis=-1, keepdims=True)))[..., 0]
    log_prob = (z[..., prefixes] - log_norm).sum(axis=-1)                 # (..., P)
    return np.exp(log_prob) @ member


_TORCH_RANKINGS = {}


def top_j_inclusion_torch(z, jammed):
    """PyTorch version of ``top_j_inclusion`` for z of shape (..., N)."""
    n, jammed = z.shape[-1], int(jammed)
    if jammed >= n:
        return torch.ones_like(z)
    key = (n, jammed, z.device, z.dtype)
    if key not in _TORCH_RANKINGS:
        prefixes, available, member = _rankings(n, jammed)
        _TORCH_RANKINGS[key] = (
            torch.as_tensor(prefixes, device=z.device),
            torch.as_tensor(available, device=z.device),
            torch.as_tensor(member, dtype=z.dtype, device=z.device),
        )
    prefixes, available, member = _TORCH_RANKINGS[key]
    masked = z[..., None, None, :].masked_fill(~available, float("-inf"))
    log_prob = (z[..., prefixes] - torch.logsumexp(masked, dim=-1)).sum(dim=-1)
    return log_prob.exp() @ member


def soft_values(rates, scores, log_inr, belief, actions, beta, jammed=1):
    """Smoothed immediate rate, one row per allocation. NumPy reference."""
    selected_rate = _select(rates, actions)
    selected_score = _select(scores, actions)
    log_inr = 20.0 * np.tanh(np.asarray(log_inr, dtype=float) / 20.0)
    iota = np.exp(_select(log_inr, actions))
    snr = np.exp2(selected_rate) - 1.0
    damage = selected_rate - np.log2(1.0 + snr / (1.0 + iota))
    damage = np.maximum(damage, 0.0)
    z = float(beta) * selected_score
    if int(jammed) > 1:
        xi = top_j_inclusion(z, jammed)
    else:
        z = z - z.max(axis=1, keepdims=True)
        xi = np.exp(z)
        xi = xi / xi.sum(axis=1, keepdims=True)
    return selected_rate.sum(axis=1) - float(belief) * (xi * damage).sum(axis=1)


def _gather(table, actions):
    """table (B, N, K), actions (A, N) long -> (B, A, N)."""
    batch, _pairs, bands = table.shape
    n_actions, pairs = actions.shape
    expanded = table.unsqueeze(1).expand(batch, n_actions, pairs, bands)
    index = actions.view(1, n_actions, pairs, 1).expand(batch, n_actions, pairs, 1)
    return expanded.gather(-1, index).squeeze(-1)


def physics_logits(magnitudes, scores, log_inr, belief, actions, rho, beta, scale, jammed=1):
    """Categorical logits, equal to ``scale`` times the soft immediate rate.

    magnitudes, scores, log_inr: (B, N, K). belief: (B,). actions: (A, N).
    """
    rates = torch.log2(1.0 + rho * magnitudes.square())
    log_inr = 20.0 * torch.tanh(log_inr / 20.0)
    selected_rate = _gather(rates, actions)
    selected_score = _gather(scores, actions)
    iota = _gather(log_inr, actions).exp()
    snr = torch.exp2(selected_rate) - 1.0
    damage = (selected_rate - torch.log2(1.0 + snr / (1.0 + iota))).clamp(min=0.0)
    z = beta * selected_score
    if int(jammed) > 1:
        xi = top_j_inclusion_torch(z, jammed)
    else:
        z = z - z.amax(dim=-1, keepdim=True)
        xi = torch.softmax(z, dim=-1)
    immediate = selected_rate.sum(dim=-1) - belief[:, None] * (xi * damage).sum(dim=-1)
    return scale * immediate
