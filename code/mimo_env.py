"""One coherence block of independent MIMO pairs, with the scalar observation layout.

The NK channel features are unjammed MIMO rates divided by ``rate_scale``.
The reward is the MMSE sum rate of the reactive one-antenna jammer.
"""
from __future__ import annotations

import numpy as np

from mimo_link import draw_block
from mimo_simulate import allocation_rates, link_table, trace_mean


def rate_scale_for(mt, mr):
    """Keep the MLP input near a few bits. The physics head multiplies back."""
    return float(max(int(mt), int(mr), 1))


def build_tables(topo, mt, mr, seed):
    """One link table per block. The Rayleigh seed restarts for this array."""
    rng = np.random.default_rng(int(seed))
    tables = []
    for block in range(topo.h.shape[0]):
        channels = draw_block(rng, topo.n, topo.k, int(mt), int(mr))
        tables.append(link_table(channels, topo.avg_snr(block)))
    return tables


def block_references(table, actions, activity, n_pairs):
    """Rate map, identity, and per-step full CSI on one block."""
    off, on, _naive, _bound = allocation_rates(table, actions)
    identity = np.arange(n_pairs, dtype=int)
    identity_index = int(np.where(np.all(actions == identity, axis=1))[0][0])
    map_index = int(np.argmax(off))
    return {
        "map_index": map_index,
        "identity_index": identity_index,
        "rate_map": trace_mean(activity, float(off[map_index]), float(on[map_index])),
        "identity": trace_mean(activity, float(off[identity_index]), float(on[identity_index])),
        "full_csi": trace_mean(activity, float(off.max()), float(on.max())),
        "hard": bool(np.argmax(on) != map_index),
    }


class MimoBlockEnv:
    """Same step API as ``NetworkEnv``, so the PPO passes run unchanged."""

    def __init__(self, cfg, table, actions, activity_trace, seed, rate_scale):
        self.cfg = cfg
        self.table = table
        self.unjammed, self.mmse, _naive, self.heard, _bound = table
        self.actions = np.asarray(actions, dtype=int)
        self.n = int(self.unjammed.shape[0])
        self.k = int(self.unjammed.shape[1])
        self.activity_trace = np.asarray(activity_trace, dtype=bool).reshape(-1)
        self.seed = int(seed)
        self.rate_scale = float(rate_scale)
        self.rng = np.random.default_rng(self.seed)
        self.activity_index = 0
        self.last_allocation = np.full(self.n, -1, dtype=int)
        self.last_jammed = -1

    @property
    def observation_size(self):
        return self.k + 1 + self.n * self.k

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.activity_index = 0
        self.last_allocation = np.full(self.n, -1, dtype=int)
        self.last_jammed = -1
        return self.observation()

    def observation(self):
        occupancy = np.zeros(self.k, dtype=float)
        assigned = self.last_allocation >= 0
        occupancy[self.last_allocation[assigned]] = (np.arange(self.n)[assigned] + 1) / self.n
        report = (self.last_jammed + 1) / self.k
        rates = self.unjammed.reshape(-1) / self.rate_scale
        return np.concatenate([occupancy, rates, [report]])

    def evaluate(self, action_index, active=None):
        allocation = self.actions[int(action_index)]
        pairs = np.arange(self.n)
        off = float(self.unjammed[pairs, allocation].sum())
        target = int(np.argmax(self.heard[pairs, allocation]))
        band = int(allocation[target])
        if active is None:
            active = bool(self.activity_trace[self.activity_index])
        if not active:
            return allocation, off, -1
        reward = off - float(self.unjammed[target, band]) + float(self.mmse[target, band])
        return allocation, float(reward), band

    def step(self, action_index):
        if self.activity_index >= len(self.activity_trace):
            raise RuntimeError("activity trace exhausted")
        active = bool(self.activity_trace[self.activity_index])
        allocation, reward, jammed_band = self.evaluate(action_index, active=active)
        self.activity_index += 1
        detect = self.cfg.get("detection", {})
        p_md = float(detect.get("miss_probability", 0.0))
        p_fa = float(detect.get("false_alarm_probability", 0.0))
        if jammed_band < 0:
            reported = int(self.rng.integers(self.k)) if self.rng.random() < p_fa else -1
        elif self.rng.random() < p_md:
            reported = -1
        elif self.rng.random() < p_fa and self.k > 1:
            reported = int(self.rng.choice([b for b in range(self.k) if b != jammed_band]))
        else:
            reported = jammed_band
        self.last_allocation = allocation
        self.last_jammed = reported
        return self.observation(), reward, jammed_band
