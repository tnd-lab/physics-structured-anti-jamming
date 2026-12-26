"""Fixed circular replay buffer shared by the value-based agents."""
from __future__ import annotations

import numpy as np


class Replay:
    """Samples are drawn without replacement.

    ``obs_shape`` is an int for a flat observation or a tuple for a window.
    ``report`` is the detection-report class used by the auxiliary head; the
    other agents leave it at zero.
    """

    def __init__(self, capacity, obs_shape, seed):
        self.capacity = int(capacity)
        shape = (int(obs_shape),) if np.isscalar(obs_shape) else tuple(int(x) for x in obs_shape)
        self.obs = np.zeros((self.capacity, *shape), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, *shape), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.reports = np.zeros(self.capacity, dtype=np.int64)
        self.size = 0
        self.pos = 0
        self.rng = np.random.default_rng(seed)

    def add(self, obs, action, reward, next_obs, report=0):
        self.obs[self.pos] = obs
        self.next_obs[self.pos] = next_obs
        self.actions[self.pos] = int(action)
        self.rewards[self.pos] = float(reward)
        self.reports[self.pos] = int(report)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, count):
        index = self.rng.choice(self.size, int(count), replace=False)
        return {
            "obs": self.obs[index],
            "next_obs": self.next_obs[index],
            "actions": self.actions[index],
            "rewards": self.rewards[index],
            "reports": self.reports[index],
        }

    def __len__(self):
        return self.size
