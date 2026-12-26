"""Seeded trajectories in the layout of the stored traces.

The paper seed replays ``data_pos_RPGM.csv`` and ``data_pos_RWP.csv``. Every
other seed draws its own trajectories here, one position per geometry epoch
(1 s), with the same mobility models and speed range:

  group   reference-point group mobility (RPGM). The group center follows a
          random waypoint (RWP) walk whose waypoints lie in the area shrunk by
          ``group_radius_m + member_radius_m``. Each node has a fixed offset
          from the center inside the disk of radius ``group_radius_m`` and,
          every epoch, a fresh random displacement drawn uniformly in a disk
          of radius ``member_radius_m``, so no node leaves the area.
  jammer  RWP over the whole area. A waypoint closer than
          ``jammer_standoff_m`` to the group center is redrawn.

Both walks use speeds U(speed_min, speed_max) and pauses U(0, pause_max)
at each waypoint. A row of the group trace holds ten nodes, as in the CSV:
the Hub, a second reference node, then (Tx_n, Rx_n) for n = 1..4. The Hub
and the reference node have offsets uniform in the disk. The two offsets
of pair n are a separation s_n ~ U(40, 60) m apart (the range of the stored
trace), centered on a point uniform in the disk of radius r_g - s_n / 2.
"""
from __future__ import annotations

import numpy as np

GROUP_NODES = 10
PAIR_SEPARATION_M = (40.0, 60.0)


def _disk(rng, radius, size=None):
    """Uniform points in a disk of the given radius."""
    shape = () if size is None else (size,)
    r = radius * np.sqrt(rng.random(shape))
    theta = 2.0 * np.pi * rng.random(shape)
    return np.stack([r * np.cos(theta), r * np.sin(theta)], axis=-1)


class _Waypoint:
    """Random waypoint walk sampled at integer seconds."""

    def __init__(self, rng, start, low, high, speed, pause_max, accept=None):
        self.rng = rng
        self.pos = np.asarray(start, dtype=float)
        self.low = np.asarray(low, dtype=float)
        self.high = np.asarray(high, dtype=float)
        self.speed_range = speed
        self.pause_max = float(pause_max)
        self.accept = accept
        self.pause = 0.0
        self._new_leg(0.0)

    def _new_leg(self, now):
        for _attempt in range(1000):
            target = self.low + (self.high - self.low) * self.rng.random(2)
            if self.accept is None or self.accept(target, now):
                break
        self.target = target
        self.speed = self.rng.uniform(*self.speed_range)

    def advance(self, now, dt=1.0):
        left = float(dt)
        while left > 1e-12:
            if self.pause > 0.0:
                used = min(self.pause, left)
                self.pause -= used
                left -= used
                continue
            step = self.target - self.pos
            dist = float(np.linalg.norm(step))
            reach = self.speed * left
            if reach < dist:
                self.pos = self.pos + step * (reach / dist)
                left = 0.0
            else:
                self.pos = self.target.copy()
                left -= dist / max(self.speed, 1e-9)
                self.pause = self.rng.uniform(0.0, self.pause_max)
                self._new_leg(now + dt - left)
        return self.pos.copy()


def generate_traces(cfg, n_epochs, seed):
    """Jammer track (E, 2) and group track (E, 20) for one seed."""
    rng = np.random.default_rng(int(seed))
    net, mob = cfg["network"], cfg["mobility"]
    area = np.asarray(net["area_m"], dtype=float)
    speed = (float(mob["speed_min_m_s"]), float(mob["speed_max_m_s"]))
    pause_max = float(mob.get("pause_max_s", 1.0))
    r_group = float(mob.get("group_radius_m", 50.0))
    r_member = float(mob.get("member_radius_m", 5.0))
    standoff = float(mob.get("jammer_standoff_m", 100.0))
    n_pairs = int(net["num_pairs"])
    if 2 + 2 * n_pairs > GROUP_NODES:
        raise ValueError("the group trace holds the Hub, one reference node, and four pairs")

    low, high = np.full(2, r_group + r_member), area - r_group - r_member
    center_walk = _Waypoint(rng, low + (high - low) * rng.random(2), low, high, speed, pause_max)

    # Reference offsets, all inside the disk of radius r_group.
    offsets = np.zeros((GROUP_NODES, 2))
    offsets[0] = _disk(rng, r_group)
    offsets[1] = _disk(rng, r_group)
    for pair in range(GROUP_NODES // 2 - 1):
        separation = rng.uniform(*PAIR_SEPARATION_M)
        middle = _disk(rng, r_group - 0.5 * separation)
        theta = 2.0 * np.pi * rng.random()
        half = 0.5 * separation * np.array([np.cos(theta), np.sin(theta)])
        offsets[2 + 2 * pair] = middle + half
        offsets[3 + 2 * pair] = middle - half

    centers = np.empty((n_epochs, 2))
    group = np.empty((n_epochs, GROUP_NODES, 2))
    centers[0] = center_walk.pos
    for epoch in range(n_epochs):
        if epoch:
            centers[epoch] = center_walk.advance(epoch - 1)
        group[epoch] = centers[epoch] + offsets + _disk(rng, r_member, GROUP_NODES)
    group = np.clip(group, 0.0, area)

    def far_from_group(point, now):
        index = min(int(now), n_epochs - 1)
        return float(np.linalg.norm(point - centers[index])) >= standoff

    for _attempt in range(1000):
        start = area * rng.random(2)
        if far_from_group(start, 0.0):
            break
    jammer_walk = _Waypoint(rng, start, np.zeros(2), area, speed, pause_max, far_from_group)
    jammer = np.empty((n_epochs, 2))
    jammer[0] = jammer_walk.pos
    for epoch in range(1, n_epochs):
        jammer[epoch] = jammer_walk.advance(epoch - 1)
    return jammer, group.reshape(n_epochs, 2 * GROUP_NODES)
