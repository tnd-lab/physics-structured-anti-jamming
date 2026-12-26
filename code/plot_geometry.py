"""Geometry of the simulated network, from the node coordinates.

Reads the two position traces (``data_pos_RPGM.csv`` for the Hub and the
pairs, ``data_pos_RWP.csv`` for the jammer) over the epochs (1 s each) of the paper
profile and draws

  (a) the occupied part of the area (x from 300 m): the track of the jammer,
      the track of the Hub, and the pair nodes of every epoch;
  (b) a zoom on the jammer: its trajectory, one dot per epoch;
  (c) a zoom on the group: the trajectory of every node and of the Hub, with
      the links and the labels at the first epoch.

The windows of (b) and (c) are boxed in (a) and joined to their frames.

Writes ``figures/fig_geometry.pdf``.

    python plot_geometry.py
"""
from __future__ import annotations

import numpy as np

from plotting import COL_W, COLORS, MUTED, panel_label, save
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.ticker import MaxNLocator

from network_topology import load_hub_positions, load_positions
from shared_config import load_config

BLUE, RED, BLACK = COLORS["tnd_blue"], COLORS["tnd_red"], COLORS["tnd_black"]
SMALL = 5.8  # annotation size inside the zoom panels (pt)
X_CUT = 300.0  # panel (a) shows x from here to the edge of the area (m)


def square_window(points, margin):
    """Square (center, half-width) that holds ``points`` with ``margin`` metres to spare."""
    low, high = points.min(axis=0), points.max(axis=0)
    return 0.5 * (low + high), 0.5 * float(np.max(high - low)) + margin


def set_window(ax, center, half):
    ax.set(xlim=(center[0] - half, center[0] + half), ylim=(center[1] - half, center[1] + half))
    ax.set_aspect("equal")
    ax.xaxis.set_major_locator(MaxNLocator(3, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(3, integer=True))


def link_zoom(fig, area_ax, zoom_ax):
    """Box the window of ``zoom_ax`` in ``area_ax`` and tie it to the zoom frame."""
    (x0, x1), (y0, y1) = zoom_ax.get_xlim(), zoom_ax.get_ylim()
    area_ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=MUTED, lw=0.7,
                                zorder=4, clip_on=False))
    for y in (y1, y0):
        fig.add_artist(ConnectionPatch(xyA=(x1, y), coordsA=area_ax.transData,
                                       xyB=(x0, y), coordsB=zoom_ax.transData,
                                       color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1))


def start_stop(ax, track, color, size=3.2):
    """Open circle at the first epoch, filled circle at the last."""
    ax.plot(*track[0], "o", color=color, ms=size, mfc="white", mew=0.7, zorder=4)
    ax.plot(*track[-1], "o", color=color, ms=size, mew=0.7, zorder=4)


def plot(cfg, block=0):
    jammer, tx, rx = load_positions(cfg)
    hub = load_hub_positions(cfg)
    n_blocks, n_pairs = tx.shape[:2]
    nodes = np.concatenate([tx, rx], axis=1)

    fig = plt.figure(figsize=(COL_W, 2.9), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=(1.0, 1.25))
    ax_area = fig.add_subplot(grid[:, 0])
    ax_jam = fig.add_subplot(grid[0, 1])
    ax_group = fig.add_subplot(grid[1, 1])

    # (a) Area view: every block of the trace.
    ax = ax_area
    ax.plot(nodes[..., 0].ravel(), nodes[..., 1].ravel(), ".", color=BLUE, ms=1.4, alpha=0.5, mew=0)
    ax.plot(hub[:, 0], hub[:, 1], "-", color=BLACK, lw=0.8, label="Hub track")
    ax.plot(jammer[:, 0], jammer[:, 1], "-", color=RED, lw=1.0, label="Jammer track")
    ax.plot([], [], ".", color=BLUE, ms=3, label="Pair nodes")
    area = float(np.max(cfg["area_m"])) if "area_m" in cfg else 500.0
    # Every node stays in the right part of the area: the empty left part is cut.
    ax.set(xlim=(X_CUT, area), ylim=(0, area), xlabel="$x$ (m)", ylabel="$y$ (m)")
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(X_CUT, area + 1, 100))
    ax.set_yticks(np.linspace(0, area, 6))
    ax.legend(loc="center", handlelength=1.2, bbox_to_anchor=(0.5, 0.52))
    panel_label(ax, "(a)")

    # (b) Zoom on the jammer: one dot per block along its trajectory.
    ax = ax_jam
    set_window(ax, *square_window(jammer, margin=8.0))
    ax.plot(jammer[:, 0], jammer[:, 1], "-", color=RED, lw=0.9)
    ax.plot(jammer[:, 0], jammer[:, 1], ".", color=RED, ms=2.6, mew=0)
    start_stop(ax, jammer, RED)
    step = jammer[-1] - jammer[0]
    away = 6.0 * np.array([step[1], -step[0]]) / max(np.linalg.norm(step), 1e-9)
    for index, text in ((0, r"$t=0$ s"), (-1, rf"$t={n_blocks - 1}$ s")):
        ax.annotate(text, jammer[index], xytext=tuple(away), textcoords="offset points",
                    ha="left" if away[0] >= 0 else "right", va="center", fontsize=SMALL, color=RED)
    panel_label(ax, "(b)")

    # (c) Zoom on the group: trajectories of the nodes and the Hub over the
    # trace, links and labels at the first block.
    ax = ax_group
    center, half = square_window(np.vstack([nodes.reshape(-1, 2), hub]), margin=12.0)
    set_window(ax, center, half)
    ax.set_xlabel("$x$ (m)")
    for index in range(nodes.shape[1]):
        ax.plot(nodes[:, index, 0], nodes[:, index, 1], "-", color=BLUE, lw=0.35, alpha=0.55)
    ax.plot(hub[:, 0], hub[:, 1], "-", color=BLACK, lw=0.7)
    start_stop(ax, hub, BLACK, size=2.6)
    for n in range(n_pairs):
        ax.annotate("", xy=rx[block, n], xytext=tx[block, n],
                    arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.7, mutation_scale=5,
                                    shrinkA=1.8, shrinkB=1.8))
        ax.plot(*tx[block, n], "s", color=BLUE, ms=2.8, mew=0, zorder=4)
        ax.plot(*rx[block, n], "o", color=BLUE, ms=2.8, mfc="white", mew=0.6, zorder=4)

    # Each label takes, among eight directions, the one farthest from every
    # link, the Hub track, and the labels already placed.
    points_per_m = 0.27 * COL_W * 72.0 / (2.0 * half)
    along = np.linspace(0.0, 1.0, 25)[None, :, None]
    links = (tx[block][:, None] + along * (rx[block] - tx[block])[:, None]).reshape(-1, 2)
    obstacles = [links * points_per_m, hub * points_per_m]
    angles = np.deg2rad(np.arange(0, 360, 45))
    ring = 6.5 * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    named = [(rf"$\mathrm{{T}}_{n + 1}$", tx[block, n]) for n in range(n_pairs)]
    named += [(rf"$\mathrm{{R}}_{n + 1}$", rx[block, n]) for n in range(n_pairs)]
    for text, anchor in named:
        blocked = np.concatenate(obstacles, axis=0)
        candidates = anchor * points_per_m + ring
        clearance = np.linalg.norm(candidates[:, None] - blocked[None], axis=2)
        # The label's own link starts at its node: ignore what lies under the marker.
        clearance[clearance < 3.5] = np.inf
        best = int(np.argmax(clearance.min(axis=1)))
        ax.annotate(text, anchor, xytext=tuple(ring[best]), textcoords="offset points",
                    ha="center", va="center", fontsize=SMALL)
        obstacles.append(candidates[best][None])
    ax.annotate("Hub", hub[-1], xytext=(-3.5, 0), textcoords="offset points",
                ha="right", va="center", fontsize=SMALL)
    panel_label(ax, "(c)", loc="lower left")

    link_zoom(fig, ax_area, ax_jam)
    link_zoom(fig, ax_area, ax_group)
    save(fig, "fig_geometry")

    separation = np.linalg.norm(jammer - nodes.mean(axis=1), axis=1)
    return {
        "epochs": int(n_blocks),
        "pair_distance_m": [float(x) for x in np.linalg.norm(tx[block] - rx[block], axis=1)],
        "jammer_path_m": float(np.linalg.norm(np.diff(jammer, axis=0), axis=1).sum()),
        "hub_path_m": float(np.linalg.norm(np.diff(hub, axis=0), axis=1).sum()),
        "jammer_to_group_m": [float(separation.min()), float(separation.max())],
    }


def main():
    print(plot(load_config("paper")), flush=True)


if __name__ == "__main__":
    main()
