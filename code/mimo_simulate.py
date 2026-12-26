"""Paper-geometry simulation of independent MIMO pairs.

Each pair has its own precoder, beams, and decoder. The Hub still assigns
the K bands. The legitimate-rate map sees only the unjammed MIMO rate of
each pair on each band. The jammer has one antenna, hears the precoded
transmission, and attacks that pair. The reported map rate uses the MMSE
decoder. A second column keeps the matched decoder while the jammer is on.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from plotting import BOUND_SERIES, COL_W, MK, save
import matplotlib.pyplot as plt

from mimo_link import draw_block, link_rates
from network_topology import NetworkTopology
from paths import RESULTS
from references import mean_ci
from shared_config import load_config

OUT = RESULTS / "mimo"
ARRAYS = (
    (1, 1), (2, 1), (1, 2), (2, 2),
    (4, 4), (8, 4), (4, 8), (8, 8),
)
SQUARE_ARRAYS = ((8, 8), (16, 16), (32, 32), (64, 64))
MIMO_SEED = 9013
# Shape of the PPO update timed below: history 16, hidden 64, rollout 128, 4 epochs.
PPO_HISTORY = 16
PPO_HIDDEN = 64
PPO_ROLLOUT = 128
PPO_EPOCHS = 4


def unique_arrays():
    """Pair sweep followed by the square sweep, 8x8 once."""
    seen = []
    for pair in ARRAYS + SQUARE_ARRAYS:
        if pair not in seen:
            seen.append(pair)
    return seen


def link_table(channels, gains):
    """Rates of every pair on every band. Each link is scored once per block."""
    h, g, q = channels
    rho_d, rho_j, rho_q = gains
    n, k = h.shape[:2]
    unjammed = np.empty((n, k), dtype=float)
    mmse = np.empty((n, k), dtype=float)
    naive = np.empty((n, k), dtype=float)
    heard = np.empty((n, k), dtype=float)
    # log2 det(R_v) = log2(1 + rho_Q ||q||^2): the most the jammer can remove.
    bound = np.log2(1.0 + np.asarray(rho_q, dtype=float)[:, None] * np.sum(np.abs(q) ** 2, axis=-1))
    for pair in range(n):
        for band in range(k):
            rates = link_rates(
                h[pair, band], g[pair, band], q[pair, band],
                float(rho_d[pair]), float(rho_j[pair]), float(rho_q[pair]),
            )
            unjammed[pair, band] = rates["unjammed"]
            mmse[pair, band] = rates["jammed_mmse"]
            naive[pair, band] = rates["jammed_naive"]
            heard[pair, band] = rates["overheard"]
    return unjammed, mmse, naive, heard, bound


def allocation_rates(table, actions):
    """Sum rate of every collision-free allocation from a link table.

    Returns (off, on_mmse, on_naive, inr_bound), one entry per row of
    ``actions``. The jammer attacks the pair it hears best on its assigned
    band; ``inr_bound`` is log2(1 + rho_Q ||q||^2) of that link.
    """
    unjammed, mmse, naive, heard, bound = table
    actions = np.asarray(actions, dtype=int)
    pairs = np.arange(actions.shape[1])
    rows = np.arange(actions.shape[0])
    selected = unjammed[pairs, actions]
    off = selected.sum(axis=1)
    target = np.argmax(heard[pairs, actions], axis=1)
    clean = off - selected[rows, target]
    on_mmse = clean + mmse[pairs, actions][rows, target]
    on_naive = clean + naive[pairs, actions][rows, target]
    return off, on_mmse, on_naive, bound[pairs, actions][rows, target]


def trace_mean(activity, off, on):
    active = np.asarray(activity, dtype=bool)
    return float(np.where(active, on, off).mean())


def simulate_array(topo, mt, mr, seed, verbose=True):
    rng = np.random.default_rng(seed)
    actions = topo.actions
    identity = np.arange(topo.n, dtype=int)
    identity_index = int(np.where(np.all(actions == identity, axis=1))[0][0])
    n_blocks = topo.h.shape[0]
    rows = []
    block_seconds = []
    for block in range(n_blocks):
        gains = topo.avg_snr(block)
        started = time.perf_counter()
        channels = draw_block(rng, topo.n, topo.k, mt, mr)
        table = link_table(channels, gains)
        off, on_mmse, on_naive, inr_bound = allocation_rates(table, actions)
        block_seconds.append(time.perf_counter() - started)
        activity = topo.activity[block]
        map_index = int(np.argmax(off))
        oracle = trace_mean(activity, float(off.max()), float(on_mmse.max()))
        rate_map = trace_mean(activity, float(off[map_index]), float(on_mmse[map_index]))
        naive = trace_mean(activity, float(off[map_index]), float(on_naive[map_index]))
        identity_rate = trace_mean(
            activity, float(off[identity_index]), float(on_mmse[identity_index]))
        active = float(np.mean(activity))
        damage = off - on_mmse
        rows.append({
            # On-state bounds on the map's regret, weighted by the on fraction.
            "bound_gap": active * float(damage[map_index] - damage.min()),
            "bound_damage": active * float(damage[map_index]),
            "bound_inr": active * float(inr_bound[map_index]),
            "oracle": oracle,
            "rate_map": rate_map,
            "naive": naive,
            "identity": identity_rate,
            "hard": bool(np.argmax(on_mmse) != map_index),
        })
        if verbose and (n_blocks <= 50 or (block + 1) % (n_blocks // 10) == 0):
            print(f"[mimo] {mt}x{mr} block {block + 1}/{n_blocks}  map {rate_map:.3f}  "
                  f"naive {naive:.3f}  identity {identity_rate:.3f}  full CSI {oracle:.3f}", flush=True)
    def mean(key):
        return float(np.mean([row[key] for row in rows]))

    oracle = mean("oracle")
    rate_map = mean("rate_map")
    identity = mean("identity")
    gap = oracle - identity
    closed = (rate_map - identity) / gap if abs(gap) > 1e-9 else float("nan")
    return {
        "mt": mt,
        "mr": mr,
        "label": f"{mt}x{mr}",
        "oracle": oracle,
        "rate_map_mmse": rate_map,
        "rate_map_naive": mean("naive"),
        "identity": identity,
        "gap_closed": closed,
        "regret": oracle - rate_map,
        "bound_gap": mean("bound_gap"),
        "bound_damage": mean("bound_damage"),
        "bound_inr": mean("bound_inr"),
        "n_hard_blocks": int(sum(row["hard"] for row in rows)),
        "n_blocks": n_blocks,
        "seconds_per_block": float(np.mean(block_seconds)),
        "per_block": rows,
    }


def _ppo_update_ms(obs_dim, repeats=8):
    """Wall time of one PPO update of the paper shape. The action count stays 120."""
    import torch
    import torch.nn as nn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trunk = nn.Sequential(
        nn.Linear(obs_dim, PPO_HIDDEN),
        nn.Tanh(),
        nn.Linear(PPO_HIDDEN, PPO_HIDDEN),
        nn.Tanh(),
    ).to(device)
    actor = nn.Linear(PPO_HIDDEN, 120).to(device)
    critic = nn.Linear(PPO_HIDDEN, 1).to(device)
    optimizer = torch.optim.Adam(
        list(trunk.parameters()) + list(actor.parameters()) + list(critic.parameters()),
        lr=1e-4,
    )
    obs = torch.randn(PPO_ROLLOUT, obs_dim, device=device)
    actions = torch.randint(0, 120, (PPO_ROLLOUT,), device=device)
    advantages = torch.randn(PPO_ROLLOUT, device=device)
    returns = torch.randn(PPO_ROLLOUT, device=device)
    old_logp = torch.zeros(PPO_ROLLOUT, device=device)

    def one_update():
        for _epoch in range(PPO_EPOCHS):
            hidden = trunk(obs)
            logits = actor(hidden).clamp(-40.0, 40.0)
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(actions)
            ratio = (logp - old_logp).exp()
            clipped = ratio.clamp(0.8, 1.2)
            policy_loss = -torch.minimum(ratio * advantages, clipped * advantages).mean()
            value = critic(hidden).squeeze(-1)
            loss = policy_loss - 0.01 * dist.entropy().mean() + 0.5 * (value - returns).pow(2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    for _warm in range(2):
        one_update()
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    for _repeat in range(repeats):
        one_update()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - started) * 1000.0 / repeats
    n_param = sum(p.numel() for p in trunk.parameters())
    n_param += sum(p.numel() for p in actor.parameters())
    n_param += sum(p.numel() for p in critic.parameters())
    return {
        "device": str(device),
        "obs_dim": int(obs_dim),
        "parameters": int(n_param),
        "ms_per_update": float(elapsed_ms),
    }


def learning_cost(topo, arrays):
    """Compare a rate observation with a raw-channel observation.

    The rate observation replaces each |h| by that pair's unjammed MIMO
    rate, so its width is the scalar-trace width at every array size. The raw
    observation stacks real and imaginary entries of every legitimate H.
    """
    n, k = topo.n, topo.k
    # A frame is K occupancy + 1 report + N*K channel features, plus belief.
    rate_frame = k + 1 + n * k + 1
    rate = _ppo_update_ms(PPO_HISTORY * rate_frame)
    rows = []
    for row in arrays:
        raw_features = 2 * n * k * row["mt"] * row["mr"]
        raw_frame = k + 1 + raw_features + 1
        timed = _ppo_update_ms(PPO_HISTORY * raw_frame)
        rows.append({
            "label": row["label"],
            "raw_obs_dim": timed["obs_dim"],
            "raw_parameters": timed["parameters"],
            "raw_ms_per_update": timed["ms_per_update"],
            "seconds_per_block": row["seconds_per_block"],
        })
    return {
        "action_count": int(topo.actions.shape[0]),
        "rollout": PPO_ROLLOUT,
        "epochs": PPO_EPOCHS,
        "rate_observation": rate,
        "note": (
            "The update count does not depend on the arrays when the actor sees "
            "the NK unjammed rates. Raw CSI only enlarges the first layer. "
            "Block seconds are the one SVD pass that builds those rates."
        ),
        "arrays": rows,
    }


def seed_sweep(topo, n_seeds):
    """Regret of the MMSE rate map and its bounds over independent Rayleigh draws."""
    names = ("regret", "bound_gap", "bound_damage", "bound_inr", "gap_closed", "relative_regret")
    out = []
    for mt, mr in unique_arrays():
        runs = [simulate_array(topo, mt, mr, MIMO_SEED + index, verbose=False) for index in range(n_seeds)]
        for run in runs:
            run["relative_regret"] = run["regret"] / run["oracle"]
        row = {"label": f"{mt}x{mr}", "mt": mt, "mr": mr, "seeds": n_seeds}
        for name in names:
            mean, half = mean_ci([run[name] for run in runs])
            row[name] = {"mean": mean, "ci95": half}
        row["bounds_hold"] = bool(all(
            run["regret"] <= run["bound_gap"] + 1e-9 <= run["bound_damage"] + 2e-9 <= run["bound_inr"] + 3e-9
            for run in runs))
        out.append(row)
        print(f"[mimo] seeds {row['label']:6s} regret {row['regret']['mean']:.4f}±{row['regret']['ci95']:.4f}  "
              f"bounds {row['bound_gap']['mean']:.3f} / {row['bound_damage']['mean']:.3f} / "
              f"{row['bound_inr']['mean']:.3f}  gap closed {row['gap_closed']['mean']:.3f}  "
              f"hold {row['bounds_hold']}", flush=True)
    return out


BOUND_LABEL = {
    "bound_inr": r"Bound: $\pi_{\mathrm{on}}\log_2(1+\rho_{\mathrm{Q}}\|\mathbf{q}\|^2)$",
    "bound_damage": "Bound: damage on the map",
    "bound_gap": "Bound: damage spread",
    "regret": "Sum-rate loss of the MMSE rate map",
}


def plot(rows):
    labels = [row["label"].replace("x", r"$\times$") for row in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(COL_W, 2.2), constrained_layout=True)
    for name, color, ls, marker in BOUND_SERIES:
        mean = np.asarray([row[name]["mean"] for row in rows])
        half = np.asarray([row[name]["ci95"] for row in rows])
        ax.errorbar(x, mean, yerr=half, color=color, ls=ls, marker=marker, capsize=1.2,
                    elinewidth=0.5, capthick=0.5, label=BOUND_LABEL[name], **MK)
    ax.set_yscale("symlog", linthresh=1e-2)
    ax.set_xticks(x, labels, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_xlabel(r"Transmit antennas $\times$ receive antennas")
    ax.set_ylabel("Below full CSI (b/s/Hz)")
    fig.legend(loc="outside upper center", ncol=2)
    save(fig, "fig_mimo")


def _report(summary):
    print("[mimo] ARRAY  identity  matched  map_mmse  full_csi  gap  hard", flush=True)
    for row in summary["arrays"]:
        print(
            f"[mimo] {row['label']:6s}  {row['identity']:.3f}  {row['rate_map_naive']:.3f}  "
            f"{row['rate_map_mmse']:.3f}  {row['oracle']:.3f}  "
            f"{row['gap_closed']:.3f}  {row['n_hard_blocks']}/{row['n_blocks']}",
            flush=True,
        )
    learning = summary["learning"]
    rate = learning["rate_observation"]
    print(
        f"[mimo] PPO update on the rate observation: dim={rate['obs_dim']}  "
        f"{rate['ms_per_update']:.2f} ms on {rate['device']}",
        flush=True,
    )
    for row in learning["arrays"]:
        print(
            f"[mimo] raw-CSI update {row['label']:6s}  link table {1000.0 * row['seconds_per_block']:.1f} ms/block  "
            f"dim={row['raw_obs_dim']}  params={row['raw_parameters']}  {row['raw_ms_per_update']:.2f} ms",
            flush=True,
        )


def main():
    """Pair sweep and square sweep. Each array restarts the Rayleigh seed."""
    parser = argparse.ArgumentParser(description="MIMO rate-map sweeps")
    parser.add_argument("--seeds", type=int, default=10, help="Rayleigh draws for the regret figure")
    args = parser.parse_args()
    cfg = load_config("paper")
    topo = NetworkTopology(cfg)
    rows = {pair: simulate_array(topo, pair[0], pair[1], MIMO_SEED) for pair in unique_arrays()}
    OUT.mkdir(parents=True, exist_ok=True)
    for array_list, summary_name in ((ARRAYS, "summary.json"), (SQUARE_ARRAYS, "summary_square.json")):
        arrays = [rows[pair] for pair in array_list]
        summary = {
            "seed": int(cfg["seed"]),
            "mimo_seed": MIMO_SEED,
            "jammer_antennas": 1,
            "small_scale": "i.i.d. Rayleigh per antenna, E[|entry|^2]=1",
            "large_scale": "paper-profile geometry and shadowing, seed 13, frequency-flat",
            "activity": "paper-profile two-state Markov chain",
            "decoder": "MMSE on an attacked band; matched SVD decoder is the comparison column",
            "precoder": "equal power on ns=min(Mt,Mr) right singular vectors",
            "arrays": arrays,
            "learning": learning_cost(topo, arrays),
        }
        (OUT / summary_name).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _report(summary)
    sweep = seed_sweep(topo, args.seeds)
    (OUT / "seed_sweep.json").write_text(json.dumps(sweep, indent=2), encoding="utf-8")
    plot(sweep)
    print("[mimo] SIM_DONE", flush=True)


if __name__ == "__main__":
    main()
