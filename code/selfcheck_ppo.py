"""Checks for the physics map and a one-block PPO step of each mode.

    python selfcheck.py
"""
from __future__ import annotations

import numpy as np
import torch

from belief import predict_belief
from physics import (hard_values, physics_logits, soft_values, top_j_inclusion,
                     top_j_inclusion_torch, unjammed_rates)
from policy import ActorCritic
import ec_theory as eca
from network_topology import NetworkEnv, NetworkTopology
from ppo import PPOConfig, run
from shared_config import load_config


def _check(name, cond):
    if not cond:
        raise AssertionError(name)
    print(f"[selfcheck] {name}", flush=True)


def check_belief():
    attack = predict_belief(0.5, False, 0.9, 0.8, 0.0, 0.0)
    null = predict_belief(0.5, True, 0.9, 0.8, 0.0, 0.0)
    _check("perfect detector: attack -> p_11", abs(attack - 0.9) < 1e-9)
    _check("perfect detector: null -> 1-p_00", abs(null - 0.2) < 1e-9)


def check_map_matches_environment():
    cfg = load_config("paper")
    topo = NetworkTopology(cfg)
    env = NetworkEnv(cfg, topo.h[0], topo.g[0], topo.q[0], seed=0, activity_trace=topo.activity[0])
    rates = unjammed_rates(env.h, env.rho)
    sensed = env.rho * np.square(env.g)
    inr = env.rho_q * np.square(env.q)
    for active in (False, True):
        predicted = hard_values(rates, sensed, inr, active, env.actions)
        for index in range(len(env.actions)):
            _allocation, reward, _band = env.evaluate(index, active=active)
            if abs(predicted[index] - reward) > 1e-5:
                raise AssertionError(f"hard map mismatch at action {index}, active={active}")
        _check(f"hard map matches evaluate (active={active})", True)
    idle = soft_values(rates, np.zeros_like(rates), np.zeros_like(rates), 0.0, env.actions, 5.0)
    _check("belief 0 ignores the jammer", np.allclose(idle, hard_values(rates, sensed, inr, False, env.actions)))


def check_top_j_target():
    """The J-band soft target is the Plackett-Luce top-J inclusion probability."""
    rng = np.random.default_rng(3)
    z = rng.normal(size=(6, 4)) * 2.0
    for jammed in (1, 2, 3, 4):
        xi = top_j_inclusion(z, jammed)
        _check(f"top-{jammed} target sums to J", np.allclose(xi.sum(axis=-1), jammed))
        _check(f"top-{jammed} target lies in [0, 1]", np.all(xi >= -1e-12) and np.all(xi <= 1.0 + 1e-12))
        _check(f"top-{jammed} target is J/N for flat scores",
               np.allclose(top_j_inclusion(np.zeros((2, 4)), jammed), jammed / 4.0))
        torch_xi = top_j_inclusion_torch(torch.tensor(z, dtype=torch.float64), jammed).numpy()
        _check(f"top-{jammed} target: torch matches numpy", np.allclose(torch_xi, xi, atol=1e-10))
        sharp = top_j_inclusion(1e3 * z, jammed)
        hard = np.zeros_like(z)
        np.put_along_axis(hard, np.argsort(-z, axis=-1)[:, :jammed], 1.0, axis=-1)
        _check(f"top-{jammed} target tends to the hard top-J rule", np.allclose(sharp, hard, atol=1e-6))
    _check("top-1 target is the softmax", np.allclose(
        top_j_inclusion(z, 1), np.exp(z) / np.exp(z).sum(axis=-1, keepdims=True)))
    # Gumbel top-k draws are Plackett-Luce rankings: compare the inclusion frequencies.
    draws = 200000
    row = z[0]
    order = np.argsort(-(row + rng.gumbel(size=(draws, row.size))), axis=1)
    for jammed in (2, 3):
        frequency = np.zeros(row.size)
        np.add.at(frequency, order[:, :jammed].ravel(), 1.0)
        frequency /= draws
        _check(f"top-{jammed} target matches Plackett-Luce sampling",
               np.max(np.abs(frequency - top_j_inclusion(row, jammed))) < 5e-3)
    big = torch.tensor(50.0 * z, dtype=torch.float32, requires_grad=True)
    top_j_inclusion_torch(big, 2).sum(dim=-1).pow(2).sum().backward()
    _check("top-J target has finite gradients at sharp scores", bool(torch.isfinite(big.grad).all()))


def check_statistical_references():
    """Exact jammer statistics of the oracle, and the order of the references."""
    import copy
    from references import attack_law, statistical_references, trace_references
    cfg = load_config("paper")
    topo = NetworkTopology(cfg)
    rng = np.random.default_rng(5)
    _rho_d, rho_j, _rho_q = topo.avg_snr(0)
    pairs = np.arange(topo.n)
    sensed = rho_j[None, :, None] * rng.gamma(topo.m_j[0], topo.omega / topo.m_j[0], size=(40000, topo.n, topo.k))
    rank = np.argsort(np.argsort(-sensed[:, pairs, topo.actions], axis=2), axis=2)
    for jammed in (1, 2, 3):
        attack = attack_law(topo, 0, jammed)
        _check(f"exact attack law sums to J={jammed}", np.allclose(attack.sum(axis=1), jammed, atol=1e-4))
        _check(f"exact attack law matches Monte Carlo, J={jammed}",
               np.max(np.abs(attack - (rank < jammed).mean(axis=0))) < 0.015)
    activity = np.asarray(topo.activity, dtype=bool)[:100]
    rate_map, oracle, _hard, _identity = trace_references(cfg, topo, activity)
    refs = statistical_references(cfg, topo, activity)
    _check("statistical oracle and causal CSI never exceed full CSI",
           bool(np.all(refs["stat_map"] <= oracle + 1e-9) and np.all(refs["causal_csi"] <= oracle + 1e-9)))
    quiet = copy.deepcopy(cfg)
    quiet["network"]["jammer_power_dbm"] = -100.0
    quiet_topo = NetworkTopology(quiet)
    rate_map, oracle, _hard, _identity = trace_references(quiet, quiet_topo, activity)
    refs = statistical_references(quiet, quiet_topo, activity)
    _check("without jamming the references coincide",
           np.allclose(refs["stat_map"], rate_map) and np.allclose(refs["causal_csi"], oracle))


def check_torch_matches_numpy():
    rng = np.random.default_rng(0)
    n, k, batch, n_actions = 4, 5, 3, 8
    actions_np = rng.integers(0, k, size=(n_actions, n))
    magnitudes = rng.random((batch, n, k)) + 0.1
    scores = rng.normal(size=(batch, n, k))
    log_inr = rng.normal(size=(batch, n, k))
    belief = rng.random(batch)
    rho, beta, scale = 2.5, 5.0, 1.0
    rates = np.log2(1.0 + rho * np.square(magnitudes))
    numpy_rows = [
        soft_values(rates[b], scores[b], log_inr[b], belief[b], actions_np, beta) for b in range(batch)
    ]
    torch_rows = physics_logits(
        torch.tensor(magnitudes, dtype=torch.float32),
        torch.tensor(scores, dtype=torch.float32),
        torch.tensor(log_inr, dtype=torch.float32),
        torch.tensor(belief, dtype=torch.float32),
        torch.tensor(actions_np, dtype=torch.long),
        torch.tensor(rho), torch.tensor(beta), torch.tensor(scale),
    )
    gap = np.max(np.abs(torch_rows.detach().numpy() / scale - np.stack(numpy_rows)))
    _check("torch physics matches numpy", gap < 1e-5)
    for jammed in (2, 3):
        numpy_rows = [soft_values(rates[b], scores[b], log_inr[b], belief[b], actions_np, beta, jammed)
                      for b in range(batch)]
        torch_rows = physics_logits(
            torch.tensor(magnitudes, dtype=torch.float32), torch.tensor(scores, dtype=torch.float32),
            torch.tensor(log_inr, dtype=torch.float32), torch.tensor(belief, dtype=torch.float32),
            torch.tensor(actions_np, dtype=torch.long), torch.tensor(rho), torch.tensor(beta),
            torch.tensor(scale), jammed,
        )
        gap = np.max(np.abs(torch_rows.detach().numpy() / scale - np.stack(numpy_rows)))
        _check(f"torch physics matches numpy, J={jammed}", gap < 1e-5)


def check_damage_bounds():
    rates = np.array([[1.0, 2.0], [0.5, 3.0]])
    scores = np.zeros_like(rates)
    for log_inr in (-20.0, 0.0, 20.0):
        values = soft_values(rates, scores, np.full_like(rates, log_inr), 1.0, np.array([[0, 1], [1, 0]]), 5.0)
        # Damage is at most the unjammed sum, so the soft value stays nonnegative here
        # only when every selected rate can cover its own damage. Check the per-allocation
        # value does not exceed the unjammed sum.
        unjammed = hard_values(rates, scores, np.zeros_like(rates), False, np.array([[0, 1], [1, 0]]))
        if np.any(values > unjammed + 1e-6):
            raise AssertionError("soft value exceeded the unjammed sum")
    _check("soft value does not exceed the unjammed sum", True)


def check_gradient_and_step():
    cfg = load_config("paper")
    cfg = dict(cfg)
    cfg["mobility"] = dict(cfg["mobility"])
    for mode in ("physics", "categorical", "embedding"):
        obs_dim_check = None
        summary = run(
            cfg, mode, PPOConfig(history=4, rollout_steps=8, epochs=1, batch_size=8),
            blocks=1, steps=8, seed=1, device="cpu", out_dir=None,
        )
        if not np.isfinite(summary["rtr_average"]):
            raise AssertionError(f"{mode} produced a non-finite reward")
        if not np.isfinite(summary["mean_update_loss"]):
            raise AssertionError(f"{mode} produced a non-finite loss")
        _check(f"{mode} one-block update is finite", True)
        obs_dim_check = summary

    # The physics head has to receive gradient through the SINR map.
    n, k = 4, 5
    actions = np.stack([np.roll(np.arange(n), shift) for shift in range(n)])  # not a full enum; enough for grad
    # Use a legal injection: permutations of 4 bands out of 5 is unnecessary here.
    actions = np.array([[0, 1, 2, 3], [1, 2, 3, 4], [4, 3, 2, 1], [0, 2, 1, 4]])
    frame_dim = k + n * k + 2
    policy = ActorCritic(frame_dim, 4, n, k, len(actions), actions, rho=10.0, mode="physics", hidden=16)
    obs = torch.randn(5, 4 * frame_dim)
    dist, value = policy(obs)
    loss = dist.logits.square().mean() + value.square().mean()
    loss.backward()
    grad = policy.actor_head.weight.grad
    _check("physics logits send gradient to the score head", grad is not None and torch.isfinite(grad).all() and float(grad.abs().sum()) > 0.0)
    del obs_dim_check


def check_regret_bounds_and_assignment():
    """Regret of the rate map against its bounds; assignment against enumeration."""
    from scipy.optimize import linear_sum_assignment
    from references import block_references

    cfg = load_config("paper")
    topo = NetworkTopology(cfg)
    bounds, off_optimal, assignment = True, True, True
    for block in range(topo.h.shape[0]):
        env = NetworkEnv(cfg, topo.h[block], topo.g[block], topo.q[block], seed=0,
                         activity_trace=topo.activity[block])
        for jammed in (1, 2, topo.n):
            ref = block_references(env, jammed)
            regret = ref["oracle_on"] - ref["map_on"]
            bounds &= -1e-12 <= regret <= ref["bound_gap"] + 1e-9
            bounds &= ref["bound_gap"] <= ref["bound_damage"] + 1e-9 <= ref["bound_inr"] + 2e-9
            off_optimal &= abs(ref["oracle_off"] - ref["map_off"]) < 1e-12
        rates = unjammed_rates(env.h, env.rho)
        rows, cols = linear_sum_assignment(-rates)
        assignment &= abs(rates[rows, cols].sum() - block_references(env)["map_off"]) < 1e-9
    _check("rate-map regret <= damage spread <= damage <= log2(1+INR)", bounds)
    _check("rate map is optimal while the jammer is off", off_optimal)
    _check("linear assignment returns the enumerated rate map", assignment)


def check_lemma1_closed_form():
    closed = eca.individual_ec_meijerg(100.0, 3.0, 1.0)
    if closed is None:
        print("[selfcheck] mpmath not installed; Meijer-G check skipped", flush=True)
        return
    numeric = eca.individual_ec_numerical(100.0, 3.0, 1.0)
    _check("Lemma 1 Meijer-G form matches the numerical integral", abs(closed - numeric) < 1e-6)


def main():
    check_lemma1_closed_form()
    check_regret_bounds_and_assignment()
    check_belief()
    check_top_j_target()
    check_statistical_references()
    check_torch_matches_numpy()
    check_damage_bounds()
    check_map_matches_environment()
    check_gradient_and_step()
    print("[selfcheck] all checks passed", flush=True)


if __name__ == "__main__":
    main()
