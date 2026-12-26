"""Learning-free references on the scalar trace.

For an allocation a the realized sum rate is  R(a) = U(a) - B D(a),  where
U is the unjammed sum, B the jammer's on/off bit, and D >= 0 the damage on the
attacked pair(s). The legitimate-rate map maximizes U and the per-step
full-CSI benchmark maximizes R. ``block_table`` returns U, D, and the regret
bounds for every allocation of one block; ``trace_references`` replays a
trace; ``identity_ec`` is the analytical anchor of the identity allocation.

Two references sit between the map and per-step full CSI and split its
regret. ``statistical_references`` returns both:

  statistical oracle  knows the jammer-link statistics (rho_J, rho_Q and the
                      Nakagami shapes of the epoch) but not the fading. It
                      maximizes U(a) - b E[D(a)], with b the activity belief
                      and E[D(a)] integrated exactly over the fading laws.
                      This is the best a rule can do that reads the
                      legitimate channel, those statistics, and the past
                      activity, but no report of the current block.
  causal full CSI     knows the realized jammer links but not the on/off bit:
                      it maximizes U(a) - b D(a).

Per-step full CSI also knows the bit, so
  regret(map) = [stat - map] + [causal - stat] + [full - causal],
the parts a statistics learner, instantaneous jammer-link CSI, and a
clairvoyant view of the bit could recover.
"""
from __future__ import annotations

import numpy as np
from scipy import special

from belief import predict_belief, stationary_on
from ec_validation import conditional_sum_ec
from network_topology import NetworkEnv
from physics import soft_values, unjammed_rates
from shared_config import jammed_bands


def block_table(env, jammed=None):
    """Unjammed sum, damage, and INR bound of every allocation in one block.

    The jammer attacks the ``jammed`` pairs it overhears best, each with its
    full power. Returns ``(unjammed, damage, inr_bound)``, one entry per row
    of ``env.actions``: the on-state rate is ``unjammed - damage`` and
    ``inr_bound`` is the sum of log2(1 + INR) over the attacked pairs, which
    upper-bounds ``damage``.
    """
    jammed = env.jammed if jammed is None else int(jammed)
    actions = np.asarray(env.actions, dtype=int)
    pairs = np.arange(actions.shape[1])
    rows = np.arange(actions.shape[0])[:, None]
    rate = unjammed_rates(env.h, env.rho)[pairs, actions]
    snr = np.exp2(rate) - 1.0
    inr = (env.rho_q * np.square(env.q))[pairs, actions]
    sensed = (env.rho * np.square(env.g))[pairs, actions]
    per_pair = rate - np.log2(1.0 + snr / (1.0 + inr))
    # argsort is stable, so ties go to the lowest pair index, as np.argmax does.
    targets = np.argsort(-sensed, axis=1, kind="stable")[:, :int(jammed)]
    damage = per_pair[rows, targets].sum(axis=1)
    inr_bound = np.log2(1.0 + inr)[rows, targets].sum(axis=1)
    return rate.sum(axis=1), damage, inr_bound


def identity_index(actions):
    actions = np.asarray(actions, dtype=int)
    identity = np.arange(actions.shape[1])
    return int(np.where(np.all(actions == identity, axis=1))[0][0])


def block_references(env, jammed=None):
    """On/off rates of the rate map, the identity allocation, and full CSI.

    Also returns the three on-state regret bounds of the rate map:
    ``D(a_map) - min_a D(a)  <=  D(a_map)  <=  sum log2(1 + INR)``.
    """
    unjammed, damage, inr_bound = block_table(env, jammed)
    on = unjammed - damage
    chosen = int(np.argmax(unjammed))  # largest unjammed sum; ties to the earliest
    same = identity_index(env.actions)
    return {
        "map_index": chosen,
        "map_off": float(unjammed[chosen]), "map_on": float(on[chosen]),
        "identity_off": float(unjammed[same]), "identity_on": float(on[same]),
        "oracle_off": float(unjammed.max()), "oracle_on": float(on.max()),
        "hard": int(np.argmax(on)) != chosen,
        "bound_gap": float(damage[chosen] - damage.min()),
        "bound_damage": float(damage[chosen]),
        "bound_inr": float(inr_bound[chosen]),
    }


def trace_references(cfg, topo, activity):
    """Rate map, identity, per-step full CSI, and the hard blocks.

    Returns ``(rate_map, oracle, hard, identity)``; the three traces have
    shape (blocks, steps) and ``hard`` marks the blocks whose optimum the
    jammer moves.
    """
    activity = np.asarray(activity, dtype=bool)
    n_blocks, _n_steps = activity.shape
    rate_map = np.zeros(activity.shape, dtype=float)
    oracle = np.zeros_like(rate_map)
    identity = np.zeros_like(rate_map)
    hard = np.zeros(n_blocks, dtype=bool)
    for block in range(n_blocks):
        env = NetworkEnv(cfg, topo.h[block], topo.g[block], topo.q[block],
                         seed=0, activity_trace=activity[block])
        ref = block_references(env)
        hard[block] = ref["hard"]
        rate_map[block] = np.where(activity[block], ref["map_on"], ref["map_off"])
        oracle[block] = np.where(activity[block], ref["oracle_on"], ref["oracle_off"])
        identity[block] = np.where(activity[block], ref["identity_on"], ref["identity_off"])
    return rate_map, oracle, hard, identity


def flat_prior_matches_rate_map(cfg, topo, activity):
    """True if the untrained physics actor picks the rate-map action at every step.

    Zero sensing scores and zero log-INR shift every allocation by the same
    damage, whatever the activity belief, so the argmax should not move.
    """
    activity = np.asarray(activity, dtype=bool)
    act = cfg.get("jammer_activity", {})
    det = cfg.get("detection", {})
    p11 = float(act.get("p_stay_on", 1.0))
    p00 = float(act.get("p_stay_off", 0.0))
    p_miss = float(det.get("miss_probability", 0.0))
    p_fa = float(det.get("false_alarm_probability", 0.0))
    belief = stationary_on(p11, p00)
    for block in range(activity.shape[0]):
        env = NetworkEnv(cfg, topo.h[block], topo.g[block], topo.q[block],
                         seed=0, activity_trace=activity[block])
        rates = unjammed_rates(env.h, env.rho)
        zeros = np.zeros_like(rates)
        action = block_references(env)["map_index"]
        for active in activity[block]:
            scores = soft_values(rates, zeros, zeros, belief, env.actions, 5.0)
            if int(np.argmax(scores)) != action:
                return False
            belief = predict_belief(belief, not active, p11, p00, p_miss, p_fa)
    return True


def identity_ec(topo, n_blocks=None):
    """Stationary conditional sum EC of the identity allocation, per block.

    The EC depends on the block only through its epoch (geometry, shadowing,
    and the fixed Nakagami shapes), so it is computed once per epoch.
    """
    n_blocks = topo.h.shape[0] if n_blocks is None else int(n_blocks)
    nominal = np.arange(topo.n)
    epochs = topo.epoch_of_block[:n_blocks]
    per_epoch = {int(e): float(conditional_sum_ec(topo, int(topo.epoch_starts[e]), nominal)[0])
                 for e in np.unique(epochs)}
    return np.asarray([per_epoch[int(e)] for e in epochs], dtype=float)


def block_env(cfg, topo, block, activity_row=None):
    return NetworkEnv(cfg, topo.h[block], topo.g[block], topo.q[block],
                      seed=0, activity_trace=None if activity_row is None else activity_row)


def full_csi_block_means(topo, activity):
    """Per-block mean of the per-step full-CSI rate."""
    out = np.empty(activity.shape[0], dtype=float)
    for block in range(activity.shape[0]):
        env = block_env(topo.cfg, topo, block, activity[block])
        unjammed, damage, _bound = block_table(env)
        on = float(np.mean(activity[block]))
        out[block] = on * float((unjammed - damage).max()) + (1.0 - on) * float(unjammed.max())
    return out


def belief_trace(cfg, activity):
    """Pr(B_t = 1 | reports through t-1) under a perfect detector.

    The chain is continuous across blocks, so the first step of a block uses
    the last state of the previous block.
    """
    det = cfg.get("detection", {})
    if det.get("miss_probability", 0.0) or det.get("false_alarm_probability", 0.0):
        raise NotImplementedError("the statistical references assume a perfect detector")
    act = cfg.get("jammer_activity", {})
    p11 = float(act.get("p_stay_on", 1.0))
    p00 = float(act.get("p_stay_off", 0.0))
    flat = np.asarray(activity, dtype=bool).reshape(-1)
    belief = np.empty(flat.size, dtype=float)
    belief[0] = stationary_on(p11, p00)
    belief[1:] = np.where(flat[:-1], p11, 1.0 - p00)
    return belief.reshape(np.shape(activity))


GRID = 4096


def attack_law(topo, block, jammed, points=GRID):
    """Exact law of the target for the epoch of ``block``.

    ``attack[a, n]`` is the probability that pair n is among the J best-heard
    pairs under allocation a, given only the epoch's average sensing SNRs and
    Nakagami shapes. The overheard SNRs are independent Gamma variables, so
    Pr = integral of Pr(fewer than J other pairs are heard louder than x)
    against the law of pair n, evaluated on a log-spaced grid.
    """
    n, jammed = topo.n, int(jammed)
    actions = np.asarray(topo.actions, dtype=int)
    if jammed >= n:
        return np.ones((len(actions), n))
    _rho_d, rho_j, _rho_q = topo.avg_snr(block)
    shape = np.asarray(topo.m_j[block], dtype=float)                   # (N, K)
    scale = np.asarray(rho_j, dtype=float)[:, None] * topo.omega / shape
    low = float(np.min(scale * special.gammaincinv(shape, 1e-13)))
    high = float(np.max(scale * special.gammainccinv(shape, 1e-15)))
    grid = np.geomspace(low, high, int(points))
    cdf = special.gammainc(shape[..., None], grid / scale[..., None])   # (N, K, G)
    pairs = np.arange(n)
    chosen = cdf[pairs, actions]                                        # (A, N, G)
    attack = np.zeros((len(actions), n))
    for pair in range(n):
        # count[:, c] = Pr(exactly c of the other pairs are heard louder than x), c < J.
        count = np.zeros((len(actions), jammed, grid.size))
        count[:, 0] = 1.0
        for other in range(n):
            if other == pair:
                continue
            louder = 1.0 - chosen[:, other]
            shifted = count * louder[:, None]
            count = count * (1.0 - louder)[:, None]
            count[:, 1:] += shifted[:, :-1]
        quiet = count.sum(axis=1)
        attack[:, pair] = (0.5 * (quiet[:, 1:] + quiet[:, :-1]) * np.diff(chosen[:, pair], axis=1)).sum(axis=1)
    return attack


def interference_law(topo, block, points=GRID):
    """Quadrature of the interference fading of the epoch: (INR nodes, weights).

    Nodes have shape (N, 1, G-1) and weights (N, K, G-1); the weights of one
    pair and band sum to one up to 1e-12.
    """
    _rho_d, _rho_j, rho_q = topo.avg_snr(block)
    shape = np.asarray(topo.m_q[block], dtype=float)
    scale = topo.omega / shape
    low = float(np.min(scale * special.gammaincinv(shape, 1e-13)))
    high = float(np.max(scale * special.gammainccinv(shape, 1e-15)))
    grid = np.geomspace(low, high, int(points))
    weights = np.diff(special.gammainc(shape[..., None], grid / scale[..., None]), axis=-1)
    nodes = np.asarray(rho_q, dtype=float)[:, None, None] * np.sqrt(grid[1:] * grid[:-1])[None, None, :]
    return nodes, weights


def expected_damage(rates, attack, law, actions):
    """E[D(a)] for every allocation, from the attack law and the interference quadrature."""
    nodes, weights = law
    snr = np.exp2(rates) - 1.0
    per_band = (weights * (rates[..., None] - np.log2(1.0 + snr[..., None] / (1.0 + nodes)))).sum(axis=-1)
    pairs = np.arange(rates.shape[0])
    return (attack * per_band[pairs, actions]).sum(axis=1)


def statistical_references(cfg, topo, activity, map_rates=None):
    """Per-step traces of the statistical oracle and of causal full CSI.

    The oracle's expected damage is computed exactly from the epoch's
    jammer-link statistics (``attack_law`` and ``interference_law``).
    ``map_rates`` optionally replaces the unjammed-rate table the two
    references see (for an imperfect legitimate CSI); rewards always use the
    true channels. Returns a dict of (blocks, steps) traces.
    """
    activity = np.asarray(activity, dtype=bool)
    belief = belief_trace(cfg, activity)
    jammed = jammed_bands(cfg)
    stat = np.zeros(activity.shape, dtype=float)
    causal = np.zeros_like(stat)
    law_epoch, attack, law = None, None, None
    for block in range(activity.shape[0]):
        epoch = int(topo.epoch_of_block[block])
        if epoch != law_epoch:
            attack = attack_law(topo, block, jammed)
            law = interference_law(topo, block)
            law_epoch = epoch
        env = block_env(cfg, topo, block, activity[block])
        unjammed, damage, _bound = block_table(env)
        rates = unjammed_rates(env.h, env.rho) if map_rates is None else map_rates[block]
        seen = rates[np.arange(topo.n), topo.actions].sum(axis=1)
        mean_damage = expected_damage(rates, attack, law, topo.actions)
        for value in np.unique(belief[block]):
            steps = belief[block] == value
            a_stat = int(np.argmax(seen - value * mean_damage))
            a_causal = int(np.argmax(unjammed - value * damage))
            on = activity[block, steps]
            stat[block, steps] = unjammed[a_stat] - on * damage[a_stat]
            causal[block, steps] = unjammed[a_causal] - on * damage[a_causal]
    return {"stat_map": stat, "causal_csi": causal}


def mean_where(values, mask):
    chosen = values[mask]
    return float(chosen.mean()) if chosen.size else float("nan")


def policy_summary(rates, oracle, identity, hard, activity):
    """Metrics of one policy trace (blocks, steps) against the two references.

    ``gap_closed`` is evaluated on the trace means: the fraction of the
    distance from the realized identity allocation to per-step full CSI.
    """
    regret = oracle - rates
    return {
        "rate": float(rates.mean()),
        "gap_closed": float((rates.mean() - identity.mean()) / (oracle.mean() - identity.mean())),
        "regret": float(regret.mean()),
        "regret_on": mean_where(regret, activity),
        "regret_off": mean_where(regret, ~activity),
        "frac_hard": float(rates[hard].mean() / oracle[hard].mean()) if hard.any() else None,
        "frac_easy": float(rates[~hard].mean() / oracle[~hard].mean()) if (~hard).any() else None,
        "agreement": float(np.mean(np.abs(regret) < 1e-3)),
    }


def mean_ci(values):
    """Mean and 95% Student-t half-width of a sample of per-seed values."""
    values = np.asarray(values, dtype=float)
    if values.size < 2:
        return float(values.mean()), 0.0
    from scipy import stats
    half = stats.t.ppf(0.975, values.size - 1) * values.std(ddof=1) / np.sqrt(values.size)
    return float(values.mean()), float(half)
