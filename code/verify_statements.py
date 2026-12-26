"""Numerical verification of the analytical statements (supplement).

    python verify_statements.py

Collects, for each lemma, theorem, proposition, and corollary of the paper,
the largest deviation between the formula and an independent simulation, or
the number of violations of an inequality. The closed forms of Section IV
were already compared with Monte Carlo by ``figure_data.py``; those numbers
are read from ``results/figure_data/trace_metrics.json``. The other checks
run here on the CPU in a few minutes. Writes ``results/verification.json``.
"""
from __future__ import annotations

import copy
import json

import numpy as np

import ec_theory as eca
from mimo_link import jammed_rate, n_streams, unjammed_rate
from network_topology import NetworkEnv, NetworkTopology
from paths import RESULTS
from references import (attack_law, block_env, block_table, statistical_references,
                        trace_references)
from shared_config import dbm_to_watt, load_config

SEEDS = tuple(range(13, 23))
MC = 200000


def lemma3_residual(cfg, topo):
    """Residual EC of an attacked pair: quadrature against Monte Carlo, and its bound."""
    nominal = np.arange(topo.n)
    rho_d, _rho_j, rho_q0 = topo.avg_snr(0)
    m_d, _m_j, m_q = topo.nakagami_shapes(0, nominal)
    nominal_watt = dbm_to_watt(cfg["network"]["jammer_power_dbm"])
    worst, slack = 0.0, np.inf
    for index, power in enumerate(np.arange(0.0, 61.0, 10.0)):
        scale = dbm_to_watt(power) / nominal_watt
        snr_d, _snr_j, inr_q = topo.fading_ensemble(0, nominal, MC, 4000 + index)
        simulated = np.log2(1.0 + snr_d / (1.0 + scale * inr_q)).mean(axis=0)
        for pair in range(topo.n):
            rho_q = rho_q0[pair] * scale
            theory = eca.residual_ec_jammed(rho_d[pair], m_d[pair], topo.omega,
                                            rho_q, m_q[pair], topo.omega)
            clean = eca.individual_ec_numerical(rho_d[pair], m_d[pair], topo.omega)
            interference = eca.individual_ec_numerical(rho_q, m_q[pair], topo.omega)
            worst = max(worst, abs(theory - simulated[pair]) / theory)
            damage = clean - theory
            slack = min(slack, damage, min(clean, interference) - damage)
    return {"max_rel_err": float(worst), "bound_min_slack": float(slack), "samples": MC}


def lemma1_meijer(topo):
    """Meijer-G form of the individual EC against direct numerical integration."""
    nominal = np.arange(topo.n)
    m_d, _m_j, _m_q = topo.nakagami_shapes(0, nominal)
    worst = 0.0
    for power in np.arange(-10.0, 21.0, 5.0):
        rho_d, _rho_j, _rho_q = topo.avg_snr(0, power)
        for pair in range(topo.n):
            closed = eca.individual_ec_meijerg(rho_d[pair], m_d[pair], topo.omega)
            direct = eca.individual_ec_numerical(rho_d[pair], m_d[pair], topo.omega)
            worst = max(worst, abs(closed - direct) / direct)
    return {"max_rel_err": float(worst)}


def attack_statistics(topo):
    """Top-J attack probabilities: exact integration against Monte Carlo."""
    rng = np.random.default_rng(5)
    _rho_d, rho_j, _rho_q = topo.avg_snr(0)
    pairs = np.arange(topo.n)
    sensed = rho_j[None, :, None] * rng.gamma(
        topo.m_j[0], topo.omega / topo.m_j[0], size=(MC, topo.n, topo.k))
    rank = np.argsort(np.argsort(-sensed[:, pairs, topo.actions], axis=2), axis=2)
    out = {"samples": MC, "allocations": int(topo.actions.shape[0])}
    for jammed in (1, 2, 3):
        exact = attack_law(topo, 0, jammed)
        simulated = (rank < jammed).mean(axis=0)
        out[f"J{jammed}"] = {
            "max_abs_err": float(np.max(np.abs(exact - simulated))),
            "max_sum_err": float(np.max(np.abs(exact.sum(axis=1) - jammed))),
        }
    return out


def prop4_detection(cfg, topo):
    """A report-blind policy earns the same rate under every detector."""
    activity = np.asarray(topo.activity, dtype=bool)
    rates = {}
    for name, miss, false_alarm in (("perfect", 0.0, 0.0), ("miss", 0.3, 0.0), ("false_alarm", 0.0, 0.3)):
        noisy = copy.deepcopy(cfg)
        noisy["detection"] = {"miss_probability": miss, "false_alarm_probability": false_alarm}
        total = 0.0
        for block in range(activity.shape[0]):
            env = NetworkEnv(noisy, topo.h[block], topo.g[block], topo.q[block],
                             seed=700 + block, activity_trace=activity[block])
            unjammed, _damage, _bound = block_table(env)
            chosen = int(np.argmax(unjammed))
            env.reset()
            for _step in range(activity.shape[1]):
                _obs, reward, _jammed = env.step(chosen)
                total += reward
        rates[name] = total / activity.size
    data = np.load(RESULTS / "figure_data" / "result_fig_imperfect_detection.npz")
    reactive = data["false_alarm_rate"]
    return {
        "rate_map": rates,
        "rate_map_max_abs_diff": float(max(abs(rates[k] - rates["perfect"]) for k in rates)),
        "reactive_at_p": float(data["probability"][-1]),
        "reactive_false_alarm": float(reactive[-1]),
        "reactive_miss": float(data["miss_rate"][-1]),
        "scalar_factor": float(data["rejected_scalar"][-1]),
    }


def prop5_bounds():
    """Chain of bounds on the loss of the rate map, block by block, on ten seeds."""
    tol = 1e-9
    count = violations = 0
    silent_max = 0.0
    slack = [np.inf, np.inf, np.inf]
    for seed in SEEDS:
        cfg = load_config("paper", seed)
        topo = NetworkTopology(cfg)
        for block in range(topo.h.shape[0]):
            env = block_env(cfg, topo, block)
            unjammed, damage, _inr = block_table(env)
            on = unjammed - damage
            chosen, best = int(np.argmax(unjammed)), int(np.argmax(on))
            loss = on[best] - on[chosen]
            chain = (damage[chosen] - damage[best], damage[chosen] - damage.min(), damage[chosen])
            steps = (chain[0] - loss, chain[1] - chain[0], chain[2] - chain[1])
            violations += int(any(value < -tol for value in steps))
            slack = [min(a, b) for a, b in zip(slack, steps)]
            silent_max = max(silent_max, float(unjammed.max() - unjammed[chosen]))
            count += 1
    return {"seeds": len(SEEDS), "blocks": count, "violations": violations,
            "min_slack": [float(x) for x in slack], "silent_loss_max": silent_max}


def prop6_damage(draws=2000):
    """MMSE damage: closed form against the log-determinants, and its bounds."""
    rng = np.random.default_rng(11)
    worst, violations, count = 0.0, 0, 0
    for mt, mr in ((1, 1), (2, 1), (1, 2), (2, 2), (4, 4), (8, 4), (4, 8), (8, 8), (16, 16)):
        ns = n_streams(mt, mr)
        for _draw in range(draws):
            shape = (mr, mt)
            channel = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2.0)
            q = (rng.standard_normal(mr) + 1j * rng.standard_normal(mr)) / np.sqrt(2.0)
            rho_d, rho_q = 10.0 ** rng.uniform(-1.0, 3.0), 10.0 ** rng.uniform(-2.0, 5.0)
            jammed, singular, _v = jammed_rate(channel, rho_d, q, rho_q, ns)
            clean = unjammed_rate(singular, rho_d, ns)
            direct = clean - jammed
            signal = (rho_d / ns) * channel @ channel.conj().T
            inner = np.real(q.conj() @ np.linalg.solve(np.eye(mr) + signal, q))
            power = float(np.real(q.conj() @ q))
            closed = np.log2(1.0 + rho_q * power) - np.log2(1.0 + rho_q * inner)
            strongest = np.log2(1.0 + (rho_d / ns) * float(np.max(singular)) ** 2)
            bound = min(strongest, np.log2(1.0 + rho_q * power))
            worst = max(worst, abs(closed - direct))
            violations += int(direct < -1e-9 or direct > bound + 1e-9 or bound > clean + 1e-9)
            count += 1
    return {"draws": count, "max_abs_err": float(worst), "bound_violations": violations}


def cor1_streams():
    """Relative loss of the MMSE rate map on square arrays (stored MIMO sweep)."""
    rows = json.loads((RESULTS / "mimo" / "seed_sweep.json").read_text(encoding="utf-8"))
    square = [row for row in rows if row["mt"] == row["mr"]]
    return {"streams": [row["mt"] for row in square],
            "relative_loss": [row["relative_regret"]["mean"] for row in square],
            "seeds": square[0]["seeds"]}


def prop7_split():
    """The three parts of the loss of the rate map, over the ten seeds."""
    parts = {"statistics": [], "fading": [], "activity": [], "loss": [],
             "causal_loss_on": [], "causal_loss_off": []}
    never_above = True
    for seed in SEEDS:
        cfg = load_config("paper", seed)
        topo = NetworkTopology(cfg)
        activity = np.asarray(topo.activity, dtype=bool)
        rate_map, oracle, _hard, _identity = trace_references(cfg, topo, activity)
        refs = statistical_references(cfg, topo, activity)
        never_above &= bool(np.all(refs["causal_csi"] <= oracle + 1e-9)
                            and np.all(refs["stat_map"] <= oracle + 1e-9))
        parts["statistics"].append(float(refs["stat_map"].mean() - rate_map.mean()))
        parts["fading"].append(float(refs["causal_csi"].mean() - refs["stat_map"].mean()))
        parts["activity"].append(float(oracle.mean() - refs["causal_csi"].mean()))
        parts["loss"].append(float(oracle.mean() - rate_map.mean()))
        causal_loss = oracle - refs["causal_csi"]
        parts["causal_loss_on"].append(float(causal_loss[activity].mean()))
        parts["causal_loss_off"].append(float(causal_loss[~activity].mean()))
    out = {name: {"mean": float(np.mean(values)), "min": float(np.min(values))}
           for name, values in parts.items()}
    residual = np.asarray(parts["loss"]) - sum(np.asarray(parts[name])
                                               for name in ("statistics", "fading", "activity"))
    out["telescoping_max_abs_err"] = float(np.max(np.abs(residual)))
    out["references_never_above_full_csi"] = never_above
    out["seeds"] = len(SEEDS)
    return out


def main():
    cfg = load_config("paper")
    topo = NetworkTopology(cfg)
    stored = json.loads((RESULTS / "figure_data" / "trace_metrics.json").read_text(encoding="utf-8"))
    report = {"stored_section_iv": stored["validation"],
              "target_versus_damage": stored["target_versus_damage"]}
    for name, check in (
            ("lemma1_meijer", lambda: lemma1_meijer(topo)),
            ("lemma3_residual", lambda: lemma3_residual(cfg, topo)),
            ("attack_statistics", lambda: attack_statistics(topo)),
            ("prop4_detection", lambda: prop4_detection(cfg, topo)),
            ("prop5_bounds", prop5_bounds),
            ("prop6_damage", prop6_damage),
            ("cor1_streams", cor1_streams),
            ("prop7_split", prop7_split)):
        report[name] = check()
        print(f"[verify] {name}: {json.dumps(report[name])}", flush=True)
    (RESULTS / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[verify] wrote {RESULTS / 'verification.json'}", flush=True)


if __name__ == "__main__":
    main()
