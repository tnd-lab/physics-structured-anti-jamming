"""Validate the ergodic-capacity analysis and save the analysis-figure data.

No plotting here. Each analysis figure gets one NPZ under
``results/figure_data/`` and ``plot_figures.py`` reads only those files.
Every closed form is compared with Monte Carlo; the worst disagreement of each
result goes to ``results/figure_data/trace_metrics.json`` under ``validation``.

Also writes the two macro files the manuscript inputs,
``results/generated_parameters.tex`` and ``results/generated_results.tex``.

    python figure_data.py
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np

import ec_theory as eca
from ec_validation import _jammed_mc, conditional_sum_ec, sandwich_report
from network_topology import NetworkEnv, NetworkTopology
from paths import RESULTS
from shared_config import (blocks_per_epoch, coherence_ms, dbm_to_watt,
                           jammer_active_probability, load_config, num_epochs)

DATA = RESULTS / "figure_data"


def _status(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _save(export_dir: Path, figure_name: str, **arrays):
    path = export_dir / f"result_{figure_name}.npz"
    np.savez_compressed(path, **arrays)
    _status(f"Exported {path.name}")
    return path


def export_ec_figure_data(cfg, topo, export_dir, block=0, mc=None, seed=None):
    """Compare every closed form with Monte Carlo and save the figure datasets.

    Returns the worst theory-versus-Monte-Carlo disagreement of each result.
    """
    validation = {}
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    n = topo.n
    nominal = np.arange(n)
    om = np.full(n, topo.omega)
    mc = int(min(cfg["monte_carlo_samples"], 200000)) if mc is None else int(mc)
    mc_mob = min(mc, 40000)
    seed = cfg["seed"] + 900 if seed is None else int(seed)
    p_dbm = np.arange(-10, 21, 5)
    # The analysis conditions on geometry and shadowing, which change once per
    # epoch, so the mobility average runs over the first block of each epoch.
    epochs = [int(b) for b in topo.epoch_starts]
    blocks = len(epochs)
    pi_on = jammer_active_probability(cfg)

    _status("EC data 1/7: individual capacity")
    m_d, _, _ = topo.nakagami_shapes(block, nominal)
    individual_theory = np.empty((n, len(p_dbm)))
    individual_mc = np.empty_like(individual_theory)
    for pair in range(n):
        for power_index, power in enumerate(p_dbm):
            rho_d, _, _ = topo.avg_snr(block, power)
            individual_theory[pair, power_index] = eca.individual_ec_numerical(
                rho_d[pair], m_d[pair], topo.omega)
            snr_d, _, _ = topo.fading_ensemble(
                block, nominal, mc, seed + pair, power)
            individual_mc[pair, power_index] = np.log2(1.0 + snr_d[:, pair]).mean()
    validation["lemma1_individual_ec_max_rel_err"] = float(np.max(np.abs(np.asarray(individual_theory) - np.asarray(individual_mc)) / np.abs(np.asarray(individual_theory))))

    _status("EC data 2/7: maximum overheard SNR distribution")
    rho_d0, rho_j0, rho_q0 = topo.avg_snr(block)
    _, m_j, m_q = topo.nakagami_shapes(block, nominal)
    _, snr_j, _ = topo.fading_ensemble(block, nominal, mc, seed + 10)
    samples = snr_j.max(axis=1)
    x = np.linspace(0, np.quantile(samples, 0.999), 300)
    empirical = np.searchsorted(np.sort(samples), x, side="right") / samples.size
    validation["lemma2_max_cdf_abs_err"] = float(np.max(np.abs(
        eca.jammed_channel_cdf(x, m_j, rho_j0 * topo.omega) - empirical)))

    _status("EC data 3/7: vulnerability and exposure")
    xi = eca.per_pair_vulnerability(rho_j0, m_j, om)
    hits = np.bincount(np.argmax(snr_j, axis=1), minlength=n) / len(snr_j)
    _, _, capacity, jammed_capacity, _ = conditional_sum_ec(topo, block, nominal)
    exposure = xi * (capacity - jammed_capacity)
    validation["prop1_vulnerability_max_abs_err"] = float(np.max(np.abs(xi - hits)))
    _save(export_dir, "fig_vulnerability", pair=np.arange(1, n + 1),
          analytical_vulnerability=xi, monte_carlo_vulnerability=hits,
          exposure=exposure, block=np.array(block + 1))

    _status("EC data 4/7: sum EC and jammer-power sweep")
    jam_th, unj_th, jam_mc, unj_mc, era_th = [], [], [], [], []
    for power_index, power in enumerate(p_dbm):
        jammed, unjammed, *_ = conditional_sum_ec(topo, block, nominal, power)
        erasure, *_ = conditional_sum_ec(topo, block, nominal, power, erasure=True)
        snr_d, snr_j_power, inr_q = topo.fading_ensemble(
            block, nominal, mc, seed + 20 + power_index, power)
        jam_th.append(jammed); unj_th.append(unjammed); era_th.append(erasure)
        unj_mc.append(np.log2(1.0 + snr_d).sum(axis=1).mean())
        jam_mc.append(_jammed_mc(snr_d, snr_j_power, inr_q, pi_on))
    pj_dbm = np.arange(0, 61, 7.5)
    m_d0, m_j0, m_q0 = topo.nakagami_shapes(block, nominal)
    sweep_th, sweep_mc = [], []
    nominal_jammer_watt = dbm_to_watt(cfg["network"].get(
        "jammer_power_dbm", cfg["network"]["tx_power_dbm"]))
    for power_index, jammer_power in enumerate(pj_dbm):
        rho_q = rho_q0 * dbm_to_watt(jammer_power) / nominal_jammer_watt
        value, *_ = eca.sum_ec(rho_d0, m_d0, om, rho_j0, m_j0, om,
                               rho_q, m_q0, om, activity_probability=pi_on)
        sweep_th.append(value)
        snr_d, snr_j_power, inr_q = topo.fading_ensemble(
            block, nominal, mc, seed + 60 + power_index)
        scale = rho_q / np.maximum(rho_q0, 1e-300)
        sweep_mc.append(_jammed_mc(snr_d, snr_j_power,
                                    inr_q * scale[None, :], pi_on))
    validation["theorem1_sum_ec_max_rel_err"] = max(
        float(np.max(np.abs(np.asarray(jam_th) - np.asarray(jam_mc)) / np.abs(np.asarray(jam_th)))),
        float(np.max(np.abs(np.asarray(sweep_th) - np.asarray(sweep_mc)) / np.abs(np.asarray(sweep_th)))))
    _save(export_dir, "fig_sum_ergodic_capacity", p_dbm=p_dbm,
          jammed_theory=np.asarray(jam_th), unjammed_theory=np.asarray(unj_th),
          jammed_monte_carlo=np.asarray(jam_mc),
          unjammed_monte_carlo=np.asarray(unj_mc),
          erasure_theory=np.asarray(era_th), jammer_power_dbm=pj_dbm,
          jammer_sweep_theory=np.asarray(sweep_th),
          jammer_sweep_monte_carlo=np.asarray(sweep_mc),
          nominal_jammer_power_dbm=np.array(cfg["network"].get(
              "jammer_power_dbm", cfg["network"]["tx_power_dbm"])),
          block=np.array(block + 1))

    _status("EC data 5/7: mobility-shadowing average")
    per_block_th, per_block_mc = [], []
    for current_block in epochs:
        jammed, *_ = conditional_sum_ec(topo, current_block, nominal)
        snr_d, snr_j_block, inr_q = topo.fading_ensemble(
            current_block, nominal, mc_mob, seed + 100 + current_block)
        per_block_th.append(jammed)
        per_block_mc.append(_jammed_mc(snr_d, snr_j_block, inr_q, pi_on))
    mob_th, mob_mc = [], []
    for power_index, power in enumerate(p_dbm):
        theory_accumulator = 0.0
        mc_accumulator = 0.0
        for current_block in epochs:
            jammed, *_ = conditional_sum_ec(topo, current_block, nominal, power)
            theory_accumulator += jammed
            snr_d, snr_j_block, inr_q = topo.fading_ensemble(
                current_block, nominal, mc_mob,
                seed + 200 + 31 * power_index + current_block, power)
            mc_accumulator += _jammed_mc(snr_d, snr_j_block, inr_q, pi_on)
        mob_th.append(theory_accumulator / blocks)
        mob_mc.append(mc_accumulator / blocks)
    validation["prop2_mobility_ec_max_rel_err"] = float(np.max(np.abs(np.asarray(mob_th) - np.asarray(mob_mc)) / np.abs(np.asarray(mob_th))))

    _status("EC data 6/7: multi-band jammer")
    jammed_bands = np.arange(1, n + 1)
    theory, simulation, theory_erasure = [], [], []
    snr_d, snr_j_multi, inr_q = topo.fading_ensemble(
        block, nominal, mc, seed + 40)
    rates_full = np.log2(1.0 + snr_d)
    order = np.argsort(-snr_j_multi, axis=1)
    rows = np.arange(len(snr_j_multi))[:, None]
    for count in jammed_bands:
        theory.append(eca.sum_ec_multijammer(
            rho_d0, m_d, om, rho_j0, m_j, om, int(count), rho_q0, m_q, om,
            n_mc=mc, seed=seed + 50 + int(count),
            activity_probability=pi_on)[0])
        theory_erasure.append(eca.sum_ec_multijammer(
            rho_d0, m_d, om, rho_j0, m_j, om, int(count), n_mc=mc,
            seed=seed + 50 + int(count), activity_probability=pi_on)[0])
        rates = rates_full.copy()
        selected = order[:, :count]
        rates[rows, selected] = np.log2(
            1.0 + np.take_along_axis(snr_d, selected, 1)
            / (1.0 + np.take_along_axis(inr_q, selected, 1)))
        simulation.append(pi_on * rates.sum(axis=1).mean()
                          + (1.0 - pi_on) * rates_full.sum(axis=1).mean())
    validation["prop3_multijammer_max_rel_err"] = float(np.max(np.abs(np.asarray(theory) - np.asarray(simulation)) / np.abs(np.asarray(theory))))
    _save(export_dir, "fig_multijammer_ec", jammed_bands=jammed_bands,
          theory=np.asarray(theory), monte_carlo=np.asarray(simulation),
          erasure_theory=np.asarray(theory_erasure), block=np.array(block + 1))

    _status("EC data 7/7: imperfect detector")
    probabilities = np.linspace(0.0, 0.3, 7)

    def reactive_run(mode, probability):
        cfg_error = copy.deepcopy(cfg)
        cfg_error["detection"] = {
            "miss_probability": probability if mode == "miss" else 0.0,
            "false_alarm_probability": probability if mode == "fa" else 0.0,
        }
        total_reward, total_steps = 0.0, 0
        for current_block in range(topo.h.shape[0]):
            env = NetworkEnv(cfg_error, topo.h[current_block], topo.g[current_block],
                             topo.q[current_block], seed + 700 + current_block,
                             activity_trace=topo.activity[current_block])
            rate_matrix = np.log2(1.0 + env.rho * np.abs(env.h) ** 2)
            allocation_sum = rate_matrix[
                np.arange(env.n)[None, :], env.actions].sum(axis=1)
            best_free = int(np.argmax(allocation_sum))
            best_avoid = {}
            for band in range(env.k):
                free = ~np.any(env.actions == band, axis=1)
                best_avoid[band] = (int(np.argmax(np.where(
                    free, allocation_sum, -np.inf))) if free.any() else best_free)
            env.reset()
            report = -1
            for _ in range(cfg["mobility"]["steps_per_block"]):
                action = best_free if report < 0 else best_avoid[report]
                _, reward, _ = env.step(action)
                report = env.last_jammed
                total_reward += reward
                total_steps += 1
        return total_reward / max(1, total_steps)

    false_alarm = np.asarray([reactive_run("fa", p) for p in probabilities])
    miss = np.asarray([reactive_run("miss", p) for p in probabilities])
    _save(export_dir, "fig_imperfect_detection", probability=probabilities,
          false_alarm_rate=false_alarm, miss_rate=miss,
          rejected_scalar=false_alarm[0] * (1.0 - probabilities))
    sandwich_report(topo, per_block_th, per_block_mc, nominal)
    return validation


def target_versus_damage(topo):
    """How often the attacked pair is not the pair that would lose the most.

    Identity allocation, realized channels, one count per coherence block.
    """
    nominal = np.arange(topo.n)
    blocks = topo.h.shape[0]
    not_most = least = 0
    for block in range(blocks):
        pair, _band = topo.jammer_target(block, nominal)
        snr = topo.legit_snr(block, nominal)
        inr = topo.jam_inr(block, nominal)
        damage = np.log2(1.0 + snr) - np.log2(1.0 + snr / (1.0 + inr))
        not_most += pair != int(np.argmax(damage))
        least += pair == int(np.argmin(damage))
    return {"blocks": blocks,
            "attacked_not_most_damageable": not_most / blocks,
            "attacked_least_damageable": least / blocks}


def write_tex(cfg, metrics, out_dir):
    """Macros for the simulation-parameter table and the three trace means."""
    net, mob, learn = cfg["network"], cfg["mobility"], cfg["learning"]
    params = (
        "% Generated by code/figure_data.py from config/paper.json. Do not edit.\n"
        f"\\newcommand{{\\CfgNumPairs}}{{{net['num_pairs']}}}\n"
        f"\\newcommand{{\\CfgNumBands}}{{{net['num_bands']}}}\n"
        f"\\newcommand{{\\CfgBandwidthMHz}}{{{net['bandwidth_hz'] / 1e6:g}}}\n"
        f"\\newcommand{{\\CfgNoiseFigure}}{{{net['noise_figure_db']:g}}}\n"
        f"\\newcommand{{\\CfgNumBlocks}}{{{mob['num_blocks']}}}\n"
        f"\\newcommand{{\\CfgStepsPerBlock}}{{{mob['steps_per_block']}}}\n"
        f"\\newcommand{{\\CfgBlocksPerEpoch}}{{{blocks_per_epoch(cfg)}}}\n"
        f"\\newcommand{{\\CfgNumEpochs}}{{{num_epochs(cfg)}}}\n"
        f"\\newcommand{{\\CfgSlotMs}}{{{mob.get('slot_ms', 2.0):g}}}\n"
        f"\\newcommand{{\\CfgCoherenceMs}}{{{coherence_ms(cfg):g}}}\n"
        f"\\newcommand{{\\CfgBatchSize}}{{{learn['batch_size']}}}\n"
        f"\\newcommand{{\\CfgReplaySize}}{{{learn['replay_size']}}}\n"
        f"\\newcommand{{\\CfgLstmUnits}}{{{learn['lstm_units']}}}\n"
        f"\\newcommand{{\\CfgSeqLen}}{{{learn['sequence_length']}}}\n"
        f"\\newcommand{{\\CfgTargetSync}}{{{learn['target_update_steps']}}}\n"
        f"\\newcommand{{\\CfgExploitFrac}}{{{learn['exploitation_fraction']:g}}}\n"
        f"\\newcommand{{\\CfgTxPower}}{{{net['tx_power_dbm']:g}}}\n"
        f"\\newcommand{{\\CfgJammerPower}}{{{net.get('jammer_power_dbm', net['tx_power_dbm']):g}}}\n"
    )
    results = (
        f"% Generated by code/figure_data.py from the coherence-{mob['steps_per_block']} traces. Do not edit.\n"
        f"\\newcommand{{\\ResultExhaustiveMean}}{{{metrics['exhaustive_mean']:.3f}}}\n"
        f"\\newcommand{{\\ResultDdqnMean}}{{{metrics['ddqn_mean']:.3f}}}\n"
        f"\\newcommand{{\\ResultAtrtrMean}}{{{metrics['atrtr_mean']:.3f}}}\n"
    )
    (out_dir / "generated_parameters.tex").write_text(params, encoding="utf-8")
    (out_dir / "generated_results.tex").write_text(results, encoding="utf-8")


def main():
    cfg = load_config("paper")
    topo = NetworkTopology(cfg)
    steps = int(cfg["mobility"]["steps_per_block"])
    trace = np.load(RESULTS / "coherence" / f"lam{steps}" / "rewards.npz")
    if not np.array_equal(trace["activity"], topo.activity):
        raise RuntimeError("the saved DDQN / AT--RTR trace is not the paper activity chain")
    metrics = {
        "exhaustive_mean": float(trace["oracle"].mean()),
        "ddqn_mean": float(trace["ddqn"].mean()),
        "atrtr_mean": float(trace["atrtr"].mean()),
        "target_versus_damage": target_versus_damage(topo),
        "validation": export_ec_figure_data(cfg, topo, DATA),
    }
    (DATA / "trace_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_tex(cfg, metrics, RESULTS)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
