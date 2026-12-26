"""Numerical validation of the EC analysis (manuscript Sec. V) at the
network's actual operating point (two-layer expectation, eq_layer_fading/
eq_layer_mob). Companion of ``ec_theory``, which holds the closed forms.

Layer 1 (fading): closed forms from ``ec_theory`` evaluated at
the snapshot parameters theta[t] = (rho_D, rho_J, m_D, m_J) extracted from
``NetworkTopology``, validated against the snapshot-conditioned Monte Carlo of
``NetworkTopology.fading_ensemble`` (fixed geometry and shapes, fresh fading).

Layer 2 (mobility): block averages over the actual RPGM/RWP trace, preserving
the shared-geometry dependence between C_n(theta) and Xi_n(theta) (Prop. 2).

All EC quantities are conditioned on the fixed non-adaptive allocation
f_{D,n} = f_n; Theorem 1's factorization is exact at layer 1 because the
legitimate and overheard fading are independent given theta (eq_exact_fact).

``figure_data.py`` computes every theory-versus-Monte-Carlo dataset from the
helpers below and ``plot_figures.py`` draws them.
"""
from __future__ import annotations

import time

import numpy as np

import ec_theory as eca
from shared_config import jammer_active_probability


def _status(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _jammed_mc(snr_d, snr_j, inr_q=None, activity_probability=1.0):
    """Monte-Carlo jammed sum rate from ensemble SNRs.

    v4: the pair with the largest overheard SNR keeps its residual SINR rate.
    Passing inr_q = None reproduces the v3 erasure model.
    """
    unjammed_rates = np.log2(1.0 + snr_d)
    rates = unjammed_rates.copy()
    rows = np.arange(len(rates))
    jammed = np.argmax(snr_j, axis=1)
    if inr_q is None:
        rates[rows, jammed] = 0.0
    else:
        rates[rows, jammed] = np.log2(
            1.0 + snr_d[rows, jammed] / (1.0 + inr_q[rows, jammed]))
    active_mean = float(rates.sum(axis=1).mean())
    inactive_mean = float(unjammed_rates.sum(axis=1).mean())
    return activity_probability * active_mean + (1.0 - activity_probability) * inactive_mean


def conditional_sum_ec(topo, block, allocation, tx_power_dbm=None, erasure=False):
    """Layer-1 theory at snapshot theta[block].

    Returns (jammed, unjammed, C_n, C_jam_n, Xi_n).  ``erasure=True`` evaluates
    the v3 abstraction on the same snapshot, for the side-by-side comparison.
    """
    rho_d, rho_j, rho_q = topo.avg_snr(block, tx_power_dbm)
    m_d, m_j, m_q = topo.nakagami_shapes(block, allocation)
    om = np.full(topo.n, topo.omega)
    pi_on = jammer_active_probability(topo.cfg)
    if erasure:
        return eca.sum_ec(rho_d, m_d, om, rho_j, m_j, om,
                          activity_probability=pi_on)
    return eca.sum_ec(rho_d, m_d, om, rho_j, m_j, om, rho_q, m_q, om,
                      activity_probability=pi_on)


def sandwich_report(topo, per_block_th, per_block_mc, nominal):
    """Cross-check the lower tier of eq_sandwich three ways:

    (i)  analytical Prop. 2 average of Theorem 1 over the trace,
    (ii) snapshot-conditioned Monte Carlo of the same expectation,
    (iii) the realized fixed-allocation sum rate through the simulation path
         (single fading draw per block, so it fluctuates around (i))."""
    analytic = float(np.mean(per_block_th))
    ensemble = float(np.mean(per_block_mc))
    realized = float(np.mean([
        np.mean([topo.sum_rate(b, nominal, active=state)[0]
                 for state in topo.activity[b]])
        for b in range(topo.h.shape[0])]))
    rel = abs(analytic - ensemble) / max(analytic, 1e-12)
    _status("Sandwich lower tier (fixed allocation, eq_sandwich):")
    _status(f"  (i)   Prop. 2 analytical      : {analytic:.4f} b/s/Hz")
    _status(f"  (ii)  ensemble Monte Carlo    : {ensemble:.4f} b/s/Hz "
            f"(rel. err. {100 * rel:.3f}%)")
    _status(f"  (iii) realized one-draw trace : {realized:.4f} b/s/Hz")
    if rel > 0.02:
        raise AssertionError(
            f"Theory vs ensemble MC disagree by {100 * rel:.2f}% (> 2%): "
            "the analysis and the network simulation are out of sync.")
