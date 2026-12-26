"""Checks for one MIMO pair: precoder, beams, matched decoder, MMSE decoder."""
from __future__ import annotations

import numpy as np

from mimo_link import (
    jammed_rate,
    link_rates,
    matched_decoder,
    mmse_decoder,
    n_streams,
    overheard_power,
    precoder_and_beams,
    unjammed_rate,
)


def _check(name, cond):
    if not cond:
        raise AssertionError(name)
    print(f"[v6] {name}", flush=True)


def check_siso_matches_scalar():
    rng = np.random.default_rng(0)
    channel = (rng.normal() + 1j * rng.normal()) / np.sqrt(2.0)
    channel = np.array([[channel]])
    q = np.array([(rng.normal() + 1j * rng.normal()) / np.sqrt(2.0)])
    g = np.array([(rng.normal() + 1j * rng.normal()) / np.sqrt(2.0)])
    rho_d, rho_j, rho_q = 12.0, 4.0, 30.0
    rates = link_rates(channel, g, q, rho_d, rho_j, rho_q)
    scalar_off = float(np.log2(1.0 + rho_d * np.abs(channel[0, 0]) ** 2))
    scalar_on = float(np.log2(1.0 + rho_d * np.abs(channel[0, 0]) ** 2 / (1.0 + rho_q * np.abs(q[0]) ** 2)))
    _check("1x1 unjammed rate is the scalar SNR rate", abs(rates["unjammed"] - scalar_off) < 1e-9)
    _check("1x1 MMSE rate is the scalar SINR rate", abs(rates["jammed_mmse"] - scalar_on) < 1e-9)
    _check("1x1 matched decoder matches MMSE", abs(rates["jammed_naive"] - scalar_on) < 1e-9)
    _check("1x1 overheard power is rho_J |g|^2", abs(rates["overheard"] - rho_j * np.abs(g[0]) ** 2) < 1e-9)


def check_precoder_beams_decoder():
    rng = np.random.default_rng(1)
    channel = (rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))) / np.sqrt(2.0)
    ns = n_streams(2, 2)
    precoder, beams, singular = precoder_and_beams(channel, ns)
    decoder, singular_rx = matched_decoder(channel, ns)
    _check("two beams", len(beams) == 2 and precoder.shape == (2, 2))
    _check("precoder has unit Frobenius power", abs(np.sum(np.abs(precoder) ** 2) - 1.0) < 1e-9)
    # Each beam is one column, and the columns are orthogonal.
    inner = np.vdot(beams[0], beams[1])
    _check("beams are orthogonal", abs(inner) < 1e-9)
    coupled = decoder.conj().T @ channel @ (np.sqrt(2.0) * precoder)
    off = np.max(np.abs(coupled - np.diag(singular)))
    _check("matched decoder diagonalizes the two beams", off < 1e-8)
    _check("decoder and precoder see the same singular values", np.allclose(singular, singular_rx))
    rho_d = 8.0
    rate = unjammed_rate(singular, rho_d, ns)
    # precoder already includes 1/sqrt(ns); signal covariance uses rho_d * precoder precoder^H
    signal = rho_d * (channel @ precoder) @ (channel @ precoder).conj().T
    sign, logabs = np.linalg.slogdet(np.eye(2) + signal)
    _check("unjammed stream sum equals the log-det", abs(rate - logabs / np.log(2.0)) < 1e-8)


def check_mmse_nulls_an_orthogonal_jammer():
    # Signal lives on receive antenna 0. The jammer arrives only on antenna 1.
    channel = np.array([[1.0 + 0j], [0.0 + 0j]])
    q = np.array([0.0 + 0j, 1.0 + 0j])
    rho_d, rho_q = 10.0, 80.0
    clean = float(np.log2(1.0 + rho_d))
    mmse, _singular, _v = jammed_rate(channel, rho_d, q, rho_q, ns=1)
    _check("two receive antennas null a jammer in the orthogonal direction", abs(mmse - clean) < 1e-8)


def check_mmse_beats_the_frozen_matched_decoder():
    rng = np.random.default_rng(2)
    channel = (rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))) / np.sqrt(2.0)
    # Put the jammer on the stronger left singular vector so the frozen matched
    # decoder loses that stream, while MMSE can use the spatial residual.
    u, _singular, vh = np.linalg.svd(channel, full_matrices=False)
    # A jammer aligned with one left singular vector leaves the stream noises
    # independent, so the matched decoder already achieves the log-det. A
    # jammer split across both vectors correlates those noises.
    q = (u[:, 0] + u[:, 1]) / np.sqrt(2.0)
    g = (rng.standard_normal(2) + 1j * rng.standard_normal(2)) / np.sqrt(2.0)
    rates = link_rates(channel, g, q, rho_d=20.0, rho_j=5.0, rho_q=40.0)
    _check("jammed MMSE does not exceed the unjammed rate", rates["jammed_mmse"] <= rates["unjammed"] + 1e-8)
    _check(
        "MMSE decoder beats the frozen matched decoder",
        rates["jammed_mmse"] > rates["jammed_naive"] + 1e-3,
    )
    # The combiner is finite and has one row per stream.
    precoder, _beams, _s = precoder_and_beams(channel, 2)
    combiner = mmse_decoder(channel, precoder, q, rho_q=40.0, rho_d=20.0)
    _check("MMSE decoder shape is streams by receive antennas", combiner.shape == (2, 2))
    _check("MMSE decoder is finite", np.isfinite(combiner).all())
    v_full = vh.conj().T
    heard = overheard_power(g, v_full, rho_j=5.0, ns=2)
    # V is square, so ||V^H g||^2 = ||g||^2 and the transpose form agrees.
    herm = 5.0 / 2.0 * float(np.sum(np.abs(g) ** 2))
    _check("square overheard power is (rho_J/ns) ||g||^2", abs(heard - herm) < 1e-8)


def check_overheard_power_uses_hermitian():
    # Mt=2, Mr=1. V is one column, and V^T g is not V^H g.
    channel = np.array([[1.0 + 0.0j, -1.0j]])
    g = np.array([1.0 + 0.0j, 1.0j])
    q = np.array([1.0 + 0.0j])
    rho_j = 3.0
    rates = link_rates(channel, g, q, rho_d=10.0, rho_j=rho_j, rho_q=4.0)
    _u, _singular, vh = np.linalg.svd(channel, full_matrices=False)
    v = vh.conj().T[:, :1]
    herm = rho_j * float(np.sum(np.abs(v.conj().T @ g) ** 2))
    transpose = rho_j * float(np.sum(np.abs(g @ v) ** 2))
    _check("Mt>Mr overheard power is rho_J ||V^H g||^2", abs(rates["overheard"] - herm) < 1e-9)
    _check("V^T g differs from V^H g when Mt>Mr", abs(herm - transpose) > 1.0)


def check_mmse_combiner_scales_snr():
    rng = np.random.default_rng(4)
    gain = (rng.normal() + 1j * rng.normal()) / np.sqrt(2.0)
    channel = np.array([[gain]])
    q = np.array([(rng.normal() + 1j * rng.normal()) / np.sqrt(2.0)])
    rho_d, rho_q = 12.0, 30.0
    precoder, _beams, _singular = precoder_and_beams(channel, 1)
    combiner = mmse_decoder(channel, precoder, q, rho_q, rho_d)
    heff = np.sqrt(rho_d) * channel[0, 0] * precoder[0, 0]
    noise = 1.0 + rho_q * float(np.abs(q[0]) ** 2)
    expect = np.conj(heff) / (float(np.abs(heff) ** 2) + noise)
    _check("MMSE combiner includes rho_D", abs(combiner[0, 0] - expect) < 1e-8)


def check_damage_identity_and_bound():
    """D = log2(1 + rho_Q ||q||^2) - log2(1 + rho_Q q^H (I + S)^{-1} q) <= log2(1 + rho_Q ||q||^2)."""
    rng = np.random.default_rng(5)
    ok = True
    for mt, mr in ((1, 1), (2, 1), (1, 2), (4, 4), (8, 4), (4, 8)):
        channel = (rng.standard_normal((mr, mt)) + 1j * rng.standard_normal((mr, mt))) / np.sqrt(2.0)
        g = (rng.standard_normal(mt) + 1j * rng.standard_normal(mt)) / np.sqrt(2.0)
        q = (rng.standard_normal(mr) + 1j * rng.standard_normal(mr)) / np.sqrt(2.0)
        rho_d, rho_q = 37.0, 110.0
        rates = link_rates(channel, g, q, rho_d, 1.0, rho_q)
        damage = rates["unjammed"] - rates["jammed_mmse"]
        signal = (rho_d / rates["ns"]) * (channel @ channel.conj().T)
        inner = np.real(np.vdot(q, np.linalg.solve(np.eye(mr) + signal, q)))
        cap = np.log2(1.0 + rho_q * np.real(np.vdot(q, q)))
        ok &= abs(damage - (cap - np.log2(1.0 + rho_q * inner))) < 1e-9
        ok &= -1e-12 <= damage <= cap + 1e-12
    _check("MMSE damage matches the determinant-lemma form and its bound", ok)


def main():
    check_siso_matches_scalar()
    check_precoder_beams_decoder()
    check_mmse_nulls_an_orthogonal_jammer()
    check_mmse_beats_the_frozen_matched_decoder()
    check_overheard_power_uses_hermitian()
    check_mmse_combiner_scales_snr()
    check_damage_identity_and_bound()
    print("[v6] all checks passed", flush=True)


if __name__ == "__main__":
    main()
