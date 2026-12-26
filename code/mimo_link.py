"""One independent MIMO pair: precoder, beams, and decoder.

The transmitter has ``mt`` antennas and the receiver ``mr``. The jammer has
one antenna. Equal power goes on ``ns = min(mt, mr)`` streams. The precoder
is built from the legitimate channel only. The matched decoder is the
unjammed left singular basis. On an attacked band the MMSE decoder whitens
the jammer and is the mutual information of the same precoder.
"""
from __future__ import annotations

import numpy as np


def n_streams(mt, mr):
    return int(min(mt, mr))


def _cn(rng, shape):
    """Circularly symmetric complex normal with unit power per entry."""
    real = rng.standard_normal(shape)
    imag = rng.standard_normal(shape)
    return (real + 1j * imag) / np.sqrt(2.0)


def draw_block(rng, n, k, mt, mr):
    """Unit-power small-scale coefficients for one coherence block.

    Large-scale SNR is applied later, per pair, and is shared by every band.
    Returns H (n, k, mr, mt), g (n, k, mt), q (n, k, mr).
    """
    return (
        _cn(rng, (n, k, mr, mt)),
        _cn(rng, (n, k, mt)),
        _cn(rng, (n, k, mr)),
    )


def _svd_economy(channel):
    """Economy SVD. ``V`` columns are the right singular vectors."""
    u, singular, vh = np.linalg.svd(channel, full_matrices=False)
    return u, singular, vh.conj().T


def precoder_and_beams(channel, ns):
    """Unit-Frobenius precoder and its beams for ``ns`` equal-power streams.

    ``channel`` is Mr × Mt. Each column of the precoder is one beam. The
    beams are the leading right singular vectors, each scaled by 1/sqrt(ns).
    """
    _u, singular, v_full = _svd_economy(channel)
    v = v_full[:, :ns]
    scale = 1.0 / np.sqrt(ns)
    precoder = scale * v
    beams = [precoder[:, i].copy() for i in range(ns)]
    return precoder, beams, singular[:ns]


def matched_decoder(channel, ns):
    """Left singular vectors, one column per stream. Used while the jammer is silent."""
    u, singular, _v = _svd_economy(channel)
    return u[:, :ns], singular[:ns]


def mmse_decoder(channel, precoder, q, rho_q, rho_d=1.0):
    """Linear MMSE combiner for y = sqrt(rho_d) H F s + sqrt(rho_q) q z + w.

    ``channel`` is the unscaled Mr × Mt matrix. ``precoder`` is the
    unit-Frobenius factor. Symbols have unit covariance. Returns the
    combiner with shape (ns, mr), so ŝ = G y.
    """
    effective = np.sqrt(rho_d) * (channel @ precoder)
    noise = np.eye(channel.shape[0], dtype=complex) + rho_q * np.outer(q, q.conj())
    # G = (H_eff^H R^{-1} H_eff + I)^{-1} H_eff^H R^{-1}
    whitened = np.linalg.solve(noise, effective)
    gram = effective.conj().T @ whitened
    gram = gram + np.eye(gram.shape[0], dtype=complex)
    return np.linalg.solve(gram, whitened.conj().T)


def _log2det_pd(matrix):
    sign, logabs = np.linalg.slogdet(matrix)
    if sign <= 0.0 or not np.isfinite(logabs):
        eigenvalues = np.linalg.eigvalsh(0.5 * (matrix + matrix.conj().T))
        eigenvalues = np.maximum(eigenvalues.real, 1e-18)
        return float(np.sum(np.log2(eigenvalues)))
    return float(logabs / np.log(2.0))


def unjammed_rate(singular, rho_d, ns):
    """Sum of per-stream rates. ``singular`` are the singular values of H."""
    gain = (rho_d / ns) * np.square(np.real(singular))
    return float(np.sum(np.log2(1.0 + gain)))


def jammed_rate(channel, rho_d, q, rho_q, ns):
    """Mutual information with the SVD precoder and the MMSE decoder."""
    _u, singular, v_full = _svd_economy(channel)
    v = v_full[:, :ns]
    covariance = (rho_d / ns) * (v @ v.conj().T)
    signal = channel @ covariance @ channel.conj().T
    noise = np.eye(channel.shape[0], dtype=complex) + rho_q * np.outer(q, q.conj())
    return _log2det_pd(noise + signal) - _log2det_pd(noise), singular[:ns], v




def overheard_power(g, v_streams, rho_j, ns):
    """Power the one-antenna jammer hears from this precoded transmitter.

    ``v_streams`` is Mt × ns with orthonormal columns. Equal power 1/ns.
    The observation is ``g^H F x``, so the power is ``(rho_j / ns) ||V^H g||^2``.
    """
    projected = v_streams.conj().T @ g
    return float((rho_j / ns) * np.sum(np.abs(projected) ** 2))


def link_rates(channel, g, q, rho_d, rho_j, rho_q):
    """Unjammed rate, MMSE jammed rate, naive jammed rate, and overheard power.

    One economy SVD supplies every column. With ``ns = min(Mt, Mr)`` the
    precoder spans the row space of H, so the jammed covariance is
    ``(rho_d / ns) H H^H``.
    """
    mr, mt = channel.shape
    ns = n_streams(mt, mr)
    u, singular, v_full = _svd_economy(channel)
    v = v_full[:, :ns]
    singular = np.real(singular[:ns])
    signal = (rho_d / ns) * (channel @ channel.conj().T)
    noise = np.eye(mr, dtype=complex) + rho_q * np.outer(q, q.conj())
    mmse = _log2det_pd(noise + signal) - _log2det_pd(noise)
    gain = (rho_d / ns) * np.square(singular)
    leak = u[:, :ns].conj().T @ q
    naive = float(np.sum(np.log2(1.0 + gain / (1.0 + rho_q * np.abs(leak) ** 2))))
    return {
        "ns": ns,
        "unjammed": unjammed_rate(singular, rho_d, ns),
        "jammed_mmse": mmse,
        "jammed_naive": naive,
        "overheard": overheard_power(g, v, rho_j, ns),
    }
