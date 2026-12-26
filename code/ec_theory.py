"""
Closed-form EC theory for the MMPI / CFFA network under reactive jamming
(manuscript Sec. V) --- the pure math layer.

Every function here is a function of the abstract parameters
(rho_bar, m, Omega) only: no network, topology, or simulation knowledge.
The numerical counterpart is ``ec_validation``, which evaluates these closed
forms at the canonical network's operating point and validates them against
snapshot-conditioned Monte Carlo.

Implements:
  * Lemma 1  -- individual ergodic capacity  (Meijer-G / numerical integral)
  * Lemma 2  -- CDF/PDF of the jammed channel (highest order statistic of
                Gamma RVs)
  * Lemma 3  -- residual ergodic capacity under a finite-power jammer (v4),
                E[log2(1 + rho_D X / (1 + rho_Q Y))] with X, Y independent
                Gamma -- the quantity the erasure model sets to zero
  * Prop. 1  -- per-pair jamming-vulnerability probability  Xi_n
  * Theorem 1 -- exact (fading-layer) closed-form sum ergodic capacity,
                C_sum = sum_n C_n - sum_l Xi_l (C_l - C_l^jam)
  * Prop. 2  -- mobility-averaged ergodic capacity (averaged over the RPGM
                Tx-Rx distance distribution)
  * Prop. 3  -- generalized J-band ("smarter") reactive jammer
  * Prop. 4  -- impact of imperfect jamming detection (evaluated in the policy
                loop; it does NOT reduce to a (1 - p_fa) scalar factor)

Channel model: Nakagami-m magnitude  =>  channel power gain
    g ~ Gamma(shape = m, scale = Omega / m),     E[g] = Omega.
Instantaneous SNR over a link = rho_bar * g, with rho_bar = P * L / sigma^2
the average (transmit-side) SNR.

v4 finite-power jammer.  Target *selection* is unchanged -- it still depends
only on the overheard link Tx_n -> J -- so Lemma 2 and Prop. 1 carry over
verbatim and Xi_n is untouched.  What changes is the *damage*: the attacked
pair retains C^jam instead of losing everything, through the separate
interference link J -> Rx_n with average INR rho_Q.  Because that link is
physically distinct from the overheard link, the conditional independence that
makes Theorem 1 exact at the fading layer still holds with no new assumption.
Setting rho_Q -> infinity gives C^jam -> 0 and recovers the v3 erasure model.

Dependencies: numpy, scipy, matplotlib (mpmath optional, for the Meijer-G check).
The canonical pipeline stores channel tensors in NumPy ``.npz`` format.

Author: extended-journal code base.
"""

import numpy as np
from scipy import integrate
from scipy.stats import gamma as gamma_dist
from scipy.special import gammainc            # regularized lower incomplete gamma P(a,x)
from scipy.special import gammaln, roots_genlaguerre

try:
    import mpmath as mp                        # optional: closed-form Meijer-G check
    _HAVE_MPMATH = True
except Exception:                              # pragma: no cover
    _HAVE_MPMATH = False


# ======================================================================
# Lemma 1 : individual ergodic capacity
# ======================================================================
def individual_ec_numerical(rho_bar, m, Omega):
    """E[log2(1 + rho_bar * g)],  g ~ Gamma(m, Omega/m).  Robust quadrature."""
    scale = Omega / m
    f = lambda g: np.log2(1.0 + rho_bar * g) * gamma_dist.pdf(g, a=m, scale=scale)
    val, _ = integrate.quad(f, 0.0, np.inf, limit=200)
    return val




def individual_ec_meijerg(rho_bar, m, Omega):
    """Lemma 1 closed form:
        C = 1/(Gamma(m) ln2) * G^{3,1}_{2,3}( m/(rho_bar*Omega) | 0,1 ; 0,0,m ).
    Requires mpmath; returns None if unavailable.
    """
    if not _HAVE_MPMATH:
        return None
    z = mp.mpf(m) / (mp.mpf(rho_bar) * mp.mpf(Omega))
    G = mp.meijerg([[0], [1]], [[0, 0, m], []], z)
    return float(G / (mp.gamma(m) * mp.log(2)))


# ======================================================================
# Lemma 2 : statistics of the jammed channel  R_J = max_n g_{J,n}
# (highest order statistic among N independent Gamma RVs)
# ======================================================================
def jammed_channel_cdf(x, m_J, Omega_J):
    """F_{R_J}(x) = prod_n P(m_{J,n}, m_{J,n}/Omega_{J,n} * x)."""
    x = np.asarray(x, dtype=float)
    F = np.ones_like(x)
    for mn, On in zip(m_J, Omega_J):
        F *= gammainc(mn, (mn / On) * x)       # regularized lower incomplete gamma
    return F


def jammed_channel_pdf(x, m_J, Omega_J):
    """f_{R_J}(x) = sum_n f_n(x) * prod_{i != n} F_i(x)."""
    x = np.asarray(x, dtype=float)
    N = len(m_J)
    Fs = [gammainc(mn, (mn / On) * x) for mn, On in zip(m_J, Omega_J)]
    fs = [gamma_dist.pdf(x, a=mn, scale=On / mn) for mn, On in zip(m_J, Omega_J)]
    f = np.zeros_like(x)
    for n in range(N):
        prod = np.ones_like(x)
        for i in range(N):
            if i != n:
                prod *= Fs[i]
        f += fs[n] * prod
    return f


# ======================================================================
# Lemma 3 (v4) : residual EC of an attacked pair under a finite-power jammer
#   C^jam = E[ log2(1 + rho_D X / (1 + rho_Q Y)) ],
#   X ~ Gamma(m_D, Omega_D/m_D),  Y ~ Gamma(m_Q, Omega_Q/m_Q),  X _||_ Y.
# Evaluated by a tensor-product generalized Gauss-Laguerre rule, which matches
# the Gamma weight u^{m-1} e^{-u} exactly and so converges fast in the node
# count.  The v3 erasure model is the limit rho_Q -> infinity (C^jam -> 0).
# ======================================================================
_GL_CACHE = {}


def _gauss_laguerre(m, nodes):
    """Nodes/weights for  (1/Gamma(m)) * int_0^inf u^{m-1} e^{-u} f(u) du."""
    key = (round(float(m), 12), int(nodes))
    if key not in _GL_CACHE:
        u, w = roots_genlaguerre(int(nodes), float(m) - 1.0)
        _GL_CACHE[key] = (u, w * np.exp(-gammaln(float(m))))
    return _GL_CACHE[key]


def residual_ec_jammed(rho_D, m_D, Omega_D, rho_Q, m_Q, Omega_Q, nodes=48):
    """Lemma 3: ergodic capacity retained by the pair under attack.

    rho_Q is the average interference-to-noise ratio P_J L(d_JRx) / sigma^2 of
    the jammer -> receiver link.  rho_Q = 0 returns the unjammed EC of Lemma 1;
    rho_Q -> infinity returns 0, the erasure model.
    """
    if rho_Q <= 0.0:
        return individual_ec_numerical(rho_D, m_D, Omega_D)
    u_d, w_d = _gauss_laguerre(m_D, nodes)
    u_q, w_q = _gauss_laguerre(m_Q, nodes)
    x = (Omega_D / m_D) * u_d                      # signal power gain samples
    y = (Omega_Q / m_Q) * u_q                      # interference power gain
    sinr = (rho_D * x)[:, None] / (1.0 + rho_Q * y)[None, :]
    return float(w_d @ np.log2(1.0 + sinr) @ w_q)




# ======================================================================
# Prop. 1 : per-pair jamming vulnerability  Xi_n = Pr(gamma_{J,n} is the max)
# (v4: UNCHANGED.  Target selection still depends only on the overheard link,
#  so the order statistics of Lemma 2 and the vulnerability Xi_n carry over.)
# ======================================================================
def per_pair_vulnerability(rho_J, m_J, Omega_J):
    """Xi_n = int f_{gamma_n}(x) * prod_{i!=n} F_{gamma_i}(x) dx,
    with gamma_{J,i} = rho_J[i] * g_i,  g_i ~ Gamma(m_J[i], Omega_J[i]/m_J[i]).
    Returns array Xi (sums to 1)."""
    N = len(m_J)
    # SNR-domain Gamma parameters: gamma_i ~ Gamma(shape=m_i, scale=rho_i*Omega_i/m_i)
    sh = np.asarray(m_J, dtype=float)
    sc = np.array([rho_J[i] * Omega_J[i] / m_J[i] for i in range(N)])
    # The overheard SNRs span many orders of magnitude across the transmit-power
    # sweep (scales ~1e-5 at low power).  Integrating in the raw SNR variable
    # over [0, inf) makes the quadrature miss a narrow peak entirely, so we work
    # in the normalized variable u = x / s_ref on a finite, quantile-based range.
    s_ref = float(np.max(sc))
    if not np.isfinite(s_ref) or s_ref <= 0.0:
        raise ValueError(f"per_pair_vulnerability: degenerate Gamma scales {sc!r}")
    upper = max(float(gamma_dist.ppf(1.0 - 1e-14, a=sh[i], scale=sc[i]))
                for i in range(N)) / s_ref
    Xi = np.zeros(N)
    for n in range(N):
        def integrand(u, n=n):
            x = u * s_ref
            fn = gamma_dist.pdf(x, a=sh[n], scale=sc[n])
            prod = 1.0
            for i in range(N):
                if i != n:
                    prod *= gamma_dist.cdf(x, a=sh[i], scale=sc[i])
            return fn * prod * s_ref
        Xi[n], _ = integrate.quad(integrand, 0.0, upper, limit=400)
    # Prop. 1 proves sum_n Xi_n = 1 analytically, so the raw quadrature output is
    # returned unnormalized: renormalizing here would enforce the identity that
    # Fig. `fig_vulnerability` is meant to *validate*.  Guard against a quadrature
    # failure instead.
    s = Xi.sum()
    if not np.isclose(s, 1.0, atol=1e-6):
        raise RuntimeError(
            f"per_pair_vulnerability: quadrature gave sum(Xi) = {s!r}, expected 1.0; "
            "check the integration limits or the Gamma parameters.")
    return Xi


# ======================================================================
# Theorem 1 : factorized sum EC under rate/attack independence
# ======================================================================
def sum_ec(rho_D, m_D, Omega_D, rho_J, m_J, Omega_J,
           rho_Q=None, m_Q=None, Omega_Q=None, activity_probability=1.0):
    """Conditional/stationary sum EC with a Markov on/off jammer.

    C_sum = sum_n C_n - pi_on sum_l Xi_l (C_l - C_l^jam).

    rho_D, m_D, Omega_D : per-pair legitimate-link avg SNR / Nakagami params.
    rho_J, m_J, Omega_J : per-pair overheard-link avg SNR / Nakagami params
                          (target selection).
    rho_Q, m_Q, Omega_Q : per-pair jammer->receiver avg INR / Nakagami params
                          (damage).  Omitting them, or passing rho_Q = None,
                          recovers the v3 erasure model C^jam = 0.

    Exact at the fading layer: given the snapshot parameters, (C_l - C_l^jam)
    is a function of |h_l|^2 and |q_l|^2 only, while I_l is a function of
    {|g_n|^2} only.  Those are distinct physical links, so the independence
    already assumed in the channel model gives E[(R_l - R_l^jam) I_l] =
    (C_l - C_l^jam) * Xi_l with no additional hypothesis.  The factorization
    does NOT survive the mobility average -- use `mobility_averaged_sum_ec`,
    which keeps C, C^jam and Xi on a common geometry snapshot.

    Returns (C_sum, C_unjammed, C_per_pair, C_jam_per_pair, Xi)."""
    N = len(m_D)
    C = np.array([individual_ec_numerical(rho_D[n], m_D[n], Omega_D[n])
                  for n in range(N)])
    if rho_Q is None:
        C_jam = np.zeros(N)                              # erasure limit
    else:
        C_jam = np.array([
            residual_ec_jammed(rho_D[n], m_D[n], Omega_D[n],
                               rho_Q[n], m_Q[n], Omega_Q[n]) for n in range(N)])
    Xi = per_pair_vulnerability(rho_J, m_J, Omega_J)
    C_unjammed = float(C.sum())
    if not 0.0 <= activity_probability <= 1.0:
        raise ValueError("activity_probability must lie in [0,1]")
    C_loss = float(activity_probability * (Xi * (C - C_jam)).sum())
    return C_unjammed - C_loss, C_unjammed, C, C_jam, Xi


# ======================================================================
# Prop. 2 : mobility-averaged ergodic capacity
# ======================================================================




def mobility_averaged_sum_ec(conditioned_C, conditioned_Xi, conditioned_C_jam=None,
                             activity_probability=1.0):
    """Joint geometry average of sum(C) - sum(Xi*(C - C_jam)).

    Rows correspond to common mobility snapshots.  Keeping C, Xi and C_jam on
    the same row preserves their shared-geometry dependence: under mobility the
    legitimate distance, the overheard distance and the jammer->receiver
    distance are all functions of the same node positions, so the product of
    averages must NOT be substituted for the average of the product.  v4 adds a
    third coupled factor, which strengthens rather than weakens this point.
    """
    C = np.asarray(conditioned_C, dtype=float)
    Xi = np.asarray(conditioned_Xi, dtype=float)
    C_jam = (np.zeros_like(C) if conditioned_C_jam is None
             else np.asarray(conditioned_C_jam, dtype=float))
    if C.shape != Xi.shape or C.shape != C_jam.shape or C.ndim != 2:
        raise ValueError("conditioned_C, conditioned_Xi and conditioned_C_jam "
                         "must have equal (snapshots, pairs) shape")
    if not 0.0 <= activity_probability <= 1.0:
        raise ValueError("activity_probability must lie in [0,1]")
    return float(np.mean(np.sum(C, axis=1)
                         - activity_probability * np.sum(Xi * (C - C_jam), axis=1)))


# ======================================================================
# Prop. 3 : generalized J-band (smarter / multi-band) jammer
# ======================================================================
def sum_ec_multijammer(rho_D, m_D, Omega_D, rho_J, m_J, Omega_J, J,
                       rho_Q=None, m_Q=None, Omega_Q=None,
                       n_mc=200000, seed=0, activity_probability=1.0):
    """Prop. 3 (v4): J-band jammer, loss = sum_l Xi_l^{(J)} (C_l - C_l^jam).

    The top-J selection set is evaluated by Monte-Carlo over the overheard
    SNRs (the J links with the largest overheard SNR are attacked); each
    attacked link then retains its residual EC instead of being erased.
    Setting J = 1 recovers Theorem 1; rho_Q = None recovers the v3 erasure
    model, in which case J = N drives the sum EC to exactly zero."""
    rng = np.random.default_rng(seed)
    N = len(m_D)
    C = np.array([individual_ec_numerical(rho_D[n], m_D[n], Omega_D[n])
                  for n in range(N)])
    if rho_Q is None:
        C_jam = np.zeros(N)
    else:
        C_jam = np.array([
            residual_ec_jammed(rho_D[n], m_D[n], Omega_D[n],
                               rho_Q[n], m_Q[n], Omega_Q[n]) for n in range(N)])
    sc_J = np.array([rho_J[i] * Omega_J[i] / m_J[i] for i in range(N)])
    g_J = np.column_stack([rng.gamma(m_J[i], sc_J[i], size=n_mc)
                           for i in range(N)])           # overheard SNRs
    # indices of the J largest overheard SNRs per realization
    jammed = np.argsort(-g_J, axis=1)[:, :J]
    if not 0.0 <= activity_probability <= 1.0:
        raise ValueError("activity_probability must lie in [0,1]")
    loss = float(activity_probability * (C - C_jam)[jammed].sum(axis=1).mean())
    return float(C.sum()) - loss, float(C.sum()), C, C_jam
