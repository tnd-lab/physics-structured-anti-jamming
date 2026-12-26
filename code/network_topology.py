"""Canonical MMPI network topology --- the single source of truth for the paper.

Realizes Section II of the manuscript end to end and is consumed by every
downstream stage (EC analysis, exhaustive-search benchmark, DDQN / AT--RTR):

  positions   Hub, (Tx_n, Rx_n) pairs from the RPGM trace; jammer from RWP.
              The paper seed replays the stored traces; any other seed draws
              its own trajectories (mobility.py). One position per epoch.
  large scale 3GPP UMi path gain L_AB (eq_pathloss, shared_config)
              multiplied by frequency-flat, per-link AR(1) lognormal shadowing,
              one value per epoch
  small scale Nakagami-m magnitudes, |h|^2 ~ Gamma(m, Omega/m) (PDF_Naka),
              redrawn every coherence block of ``steps_per_block`` steps
  time scales an epoch (1 s) holds ``blocks_per_epoch`` coherence blocks, so
              geometry and shadowing are constant over the blocks of an epoch
  matrices    H[t] (N,K) legitimate, G[t] (N,K) overheard (Tx_n -> J), and
              Q[t] (N,K) jamming-interference (J -> Rx_n) magnitudes;
              G and Q are both hidden from the Hub (subsec_channel_model)
  jammer rule attack the pair with the highest overheard SNR (eq_attack)
  activity    a stationary two-state Markov on/off trace, continuous across
              coherence-block boundaries and shared by all compared methods
  SINR        v4 finite-power jammer: the attacked pair is NOT erased; it
              retains the residual rate log2(1 + SINR) with
              SINR_n = P_n|h_n|^2 / (P_J|q_n|^2 + sigma^2)  (eq_sinr).
              The v3 erasure model is the limit P_J -> infinity.

Selection and damage travel over *different* links: the jammer picks its
target with G (Tx_n -> J) but inflicts loss through Q (J -> Rx_n).  Under
mobility these decouple, so a highly vulnerable pair is not necessarily a
badly damaged one -- the effect the v4 model exists to expose.

"""
from __future__ import annotations

import itertools

import numpy as np

from mobility import generate_traces
from shared_config import (CODE_DIR, action_count, blocks_per_epoch, dbm_to_watt,
                           jammed_bands, jammer_active_probability, jammer_power_dbm,
                           noise_power_dbm, num_epochs, path_gain_linear)


# ----------------------------------------------------------------------
# Positions and channel matrices
# ----------------------------------------------------------------------
def uses_stored_trace(cfg):
    """True when the positions come from the two CSV traces."""
    mode = cfg["mobility"].get("trajectory", "auto")
    if mode == "auto":
        return int(cfg["seed"]) == int(cfg.get("paper_seed", cfg["seed"]))
    return mode == "trace"


def load_traces(cfg):
    """Raw per-epoch tracks: jammer (E, 2) and group (E, 20)."""
    epochs = num_epochs(cfg)
    if uses_stored_trace(cfg):
        rwp = np.loadtxt(CODE_DIR / "data_pos_RWP.csv", delimiter=",")[:epochs, :2]
        rpgm = np.loadtxt(CODE_DIR / "data_pos_RPGM.csv", delimiter=",")[:epochs]
        if len(rpgm) < epochs or len(rwp) < epochs:
            raise ValueError(f"the stored traces hold {min(len(rpgm), len(rwp))} epochs, need {epochs}")
        return rwp, rpgm
    return generate_traces(cfg, epochs, int(cfg["seed"]) + 7000)


def load_positions(cfg):
    """Per-epoch (jammer, tx, rx) positions."""
    rwp, rpgm = load_traces(cfg)
    n = cfg["network"]["num_pairs"]
    tx = np.stack([rpgm[:, 4 + 4 * i:6 + 4 * i] for i in range(n)], axis=1)
    rx = np.stack([rpgm[:, 6 + 4 * i:8 + 4 * i] for i in range(n)], axis=1)
    return rwp[:, :2], tx, rx


def load_hub_positions(cfg):
    """Hub position per epoch: the first RPGM reference node (columns 0:2)."""
    return load_traces(cfg)[1][:, :2]


def _ar1_shadowing_db(rng, blocks, n, std_db, correlation):
    """Stationary, frequency-flat Gaussian shadowing for one link family."""
    values = np.empty((blocks, n), dtype=float)
    values[0] = rng.normal(0.0, std_db, size=n)
    innovation_std = std_db * np.sqrt(max(0.0, 1.0 - correlation ** 2))
    for block in range(1, blocks):
        values[block] = (correlation * values[block - 1]
                         + rng.normal(0.0, innovation_std, size=n))
    return values


def generate_jammer_activity(cfg, blocks=None, steps=None, seed=None):
    """Generate one stationary Markov on/off trace, continuous across blocks."""
    blocks = cfg["mobility"]["num_blocks"] if blocks is None else int(blocks)
    steps = cfg["mobility"]["steps_per_block"] if steps is None else int(steps)
    activity = cfg.get("jammer_activity", {})
    p11 = float(activity.get("p_stay_on", 1.0))
    p00 = float(activity.get("p_stay_off", 0.0))
    rng = np.random.default_rng(cfg["seed"] + 4000 if seed is None else seed)
    flat = np.empty(blocks * steps, dtype=bool)
    flat[0] = rng.random() < jammer_active_probability(cfg)
    for index in range(1, len(flat)):
        stay = p11 if flat[index - 1] else p00
        flat[index] = flat[index - 1] if rng.random() < stay else not flat[index - 1]
    return flat.reshape(blocks, steps)


def generate_channels_full(cfg):
    """Generate composite magnitudes |h_tilde| = sqrt(L)|h| once for all methods.

    Three link families are drawn, all mutually independent (subsec_channel_model
    already assumes independence across distinct physical links, so the v4
    jamming-interference link needs no new assumption):

      h : Tx_n -> Rx_n  legitimate
      g : Tx_n -> J     overheard, drives the jammer's *target selection*
      q : J    -> Rx_n  jamming interference, drives the *damage inflicted*

    Also returns the Nakagami shape tensors (m_d, m_j, m_q) so the EC analysis
    can condition on the same snapshot parameters that produced the channels.

    Fading is drawn per block; distances and shadowing per epoch, then
    repeated over the ``blocks_per_epoch`` blocks of the epoch. With one block
    per epoch the draws are those of the single-time-scale model."""
    rng = np.random.default_rng(cfg["seed"])
    jammer, tx, rx = load_positions(cfg)
    epochs, n, _ = tx.shape
    per = blocks_per_epoch(cfg)
    blocks = epochs * per
    k = cfg["network"]["num_bands"]
    net = cfg["network"]
    # A link/band's fading law is fixed across blocks; only its realization changes.
    m_d = np.broadcast_to(rng.uniform(net["nakagami_m_min"], net["nakagami_m_max"],
                                     (1, n, k)), (blocks, n, k)).copy()
    m_j = np.broadcast_to(rng.uniform(net["nakagami_m_min"], net["nakagami_m_max"],
                                     (1, n, k)), (blocks, n, k)).copy()
    m_q = np.broadcast_to(rng.uniform(net["nakagami_m_min"], net["nakagami_m_max"],
                                     (1, n, k)), (blocks, n, k)).copy()
    omega = net["nakagami_omega"]
    # If X^2~Gamma(m,Omega/m), then X is Nakagami(m,Omega). The first block of
    # every epoch is drawn before the shadowing and the other blocks after it,
    # so the large scale does not depend on blocks_per_epoch.
    first = np.arange(epochs) * per
    x_d, x_j, x_q = (np.empty((blocks, n, k)) for _ in range(3))
    for x, m in ((x_d, m_d), (x_j, m_j), (x_q, m_q)):
        x[first] = np.sqrt(rng.gamma(m[first], omega / m[first]))
    d_d = np.linalg.norm(tx - rx, axis=2)
    d_j = np.linalg.norm(tx - jammer[:, None, :], axis=2)
    d_q = np.linalg.norm(rx - jammer[:, None, :], axis=2)     # J -> Rx_n
    std = net.get("shadowing_std_db", {})
    corr = net.get("shadowing_correlation", {})
    s_d = _ar1_shadowing_db(rng, epochs, n, float(std.get("data", 0.0)),
                            float(corr.get("data", 0.0)))
    s_j = _ar1_shadowing_db(rng, epochs, n, float(std.get("sensing", 0.0)),
                            float(corr.get("sensing", 0.0)))
    s_q = _ar1_shadowing_db(rng, epochs, n, float(std.get("interference", 0.0)),
                            float(corr.get("interference", 0.0)))
    # S_X is frequency-flat for a physical link and therefore shared by its K bands.
    gain_d = path_gain_linear(d_d, cfg) * 10.0 ** (s_d / 10.0)
    gain_j = path_gain_linear(d_j, cfg) * 10.0 ** (s_j / 10.0)
    gain_q = path_gain_linear(d_q, cfg) * 10.0 ** (s_q / 10.0)
    later = np.setdiff1d(np.arange(blocks), first)
    for x, m in ((x_d, m_d), (x_j, m_j), (x_q, m_q)):
        x[later] = np.sqrt(rng.gamma(m[later], omega / m[later]))
    gain_d, gain_j, gain_q, s_d, s_j, s_q = (
        np.repeat(x, per, axis=0) for x in (gain_d, gain_j, gain_q, s_d, s_j, s_q))
    h = np.sqrt(gain_d)[:, :, None] * x_d
    g = np.sqrt(gain_j)[:, :, None] * x_j
    q = np.sqrt(gain_q)[:, :, None] * x_q
    return h, g, q, m_d, m_j, m_q, s_d, s_j, s_q


class NetworkTopology:
    """One realization of the MMPI network across all coherence blocks."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.n = cfg["network"]["num_pairs"]
        self.k = cfg["network"]["num_bands"]
        self.jammed = jammed_bands(cfg)
        self.blocks_per_epoch = blocks_per_epoch(cfg)
        per_epoch = load_positions(cfg)
        self.n_epochs = per_epoch[1].shape[0]
        # Per-block copies, so every block-indexed method sees its epoch's geometry.
        self.jammer_pos, self.tx_pos, self.rx_pos = (
            np.repeat(x, self.blocks_per_epoch, axis=0) for x in per_epoch)
        self.hub_pos = np.repeat(load_hub_positions(cfg), self.blocks_per_epoch, axis=0)
        self.epoch_of_block = np.arange(self.n_epochs * self.blocks_per_epoch) // self.blocks_per_epoch
        self.epoch_starts = np.arange(self.n_epochs) * self.blocks_per_epoch
        (self.h, self.g, self.q, self.m_d, self.m_j, self.m_q,
         self.shadow_d_db, self.shadow_j_db,
         self.shadow_q_db) = generate_channels_full(cfg)
        self.activity = generate_jammer_activity(cfg)
        self.omega = cfg["network"]["nakagami_omega"]
        noise = dbm_to_watt(noise_power_dbm(cfg))
        self.rho = dbm_to_watt(cfg["network"]["tx_power_dbm"]) / noise
        self.rho_q = dbm_to_watt(jammer_power_dbm(cfg)) / noise
        self.actions = np.asarray(
            list(itertools.permutations(range(self.k), self.n)), dtype=int)

    # -- physical quantities per block ---------------------------------
    def legit_snr(self, block, allocation):
        """Received SNR of each pair on its assigned band (eq_snr)."""
        idx = np.arange(self.n)
        return self.rho * np.abs(self.h[block, idx, allocation]) ** 2

    def overheard_snr(self, block, allocation):
        """SNR overheard by the jammer from each active pair (eq_snr_jammer)."""
        idx = np.arange(self.n)
        return self.rho * np.abs(self.g[block, idx, allocation]) ** 2

    def jam_inr(self, block, allocation):
        """Interference-to-noise ratio the jammer would inflict on each Rx.

        P_J |q_n|^2 / sigma^2 on the band assigned to pair n.  Only the entry of
        the attacked pair is realized; the others are counterfactual.
        """
        idx = np.arange(self.n)
        return self.rho_q * np.abs(self.q[block, idx, allocation]) ** 2

    def jammer_target(self, block, allocation):
        """Reactive-jammer rule (eq_attack): (attacked pair n*, band f_J*).

        Selection uses the *overheard* SNR only: the jammer knows what it hears,
        not what it will destroy.
        """
        pair = int(np.argmax(self.overheard_snr(block, allocation)))
        return pair, int(allocation[pair])

    def sum_rate(self, block, allocation, active=True):
        """Jammed sum rate (eq_sumrate) and the attacked pair.

        v4: the attacked pair keeps its residual SINR rate instead of being
        erased.  Recovers the v3 erasure model as rho_q -> infinity.
        """
        snr = self.legit_snr(block, allocation)
        rates = np.log2(1.0 + snr)
        if not active:
            return float(rates.sum()), -1
        if self.jammed > 1:
            order = np.argsort(-self.overheard_snr(block, allocation), kind="stable")
            pairs = order[:self.jammed]
            inr = self.jam_inr(block, allocation)[pairs]
            rates[pairs] = np.log2(1.0 + snr[pairs] / (1.0 + inr))
            return float(rates.sum()), int(order[0])
        pair, _ = self.jammer_target(block, allocation)
        inr = self.jam_inr(block, allocation)[pair]
        rates[pair] = np.log2(1.0 + snr[pair] / (1.0 + inr))
        return float(rates.sum()), pair

    def exhaustive_best(self, block, active=True):
        """Known-CSI per-snapshot benchmark (eq_upper_benchmark)."""
        best_rate, best_action = -1.0, None
        for allocation in self.actions:
            rate, _ = self.sum_rate(block, allocation, active=active)
            if rate > best_rate:
                best_rate, best_action = rate, allocation
        return best_action, best_rate

    def exhaustive_trace_mean(self, block, activity_trace=None):
        """Full-CSI benchmark averaged over a block's known on/off states."""
        trace = self.activity[block] if activity_trace is None else np.asarray(activity_trace)
        active_fraction = float(np.mean(trace))
        active_best = self.exhaustive_best(block, active=True)[1]
        inactive_best = self.exhaustive_best(block, active=False)[1]
        return active_fraction * active_best + (1.0 - active_fraction) * inactive_best

    # -- EC-analysis interface (manuscript Sec. V, two-layer expectation) --
    def avg_snr(self, block, tx_power_dbm=None):
        """Snapshot average SNRs (rho_D, rho_J, rho_Q): geometry only, no fading.

        rho_D,n = P   L(d_TxRx,n) / sigma^2 (Lemma 1 input),
        rho_J,n = P   L(d_TxJ,n)  / sigma^2 (Lemma 2 / Prop. 1 input),
        rho_Q,n = P_J L(d_JRx,n)  / sigma^2 (Lemma 3 input, v4).

        rho_J and rho_Q are the two faces of the jammer: what it *hears* from
        Tx_n and what it *delivers* to Rx_n.  They are driven by different
        distances and therefore decouple under mobility.
        """
        p_dbm = (self.cfg["network"]["tx_power_dbm"]
                 if tx_power_dbm is None else tx_power_dbm)
        noise = dbm_to_watt(noise_power_dbm(self.cfg))
        rho0 = dbm_to_watt(p_dbm) / noise
        rho0_j = dbm_to_watt(jammer_power_dbm(self.cfg)) / noise
        d_leg = np.linalg.norm(self.tx_pos[block] - self.rx_pos[block], axis=1)
        d_jam = np.linalg.norm(self.tx_pos[block] - self.jammer_pos[block], axis=1)
        d_int = np.linalg.norm(self.rx_pos[block] - self.jammer_pos[block], axis=1)
        return (rho0 * path_gain_linear(d_leg, self.cfg)
                * 10.0 ** (self.shadow_d_db[block] / 10.0),
                rho0 * path_gain_linear(d_jam, self.cfg)
                * 10.0 ** (self.shadow_j_db[block] / 10.0),
                rho0_j * path_gain_linear(d_int, self.cfg)
                * 10.0 ** (self.shadow_q_db[block] / 10.0))

    def nakagami_shapes(self, block, allocation):
        """Shapes (m_D, m_J, m_Q) of the bands selected by the fixed allocation."""
        idx = np.arange(self.n)
        return (self.m_d[block, idx, allocation],
                self.m_j[block, idx, allocation],
                self.m_q[block, idx, allocation])

    def fading_ensemble(self, block, allocation, n_mc, seed=0, tx_power_dbm=None):
        """Snapshot-conditioned Monte Carlo: redraw fading with fixed geometry
        and shapes. Returns (snr_D, snr_J, inr_Q), each of shape (n_mc, N), on
        the bands of the given allocation."""
        rng = np.random.default_rng(seed)
        rho_d, rho_j, rho_q = self.avg_snr(block, tx_power_dbm)
        m_d, m_j, m_q = self.nakagami_shapes(block, allocation)
        g_d = rng.gamma(m_d, self.omega / m_d, size=(int(n_mc), self.n))
        g_j = rng.gamma(m_j, self.omega / m_j, size=(int(n_mc), self.n))
        g_q = rng.gamma(m_q, self.omega / m_q, size=(int(n_mc), self.n))
        return rho_d * g_d, rho_j * g_j, rho_q * g_q

    def fading_ensemble_full(self, block, n_mc, seed=0, tx_power_dbm=None):
        """Snapshot-conditioned Monte Carlo on all K bands: (snr_D, snr_J, inr_Q)
        tensors of shape (n_mc, N, K), for expectations that involve a search
        over allocations (e.g., the exhaustive-search benchmark)."""
        rng = np.random.default_rng(seed)
        rho_d, rho_j, rho_q = self.avg_snr(block, tx_power_dbm)
        m_d, m_j, m_q = self.m_d[block], self.m_j[block], self.m_q[block]   # (N,K)
        g_d = rng.gamma(m_d, self.omega / m_d, size=(int(n_mc), self.n, self.k))
        g_j = rng.gamma(m_j, self.omega / m_j, size=(int(n_mc), self.n, self.k))
        g_q = rng.gamma(m_q, self.omega / m_q, size=(int(n_mc), self.n, self.k))
        return (rho_d[None, :, None] * g_d,
                rho_j[None, :, None] * g_j,
                rho_q[None, :, None] * g_q)


class NetworkEnv:
    """Sequential (per-time-step) MDP wrapper of one coherence block's channels.

    Shared by every learning method (DDQN baseline, AT--RTR): given the fixed
    (H, G, Q) of a block and its Markov activity-trace slice, it maps an action
    to the SINR sum-rate
    reward (eq_sumrate) and the post-attack observation (eq_def_state), and
    applies the imperfect-detection kernel (subsec_imperfect) to the reported
    jammed band. Pure NumPy: no learning-framework dependency.

    The Hub observes neither G nor Q.  Under the v4 finite-power model the
    reward itself is graded rather than binary, so the residual damage is the
    only channel through which the agent can learn about Q.

    With ``jammed_bands`` J > 1 the jammer attacks its J best-heard pairs and
    the report is a K-vector of jammed bands followed by an attack flag, so
    the last entry is still zero exactly when the report is null."""

    def __init__(self, cfg, h, g, q, seed=0, activity_trace=None):
        self.cfg, self.h, self.g, self.q = cfg, h, g, q
        self.n = cfg["network"]["num_pairs"]
        self.k = cfg["network"]["num_bands"]
        self.jammed = jammed_bands(cfg)
        self.actions = np.asarray(list(itertools.permutations(range(self.k), self.n)), dtype=int)
        assert len(self.actions) == action_count(cfg)
        noise = dbm_to_watt(noise_power_dbm(cfg))
        self.rho = dbm_to_watt(cfg["network"]["tx_power_dbm"]) / noise
        self.rho_q = dbm_to_watt(jammer_power_dbm(cfg)) / noise
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        if activity_trace is None:
            activity_trace = generate_jammer_activity(cfg, blocks=1, seed=self.seed + 4000)[0]
        self.activity_trace = np.asarray(activity_trace, dtype=bool).reshape(-1)
        if not len(self.activity_trace):
            raise ValueError("activity_trace must contain at least one sub-time step")
        self.activity_index = 0
        self.last_allocation = np.full(self.n, -1, dtype=int)
        self.last_jammed = -1
        self.last_jammed_set = ()

    @property
    def observation_size(self):
        report = 1 if self.jammed == 1 else self.k + 1
        return self.k + report + self.n * self.k

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.activity_index = 0
        self.last_allocation = np.full(self.n, -1, dtype=int)
        self.last_jammed = -1
        self.last_jammed_set = ()
        return self.observation()

    def observation(self):
        occupancy = np.zeros(self.k, dtype=float)
        assigned = self.last_allocation >= 0
        occupancy[self.last_allocation[assigned]] = ((np.arange(self.n)[assigned] + 1)
                                                      / self.n)
        if self.jammed > 1:
            bands = np.zeros(self.k, dtype=float)
            bands[list(self.last_jammed_set)] = 1.0
            flag = float(len(self.last_jammed_set) > 0)
            return np.concatenate([occupancy, self.h.reshape(-1), bands, [flag]])
        # Null report -> 0; band indices 0,...,K-1 -> 1/K,...,1.
        report = (self.last_jammed + 1) / self.k
        return np.concatenate([occupancy, self.h.reshape(-1), [report]])

    def evaluate(self, action_index, active=None):
        """Pure sum rate and jammed band for an action.

        No state mutation and no RNG consumption, so it is safe to sweep over
        every action (exhaustive search) without perturbing the detection RNG
        stream used by the sequential learners.
        """
        allocation = self.actions[int(action_index)]
        if active is None:
            if self.activity_index >= len(self.activity_trace):
                raise RuntimeError("activity trace exhausted; provide one state per step")
            active = bool(self.activity_trace[self.activity_index])
        idx = np.arange(self.n)
        active_g = self.rho * np.abs(self.g[idx, allocation]) ** 2
        active_h = self.rho * np.abs(self.h[idx, allocation]) ** 2
        rates = np.log2(1.0 + active_h)
        if not active:
            return allocation, float(rates.sum()), -1
        if self.jammed > 1:
            pairs = np.argsort(-active_g, kind="stable")[:self.jammed]
            inr = self.rho_q * np.abs(self.q[pairs, allocation[pairs]]) ** 2
            rates[pairs] = np.log2(1.0 + active_h[pairs] / (1.0 + inr))
            # The first entry is the best-heard pair's band, as for J = 1.
            return allocation, float(rates.sum()), int(allocation[pairs[0]])
        jammed_pair = int(np.argmax(active_g))       # selection: Tx_n -> J link
        jammed_band = int(allocation[jammed_pair])
        # damage: J -> Rx_n link, a different link from the one that selected it
        inr = self.rho_q * np.abs(self.q[jammed_pair, allocation[jammed_pair]]) ** 2
        rates[jammed_pair] = np.log2(1.0 + active_h[jammed_pair] / (1.0 + inr))
        return allocation, float(rates.sum()), jammed_band

    def step(self, action_index):
        if self.activity_index >= len(self.activity_trace):
            raise RuntimeError("activity trace exhausted; provide one state per step")
        active = bool(self.activity_trace[self.activity_index])
        allocation, reward, jammed_band = self.evaluate(action_index, active=active)
        self.activity_index += 1
        if self.jammed > 1:
            # Perfect detector (validate_config refuses an imperfect one for J > 1).
            if jammed_band < 0:
                self.last_jammed_set = ()
            else:
                sensed = self.rho * np.abs(self.g[np.arange(self.n), allocation]) ** 2
                pairs = np.argsort(-sensed, kind="stable")[:self.jammed]
                self.last_jammed_set = tuple(int(b) for b in allocation[pairs])
            self.last_allocation, self.last_jammed = allocation, jammed_band
            return self.observation(), reward, jammed_band
        detect = self.cfg.get("detection", {})
        p_md = float(detect.get("miss_probability", 0.0))
        p_fa = float(detect.get("false_alarm_probability", 0.0))
        if jammed_band < 0:
            reported_band = int(self.rng.integers(self.k)) if self.rng.random() < p_fa else -1
        elif self.rng.random() < p_md:
            reported_band = -1
        elif self.rng.random() < p_fa and self.k > 1:
            reported_band = int(self.rng.choice([b for b in range(self.k)
                                                 if b != jammed_band]))
        else:
            reported_band = jammed_band
        self.last_allocation, self.last_jammed = allocation, reported_band
        return self.observation(), reward, jammed_band
