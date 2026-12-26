"""Shared configuration and physical-model utilities."""
from __future__ import annotations

import json
import math
from pathlib import Path


# CODE_DIR is this folder, beside the two position CSVs. ROOT is the v6 folder.
CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent


def load_config(profile: str = "paper", seed=None) -> dict:
    """Load a profile. ``seed`` replaces the profile seed, which drives the
    fading, the shadowing, the jammer activity, and (for any seed other than
    the profile seed) the generated trajectories."""
    path = ROOT / "config" / f"{profile}.json"
    with path.open("r", encoding="utf-8") as stream:
        cfg = json.load(stream)
    validate_config(cfg)
    cfg["paper_seed"] = int(cfg["seed"])
    if seed is not None:
        cfg["seed"] = int(seed)
    return cfg


def validate_config(cfg: dict) -> None:
    n = cfg["network"]["num_pairs"]
    k = cfg["network"]["num_bands"]
    if not 1 <= n <= k:
        raise ValueError("Require 1 <= num_pairs <= num_bands")
    learn = cfg["learning"]
    if not 0.0 <= learn["epsilon_min"] <= learn["epsilon_start"] <= 1.0:
        raise ValueError("Invalid epsilon range")
    if not 0.0 <= learn["gamma"] < 1.0:
        raise ValueError("Discount factor must satisfy 0 <= gamma < 1")
    detect = cfg.get("detection", {})
    for name in ("miss_probability", "false_alarm_probability"):
        if not 0.0 <= detect.get(name, 0.0) <= 1.0:
            raise ValueError(f"Invalid detection probability: {name}")
    net = cfg["network"]
    std = net.get("shadowing_std_db", {})
    corr = net.get("shadowing_correlation", {})
    for link in ("data", "sensing", "interference"):
        if float(std.get(link, 0.0)) < 0.0:
            raise ValueError(f"shadowing_std_db.{link} must be nonnegative")
        if not 0.0 <= float(corr.get(link, 0.0)) < 1.0:
            raise ValueError(f"shadowing_correlation.{link} must lie in [0,1)")
    activity = cfg.get("jammer_activity", {})
    activity_defaults = {"p_stay_on": 1.0, "p_stay_off": 0.0}
    for name in ("p_stay_on", "p_stay_off"):
        if not 0.0 <= float(activity.get(name, activity_defaults[name])) <= 1.0:
            raise ValueError(f"jammer_activity.{name} must lie in [0,1]")
    mob = cfg["mobility"]
    if mob["num_blocks"] < 1 or mob["steps_per_block"] < 1:
        raise ValueError("num_blocks and steps_per_block must be positive")
    per = int(mob.get("blocks_per_epoch", 1))
    if per < 1 or int(mob["num_blocks"]) % per:
        raise ValueError("blocks_per_epoch must be positive and divide num_blocks")
    if mob.get("trajectory", "auto") not in ("auto", "trace", "generated"):
        raise ValueError("mobility.trajectory must be auto, trace, or generated")
    jammed = int(net.get("jammed_bands", 1))
    if not 1 <= jammed <= n:
        raise ValueError("Require 1 <= jammed_bands <= num_pairs")
    if jammed > 1 and (detect.get("miss_probability", 0.0) or detect.get("false_alarm_probability", 0.0)):
        raise ValueError("an imperfect detector is modeled for one jammed band only")


def blocks_per_epoch(cfg: dict) -> int:
    """Fading blocks per geometry epoch.

    Small-scale fading is redrawn every block of ``steps_per_block`` steps.
    Positions and shadowing change once per epoch of ``blocks_per_epoch``
    blocks. One block per epoch is the single-time-scale model.
    """
    return int(cfg["mobility"].get("blocks_per_epoch", 1))


def num_epochs(cfg: dict) -> int:
    return int(cfg["mobility"]["num_blocks"]) // blocks_per_epoch(cfg)


def jammed_bands(cfg: dict) -> int:
    """Number of pairs the reactive jammer attacks at once (J)."""
    return int(cfg["network"].get("jammed_bands", 1))


def coherence_ms(cfg: dict) -> float:
    """Fading coherence time T_c = steps_per_block x slot duration, in ms."""
    mob = cfg["mobility"]
    return float(mob["steps_per_block"]) * float(mob.get("slot_ms", 2.0))


def doppler_hz(cfg: dict, speed_m_s: float) -> float:
    """Maximum Doppler shift f_D = v f_c / c."""
    return float(speed_m_s) * cfg["network"]["carrier_ghz"] * 1e9 / 299792458.0


def jammer_power_dbm(cfg: dict) -> float:
    """Jammer transmit power P_J [dBm] (v4 finite-power SINR jammer).

    Absent from a config, it defaults to the legitimate transmit power, i.e.,
    a jammer with no power advantage.  The erasure model of v3 is recovered in
    the limit P_J -> infinity.
    """
    net = cfg["network"]
    return float(net.get("jammer_power_dbm", net["tx_power_dbm"]))


def jammer_active_probability(cfg: dict) -> float:
    """Stationary probability of the two-state Markov jammer being active."""
    activity = cfg.get("jammer_activity", {})
    p11 = float(activity.get("p_stay_on", 1.0))
    p00 = float(activity.get("p_stay_off", 0.0))
    denominator = 2.0 - p00 - p11
    if denominator <= 0.0:  # both states absorbing; default to always active
        return 1.0
    return (1.0 - p00) / denominator


def noise_power_dbm(cfg: dict) -> float:
    net = cfg["network"]
    return (net["noise_density_dbm_hz"]
            + 10.0 * math.log10(net["bandwidth_hz"])
            + net["noise_figure_db"])


def dbm_to_watt(value_dbm):
    return 10.0 ** ((value_dbm - 30.0) / 10.0)


def path_gain_linear(distance_m, cfg: dict):
    """3GPP UMi NLoS power gain used by the manuscript and Python pipeline."""
    import numpy as np

    net = cfg["network"]
    d = np.maximum(np.asarray(distance_m, dtype=float), net["reference_distance_m"])
    gain_db = (net["antenna_gain_tx_db"] + net["antenna_gain_rx_db"]
               - 22.7 - 26.0 * np.log10(net["carrier_ghz"])
               - 36.7 * np.log10(d / net["reference_distance_m"]))
    return 10.0 ** (gain_db / 10.0)


def action_count(cfg: dict) -> int:
    n = cfg["network"]["num_pairs"]
    k = cfg["network"]["num_bands"]
    return math.factorial(k) // math.factorial(k - n)
