"""Two-state filter for the jammer's hidden on/off bit.

The observation at a decision is the previous step's detection report.
``predict_belief`` folds that report into the posterior of the bit that
produced it, then applies the Markov transition to the bit in force now.
With a perfect detector this is  p_11  after an attack report and  1-p_00
after a null report.
"""
from __future__ import annotations


def stationary_on(p_stay_on, p_stay_off):
    denominator = 2.0 - float(p_stay_off) - float(p_stay_on)
    if denominator <= 0.0:
        return 1.0
    return (1.0 - float(p_stay_off)) / denominator


def predict_belief(belief, report_null, p_stay_on, p_stay_off, p_miss, p_false_alarm):
    """Return Pr(B_t = 1 | reports through t-1).

    ``belief`` is Pr(B_{t-1} = 1 | reports through t-2). ``report_null`` is
    the detector output of the action just taken at t-1.
    """
    belief = float(belief)
    if report_null:
        like_on, like_off = float(p_miss), 1.0 - float(p_false_alarm)
    else:
        like_on, like_off = 1.0 - float(p_miss), float(p_false_alarm)
    denom = belief * like_on + (1.0 - belief) * like_off
    if denom <= 1e-12:
        posterior = 0.0 if report_null else 1.0
    else:
        posterior = belief * like_on / denom
    p11 = float(p_stay_on)
    p00 = float(p_stay_off)
    return p11 * posterior + (1.0 - p00) * (1.0 - posterior)
