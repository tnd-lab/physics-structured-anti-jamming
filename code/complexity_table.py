"""Leading terms of the computational-complexity expressions (the complexity table).

The integers are the polynomials inside the O, with bias and activation
terms omitted. They are not profiler counts. A backward pass is the same
order as one forward and is not given an extra factor. Discrete SAC is the
exception already stated in the manuscript: one minibatch pays for the
actor and both critics.

The LSTM of AT--RTR reads the scalar observation of width K(N+1)+1. PPO,
SAC, factored assignment, DDQN, and the auxiliary network read a length-S
stack of that observation plus the activity belief. The raw-array width replaces the
NK channel features by the real and imaginary entries of every legitimate
matrix. That network is the comparison curve; it is not the trained actor.
"""
from __future__ import annotations

import numpy as np

N, K = 4, 5
A = 120  # K! / (K - N)!
T, LAM = 1000, 10  # coherence blocks of the trace, steps per block
BM = 128
S, H = 16, 64
NU = 64
STEPS = T * LAM
# One gradient step per training decision once the replay holds a minibatch.
N_OPT_PERSIST = STEPS - BM + 1
N_OPT_DDQN = N_OPT_PERSIST
N_OPT_SAC = STEPS - 256 + 1
# PPO: one update per full rollout of BM training samples (rollouts span blocks).
N_CALLS = STEPS // BM
N_OPT_PPO = N_CALLS * 4
Z_DDQN = K * (N + 1) + 1
Z_PPO = S * (K + N * K + 2)


def c_ff(zin: int, zout: int) -> int:
    return zin * H + H * H + H * zout


def trace(decisions: int, one: int, n_opt: int, batch_row: int) -> int:
    return decisions * one + n_opt * BM * batch_row


def cost_rows():
    """(method, multiply-adds per decision, per minibatch row, per trace) for every method."""
    assert (N_OPT_DDQN, N_OPT_PERSIST, N_OPT_SAC, N_OPT_PPO) == (9873, 9873, 9745, 312)
    assert (Z_DDQN, Z_PPO) == (26, 432)

    cat = c_ff(Z_PPO, A)
    phys = c_ff(Z_PPO, 2 * N * K) + N * A
    embed = c_ff(Z_PPO, 2 * N * K) + (2 * N * K) * A
    fact = c_ff(Z_PPO, N * K) + (N * K) * A
    ddqn = c_ff(Z_PPO, A)
    aux = c_ff(Z_PPO, A) + H * (K + 1)
    sac_row = cat
    sac_batch = 3 * cat
    lstm = S * NU * (Z_DDQN + NU) + NU * A
    rate = N * A
    full = N * A

    rows = (
        ("Rate map", rate, None, T * rate),
        ("Full CSI", full, None, 2 * T * full),
        ("Physics PPO", phys, phys, trace(2 * STEPS, phys, N_OPT_PPO, phys)),
        ("Categorical PPO", cat, cat, trace(2 * STEPS, cat, N_OPT_PPO, cat)),
        ("Embedding PPO", embed, embed, trace(2 * STEPS, embed, N_OPT_PPO, embed)),
        ("Factored PPO", fact, fact, trace(2 * STEPS, fact, N_OPT_PPO, fact)),
        ("DDQN", ddqn, ddqn, trace(2 * STEPS, ddqn, N_OPT_DDQN, ddqn)),
        ("Auxiliary DDQN", aux, aux, trace(2 * STEPS, aux, N_OPT_PERSIST, aux)),
        ("Discrete SAC", sac_row, sac_batch, trace(2 * STEPS, sac_row, N_OPT_SAC, sac_batch)),
        ("AT--RTR", lstm, lstm, trace(2 * STEPS, lstm, N_OPT_PERSIST, lstm)),
    )
    return rows


def main() -> None:
    rows = cost_rows()
    cat_trace = rows[3][3]
    ddqn_trace = rows[6][3]
    at_trace = rows[9][3]
    print(f"calls={N_CALLS} ppo_steps={N_OPT_PPO} ddqn={N_OPT_DDQN} persist={N_OPT_PERSIST} sac={N_OPT_SAC}")
    print(f"ratio_ddqn_over_cat={ddqn_trace / cat_trace:.6f}")
    print(f"ratio_at_over_cat={at_trace / cat_trace:.6f}")
    for name, one, batch, total in rows:
        batch_s = "---" if batch is None else str(batch)
        print(f"{name:16}  decision={one:<12}  minibatch={batch_s:<14}  trace={total}")

    squares = (1, 2, 4, 8, 16, 32, 64)
    link = np.array([T * N * K * m ** 3 for m in squares], dtype=float)

    def raw_trace(m: int) -> int:
        zin = S * (K + 2 + 2 * N * K * m * m)
        one = c_ff(zin, A)
        return trace(2 * STEPS, one, N_OPT_PPO, one)

    raw = np.array([raw_trace(m) for m in squares], dtype=float)
    print(f"link_64={int(link[-1])} raw_row_64={c_ff(S * (K + 2 + 2 * N * K * 64 * 64), A)}")
    print(f"raw_trace_64={int(raw[-1])} ratio_raw_over_cat={raw[-1] / cat_trace:.6f}")
    print(f"cat_over_link64={cat_trace / link[-1]:.6f}")

    def sci(n: int) -> str:
        if n < 10000:
            return f"${n}$"
        exp = int(np.floor(np.log10(n)))
        mant = n / 10 ** exp
        return rf"${mant:.2f}\times 10^{{{exp}}}$"

    print("--- latex ---")
    for name, one, batch, total in rows:
        batch_n = None if batch is None else BM * batch
        batch_s = "---" if batch_n is None else sci(batch_n)
        print(f"{name} & {sci(one)} & {batch_s} & {sci(total)} \\\\")


if __name__ == "__main__":
    main()
