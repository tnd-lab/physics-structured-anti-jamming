"""Checks for the three literature baselines.

    python selfcheck_baselines.py
"""
from __future__ import annotations

import numpy as np
import torch

from baseline_auxddqn import AuxDDQN, report_class
from baseline_factored import FactoredPPO
from baseline_sac import DiscreteSAC
from baseline_loop import run_method
from ppo import PPOConfig
from shared_config import load_config
from train_baselines import METHODS


def _check(name, cond):
    if not cond:
        raise AssertionError(name)
    print(f"[selfcheck] {name}", flush=True)


def check_report_class():
    k = 5
    for band in range(-1, k):
        frame = np.zeros(4, dtype=np.float32)
        frame[-2] = (band + 1) / k
        if report_class(frame, k) != band + 1:
            raise AssertionError(f"report class for band {band}")
    _check("report class is 0 for null and b+1 for band b", True)


def _fill_factored(policy, obs_np):
    """Four stochastic steps, one PPO update (rollout length 4)."""
    loss = None
    policy.begin()
    for _step in range(4):
        action = policy.act(obs_np, False)
        step_loss = policy.observe(obs_np, action, 1.0, obs_np)
        if step_loss is not None:
            loss = step_loss
    tail = policy.finish(obs_np)
    return tail if tail is not None else loss


def check_factored_distribution():
    torch.manual_seed(0)
    actions = np.array([[0, 1], [1, 0], [0, 2], [2, 0], [1, 2], [2, 1]], dtype=np.int64)
    policy = FactoredPPO(5, 2, 3, actions, PPOConfig(hidden=8, rollout_steps=4), "cpu")
    obs = torch.zeros(4, 5)
    with torch.no_grad():
        policy.actor_head.weight.zero_()
        policy.actor_head.bias.zero_()
        policy.actor_head.bias.copy_(torch.tensor([5.0, 0.0, 0.0, 0.0, 5.0, 0.0]))
        logits, _value = policy.forward(obs)
        logp_all = policy._log_prob_all(logits)
        probs = logp_all.exp()
        _check("factored legal actions sum to one", torch.allclose(probs.sum(-1), torch.ones(4), atol=1e-5))
        bands = policy.action_table[:1].expand(4, -1)
        taken = policy._log_prob_taken(logits, bands)
        _check("factored taken log-prob matches the table", torch.allclose(taken, logp_all[:, 0], atol=1e-5))
        mode = int(logp_all[0].argmax())
        # Pair 0 prefers band 0 and pair 1 prefers band 1, so (0, 1) is the mode.
        _check("factored mode is the preferred injection", int(policy.action_table[mode, 0]) == 0 and int(policy.action_table[mode, 1]) == 1)
    obs_np = np.random.default_rng(0).normal(size=5).astype(np.float32)
    for _draw in range(40):
        action = policy.act(obs_np, False)
        bands_np = tuple(int(x) for x in policy.action_table[action].tolist())
        if len(bands_np) != len(set(bands_np)):
            raise AssertionError("sampled a band collision")
    _check("factored samples stay collision-free", True)
    loss = _fill_factored(policy, obs_np)
    _check("factored PPO step is finite", loss is not None and np.isfinite(loss))
    policy.actor_head.weight.grad = None
    _fill_factored(policy, obs_np)
    grad = policy.actor_head.weight.grad
    _check(
        "factored actor receives a gradient",
        grad is not None and torch.isfinite(grad).all() and float(grad.abs().sum()) > 0.0,
    )


def check_sac_step():
    torch.manual_seed(0)
    agent = DiscreteSAC(6, 5, seed=0, device="cpu", hidden=8, batch_size=8, replay_size=32, warmup=8, lr=1e-3)
    obs = np.zeros(6, dtype=np.float32)
    for step in range(8):
        action = agent.act(obs, False)
        loss = agent.observe(obs, action, 1.0 + 0.1 * step, obs)
    _check("discrete SAC update is finite", loss is not None and np.isfinite(loss))
    _check("discrete SAC temperature stays positive", float(agent.log_alpha.detach().exp()) > 0.0)
    probs = agent._dist(torch.zeros(2, 6))[1]
    _check("discrete SAC probabilities sum to one", torch.allclose(probs.sum(-1), torch.ones(2), atol=1e-5))
    greedy = agent.act(obs, True)
    _check("discrete SAC greedy action is in range", 0 <= greedy < 5)


def check_aux_step():
    torch.manual_seed(0)
    learn = {
        "gamma": 0.99,
        "batch_size": 8,
        "replay_size": 32,
        "target_update_steps": 2,
        "epsilon_start": 0.0,
        "epsilon_min": 0.0,
        "exploitation_fraction": 0.05,
        "learning_rate": 1e-3,
    }
    agent = AuxDDQN(6, 5, 4, seed=0, device="cpu", total_steps=20, learn=learn, hidden=8)
    obs = np.zeros(6, dtype=np.float32)
    nxt = obs.copy()
    nxt[-2] = 2 / 4
    loss = None
    for step in range(9):
        action = agent.act(obs, False)
        loss = agent.observe(obs, action, 1.0, nxt)
    _check("aux DDQN update is finite", loss is not None and np.isfinite(loss))
    _check("aux DDQN target has been copied", agent.updates == 2)
    online = torch.cat([param.detach().flatten() for param in agent.q_head.parameters()])
    target = torch.cat([param.detach().flatten() for param in agent.q_t.parameters()])
    _check("aux DDQN target matches the online head after the copy", torch.allclose(online, target))
    _check("aux report head has the null-plus-bands width", agent.aux_head.out_features == 5)


def check_short_trace():
    cfg = load_config("paper")
    for name, (builder, meta) in METHODS.items():
        summary = run_method(
            cfg, name, builder,
            lambda agent, meta=meta: {**meta, **agent.extra_metrics()},
            blocks=1, steps=24, seed=0, device="cpu", out_dir=None, history=4,
        )
        _check(
            f"{name} short trace stays finite",
            np.isfinite(summary["rtr_average"]) and np.isfinite(summary["train_average"]),
        )


def main():
    check_report_class()
    check_factored_distribution()
    check_sac_step()
    check_aux_step()
    check_short_trace()
    print("[selfcheck] all baseline checks passed", flush=True)


if __name__ == "__main__":
    main()
