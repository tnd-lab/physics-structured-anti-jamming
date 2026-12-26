"""Held-out test of the learners on trajectories they never saw.

The main runs score every learner online on the trace it trains on. Here a
learner trains on the traces of the training seeds only, with the same
training step as the main runs, and visits them in a fresh random order in
every pass. At fixed checkpoints its weights are frozen and scored by greedy
passes on the test seeds, whose trajectories, fading, shadowing, and jammer
activity it never saw. The test passes do not learn. The test seeds are used
nowhere else in the paper.

    python holdout.py --learner physics --repeat 0        # one training run
    python holdout.py --learner ddqn --repeat 2 --device cuda
    python holdout.py --collect                           # holdout.json, fig_holdout

Learners: physics and categorical PPO, DDQN, and AT--RTR. A checkpoint is
counted in training traces of 10^4 steps; the last one is PASSES times the
eight training traces.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

import baseline_auxddqn
from baseline_loop import LoopSpec, _play
from belief import stationary_on
from manuscript_agents import DoubleQ, LstmQ, epsilon_at, padded_sequence
from network_topology import NetworkEnv, NetworkTopology
from paths import RESULTS, device_name
from policy import ActorCritic
from ppo import History, PPOConfig, detector, frame, new_chunk, next_belief, train_pass
from references import belief_trace, mean_ci, statistical_references, trace_references
from replay import Replay
from shared_config import load_config

LEARNERS = ("physics", "categorical", "ddqn", "atrtr")
TRAIN_SEEDS = tuple(range(14, 22))
TEST_SEEDS = tuple(range(23, 33))
PASSES = 6
CHECKPOINTS = (0, 1, 2, 4, 8, 16, 24, 32, 40, 48)
REPEATS = 3
OUT = RESULTS / "holdout"


class Trace:
    """One seed's channels and activity; ``blocks`` truncates it for a smoke test."""

    def __init__(self, seed, blocks=None):
        self.seed = int(seed)
        self.cfg = load_config("paper", self.seed)
        self.topo = NetworkTopology(self.cfg)
        count = self.topo.h.shape[0] if blocks is None else int(blocks)
        self.activity = np.asarray(self.topo.activity, dtype=bool)[:count]
        self.belief = belief_trace(self.cfg, self.activity)

    @property
    def n_blocks(self):
        return self.activity.shape[0]

    @property
    def n_steps(self):
        return self.activity.shape[1]

    def env(self, block):
        return NetworkEnv(self.cfg, self.topo.h[block], self.topo.g[block], self.topo.q[block],
                          seed=self.seed + block, activity_trace=self.activity[block])


class PPOLearner:
    """Physics or categorical PPO with the settings of the main runs."""

    def __init__(self, mode, first, cfg, device, total_steps, seed):
        self.ppo = PPOConfig()
        self.det = detector(cfg)
        self.frame_dim = first.observation_size + 1
        self.policy = ActorCritic(
            self.frame_dim, self.ppo.history, first.n, first.k, len(first.actions), first.actions,
            first.rho, mode, self.ppo.hidden, self.ppo.beta, self.ppo.logit_scale, first.jammed,
        ).to(device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.ppo.learning_rate)
        self.chunk = new_chunk()
        self.device = device

    def train_trace(self, trace):
        history = History(self.ppo.history, self.frame_dim)
        for block in range(trace.n_blocks):
            train_pass(self.policy, self.optimizer, trace.env(block), history,
                       float(trace.belief[block, 0]), trace.n_steps, self.det, self.ppo, self.chunk)

    def new_state(self):
        return History(self.ppo.history, self.frame_dim)

    def observe(self, state, env_obs, belief):
        state.push(frame(env_obs, belief))

    def inputs(self, state):
        return state.vector()

    @torch.no_grad()
    def greedy(self, batch):
        obs = torch.as_tensor(batch, dtype=torch.float32, device=self.device)
        dist, _value = self.policy(obs)
        return dist.logits.argmax(dim=-1).cpu().numpy()


class DDQNLearner:
    """The manuscript Double DQN, one network over the whole training budget."""

    def __init__(self, first, cfg, device, total_steps, seed):
        self.history = 16
        self.det = detector(cfg)
        self.frame_dim = first.observation_size + 1
        spec = LoopSpec(
            frame_dim=self.frame_dim, history=self.history, n_pairs=first.n, n_bands=first.k,
            n_actions=len(first.actions), actions=np.asarray(first.actions, dtype=np.int64),
            device=device, total_steps=int(total_steps), learn=dict(cfg["learning"]), seed=int(seed),
        )
        self.agent = baseline_auxddqn.build_plain(spec)
        self.device = device

    def train_trace(self, trace):
        history = History(self.history, self.frame_dim)
        self.agent.train()
        for block in range(trace.n_blocks):
            _play(self.agent, trace.env(block), history, float(trace.belief[block, 0]),
                  trace.n_steps, self.det, False)

    def new_state(self):
        return History(self.history, self.frame_dim)

    def observe(self, state, env_obs, belief):
        state.push(frame(env_obs, belief))

    def inputs(self, state):
        return state.vector()

    @torch.no_grad()
    def greedy(self, batch):
        self.agent.eval()
        obs = torch.as_tensor(batch, dtype=torch.float32, device=self.device)
        return self.agent._q(obs, False).argmax(dim=-1).cpu().numpy()


class ATRTRLearner:
    """The AT network of AT--RTR; the frozen greedy copy is the RTR network."""

    def __init__(self, first, cfg, device, total_steps, seed):
        self.learn = cfg["learning"]
        self.length = int(self.learn["sequence_length"])
        self.obs_size = first.observation_size
        self.at = DoubleQ(
            LstmQ(self.obs_size, len(first.actions), int(self.learn["lstm_units"])),
            len(first.actions), self.learn, device,
        )
        self.memory = Replay(int(self.learn["replay_size"]), (self.length, self.obs_size), int(seed))
        self.rng = np.random.default_rng(int(seed))
        self.device = device

    def train_trace(self, trace):
        history = []
        for block in range(trace.n_blocks):
            env = trace.env(block)
            history.append(np.asarray(env.reset(), dtype=np.float32))
            for step in range(trace.n_steps):
                state = padded_sequence(history, self.length, self.obs_size)
                action = self.at.act(state, epsilon_at(step, trace.n_steps, self.learn), self.rng)
                obs_next, reward, _jammed = env.step(action)
                history.append(np.asarray(obs_next, dtype=np.float32))
                del history[:-self.length]
                self.memory.add(state, action, reward, padded_sequence(history, self.length, self.obs_size))
                if len(self.memory) >= self.at.batch_size:
                    self.at.train_batch(self.memory.sample(self.at.batch_size))

    def new_state(self):
        return []

    def observe(self, state, env_obs, belief):
        state.append(np.asarray(env_obs, dtype=np.float32))
        del state[:-self.length]

    def inputs(self, state):
        return padded_sequence(state, self.length, self.obs_size)

    @torch.no_grad()
    def greedy(self, batch):
        obs = torch.as_tensor(batch, dtype=torch.float32, device=self.device)
        return self.at.online(obs).argmax(dim=-1).cpu().numpy()


def build(name, first, cfg, device, total_steps, seed):
    if name in ("physics", "categorical"):
        return PPOLearner(name, first, cfg, device, total_steps, seed)
    if name == "ddqn":
        return DDQNLearner(first, cfg, device, total_steps, seed)
    if name == "atrtr":
        return ATRTRLearner(first, cfg, device, total_steps, seed)
    raise ValueError(f"unknown learner {name}")


def evaluate(learner, traces):
    """Frozen greedy passes on every test trace, stepped together. Returns (traces, blocks, steps)."""
    n_blocks, n_steps = traces[0].n_blocks, traces[0].n_steps
    rewards = np.zeros((len(traces), n_blocks, n_steps), dtype=np.float32)
    states = [learner.new_state() for _ in traces]
    det = detector(traces[0].cfg)
    beliefs = [stationary_on(det["p_stay_on"], det["p_stay_off"])] * len(traces)
    for block in range(n_blocks):
        envs = [trace.env(block) for trace in traces]
        for index, env in enumerate(envs):
            learner.observe(states[index], env.reset(), beliefs[index])
        for step in range(n_steps):
            actions = learner.greedy(np.stack([learner.inputs(state) for state in states]))
            for index, env in enumerate(envs):
                env_obs, reward, _jammed = env.step(int(actions[index]))
                beliefs[index] = next_belief(beliefs[index], env_obs, det)
                learner.observe(states[index], env_obs, beliefs[index])
                rewards[index, block, step] = reward
    return rewards


def train(name, repeat, device, passes=PASSES, checkpoints=CHECKPOINTS, train_seeds=TRAIN_SEEDS,
          test_seeds=TEST_SEEDS, blocks=None, out=None):
    started = time.time()
    out = OUT / name / f"repeat{repeat}" if out is None else out
    train_traces = [Trace(seed, blocks) for seed in train_seeds]
    test_traces = [Trace(seed, blocks) for seed in test_seeds]
    steps_per_trace = train_traces[0].n_blocks * train_traces[0].n_steps
    schedule_rng = np.random.default_rng(2000 + int(repeat))
    schedule = [train_traces[i] for _ in range(int(passes)) for i in schedule_rng.permutation(len(train_traces))]
    checkpoints = sorted({int(c) for c in checkpoints if 0 <= int(c) <= len(schedule)})
    torch.manual_seed(1000 + int(repeat))
    np.random.seed(1000 + int(repeat))
    first = train_traces[0].env(0)
    learner = build(name, first, train_traces[0].cfg, device, len(schedule) * steps_per_trace, 5000 + int(repeat))
    record = {"learner": name, "repeat": int(repeat), "train_seeds": [t.seed for t in train_traces],
              "test_seeds": [t.seed for t in test_traces], "steps_per_trace": steps_per_trace,
              "schedule": [t.seed for t in schedule], "checkpoints": []}
    out.mkdir(parents=True, exist_ok=True)
    print(f"[holdout] {name} repeat {repeat} device={device} train={record['train_seeds']} "
          f"test={record['test_seeds']} traces={len(schedule)} checkpoints={checkpoints}", flush=True)
    for seen in range(len(schedule) + 1):
        if seen in checkpoints:
            rewards = evaluate(learner, test_traces)
            rates = rewards.mean(axis=(1, 2))
            record["checkpoints"].append({"traces": seen, "steps": seen * steps_per_trace,
                                          "test_rate": [float(x) for x in rates],
                                          "seconds": time.time() - started})
            (out / "curve.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            print(f"[holdout] {name} repeat {repeat} traces {seen:3d}  test mean {rates.mean():.4f}  "
                  f"({time.time() - started:.0f} s)", flush=True)
            if seen == checkpoints[-1]:
                np.savez_compressed(out / "test_rewards.npz", rewards=rewards)
                break
        learner.train_trace(schedule[seen])
    return record


def test_references(blocks=None):
    """Identity, rate map, statistical oracle, causal and per-step full CSI on each test trace."""
    path = OUT / "references.json"
    if path.is_file() and blocks is None:
        return json.loads(path.read_text(encoding="utf-8"))
    rows = {}
    for seed in TEST_SEEDS:
        trace = Trace(seed, blocks)
        rate_map, oracle, _hard, identity = trace_references(trace.cfg, trace.topo, trace.activity)
        stat = statistical_references(trace.cfg, trace.topo, trace.activity)
        rows[str(seed)] = {"identity": float(identity.mean()), "rate_map": float(rate_map.mean()),
                           "stat_map": float(stat["stat_map"].mean()),
                           "causal_csi": float(stat["causal_csi"].mean()), "oracle": float(oracle.mean())}
        print(f"[holdout] references seed {seed}: " + "  ".join(f"{k} {v:.3f}" for k, v in rows[str(seed)].items()),
              flush=True)
    if blocks is None:
        OUT.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def collect():
    refs = test_references()
    seeds = [str(s) for s in TEST_SEEDS]
    oracle = np.asarray([refs[s]["oracle"] for s in seeds])
    identity = np.asarray([refs[s]["identity"] for s in seeds])
    summary = {"test_seeds": list(TEST_SEEDS), "train_seeds": list(TRAIN_SEEDS), "references": {}, "learners": {}}
    for name in ("identity", "rate_map", "stat_map", "causal_csi"):
        values = np.asarray([refs[s][name] for s in seeds])
        loss, loss_half = mean_ci(oracle - values)
        gap, gap_half = mean_ci((values - identity) / (oracle - identity))
        summary["references"][name] = {"loss": {"mean": loss, "ci95": loss_half},
                                       "gap_closed": {"mean": gap, "ci95": gap_half}}
    for name in LEARNERS:
        curves = [json.loads(path.read_text(encoding="utf-8"))
                  for path in sorted((OUT / name).glob("repeat*/curve.json"))]
        if not curves:
            continue
        rows = []
        common = sorted(set.intersection(*[{c["traces"] for c in curve["checkpoints"]} for curve in curves]))
        for traces in common:
            # Average the repeats on each test seed, then the interval runs over the test seeds.
            per_seed = np.mean([[c["test_rate"] for c in curve["checkpoints"] if c["traces"] == traces][0]
                                for curve in curves], axis=0)
            loss, loss_half = mean_ci(oracle - per_seed)
            gap, gap_half = mean_ci((per_seed - identity) / (oracle - identity))
            rows.append({"traces": traces, "steps": traces * curves[0]["steps_per_trace"],
                         "loss": {"mean": loss, "ci95": loss_half},
                         "gap_closed": {"mean": gap, "ci95": gap_half},
                         "repeats": len(curves)})
        summary["learners"][name] = rows
        last = rows[-1]
        print(f"[holdout] {name:12s} repeats {len(curves)}  after {last['traces']} traces: "
              f"loss {last['loss']['mean']:.3f}±{last['loss']['ci95']:.3f}  "
              f"gap closed {last['gap_closed']['mean']:.3f}±{last['gap_closed']['ci95']:.3f}  "
              f"(untrained {rows[0]['gap_closed']['mean']:.3f})", flush=True)
    for name, row in summary["references"].items():
        print(f"[holdout] {name:12s} loss {row['loss']['mean']:.3f}  gap closed {row['gap_closed']['mean']:.3f}",
              flush=True)
    (RESULTS / "holdout.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(summary)
    return summary


def plot(summary):
    """Sum-rate loss on the test traces against the training budget."""
    import matplotlib.pyplot as plt
    from plotting import COL_W, COLOR, LABEL, MK, MUTED, REFERENCE, STYLE, save

    fig, ax = plt.subplots(figsize=(COL_W, 2.3), constrained_layout=True)
    refs = summary["references"]
    ax.axhline(refs["causal_csi"]["loss"]["mean"], color=REFERENCE, ls="--", lw=0.9, label="Causal full CSI")
    ax.axhline(refs["rate_map"]["loss"]["mean"], color=COLOR["rate_map"], ls="-", lw=0.9, label=LABEL["rate_map"])
    for name in LEARNERS:
        rows = summary["learners"].get(name)
        if not rows:
            continue
        x = np.asarray([row["steps"] for row in rows]) / 1e4
        mean = np.asarray([row["loss"]["mean"] for row in rows])
        half = np.asarray([row["loss"]["ci95"] for row in rows])
        ax.plot(x, mean, color=COLOR[name], label=LABEL[name], **STYLE[name], **MK)
        ax.fill_between(x, mean - half, mean + half, color=COLOR[name], alpha=0.12, lw=0)
    ax.axhline(refs["identity"]["loss"]["mean"], color=MUTED, ls=":", lw=0.9, label="Identity allocation")
    ax.set_yscale("log")
    ax.set_ylim(0.01, 10.0)
    ax.set_xlabel(r"Training steps ($\times 10^4$)")
    ax.set_ylabel("Below full CSI (b/s/Hz)")
    fig.legend(loc="outside upper center", ncol=2)
    save(fig, "fig_holdout")


def main():
    parser = argparse.ArgumentParser(description="Held-out test on unseen trajectories")
    parser.add_argument("--learner", choices=LEARNERS, default=None)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--passes", type=int, default=PASSES)
    parser.add_argument("--checkpoints", default=",".join(str(c) for c in CHECKPOINTS))
    parser.add_argument("--train-seeds", type=int, default=len(TRAIN_SEEDS), help="first N training seeds")
    parser.add_argument("--test-seeds", type=int, default=len(TEST_SEEDS), help="first N test seeds")
    parser.add_argument("--blocks", type=int, default=None, help="truncate every trace (smoke test)")
    parser.add_argument("--out", default=None)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        collect()
        return
    if args.learner is None:
        raise SystemExit("--learner or --collect is required")
    from pathlib import Path
    train(args.learner, args.repeat, device_name(args.device), args.passes,
          [int(c) for c in args.checkpoints.split(",")], TRAIN_SEEDS[:args.train_seeds],
          TEST_SEEDS[:args.test_seeds], args.blocks, Path(args.out) if args.out else None)


if __name__ == "__main__":
    main()
