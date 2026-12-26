"""DDQN plus a head that predicts the next detection report.

Cut of Zhang, Wu, and Hu, "Fast adaptive anti-jamming channel access via
deep Q learning and coarse-grained spectrum prediction," IEEE Trans. Veh.
Technol., early access, 2025, doi:10.1109/TVT.2025.3646999.

The Q network has the manuscript width (two layers of 64, ReLU) and the
manuscript Double DQN hyperparameters: discount 0.99, replay 512, batch 128,
target copy every 50 updates, and the linear epsilon schedule. A second head
on the same trunk predicts the next report as one of K+1 classes (null, or
one of the K bands). Its loss is cross-entropy with weight 1 beside the
Bellman MSE. The report's band depends on the action just taken, so the
class is a noisy label for a state-only head; the null-versus-attack bit
does not.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from replay import Replay


def report_class(frame, n_bands):
    """Class of the report stored in a belief frame: 0 is null, b+1 is band b."""
    return int(np.rint(float(np.asarray(frame)[-2]) * int(n_bands)))


def _trunk(in_dim, hidden):
    net = nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
    )
    for layer in net:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=np.sqrt(2.0))
            nn.init.zeros_(layer.bias)
    return net


class AuxDDQN(nn.Module):
    def __init__(self, obs_dim, n_actions, n_bands, seed, device, total_steps, learn,
                 hidden=64, aux_coef=1.0):
        super().__init__()
        self.n_actions = int(n_actions)
        self.n_bands = int(n_bands)
        self.n_reports = self.n_bands + 1
        self.gamma = float(learn["gamma"])
        self.batch_size = int(learn["batch_size"])
        self.target_period = int(learn["target_update_steps"])
        self.aux_coef = float(aux_coef)
        self.epsilon_start = float(learn["epsilon_start"])
        self.epsilon_min = float(learn["epsilon_min"])
        self.exploitation_fraction = float(learn["exploitation_fraction"])
        self.total_steps = int(total_steps)
        self.device = device
        self.trunk = _trunk(obs_dim, hidden)
        self.q_head = nn.Linear(hidden, n_actions)
        self.aux_head = nn.Linear(hidden, self.n_reports)
        nn.init.orthogonal_(self.q_head.weight, gain=1.0)
        nn.init.zeros_(self.q_head.bias)
        nn.init.orthogonal_(self.aux_head.weight, gain=0.01)
        nn.init.zeros_(self.aux_head.bias)
        self.trunk_t = _trunk(obs_dim, hidden)
        self.q_t = nn.Linear(hidden, n_actions)
        self.to(device)
        self.trunk_t.load_state_dict(self.trunk.state_dict())
        self.q_t.load_state_dict(self.q_head.state_dict())
        for param in list(self.trunk_t.parameters()) + list(self.q_t.parameters()):
            param.requires_grad_(False)
        self.optimizer = torch.optim.Adam(
            list(self.trunk.parameters()) + list(self.q_head.parameters()) + list(self.aux_head.parameters()),
            lr=float(learn["learning_rate"]),
        )
        self.replay = Replay(int(learn["replay_size"]), obs_dim, seed)
        self.rng = np.random.default_rng(seed + 17)
        self.learn_steps = 0
        self.updates = 0
        self.last_loss = None
        self.last_q = None
        self.last_aux = None

    def begin(self):
        return None

    def finish(self, last_obs):
        return None

    def epsilon(self):
        decay_steps = max(1, int(self.total_steps * (1.0 - self.exploitation_fraction)))
        fraction = min(1.0, self.learn_steps / decay_steps)
        return self.epsilon_start + fraction * (self.epsilon_min - self.epsilon_start)

    def status(self):
        text = f"eps={self.epsilon():.3f}"
        if self.last_q is not None:
            text += f" q={self.last_q:.3f} aux={self.last_aux:.3f}"
        return text

    def _q(self, obs, target):
        if target:
            return self.q_t(self.trunk_t(obs))
        return self.q_head(self.trunk(obs))

    @torch.no_grad()
    def act(self, obs_np, deterministic):
        if (not deterministic) and self.rng.random() < self.epsilon():
            return int(self.rng.integers(self.n_actions))
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        return int(self._q(obs, False).argmax(dim=-1).item())

    def observe(self, obs, action, reward, next_obs):
        report = report_class(next_obs, self.n_bands)
        if not 0 <= report < self.n_reports:
            raise RuntimeError(f"report class {report} outside 0..{self.n_reports - 1}")
        self.replay.add(obs, action, reward, next_obs, report)
        self.learn_steps += 1
        if len(self.replay) < self.batch_size:
            return None
        return self._update()

    def _update(self):
        batch = self.replay.sample(self.batch_size)
        obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(batch["next_obs"], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch["actions"], dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=self.device)
        reports = torch.as_tensor(batch["reports"], dtype=torch.long, device=self.device)
        with torch.no_grad():
            selected = self._q(next_obs, False).argmax(dim=-1)
            next_q = self._q(next_obs, True).gather(1, selected[:, None]).squeeze(1)
            target = rewards + self.gamma * next_q
        features = self.trunk(obs)
        q_taken = self.q_head(features).gather(1, actions[:, None]).squeeze(1)
        q_loss = nn.functional.mse_loss(q_taken, target)
        aux_loss = nn.functional.cross_entropy(self.aux_head(features), reports)
        loss = q_loss + self.aux_coef * aux_loss
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.target_period == 0:
            self.trunk_t.load_state_dict(self.trunk.state_dict())
            self.q_t.load_state_dict(self.q_head.state_dict())
        self.last_q = float(q_loss.detach())
        self.last_aux = float(aux_loss.detach())
        self.last_loss = float(loss.detach())
        return self.last_loss

    def extra_metrics(self):
        return {
            "updates": self.updates,
            "aux_coef": self.aux_coef,
            "final_epsilon": self.epsilon(),
            "mean_q_loss": self.last_q,
            "mean_aux_loss": self.last_aux,
            "gamma": self.gamma,
            "replay_size": self.replay.capacity,
        }


def build(spec, aux_coef=1.0):
    return AuxDDQN(
        spec.frame_dim * spec.history,
        spec.n_actions,
        spec.n_bands,
        spec.seed,
        spec.device,
        spec.total_steps,
        spec.learn,
        aux_coef=aux_coef,
    )


def build_plain(spec):
    """The manuscript Double DQN: the same network and schedule, no report head."""
    return build(spec, aux_coef=0.0)
