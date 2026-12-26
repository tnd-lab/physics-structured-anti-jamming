"""Factored collision-free band assignment, trained with the same PPO.

Cut of Li, Xu, Li, Li, Feng, Liu, Du, and Li, "Achieving hiding and smart
anti-jamming communication: A parallel DRL approach against moving reactive
jammer," IEEE Trans. Commun., vol. 73, no. 9, pp. 8377-8390, Sep. 2025,
doi:10.1109/TCOMM.2025.3552297.

The actor emits one logit per pair and band (NK), not one logit per joint
allocation. Bands are drawn without replacement, pair by pair, so every
sample is a collision-free injection. The PPO clip, discount, and network
width match the categorical PPO control. Spreading factor and the hiding
reward are left out. The deployed action is the mode of the joint factored
distribution, scored exactly over the 120 legal allocations.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from policy import _mlp
from ppo import PPOConfig, gae, normalized


class FactoredActorCritic(nn.Module):
    def __init__(self, obs_dim, n_pairs, n_bands, actions, hidden=64, device="cpu"):
        super().__init__()
        self.n = int(n_pairs)
        self.k = int(n_bands)
        span = self.k ** self.n
        if span > 2_000_000:
            raise RuntimeError(f"factored decode table would have {span} entries")
        actions = np.asarray(actions, dtype=np.int64)
        powers = (self.k ** np.arange(self.n, dtype=np.int64))
        keys = (actions * powers).sum(axis=1)
        table = np.full(span, -1, dtype=np.int64)
        table[keys] = np.arange(actions.shape[0])
        self.actor = _mlp(obs_dim, hidden)
        self.critic = _mlp(obs_dim, hidden)
        self.actor_head = nn.Linear(hidden, self.n * self.k)
        self.critic_head = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.actor_head.weight, gain=0.01)
        nn.init.zeros_(self.actor_head.bias)
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)
        nn.init.zeros_(self.critic_head.bias)
        self.register_buffer("action_table", torch.tensor(actions, dtype=torch.long))
        self.register_buffer("powers", torch.tensor(powers, dtype=torch.long))
        self.register_buffer("key_to_index", torch.tensor(table, dtype=torch.long))
        self.to(device)
        self.device = device

    def forward(self, obs):
        raw = self.actor_head(self.actor(obs)).view(-1, self.n, self.k).clamp(-40.0, 40.0)
        value = self.critic_head(self.critic(obs)).squeeze(-1)
        return raw, value

    def _log_prob_taken(self, logits, bands):
        """Joint log-prob of ``bands`` (B, N) under the masked chain."""
        batch, _pairs, bands_n = logits.shape
        logp = torch.zeros(batch, device=logits.device)
        available = torch.ones(batch, bands_n, dtype=torch.bool, device=logits.device)
        for pair in range(self.n):
            masked = logits[:, pair, :].masked_fill(~available, -1e8)
            choice = bands[:, pair]
            chosen = masked.gather(1, choice[:, None]).squeeze(1)
            logp = logp + chosen - torch.logsumexp(masked, dim=-1)
            available = available.scatter(1, choice[:, None], False)
        return logp

    def _log_prob_all(self, logits):
        """Joint log-prob of every legal allocation. Shape (B, A)."""
        batch = logits.shape[0]
        count = self.action_table.shape[0]
        logp = torch.zeros(batch, count, device=logits.device)
        available = torch.ones(batch, count, self.k, dtype=torch.bool, device=logits.device)
        for pair in range(self.n):
            choice = self.action_table[:, pair]
            masked = logits[:, pair, :].unsqueeze(1).expand(batch, count, self.k)
            masked = masked.masked_fill(~available, -1e8)
            chosen = masked.gather(2, choice.view(1, count, 1).expand(batch, count, 1)).squeeze(2)
            logp = logp + chosen - torch.logsumexp(masked, dim=-1)
            available = available.scatter(2, choice.view(1, count, 1).expand(batch, count, 1), False)
        return logp

    def _index_of(self, bands):
        keys = (bands * self.powers).sum(dim=-1)
        index = self.key_to_index[keys]
        if bool((index < 0).any()):
            raise RuntimeError("factored policy produced a band collision")
        return index

    @torch.no_grad()
    def act(self, obs_np, deterministic):
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits, value = self.forward(obs)
        if deterministic:
            logp_all = self._log_prob_all(logits)
            action = int(logp_all.argmax(dim=-1).item())
            logp = float(logp_all[0, action].item())
        else:
            bands, logp_t = self._sample(logits)
            action = int(self._index_of(bands).item())
            logp = float(logp_t.item())
        self._pending = (np.asarray(obs_np, dtype=np.float32).copy(), action, logp, float(value.item()))
        return action

    def _sample(self, logits):
        batch = logits.shape[0]
        available = torch.ones(batch, self.k, dtype=torch.bool, device=logits.device)
        chosen = []
        logp = torch.zeros(batch, device=logits.device)
        for pair in range(self.n):
            masked = logits[:, pair, :].masked_fill(~available, -1e8)
            choice = torch.distributions.Categorical(logits=masked).sample()
            chosen_logit = masked.gather(1, choice[:, None]).squeeze(1)
            logp = logp + chosen_logit - torch.logsumexp(masked, dim=-1)
            chosen.append(choice)
            available = available.scatter(1, choice[:, None], False)
        return torch.stack(chosen, dim=1), logp


class FactoredPPO(FactoredActorCritic):
    def __init__(self, obs_dim, n_pairs, n_bands, actions, ppo_cfg: PPOConfig, device):
        super().__init__(obs_dim, n_pairs, n_bands, actions, ppo_cfg.hidden, device)
        self.cfg = ppo_cfg
        self.optimizer = torch.optim.Adam(self.parameters(), lr=ppo_cfg.learning_rate)
        self._clear()
        self.last_loss = None

    def _clear(self):
        self.chunk = {"obs": [], "actions": [], "logp": [], "values": [], "rewards": []}

    def begin(self):
        # A rollout of rollout_steps samples may span several short blocks.
        return None

    def status(self):
        if self.last_loss is None:
            return ""
        return f"loss={self.last_loss:.4f}"

    def observe(self, obs, action, reward, next_obs):
        pending_obs, pending_action, logp, value = self._pending
        if pending_action != int(action):
            raise RuntimeError("factored observe() did not follow act()")
        self.chunk["obs"].append(pending_obs)
        self.chunk["actions"].append(int(action))
        self.chunk["logp"].append(logp)
        self.chunk["values"].append(value)
        self.chunk["rewards"].append(float(reward))
        if len(self.chunk["rewards"]) >= self.cfg.rollout_steps:
            return self._update(next_obs)
        return None

    def finish(self, last_obs):
        return None

    def _update(self, bootstrap_obs):
        with torch.no_grad():
            obs = torch.as_tensor(bootstrap_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            _logits, value = self.forward(obs)
            bootstrap = float(value.item())
        advantages, returns = gae(
            self.chunk["rewards"], self.chunk["values"], bootstrap,
            self.cfg.gamma, self.cfg.gae_lambda,
        )
        obs = torch.as_tensor(np.stack(self.chunk["obs"]), dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(self.chunk["actions"], dtype=torch.long, device=self.device)
        old_logp = torch.as_tensor(self.chunk["logp"], dtype=torch.float32, device=self.device)
        advantages_t = normalized(torch.as_tensor(advantages, dtype=torch.float32, device=self.device))
        returns_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        count = obs.shape[0]
        mb = min(self.cfg.batch_size, count)
        last = 0.0
        bands = self.action_table[actions]
        for _epoch in range(self.cfg.epochs):
            order = torch.randperm(count, device=self.device)
            for start in range(0, count, mb):
                idx = order[start:start + mb]
                logits, value = self.forward(obs[idx])
                logp = self._log_prob_taken(logits, bands[idx])
                logp_all = self._log_prob_all(logits)
                probs = logp_all.exp()
                entropy = -(probs * logp_all).sum(dim=-1).mean()
                ratio = torch.exp(logp - old_logp[idx])
                unclipped = ratio * advantages_t[idx]
                clipped = torch.clamp(
                    ratio, 1.0 - self.cfg.clip_range, 1.0 + self.cfg.clip_range,
                ) * advantages_t[idx]
                policy_loss = -torch.min(unclipped, clipped).mean()
                value_loss = nn.functional.mse_loss(value, returns_t[idx])
                loss = policy_loss + self.cfg.vf_coef * value_loss - self.cfg.ent_coef * entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()
                last = float(loss.detach())
        self.last_loss = last
        self._clear()
        return last

    def extra_metrics(self):
        return {"ppo": {
            "gamma": self.cfg.gamma,
            "gae_lambda": self.cfg.gae_lambda,
            "clip_range": self.cfg.clip_range,
            "ent_coef": self.cfg.ent_coef,
            "vf_coef": self.cfg.vf_coef,
            "learning_rate": self.cfg.learning_rate,
            "epochs": self.cfg.epochs,
            "rollout_steps": self.cfg.rollout_steps,
            "hidden": self.cfg.hidden,
        }}


def build(spec, ppo_cfg=None):
    if ppo_cfg is None:
        ppo_cfg = PPOConfig(history=spec.history)
    return FactoredPPO(
        spec.frame_dim * spec.history,
        spec.n_pairs,
        spec.n_bands,
        spec.actions,
        ppo_cfg,
        spec.device,
    )
