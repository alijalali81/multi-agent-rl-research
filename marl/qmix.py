"""QMIX: monotonic value function factorisation for cooperative MARL.

Implements the feed-forward (non-recurrent) version of QMIX:
  * per-agent Q-networks Q_i(o_i, a_i);
  * a hypernetwork-conditioned monotonic mixing network whose non-negative
    weights (produced by ``abs``) guarantee dQ_tot / dQ_i >= 0;
  * shared team reward, replay buffer and epsilon-greedy exploration.

Reference: Rashid et al., "QMIX: Monotonic Value Function Factorisation for
Deep Multi-Agent Reinforcement Learning", ICML 2018 (arXiv:1803.11485).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .buffers import DiscreteReplayBuffer
from .utils import hard_update, layer_init, resolve_device, set_seed


@dataclass
class QMIXConfig:
    num_agents: int
    obs_dim: int
    state_dim: int
    n_actions: int
    hidden: tuple = (64, 64)
    mixing_embed_dim: int = 32
    gamma: float = 0.99
    lr: float = 5e-4
    batch_size: int = 32
    buffer_size: int = 50_000
    warmup_steps: int = 200
    target_update_interval: int = 200
    grad_clip: float = 5.0
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 5000
    double_q: bool = False
    device: str = "cpu"
    seed: int = 0

    def __post_init__(self) -> None:
        self.hidden = tuple(self.hidden)


class AgentQNetwork(nn.Module):
    """Per-agent action-value network Q_i(o_i, .) -> R^{n_actions}."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: tuple = (64, 64)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = obs_dim
        for width in hidden:
            layers.append(layer_init(nn.Linear(in_dim, width), gain=np.sqrt(2.0)))
            layers.append(nn.ReLU())
            in_dim = width
        layers.append(layer_init(nn.Linear(in_dim, n_actions), gain=1.0))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class QMixer(nn.Module):
    """Monotonic hypernetwork mixing network: (Q_1, ..., Q_N, state) -> Q_tot."""

    def __init__(self, state_dim: int, num_agents: int, mixing_embed_dim: int = 32) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.num_agents = num_agents
        self.embed_dim = mixing_embed_dim

        # Hypernetworks conditioned on the global state.
        self.hyper_w1 = nn.Sequential(
            nn.Linear(state_dim, mixing_embed_dim),
            nn.ReLU(),
            nn.Linear(mixing_embed_dim, num_agents * mixing_embed_dim),
        )
        self.hyper_b1 = nn.Linear(state_dim, mixing_embed_dim)
        self.hyper_w2 = nn.Sequential(
            nn.Linear(state_dim, mixing_embed_dim),
            nn.ReLU(),
            nn.Linear(mixing_embed_dim, mixing_embed_dim),
        )
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, mixing_embed_dim),
            nn.ReLU(),
            nn.Linear(mixing_embed_dim, 1),
        )

    def forward(self, agent_qs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """agent_qs: (B, N), state: (B, state_dim) -> Q_tot: (B,)."""
        batch_size = agent_qs.shape[0]
        # Non-negative weights enforce monotonicity in every agent's Q-value.
        w1 = torch.abs(self.hyper_w1(state)).view(batch_size, self.num_agents, self.embed_dim)
        b1 = self.hyper_b1(state).view(batch_size, 1, self.embed_dim)
        hidden = torch.bmm(agent_qs.unsqueeze(1), w1) + b1
        hidden = F.elu(hidden)

        w2 = torch.abs(self.hyper_w2(state)).view(batch_size, self.embed_dim, 1)
        b2 = self.hyper_b2(state).view(batch_size, 1, 1)
        q_tot = torch.bmm(hidden, w2) + b2
        return q_tot.view(batch_size)


class QMixNetwork(nn.Module):
    """Per-agent Q-networks + monotonic mixer."""

    def __init__(self, cfg: QMIXConfig) -> None:
        super().__init__()
        self.agent_nets = nn.ModuleList(
            [AgentQNetwork(cfg.obs_dim, cfg.n_actions, cfg.hidden) for _ in range(cfg.num_agents)]
        )
        self.mixer = QMixer(cfg.state_dim, cfg.num_agents, cfg.mixing_embed_dim)

    def agent_q_values(self, obs: torch.Tensor) -> torch.Tensor:
        """obs: (B, N, obs_dim) -> (B, N, n_actions)."""
        return torch.stack(
            [self.agent_nets[i](obs[:, i]) for i in range(len(self.agent_nets))], dim=1
        )

    def forward(self, obs: torch.Tensor, state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Return Q_tot for the given joint actions: obs (B,N,O), state (B,S), actions (B,N)."""
        q_values = self.agent_q_values(obs)
        chosen = torch.gather(q_values, dim=2, index=actions.unsqueeze(-1)).squeeze(-1)  # (B, N)
        return self.mixer(chosen, state)

    def q_tot_from_actions(self, obs: torch.Tensor, state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.forward(obs, state, actions)


class QMIX:
    """QMIX trainer with epsilon-greedy exploration and target networks."""

    def __init__(self, config: QMIXConfig) -> None:
        self.cfg = config
        set_seed(config.seed)
        self.device = resolve_device(config.device)
        self.num_agents = int(config.num_agents)
        self.n_actions = int(config.n_actions)
        self.rng = np.random.default_rng(config.seed)

        self.online_net = QMixNetwork(config).to(self.device)
        self.target_net = copy.deepcopy(self.online_net).to(self.device)
        hard_update(self.target_net, self.online_net)
        self.optimizer = torch.optim.RMSprop(self.online_net.parameters(), lr=config.lr, alpha=0.99, eps=1e-5)

        self.memory = DiscreteReplayBuffer(
            config.buffer_size, config.num_agents, config.obs_dim, config.state_dim, seed=config.seed
        )
        self.train_steps = 0
        self.last_update_metrics: dict[str, float] = {}

    # ------------------------------------------------------------------ acting
    def epsilon_by_step(self, step: int) -> float:
        cfg = self.cfg
        if cfg.epsilon_decay_steps <= 0:
            return cfg.epsilon_end
        frac = min(1.0, max(0.0, step / float(cfg.epsilon_decay_steps)))
        return float(cfg.epsilon_start + frac * (cfg.epsilon_end - cfg.epsilon_start))

    def act(self, obs: np.ndarray, epsilon: float = 0.0) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32).reshape(self.num_agents, self.cfg.obs_dim)
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, device=self.device).unsqueeze(0)  # (1, N, O)
            q_values = self.online_net.agent_q_values(obs_t).squeeze(0)  # (N, A)
            greedy_actions = q_values.argmax(dim=-1).cpu().numpy()
        actions = greedy_actions.copy()
        if epsilon > 0:
            random_mask = self.rng.random(self.num_agents) < epsilon
            actions[random_mask] = self.rng.integers(0, self.n_actions, size=int(random_mask.sum()))
        return actions.astype(np.int64)

    def store(self, obs, state, actions, reward, next_obs, next_state, done) -> None:
        self.memory.add(obs, state, actions, reward, next_obs, next_state, done)

    @property
    def can_update(self) -> bool:
        return len(self.memory) >= max(self.cfg.batch_size, self.cfg.warmup_steps)

    # ------------------------------------------------------------------ learning
    def update(self) -> Optional[dict[str, float]]:
        cfg = self.cfg
        if len(self.memory) < cfg.batch_size:
            return None
        batch = self.memory.sample(cfg.batch_size, self.device)
        obs = batch["obs"]  # (B, N, O)
        state = batch["state"]  # (B, S)
        actions = batch["actions"]  # (B, N)
        rewards = batch["rewards"]  # (B,)
        next_obs = batch["next_obs"]
        next_state = batch["next_state"]
        dones = batch["dones"]  # (B,)

        q_tot = self.online_net(obs, state, actions)

        with torch.no_grad():
            if cfg.double_q:
                next_actions = self.online_net.agent_q_values(next_obs).argmax(dim=-1)
            else:
                next_actions = self.target_net.agent_q_values(next_obs).argmax(dim=-1)
            next_q_tot = self.target_net(next_obs, next_state, next_actions)
            targets = rewards + cfg.gamma * (1.0 - dones) * next_q_tot

        loss = F.mse_loss(q_tot, targets)
        self.optimizer.zero_grad()
        loss.backward()
        if cfg.grad_clip and cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), cfg.grad_clip)
        self.optimizer.step()

        self.train_steps += 1
        if cfg.target_update_interval > 0 and self.train_steps % cfg.target_update_interval == 0:
            hard_update(self.target_net, self.online_net)

        metrics = {
            "td_loss": float(loss.item()),
            "q_mean": float(q_tot.mean().item()),
            "target_mean": float(targets.mean().item()),
        }
        self.last_update_metrics = metrics
        return metrics

    def maybe_update(self) -> Optional[dict[str, float]]:
        if not self.can_update:
            return None
        return self.update()

    # ------------------------------------------------------------------ io
    def state_dict(self) -> dict:
        return {
            "config": dict(self.cfg.__dict__),
            "online_net": self.online_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "train_steps": self.train_steps,
        }

    def load_state_dict(self, state: dict) -> None:
        self.online_net.load_state_dict(state["online_net"])
        self.target_net.load_state_dict(state["target_net"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.train_steps = int(state.get("train_steps", 0))

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    def load(self, path: str, map_location: str | torch.device = "cpu") -> None:
        state = torch.load(path, map_location=map_location, weights_only=False)
        self.load_state_dict(state)
