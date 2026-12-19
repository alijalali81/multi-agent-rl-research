"""Corrected Multi-Agent Deep Deterministic Policy Gradient (MADDPG).

Differences from the original notebook baseline:
  * Centralised critics: each critic Q_i(s, a_1, ..., a_N) sees the global
    state and the joint action, allowing centralised training with
    decentralised execution (CTDE).
  * One shared replay buffer storing joint transitions instead of one local
    buffer per agent.
  * Proper zero-mean Gaussian Ornstein-Uhlenbeck exploration noise.
  * Delayed target copies and gradient clipping.

Reference: Lowe et al., "Multi-Agent Actor-Critic for Mixed Cooperative-
Competitive Environments", NeurIPS 2017 (arXiv:1706.02275).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from .buffers import MultiAgentReplayBuffer
from .networks import DeterministicActor, QNetwork, TwinQNetwork
from .noise import GaussianNoise, GaussianOUNoise
from .utils import hard_update, resolve_device, set_seed, soft_update


@dataclass
class OffPolicyConfig:
    num_agents: int
    obs_dim: int
    action_dim: int
    state_dim: Optional[int] = None
    hidden: tuple = (128, 128)
    gamma: float = 0.95
    tau: float = 0.01
    lr_actor: float = 1e-3
    lr_critic: float = 1e-3
    weight_decay: float = 0.0
    buffer_size: int = 100_000
    batch_size: int = 256
    warmup_steps: int = 256
    grad_clip: float = 1.0
    exploration_noise: float = 0.2
    noise_type: str = "ou"  # "ou" or "gaussian"
    ou_theta: float = 0.15
    ou_sigma: float = 0.2
    policy_delay: int = 1
    target_noise: float = 0.0
    target_noise_clip: float = 0.5
    use_twin_critics: bool = False
    device: str = "cpu"
    seed: int = 0

    def __post_init__(self) -> None:
        if self.state_dim is None:
            self.state_dim = self.num_agents * self.obs_dim
        self.hidden = tuple(self.hidden)


class _DDPGAgent:
    """One actor with its centralised critic(s) and target networks."""

    def __init__(self, agent_index: int, cfg: OffPolicyConfig, device: torch.device, seed: int) -> None:
        self.agent_index = agent_index
        self.cfg = cfg
        self.device = device
        state_dim = int(cfg.state_dim)
        joint_action_dim = cfg.num_agents * cfg.action_dim
        hidden = tuple(cfg.hidden)

        self.actor_local = DeterministicActor(cfg.obs_dim, cfg.action_dim, hidden).to(device)
        self.actor_target = copy.deepcopy(self.actor_local).to(device)

        if cfg.use_twin_critics:
            self.critic_local = TwinQNetwork(state_dim, joint_action_dim, hidden).to(device)
            self.critic_target = copy.deepcopy(self.critic_local).to(device)
        else:
            self.critic_local = QNetwork(state_dim, joint_action_dim, hidden).to(device)
            self.critic_target = copy.deepcopy(self.critic_local).to(device)

        self.actor_optimizer = torch.optim.Adam(
            self.actor_local.parameters(), lr=cfg.lr_actor, weight_decay=cfg.weight_decay
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic_local.parameters(), lr=cfg.lr_critic, weight_decay=cfg.weight_decay
        )
        hard_update(self.actor_target, self.actor_local)
        hard_update(self.critic_target, self.critic_local)

        action_dim = cfg.action_dim
        if cfg.noise_type == "gaussian":
            self.noise = GaussianNoise(action_dim, seed=seed, sigma=cfg.exploration_noise)
        elif cfg.noise_type == "ou":
            self.noise = GaussianOUNoise(
                action_dim, seed=seed, theta=cfg.ou_theta, sigma=cfg.ou_sigma
            )
        else:
            raise ValueError(f"Unknown noise_type: {cfg.noise_type}")

    def act(self, obs: np.ndarray, add_noise: bool = True) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(1, -1)
        self.actor_local.eval()
        with torch.no_grad():
            action = self.actor_local(obs_t).squeeze(0).cpu().numpy()
        self.actor_local.train()
        if add_noise:
            action = action + self.noise.sample()
        return np.clip(action, -1.0, 1.0)

    def reset_noise(self) -> None:
        self.noise.reset()

    def _q_actor(self, critic_local: torch.nn.Module, state: torch.Tensor, joint_actions: torch.Tensor) -> torch.Tensor:
        output = critic_local(state, joint_actions)
        if self.cfg.use_twin_critics:
            return output[0]
        return output.squeeze(-1)

    def update(self, batch: dict[str, torch.Tensor], step: int) -> tuple[float, Optional[float], float]:
        cfg = self.cfg
        obs = batch["obs"]
        state = batch["state"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        next_obs = batch["next_obs"]
        next_state = batch["next_state"]
        dones = batch["dones"]
        batch_size = obs.shape[0]
        num_agents = cfg.num_agents
        joint_actions = actions.reshape(batch_size, -1)
        next_joint_actions_flat = torch.empty_like(joint_actions)

        # Build joint next actions with the target actors (decentralised execution).
        with torch.no_grad():
            for j in range(num_agents):
                next_joint_actions_flat[:, j * cfg.action_dim : (j + 1) * cfg.action_dim] = (
                    self_target_action(self, j, next_obs)
                )
            if cfg.target_noise > 0.0:
                noise = torch.randn_like(next_joint_actions_flat) * cfg.target_noise
                noise = noise.clamp(-cfg.target_noise_clip, cfg.target_noise_clip)
                next_joint_actions_flat = (next_joint_actions_flat + noise).clamp(-1.0, 1.0)

            if cfg.use_twin_critics:
                q1_next, q2_next = self.critic_target(next_state, next_joint_actions_flat)
                next_q = torch.min(q1_next, q2_next)
            else:
                next_q = self.critic_target(next_state, next_joint_actions_flat).squeeze(-1)

            target = rewards[:, self.agent_index] + cfg.gamma * (1.0 - dones[:, self.agent_index]) * next_q

        # ---- Critic update ----
        if cfg.use_twin_critics:
            q1, q2 = self.critic_local(state, joint_actions)
            critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
            q_mean = float(((q1 + q2) * 0.5).mean().item())
        else:
            q = self.critic_local(state, joint_actions).squeeze(-1)
            critic_loss = F.mse_loss(q, target)
            q_mean = float(q.mean().item())

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        if cfg.grad_clip and cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.critic_local.parameters(), cfg.grad_clip)
        self.critic_optimizer.step()

        actor_loss_value = None
        if (step + 1) % cfg.policy_delay == 0:
            # ---- Actor update (only this agent's action carries gradient) ----
            actor_actions = []
            for j in range(num_agents):
                if j == self.agent_index:
                    actor_actions.append(self.actor_local(obs[:, j]))
                else:
                    other = self.owner.agents[j]
                    actor_actions.append(other.actor_local(obs[:, j]).detach())
            joint_pred_actions = torch.stack(actor_actions, dim=1).reshape(batch_size, -1)
            actor_loss = -self._q_actor(self.critic_local, state, joint_pred_actions).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            if cfg.grad_clip and cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.actor_local.parameters(), cfg.grad_clip)
            self.actor_optimizer.step()
            actor_loss_value = float(actor_loss.item())

            # ---- Target network update ----
            soft_update(self.critic_target, self.critic_local, cfg.tau)
            soft_update(self.actor_target, self.actor_local, cfg.tau)

        return float(critic_loss.item()), actor_loss_value, q_mean

    def state_dict(self) -> dict:
        return {
            "actor_local": self.actor_local.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic_local": self.critic_local.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        self.actor_local.load_state_dict(state["actor_local"])
        self.actor_target.load_state_dict(state["actor_target"])
        self.critic_local.load_state_dict(state["critic_local"])
        self.critic_target.load_state_dict(state["critic_target"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])


def self_target_action(agent: _DDPGAgent, index: int, next_obs: torch.Tensor) -> torch.Tensor:
    """Action from *agent*'s target actor for another agent index.

    Kept as a module-level helper so each agent's update can query target
    actors without duplicating code inside the inner loop.
    """
    return agent.owner.agents[index].actor_target(next_obs[:, index])


class MADDPG:
    """Multi-agent DDPG manager with a shared replay buffer."""

    def __init__(self, config: OffPolicyConfig) -> None:
        self.cfg = config
        set_seed(config.seed)
        self.device = resolve_device(config.device)
        self.num_agents = int(config.num_agents)
        self.obs_dim = int(config.obs_dim)
        self.action_dim = int(config.action_dim)
        self.state_dim = int(config.state_dim) if config.state_dim is not None else self.num_agents * self.obs_dim
        self.cfg.state_dim = self.state_dim

        self.memory = MultiAgentReplayBuffer(
            config.buffer_size,
            self.num_agents,
            self.obs_dim,
            self.action_dim,
            self.state_dim,
            seed=config.seed,
        )
        self.agents = [
            _DDPGAgent(i, config, self.device, seed=config.seed + 1 + i)
            for i in range(self.num_agents)
        ]
        for agent in self.agents:
            agent.owner = self
        self._step_count = 0

    def reset_noise(self) -> None:
        for agent in self.agents:
            agent.reset_noise()

    def act(self, obs: np.ndarray, add_noise: bool = True) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32)
        return np.stack([agent.act(obs[i], add_noise=add_noise) for i, agent in enumerate(self.agents)], axis=0)

    def store(self, obs, state, actions, rewards, next_obs, next_state, dones) -> None:
        self.memory.add(obs, state, actions, rewards, next_obs, next_state, dones)

    def update(self, batch: Optional[dict[str, torch.Tensor]] = None) -> Optional[dict[str, float]]:
        if batch is None:
            if len(self.memory) < self.cfg.batch_size:
                return None
            batch = self.memory.sample(self.cfg.batch_size, self.device)
        step = self._step_count
        critic_losses: list[float] = []
        actor_losses: list[float] = []
        q_means: list[float] = []
        for agent in self.agents:
            critic_loss, actor_loss, q_mean = agent.update(batch, step)
            critic_losses.append(critic_loss)
            q_means.append(q_mean)
            if actor_loss is not None:
                actor_losses.append(actor_loss)
        self._step_count += 1
        return {
            "critic_loss": float(np.mean(critic_losses)),
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else float("nan"),
            "q_mean": float(np.mean(q_means)),
        }

    def maybe_update(self) -> Optional[dict[str, float]]:
        if len(self.memory) < max(self.cfg.batch_size, self.cfg.warmup_steps):
            return None
        return self.update()

    def state_dict(self) -> dict:
        return {
            "config": dict(self.cfg.__dict__),
            "agents": [agent.state_dict() for agent in self.agents],
            "step_count": self._step_count,
        }

    def load_state_dict(self, state: dict) -> None:
        for agent, agent_state in zip(self.agents, state["agents"]):
            agent.load_state_dict(agent_state)
        self._step_count = int(state.get("step_count", 0))

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    def load(self, path: str, map_location: str | torch.device = "cpu") -> None:
        state = torch.load(path, map_location=map_location, weights_only=False)
        self.load_state_dict(state)
