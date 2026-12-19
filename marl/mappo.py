"""MAPPO / IPPO: PPO for cooperative multi-agent games.

MAPPO (Multi-Agent PPO) uses a decentralised actor and a **centralised value
function** that conditions on the global state during training (CTDE).
IPPO (Independent PPO) uses local observations for both actor and critic.

References:
  * Yu et al., "The Surprising Effectiveness of PPO in Cooperative Multi-Agent
    Games", NeurIPS 2022 Datasets & Benchmarks (arXiv:2103.01955).
  * de Witt et al., "Is Independent Learning All You Need in the StarCraft
    Multi-Agent Challenge?", 2020 (arXiv:2011.09533).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from .buffers import RolloutBuffer
from .networks import GaussianPolicy, ValueNetwork
from .utils import resolve_device, set_seed


@dataclass
class PPOConfig:
    num_agents: int
    obs_dim: int
    action_dim: int
    state_dim: Optional[int] = None
    hidden: tuple = (128, 128)
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 1.0
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    minibatch_size: int = 256
    rollout_steps: int = 512
    normalize_advantages: bool = True
    critic_centralized: bool = True
    share_actor: bool = True
    actor_id: bool = False
    critic_id: bool = True
    value_clip: bool = False
    device: str = "cpu"
    seed: int = 0

    def __post_init__(self) -> None:
        if self.state_dim is None:
            self.state_dim = self.num_agents * self.obs_dim
        self.hidden = tuple(self.hidden)


@dataclass
class IPPOConfig(PPOConfig):
    critic_centralized: bool = False
    share_actor: bool = False
    critic_id: bool = False


class MAPPO:
    """Multi-Agent Proximal Policy Optimisation with a centralised critic."""

    def __init__(self, config: PPOConfig) -> None:
        self.cfg = config
        set_seed(config.seed)
        self.device = resolve_device(config.device)
        self.num_agents = int(config.num_agents)
        self.obs_dim = int(config.obs_dim)
        self.action_dim = int(config.action_dim)
        self.state_dim = int(config.state_dim) if config.state_dim is not None else self.num_agents * self.obs_dim
        self.cfg.state_dim = self.state_dim
        self.rng = np.random.default_rng(config.seed)

        actor_in_dim = self.obs_dim + (self.num_agents if config.actor_id else 0)
        critic_base_dim = self.state_dim if config.critic_centralized else self.obs_dim
        critic_in_dim = critic_base_dim + (self.num_agents if config.critic_id else 0)

        hidden = tuple(config.hidden)
        if config.share_actor:
            self.actor = GaussianPolicy(actor_in_dim, self.action_dim, hidden).to(self.device)
            self.actors = None
        else:
            self.actors = torch.nn.ModuleList(
                [GaussianPolicy(actor_in_dim, self.action_dim, hidden).to(self.device) for _ in range(self.num_agents)]
            )
            self.actor = None
        self.critic = ValueNetwork(critic_in_dim, hidden).to(self.device)

        actor_params = self.actor.parameters() if config.share_actor else self.actors.parameters()
        self.actor_optimizer = torch.optim.Adam(actor_params, lr=config.lr_actor, eps=1e-5)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config.lr_critic, eps=1e-5)

        self.buffer = RolloutBuffer(
            config.rollout_steps, self.num_agents, self.obs_dim, self.action_dim, self.state_dim
        )
        self._last_update_metrics: dict[str, float] = {}

    # ------------------------------------------------------------------ helpers
    def _ids_one_hot(self, agent_ids: torch.Tensor) -> torch.Tensor:
        return F.one_hot(agent_ids.long(), num_classes=self.num_agents).float()

    def _actor_input(self, obs: torch.Tensor, agent_ids: torch.Tensor) -> torch.Tensor:
        if not self.cfg.actor_id:
            return obs
        return torch.cat([obs, self._ids_one_hot(agent_ids)], dim=-1)

    def _critic_input(self, obs: torch.Tensor, state: torch.Tensor, agent_ids: torch.Tensor) -> torch.Tensor:
        base = state if self.cfg.critic_centralized else obs
        if not self.cfg.critic_id:
            return base
        return torch.cat([base, self._ids_one_hot(agent_ids)], dim=-1)

    def _values(
        self,
        obs: torch.Tensor,
        state: torch.Tensor,
        agent_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Critic values for each agent: obs (..., N, obs_dim) or (N, obs_dim)."""
        if agent_ids is None:
            if obs.dim() == 2:
                agent_ids = torch.arange(self.num_agents, device=obs.device).expand(obs.shape[0], -1)
            else:
                raise ValueError("agent_ids required for flattened observations")
        if state.dim() == 1:
            # Single global state shared by all agents.
            state = state.unsqueeze(0).expand(obs.shape[0], -1)
        elif state.dim() == 2 and state.shape[0] == 1 and obs.dim() == 2 and obs.shape[0] > 1:
            state = state.expand(obs.shape[0], -1)
        if state.dim() == 2 and obs.dim() == 2 and state.shape[0] != obs.shape[0]:
            raise ValueError(f"Batch mismatch: obs {tuple(obs.shape)} vs state {tuple(state.shape)}")
        critic_in = self._critic_input(obs, state, agent_ids)
        return self.critic(critic_in)

    # ------------------------------------------------------------------ acting
    def select_actions(
        self,
        obs: np.ndarray,
        state: np.ndarray,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Select joint actions + log-probs + per-agent values for one env step."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(self.num_agents, self.obs_dim)
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).reshape(self.state_dim)
        ids = torch.arange(self.num_agents, device=self.device)

        self.actor_networks_eval()
        with torch.no_grad():
            if self.cfg.share_actor:
                obs_in = self._actor_input(obs_t, ids)
                actions, log_probs = self.actor(obs_in, deterministic=deterministic)
            else:
                actions_list, logp_list = [], []
                for i, actor in enumerate(self.actors):
                    a_in = self._actor_input(obs_t[i : i + 1], ids[i : i + 1])
                    a, lp = actor(a_in, deterministic=deterministic)
                    actions_list.append(a.squeeze(0))
                    logp_list.append(lp.squeeze(0))
                actions = torch.stack(actions_list, dim=0)
                log_probs = torch.stack(logp_list, dim=0)
            state_rep = state_t.unsqueeze(0).expand(self.num_agents, -1)
            values = self._values(obs_t, state_rep, ids)
        self.actor_networks_train()
        return (
            actions.cpu().numpy().astype(np.float32),
            log_probs.cpu().numpy().astype(np.float32),
            values.cpu().numpy().astype(np.float32),
        )

    def actor_networks_eval(self) -> None:
        if self.cfg.share_actor:
            self.actor.eval()
        else:
            self.actors.eval()

    def actor_networks_train(self) -> None:
        if self.cfg.share_actor:
            self.actor.train()
        else:
            self.actors.train()

    def store_transition(self, obs, state, actions, log_probs, rewards, dones, values) -> None:
        self.buffer.add(obs, state, actions, log_probs, rewards, dones, values)

    @property
    def buffer_full(self) -> bool:
        return self.buffer.full

    # ------------------------------------------------------------------ learning
    def _policy_outputs(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        agent_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cfg.share_actor:
            obs_in = self._actor_input(obs, agent_ids)
            return self.actor.evaluate_actions(obs_in, actions)

        log_probs = torch.zeros(obs.shape[0], device=obs.device)
        entropy = torch.zeros(obs.shape[0], device=obs.device)
        for i, actor in enumerate(self.actors):
            mask = agent_ids == i
            if not mask.any():
                continue
            a_in = self._actor_input(obs[mask], agent_ids[mask])
            lp, ent = actor.evaluate_actions(a_in, actions[mask])
            log_probs = log_probs.index_copy(0, mask.nonzero(as_tuple=True)[0], lp)
            entropy = entropy.index_copy(0, mask.nonzero(as_tuple=True)[0], ent)
        return log_probs, entropy

    def update(
        self,
        last_obs: Optional[np.ndarray] = None,
        last_state: Optional[np.ndarray] = None,
    ) -> dict[str, float]:
        cfg = self.cfg
        if self.buffer.step == 0:
            return {}

        # Bootstrap values V(s_T) for the state after the last collected step.
        with torch.no_grad():
            if last_obs is not None and last_state is not None:
                obs_t = torch.as_tensor(last_obs, dtype=torch.float32, device=self.device).reshape(
                    self.num_agents, self.obs_dim
                )
                state_t = torch.as_tensor(last_state, dtype=torch.float32, device=self.device).reshape(
                    self.state_dim
                )
                ids = torch.arange(self.num_agents, device=self.device)
                state_rep = state_t.unsqueeze(0).expand(self.num_agents, -1)
                last_values = self._values(obs_t, state_rep, ids).cpu().numpy()
            else:
                last_values = np.zeros(self.num_agents, dtype=np.float32)

        self.buffer.compute_gae(last_values, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda)
        flat = self.buffer.flatten()
        total = flat["obs"].shape[0]
        if total == 0:
            self.buffer.reset()
            return {}

        obs_t = torch.as_tensor(flat["obs"], device=self.device)
        state_t = torch.as_tensor(flat["state"], device=self.device)
        actions_t = torch.as_tensor(flat["actions"], device=self.device)
        old_log_probs_t = torch.as_tensor(flat["log_probs"], device=self.device)
        old_values_t = torch.as_tensor(flat["values"], device=self.device)
        advantages_np = flat["advantages"].copy()
        if cfg.normalize_advantages and advantages_np.size > 1:
            advantages_np = (advantages_np - advantages_np.mean()) / (advantages_np.std() + 1e-8)
        advantages_t = torch.as_tensor(advantages_np, device=self.device)
        returns_t = torch.as_tensor(flat["returns"], device=self.device)
        agent_ids_t = torch.as_tensor(flat["agent_ids"], device=self.device)

        batch_size = int(cfg.minibatch_size)
        metrics = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clip_fraction": []}

        for _ in range(int(cfg.ppo_epochs)):
            permutation = self.rng.permutation(total)
            for start in range(0, total, batch_size):
                idx = torch.as_tensor(permutation[start : start + batch_size], device=self.device)
                mb_obs = obs_t[idx]
                mb_state = state_t[idx]
                mb_actions = actions_t[idx]
                mb_old_log_probs = old_log_probs_t[idx]
                mb_old_values = old_values_t[idx]
                mb_advantages = advantages_t[idx]
                mb_returns = returns_t[idx]
                mb_ids = agent_ids_t[idx]

                new_log_probs, entropy = self._policy_outputs(mb_obs, mb_actions, mb_ids)
                ratio = torch.exp(new_log_probs - mb_old_log_probs)
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef) * mb_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                entropy_mean = entropy.mean()

                self.actor_optimizer.zero_grad()
                (policy_loss - cfg.ent_coef * entropy_mean).backward()
                if cfg.max_grad_norm and cfg.max_grad_norm > 0:
                    actor_params = self.actor.parameters() if cfg.share_actor else self.actors.parameters()
                    torch.nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm)
                self.actor_optimizer.step()

                critic_in = self._critic_input(mb_obs, mb_state, mb_ids)
                new_values = self.critic(critic_in)
                if cfg.value_clip:
                    clipped_values = mb_old_values + torch.clamp(
                        new_values - mb_old_values, -cfg.clip_coef, cfg.clip_coef
                    )
                    value_loss_unclipped = (new_values - mb_returns).pow(2)
                    value_loss_clipped = (clipped_values - mb_returns).pow(2)
                    value_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()
                else:
                    value_loss = 0.5 * F.mse_loss(new_values, mb_returns)

                self.critic_optimizer.zero_grad()
                (cfg.vf_coef * value_loss).backward()
                if cfg.max_grad_norm and cfg.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
                self.critic_optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - (new_log_probs - mb_old_log_probs)).mean().item()
                    clip_fraction = ((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item()
                metrics["policy_loss"].append(float(policy_loss.item()))
                metrics["value_loss"].append(float(value_loss.item()))
                metrics["entropy"].append(float(entropy_mean.item()))
                metrics["approx_kl"].append(float(approx_kl))
                metrics["clip_fraction"].append(float(clip_fraction))

        self.buffer.reset()
        result = {k: float(np.mean(v)) for k, v in metrics.items() if v}
        result["advantage_mean"] = float(advantages_np.mean())
        self._last_update_metrics = result
        return result

    # ------------------------------------------------------------------ io
    def state_dict(self) -> dict:
        return {
            "config": dict(self.cfg.__dict__),
            "actor": self.actor.state_dict() if self.cfg.share_actor else None,
            "actors": None if self.cfg.share_actor else self.actors.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        if self.cfg.share_actor:
            self.actor.load_state_dict(state["actor"])
        else:
            self.actors.load_state_dict(state["actors"])
        self.critic.load_state_dict(state["critic"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    def load(self, path: str, map_location: str | torch.device = "cpu") -> None:
        state = torch.load(path, map_location=map_location, weights_only=False)
        self.load_state_dict(state)


class IPPO(MAPPO):
    """Independent PPO: local actor and local critic for every agent."""

    def __init__(self, config: IPPOConfig) -> None:
        super().__init__(config)
