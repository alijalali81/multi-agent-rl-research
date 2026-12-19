"""HAPPO: Heterogeneous-Agent Proximal Policy Optimisation.

HAPPO performs *sequential* policy updates over agents in a random order.
Each agent's PPO objective is multiplied by the likelihood-ratio product of the
agents that have already been updated, implementing the multi-agent advantage
decomposition:

    M^{i_1:m}(s, a) = (prod_{k < m} pi^{i_k}_new / pi^{i_k}_old)
                      * A^{i_m}_{old}(s, a)

which gives a monotonic joint-policy improvement guarantee under the trust
region / clipped surrogate approximation. Agents have separate actor networks,
so heterogeneous teams are supported without parameter sharing.

Reference: Kuba et al., "Trust Region Policy Optimisation in Multi-Agent
Reinforcement Learning", ICLR 2022 (arXiv:2109.11251); HARL (arXiv:2304.09870).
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
class HAPPOConfig:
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
    minibatch_size: int = 256  # number of timesteps per minibatch
    rollout_steps: int = 512
    normalize_advantages: bool = True
    critic_id: bool = True
    value_clip: bool = False
    device: str = "cpu"
    seed: int = 0

    def __post_init__(self) -> None:
        if self.state_dim is None:
            self.state_dim = self.num_agents * self.obs_dim
        self.hidden = tuple(self.hidden)


class HAPPO:
    """Heterogeneous-Agent PPO with sequential per-agent updates."""

    def __init__(self, config: HAPPOConfig) -> None:
        self.cfg = config
        set_seed(config.seed)
        self.device = resolve_device(config.device)
        self.num_agents = int(config.num_agents)
        self.obs_dim = int(config.obs_dim)
        self.action_dim = int(config.action_dim)
        self.state_dim = int(config.state_dim) if config.state_dim is not None else self.num_agents * self.obs_dim
        self.cfg.state_dim = self.state_dim
        self.rng = np.random.default_rng(config.seed)

        hidden = tuple(config.hidden)
        self.actors = torch.nn.ModuleList(
            [GaussianPolicy(self.obs_dim, self.action_dim, hidden).to(self.device) for _ in range(self.num_agents)]
        )
        critic_in_dim = self.state_dim + (self.num_agents if config.critic_id else 0)
        self.critic = ValueNetwork(critic_in_dim, hidden).to(self.device)
        self.actor_optimizers = [
            torch.optim.Adam(actor.parameters(), lr=config.lr_actor, eps=1e-5) for actor in self.actors
        ]
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config.lr_critic, eps=1e-5)

        self.buffer = RolloutBuffer(
            config.rollout_steps, self.num_agents, self.obs_dim, self.action_dim, self.state_dim
        )
        self.last_update_metrics: dict[str, float] = {}

    # ------------------------------------------------------------------ helpers
    def _ids_one_hot(self, ids: torch.Tensor) -> torch.Tensor:
        return F.one_hot(ids.long(), num_classes=self.num_agents).float()

    def _critic_values_batched(self, state: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """state (B, state_dim), ids (B, N) -> values (B, N)."""
        batch, n = ids.shape
        state_rep = state.unsqueeze(1).expand(batch, n, -1).reshape(batch * n, -1)
        if self.cfg.critic_id:
            critic_in = torch.cat([state_rep, self._ids_one_hot(ids.reshape(-1))], dim=-1)
        else:
            critic_in = state_rep
        return self.critic(critic_in).reshape(batch, n)

    # ------------------------------------------------------------------ acting
    def select_actions(
        self,
        obs: np.ndarray,
        state: np.ndarray,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(self.num_agents, self.obs_dim)
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).reshape(self.state_dim)

        actions = []
        log_probs = []
        for i, actor in enumerate(self.actors):
            actor.eval()
            with torch.no_grad():
                action, log_prob = actor(obs_t[i : i + 1], deterministic=deterministic)
            actor.train()
            actions.append(action.squeeze(0))
            log_probs.append(log_prob.squeeze(0))
        actions_t = torch.stack(actions, dim=0)
        log_probs_t = torch.stack(log_probs, dim=0)

        with torch.no_grad():
            ids = torch.arange(self.num_agents, device=self.device).unsqueeze(0)
            values = self._critic_values_batched(state_t.unsqueeze(0), ids).squeeze(0)
        return (
            actions_t.cpu().numpy().astype(np.float32),
            log_probs_t.cpu().numpy().astype(np.float32),
            values.cpu().numpy().astype(np.float32),
        )

    def store_transition(self, obs, state, actions, log_probs, rewards, dones, values) -> None:
        self.buffer.add(obs, state, actions, log_probs, rewards, dones, values)

    @property
    def buffer_full(self) -> bool:
        return self.buffer.full

    # ------------------------------------------------------------------ learning
    def update(
        self,
        last_obs: Optional[np.ndarray] = None,
        last_state: Optional[np.ndarray] = None,
    ) -> dict[str, float]:
        cfg = self.cfg
        T = self.buffer.step
        if T == 0:
            return {}

        with torch.no_grad():
            if last_state is not None:
                state_t = torch.as_tensor(last_state, dtype=torch.float32, device=self.device).reshape(
                    self.state_dim
                )
                ids = torch.arange(self.num_agents, device=self.device).unsqueeze(0)
                last_values = self._critic_values_batched(state_t.unsqueeze(0), ids).squeeze(0).cpu().numpy()
            else:
                last_values = np.zeros(self.num_agents, dtype=np.float32)

        self.buffer.compute_gae(last_values, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda)

        obs_np = self.buffer.obs[:T]  # (T, N, obs_dim)
        state_np = self.buffer.state[:T]  # (T, state_dim)
        actions_np = self.buffer.actions[:T]  # (T, N, act_dim)
        log_probs_np = self.buffer.log_probs[:T]  # (T, N)
        values_np = self.buffer.values[:T]  # (T, N)
        returns_np = self.buffer.returns[:T]  # (T, N)
        advantages_np = self.buffer.advantages[:T].copy()  # (T, N)
        if cfg.normalize_advantages and advantages_np.size > 1:
            advantages_np = (advantages_np - advantages_np.mean()) / (advantages_np.std() + 1e-8)

        obs_t = torch.as_tensor(obs_np, device=self.device)  # (T, N, obs_dim)
        state_t = torch.as_tensor(state_np, device=self.device)  # (T, state_dim)
        actions_t = torch.as_tensor(actions_np, device=self.device)  # (T, N, act_dim)
        old_log_probs_t = torch.as_tensor(log_probs_np, device=self.device)  # (T, N)
        old_values_t = torch.as_tensor(values_np, device=self.device)  # (T, N)
        returns_t = torch.as_tensor(returns_np, device=self.device)  # (T, N)
        advantages_t = torch.as_tensor(advantages_np, device=self.device)  # (T, N)
        ids_all = torch.arange(self.num_agents, device=self.device).unsqueeze(0).expand(T, -1)

        mb_size = max(1, int(cfg.minibatch_size))
        metrics: dict[str, list[float]] = {
            "critic_loss": [],
            "policy_loss": [],
            "entropy": [],
            "approx_kl": [],
            "clip_fraction": [],
        }

        # ---- Critic update (centralised value function) ----
        for _ in range(int(cfg.ppo_epochs)):
            perm = self.rng.permutation(T)
            for start in range(0, T, mb_size):
                idx = torch.as_tensor(perm[start : start + mb_size], device=self.device)
                mb_state = state_t[idx]
                mb_ids = ids_all[idx]
                new_values = self._critic_values_batched(mb_state, mb_ids)
                mb_returns = returns_t[idx]
                if cfg.value_clip:
                    mb_old_values = old_values_t[idx]
                    clipped = mb_old_values + torch.clamp(
                        new_values - mb_old_values, -cfg.clip_coef, cfg.clip_coef
                    )
                    loss_unclipped = (new_values - mb_returns).pow(2)
                    loss_clipped = (clipped - mb_returns).pow(2)
                    critic_loss = 0.5 * torch.max(loss_unclipped, loss_clipped).mean()
                else:
                    critic_loss = 0.5 * F.mse_loss(new_values, mb_returns)
                self.critic_optimizer.zero_grad()
                (cfg.vf_coef * critic_loss).backward()
                if cfg.max_grad_norm and cfg.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
                self.critic_optimizer.step()
                metrics["critic_loss"].append(float(critic_loss.item()))

        # ---- Sequential actor updates in a random agent order ----
        order = [int(i) for i in self.rng.permutation(self.num_agents)]
        for updated_before_pos, agent_idx in enumerate(order):
            updated_before = order[:updated_before_pos]
            actor = self.actors[agent_idx]
            optimizer = self.actor_optimizers[agent_idx]
            for _ in range(int(cfg.ppo_epochs)):
                perm = self.rng.permutation(T)
                for start in range(0, T, mb_size):
                    idx = torch.as_tensor(perm[start : start + mb_size], device=self.device)
                    mb_obs = obs_t[idx]  # (B, N, obs_dim)
                    mb_actions = actions_t[idx]  # (B, N, act_dim)
                    mb_old_log_probs = old_log_probs_t[idx]  # (B, N)
                    mb_advantages = advantages_t[idx]  # (B, N)

                    # Likelihood-ratio product of agents already updated in this round.
                    prev_ratio = torch.ones(mb_obs.shape[0], device=self.device)
                    if updated_before:
                        with torch.no_grad():
                            for j in updated_before:
                                logp_j, _ = self.actors[j].evaluate_actions(
                                    mb_obs[:, j], mb_actions[:, j]
                                )
                                prev_ratio = prev_ratio * torch.exp(
                                    logp_j - mb_old_log_probs[:, j]
                                )

                    new_log_prob, entropy = actor.evaluate_actions(
                        mb_obs[:, agent_idx], mb_actions[:, agent_idx]
                    )
                    ratio = torch.exp(new_log_prob - mb_old_log_probs[:, agent_idx])
                    surrogate_multiplier = prev_ratio.detach() * mb_advantages[:, agent_idx]
                    surr1 = ratio * surrogate_multiplier
                    surr2 = torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef) * surrogate_multiplier
                    policy_loss = -torch.min(surr1, surr2).mean()
                    entropy_mean = entropy.mean()

                    optimizer.zero_grad()
                    (policy_loss - cfg.ent_coef * entropy_mean).backward()
                    if cfg.max_grad_norm and cfg.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
                    optimizer.step()

                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - (new_log_prob - mb_old_log_probs[:, agent_idx])).mean().item()
                        clip_fraction = ((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item()
                    metrics["policy_loss"].append(float(policy_loss.item()))
                    metrics["entropy"].append(float(entropy_mean.item()))
                    metrics["approx_kl"].append(float(approx_kl))
                    metrics["clip_fraction"].append(float(clip_fraction))

        self.buffer.reset()
        result = {k: float(np.mean(v)) for k, v in metrics.items() if v}
        result["update_order"] = float(order[0])  # first-updated agent (debug)
        self.last_update_metrics = result
        return result

    # ------------------------------------------------------------------ io
    def state_dict(self) -> dict:
        return {
            "config": dict(self.cfg.__dict__),
            "actors": self.actors.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_optimizers": [opt.state_dict() for opt in self.actor_optimizers],
            "critic_optimizer": self.critic_optimizer.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        self.actors.load_state_dict(state["actors"])
        self.critic.load_state_dict(state["critic"])
        for opt, opt_state in zip(self.actor_optimizers, state["actor_optimizers"]):
            opt.load_state_dict(opt_state)
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    def load(self, path: str, map_location: str | torch.device = "cpu") -> None:
        state = torch.load(path, map_location=map_location, weights_only=False)
        self.load_state_dict(state)
