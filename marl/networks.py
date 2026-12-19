"""Actor / critic building blocks for continuous and discrete MARL."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from .utils import layer_init


class DeterministicActor(nn.Module):
    """Deterministic policy network (used by MADDPG / MATD3)."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden: Sequence[int] = (128, 128),
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = obs_dim
        for width in hidden:
            layers.append(layer_init(nn.Linear(in_dim, width), gain=np.sqrt(2.0)))
            layers.append(nn.ReLU())
            in_dim = width
        layers.append(layer_init(nn.Linear(in_dim, action_dim), gain=0.01))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs))


class QNetwork(nn.Module):
    """Centralised action-value network taking global state and joint actions."""

    def __init__(
        self,
        state_dim: int,
        joint_action_dim: int,
        hidden: Sequence[int] = (128, 128),
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = state_dim + joint_action_dim
        for width in hidden:
            layers.append(layer_init(nn.Linear(in_dim, width), gain=np.sqrt(2.0)))
            layers.append(nn.ReLU())
            in_dim = width
        layers.append(layer_init(nn.Linear(in_dim, 1), gain=1.0))
        self.net = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor, joint_actions: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([state, joint_actions], dim=-1))


class TwinQNetwork(nn.Module):
    """Two independent centralised critics for TD3-style overestimation control."""

    def __init__(
        self,
        state_dim: int,
        joint_action_dim: int,
        hidden: Sequence[int] = (128, 128),
    ) -> None:
        super().__init__()
        self.q1 = QNetwork(state_dim, joint_action_dim, hidden)
        self.q2 = QNetwork(state_dim, joint_action_dim, hidden)

    def forward(
        self, state: torch.Tensor, joint_actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.q1(state, joint_actions).squeeze(-1),
            self.q2(state, joint_actions).squeeze(-1),
        )


class ValueNetwork(nn.Module):
    """Centralised (or local) state-value network for PPO-family algorithms."""

    def __init__(self, input_dim: int, hidden: Sequence[int] = (128, 128)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_dim
        for width in hidden:
            layers.append(layer_init(nn.Linear(in_dim, width), gain=np.sqrt(2.0)))
            layers.append(nn.Tanh())
            in_dim = width
        layers.append(layer_init(nn.Linear(in_dim, 1), gain=1.0))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class GaussianPolicy(nn.Module):
    """Tanh-squashed state-dependent Gaussian policy with learnable log-std.

    The policy outputs the pre-squash mean and a learnable state-independent
    log-standard-deviation vector (as used in MAPPO / HAPPO / PPO continuous
    control). Actions are squashed with tanh so they lie in [-1, 1].
    """

    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 1.0

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden: Sequence[int] = (128, 128),
        log_std_init: float = -0.5,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = obs_dim
        for width in hidden:
            layers.append(layer_init(nn.Linear(in_dim, width), gain=np.sqrt(2.0)))
            layers.append(nn.Tanh())
            in_dim = width
        layers.append(layer_init(nn.Linear(in_dim, action_dim), gain=0.01))
        self.net = nn.Sequential(*layers)
        self.log_std = nn.Parameter(torch.ones(action_dim) * log_std_init)

    @property
    def std(self) -> torch.Tensor:
        return torch.exp(torch.clamp(self.log_std, self.LOG_STD_MIN, self.LOG_STD_MAX))

    def distribution(self, obs: torch.Tensor) -> Normal:
        mean = self.net(obs)
        return Normal(mean, self.std.expand_as(mean))

    def forward(self, obs: torch.Tensor, deterministic: bool = False):
        dist = self.distribution(obs)
        if deterministic:
            action = torch.tanh(dist.mean)
            log_prob = torch.zeros(action.shape[:-1], device=action.device, dtype=action.dtype)
            return action, log_prob
        raw_action = dist.rsample()
        action = torch.tanh(raw_action)
        # Change-of-variables correction for the tanh squashing.
        log_prob = dist.log_prob(raw_action)
        log_prob = log_prob - torch.log(1.0 - action.pow(2) + 1e-6)
        return action, log_prob.sum(dim=-1)

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        """Recompute log-probabilities, entropy and values for stored actions."""
        dist = self.distribution(obs)
        eps = 1e-6
        bounded = torch.clamp(actions, -1.0 + eps, 1.0 - eps)
        raw_action = torch.atanh(bounded)
        log_prob = dist.log_prob(raw_action)
        log_prob = log_prob - torch.log(1.0 - bounded.pow(2) + 1e-6)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob.sum(dim=-1), entropy

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        with torch.no_grad():
            action, log_prob = self.forward(obs, deterministic=deterministic)
        return action, log_prob
