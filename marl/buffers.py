"""Replay buffers for off-policy MARL and rollout buffers for on-policy MARL."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch


class MultiAgentReplayBuffer:
    """Shared replay buffer with joint actions, global state and per-agent rewards.

    A single shared buffer is a core component of CTDE methods such as MADDPG,
    MATD3 and MAPPO (in its off-policy variants). Each transition stores:

        obs        : (N, obs_dim)
        state      : (state_dim,)      global state = concat of all local observations by default
        actions    : (N, action_dim)   joint action
        rewards    : (N,)              per-agent reward (often identical in cooperative tasks)
        next_obs   : (N, obs_dim)
        next_state : (state_dim,)
        dones      : (N,) or scalar
    """

    def __init__(
        self,
        capacity: int,
        num_agents: int,
        obs_dim: int,
        action_dim: int,
        state_dim: Optional[int] = None,
        seed: int = 0,
    ) -> None:
        self.capacity = int(capacity)
        self.num_agents = int(num_agents)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.state_dim = int(state_dim) if state_dim is not None else self.num_agents * self.obs_dim
        self.rng = np.random.default_rng(seed)

        self.obs = np.zeros((self.capacity, self.num_agents, self.obs_dim), dtype=np.float32)
        self.state = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, self.num_agents, self.action_dim), dtype=np.float32)
        self.rewards = np.zeros((self.capacity, self.num_agents), dtype=np.float32)
        self.next_obs = np.zeros_like(self.obs)
        self.next_state = np.zeros_like(self.state)
        self.dones = np.zeros((self.capacity, self.num_agents), dtype=np.float32)

        self.ptr = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def add(self, obs, state, actions, rewards, next_obs, next_state, dones) -> None:
        obs = np.asarray(obs, dtype=np.float32)
        if state is None:
            state = obs.reshape(-1)
        actions = np.asarray(actions, dtype=np.float32)
        rewards = np.asarray(rewards, dtype=np.float32).reshape(self.num_agents)
        dones = np.asarray(dones, dtype=np.float32)
        if dones.ndim == 0:
            dones = np.full(self.num_agents, float(dones), dtype=np.float32)

        index = self.ptr
        self.obs[index] = obs
        self.state[index] = np.asarray(state, dtype=np.float32).reshape(-1)
        self.actions[index] = actions.reshape(self.num_agents, self.action_dim)
        self.rewards[index] = rewards
        self.next_obs[index] = np.asarray(next_obs, dtype=np.float32)
        self.next_state[index] = (
            np.asarray(next_state, dtype=np.float32).reshape(-1)
            if next_state is not None
            else np.asarray(next_obs, dtype=np.float32).reshape(-1)
        )
        self.dones[index] = dones

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
        if self.size < batch_size:
            raise ValueError(f"Cannot sample {batch_size} transitions from buffer of size {self.size}")
        indices = self.rng.integers(0, self.size, size=batch_size)
        return {
            "obs": torch.as_tensor(self.obs[indices], device=device),
            "state": torch.as_tensor(self.state[indices], device=device),
            "actions": torch.as_tensor(self.actions[indices], device=device),
            "rewards": torch.as_tensor(self.rewards[indices], device=device),
            "next_obs": torch.as_tensor(self.next_obs[indices], device=device),
            "next_state": torch.as_tensor(self.next_state[indices], device=device),
            "dones": torch.as_tensor(self.dones[indices], device=device),
        }


class RolloutBuffer:
    """Fixed-horizon on-policy rollout buffer with GAE advantage estimation."""

    def __init__(self, rollout_steps: int, num_agents: int, obs_dim: int, action_dim: int, state_dim: int) -> None:
        self.rollout_steps = int(rollout_steps)
        self.num_agents = int(num_agents)
        self.T = self.rollout_steps
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.state_dim = int(state_dim)

        self.obs = np.zeros((self.T, self.num_agents, self.obs_dim), dtype=np.float32)
        self.state = np.zeros((self.T, self.state_dim), dtype=np.float32)
        self.actions = np.zeros((self.T, self.num_agents, self.action_dim), dtype=np.float32)
        self.log_probs = np.zeros((self.T, self.num_agents), dtype=np.float32)
        self.rewards = np.zeros((self.T, self.num_agents), dtype=np.float32)
        self.dones = np.zeros((self.T, self.num_agents), dtype=np.float32)
        self.values = np.zeros((self.T, self.num_agents), dtype=np.float32)
        self.advantages = np.zeros((self.T, self.num_agents), dtype=np.float32)
        self.returns = np.zeros((self.T, self.num_agents), dtype=np.float32)
        self.step = 0

    def __len__(self) -> int:
        return self.step

    @property
    def full(self) -> bool:
        return self.step >= self.T

    def reset(self) -> None:
        self.step = 0

    def add(
        self,
        obs,
        state,
        actions,
        log_probs,
        rewards,
        dones,
        values,
    ) -> None:
        if self.step >= self.T:
            raise RuntimeError("RolloutBuffer is full; call reset() after update().")
        i = self.step
        self.obs[i] = obs
        self.state[i] = np.asarray(state, dtype=np.float32).reshape(-1)
        self.actions[i] = actions
        self.log_probs[i] = log_probs
        self.rewards[i] = np.asarray(rewards, dtype=np.float32).reshape(self.num_agents)
        dones_arr = np.asarray(dones, dtype=np.float32)
        if dones_arr.ndim == 0:
            dones_arr = np.full(self.num_agents, float(dones_arr), dtype=np.float32)
        self.dones[i] = dones_arr
        self.values[i] = np.asarray(values, dtype=np.float32).reshape(self.num_agents)
        self.step += 1

    def compute_gae(
        self,
        last_values: np.ndarray,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> None:
        """Compute GAE advantages and returns in-place.

        ``last_values`` are bootstrap values V(s_T) for each agent at the state
        following the final rollout step.
        """
        last_values = np.asarray(last_values, dtype=np.float32).reshape(self.num_agents)
        advantage = np.zeros(self.num_agents, dtype=np.float32)
        for t in reversed(range(self.step)):
            next_value = last_values if t == self.step - 1 else self.values[t + 1]
            not_done = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_value * not_done - self.values[t]
            advantage = delta + gamma * gae_lambda * not_done * advantage
            self.advantages[t] = advantage
            self.returns[t] = advantage + self.values[t]

    def flatten(self) -> dict[str, np.ndarray]:
        """Return flattened arrays with agent dimension merged into the batch."""
        T = self.step
        N = self.num_agents
        state_rep = np.repeat(self.state[:T, None, :], N, axis=1)
        return {
            "obs": self.obs[:T].reshape(T * N, self.obs_dim),
            "state": state_rep.reshape(T * N, self.state_dim),
            "actions": self.actions[:T].reshape(T * N, self.action_dim),
            "log_probs": self.log_probs[:T].reshape(T * N),
            "rewards": self.rewards[:T].reshape(T * N),
            "dones": self.dones[:T].reshape(T * N),
            "values": self.values[:T].reshape(T * N),
            "advantages": self.advantages[:T].reshape(T * N),
            "returns": self.returns[:T].reshape(T * N),
            "agent_ids": np.tile(np.arange(N, dtype=np.int64), T),
        }


class DiscreteReplayBuffer:
    """Shared replay buffer for discrete-action value-decomposition methods."""

    def __init__(
        self,
        capacity: int,
        num_agents: int,
        obs_dim: int,
        state_dim: int,
        seed: int = 0,
    ) -> None:
        self.capacity = int(capacity)
        self.num_agents = int(num_agents)
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.rng = np.random.default_rng(seed)

        self.obs = np.zeros((self.capacity, self.num_agents, self.obs_dim), dtype=np.float32)
        self.state = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, self.num_agents), dtype=np.int64)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.next_obs = np.zeros_like(self.obs)
        self.next_state = np.zeros_like(self.state)
        self.dones = np.zeros((self.capacity,), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def add(self, obs, state, actions, reward, next_obs, next_state, done) -> None:
        i = self.ptr
        self.obs[i] = obs
        self.state[i] = np.asarray(state, dtype=np.float32).reshape(-1)
        self.actions[i] = np.asarray(actions, dtype=np.int64).reshape(self.num_agents)
        self.rewards[i] = float(reward)
        self.next_obs[i] = next_obs
        self.next_state[i] = np.asarray(next_state, dtype=np.float32).reshape(-1)
        self.dones[i] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
        if self.size < batch_size:
            raise ValueError(f"Cannot sample {batch_size} transitions from buffer of size {self.size}")
        indices = self.rng.integers(0, self.size, size=batch_size)
        return {
            "obs": torch.as_tensor(self.obs[indices], device=device),
            "state": torch.as_tensor(self.state[indices], device=device),
            "actions": torch.as_tensor(self.actions[indices], device=device),
            "rewards": torch.as_tensor(self.rewards[indices], device=device),
            "next_obs": torch.as_tensor(self.next_obs[indices], device=device),
            "next_state": torch.as_tensor(self.next_state[indices], device=device),
            "dones": torch.as_tensor(self.dones[indices], device=device),
        }
