"""A tiny discrete cooperative grid-world for QMIX-style value decomposition.

Agents move on a bounded grid and must jointly visit all target cells. The
reward is shared across the team and rewards both individual target coverage
and full-team completion, requiring credit assignment / coordination.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


# 0: stay, 1: up, 2: down, 3: left, 4: right
_MOVES = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]


class CooperativeGridEnv:
    def __init__(
        self,
        grid_size: int = 5,
        num_agents: int = 2,
        num_targets: int = 2,
        max_steps: int = 40,
        step_penalty: float = 0.01,
        target_reward: float = 1.0,
        completion_bonus: float = 2.0,
        distance_coef: float = 0.02,
        seed: int = 0,
    ) -> None:
        self.grid_size = int(grid_size)
        self.num_agents = int(num_agents)
        self.num_targets = int(num_targets)
        self.max_steps = int(max_steps)
        self.step_penalty = float(step_penalty)
        self.target_reward = float(target_reward)
        self.completion_bonus = float(completion_bonus)
        self.distance_coef = float(distance_coef)
        self.n_actions = len(_MOVES)

        self.obs_dim = self.grid_size**2 + 2 * self.num_targets + 2 * (self.num_agents - 1) + self.num_targets
        self.state_dim = (
            self.num_agents * self.grid_size**2
            + self.num_targets * self.grid_size**2
            + self.num_targets
        )
        self.rng = np.random.default_rng(seed)
        self.agent_pos = np.zeros((self.num_agents, 2), dtype=np.int64)
        self.target_pos = np.zeros((self.num_targets, 2), dtype=np.int64)
        self.covered = np.zeros(self.num_targets, dtype=bool)
        self.t = 0

    def _cell_index(self, row: int, col: int) -> int:
        return row * self.grid_size + col

    def _one_hot_cell(self, row: int, col: int) -> np.ndarray:
        vec = np.zeros(self.grid_size**2, dtype=np.float32)
        vec[self._cell_index(row, col)] = 1.0
        return vec

    def _observations(self) -> np.ndarray:
        obs = np.empty((self.num_agents, self.obs_dim), dtype=np.float32)
        scale = max(1, self.grid_size - 1)
        for i in range(self.num_agents):
            parts = [self._one_hot_cell(*self.agent_pos[i])]
            for t in range(self.num_targets):
                rel = (self.target_pos[t] - self.agent_pos[i]) / scale
                parts.append(rel.astype(np.float32))
            for j in range(self.num_agents):
                if j == i:
                    continue
                rel = (self.agent_pos[j] - self.agent_pos[i]) / scale
                parts.append(rel.astype(np.float32))
            parts.append(self.covered.astype(np.float32))
            obs[i] = np.concatenate(parts)
        return obs

    def _global_state(self) -> np.ndarray:
        parts = [self._one_hot_cell(*self.agent_pos[i]) for i in range(self.num_agents)]
        parts += [self._one_hot_cell(*self.target_pos[t]) for t in range(self.num_targets)]
        parts.append(self.covered.astype(np.float32))
        return np.concatenate(parts).astype(np.float32)

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        total_cells = self.grid_size**2
        # Disjoint starting cells for agents and targets.
        chosen = self.rng.choice(total_cells, size=self.num_agents + self.num_targets, replace=False)
        agent_cells = chosen[: self.num_agents]
        target_cells = chosen[self.num_agents :]
        self.agent_pos = np.stack(np.unravel_index(agent_cells, (self.grid_size, self.grid_size)), axis=-1)
        self.target_pos = np.stack(np.unravel_index(target_cells, (self.grid_size, self.grid_size)), axis=-1)
        self.covered = np.zeros(self.num_targets, dtype=bool)
        self.t = 0
        return self._observations(), self._global_state()

    def step(self, actions: np.ndarray):
        actions = np.asarray(actions, dtype=np.int64).reshape(self.num_agents)
        for i in range(self.num_agents):
            dr, dc = _MOVES[int(actions[i]) % self.n_actions]
            self.agent_pos[i, 0] = np.clip(self.agent_pos[i, 0] + dr, 0, self.grid_size - 1)
            self.agent_pos[i, 1] = np.clip(self.agent_pos[i, 1] + dc, 0, self.grid_size - 1)

        newly_covered = 0
        for t in range(self.num_targets):
            if self.covered[t]:
                continue
            if np.any(np.all(self.agent_pos == self.target_pos[t], axis=-1)):
                self.covered[t] = True
                newly_covered += 1

        all_covered = bool(self.covered.all())
        reward = self.target_reward * newly_covered - self.step_penalty
        if all_covered:
            reward += self.completion_bonus
        # Optional dense shaping: negative mean distance from each target to its nearest agent.
        if self.distance_coef > 0:
            agent_cells = self.agent_pos[:, None, :].astype(np.float64)  # (N, 1, 2)
            target_cells = self.target_pos[None, :, :].astype(np.float64)  # (1, T, 2)
            dists = np.abs(agent_cells - target_cells).sum(axis=-1)  # Manhattan (N, T)
            nearest = dists.min(axis=0)  # (T,)
            reward -= self.distance_coef * float(nearest.mean())
        self.t += 1
        done = all_covered or self.t >= self.max_steps
        rewards = np.full(self.num_agents, reward, dtype=np.float32)
        dones = np.full(self.num_agents, done, dtype=bool)
        info = {"all_covered": all_covered, "newly_covered": newly_covered, "targets_covered": int(self.covered.sum())}
        return self._observations(), self._global_state(), rewards, dones, info
