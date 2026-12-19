"""Multi-Agent Particle Environment style cooperative ``simple_spread`` task.

Pure NumPy implementation inspired by the OpenAI MPE / PettingZoo
``simple_spread`` scenario. Agents move in a 2D box and cooperatively cover a
set of landmarks (minimise the sum over landmarks of the distance to the
nearest agent). All agents receive the shared team reward, which gives a clean
fully-cooperative CTDE benchmark for MADDPG, MATD3, MAPPO, IPPO and HAPPO.

API (Gymnasium-like but batched over agents):
    obs, state = env.reset()
    obs, state, rewards, dones, info = env.step(actions)
where obs has shape (num_agents, obs_dim) and actions (num_agents, action_dim)
in [-1, 1].
"""

from __future__ import annotations

from typing import Optional

import numpy as np


class SimpleSpreadEnv:
    def __init__(
        self,
        num_agents: int = 3,
        max_steps: int = 25,
        world_size: float = 1.5,
        landmark_radius: float = 1.0,
        agent_radius: float = 0.3,
        collision_threshold: float = 0.2,
        collision_penalty: float = 0.05,
        dt: float = 0.1,
        seed: int = 0,
    ) -> None:
        self.num_agents = int(num_agents)
        self.num_landmarks = self.num_agents
        self.max_steps = int(max_steps)
        self.world_size = float(world_size)
        self.landmark_radius = float(landmark_radius)
        self.agent_radius = float(agent_radius)
        self.collision_threshold = float(collision_threshold)
        self.collision_penalty = float(collision_penalty)
        self.dt = float(dt)
        self.action_dim = 2

        # obs_i = pos_i (2), vel_i (2), landmark rel positions (2L), other agents rel pos + vel (4(N-1))
        self.obs_dim = 4 + 2 * self.num_landmarks + 4 * (self.num_agents - 1)
        self.state_dim = self.num_agents * self.obs_dim

        self.rng = np.random.default_rng(seed)
        self.pos = np.zeros((self.num_agents, 2), dtype=np.float64)
        self.vel = np.zeros((self.num_agents, 2), dtype=np.float64)
        self.landmarks = np.zeros((self.num_landmarks, 2), dtype=np.float64)
        self.t = 0

    # ------------------------------------------------------------------ obs
    def _observations(self) -> np.ndarray:
        obs = np.empty((self.num_agents, self.obs_dim), dtype=np.float32)
        for i in range(self.num_agents):
            parts = [self.pos[i], self.vel[i], (self.landmarks - self.pos[i]).reshape(-1)]
            for j in range(self.num_agents):
                if j == i:
                    continue
                parts.append(self.pos[j] - self.pos[i])
                parts.append(self.vel[j])
            obs[i] = np.concatenate(parts).astype(np.float32)
        return obs

    def _global_state(self, obs: Optional[np.ndarray] = None) -> np.ndarray:
        if obs is None:
            obs = self._observations()
        return obs.reshape(-1).astype(np.float32)

    # ------------------------------------------------------------------ reset
    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        # Agents start on a small ring near the origin.
        agent_base = self.rng.uniform(0.0, 2.0 * np.pi)
        agent_angles = agent_base + np.arange(self.num_agents) * 2.0 * np.pi / self.num_agents
        agent_angles += self.rng.normal(0.0, 0.05, size=self.num_agents)
        radii = self.agent_radius + self.rng.uniform(-0.03, 0.03, size=self.num_agents)
        self.pos = np.stack([np.cos(agent_angles) * radii, np.sin(agent_angles) * radii], axis=-1)
        self.vel = np.zeros((self.num_agents, 2), dtype=np.float64)

        # Landmarks are evenly spaced on a ring with a random rotation.
        landmark_base = self.rng.uniform(0.0, 2.0 * np.pi)
        landmark_angles = landmark_base + np.arange(self.num_landmarks) * 2.0 * np.pi / self.num_landmarks
        self.landmarks = np.stack(
            [
                np.cos(landmark_angles) * self.landmark_radius,
                np.sin(landmark_angles) * self.landmark_radius,
            ],
            axis=-1,
        )
        self.t = 0
        obs = self._observations()
        return obs, self._global_state(obs)

    # ------------------------------------------------------------------ reward
    def _reward(self) -> tuple[np.ndarray, float]:
        dists = np.linalg.norm(self.pos[:, None, :] - self.landmarks[None, :, :], axis=-1)  # (N, L)
        min_dists = dists.min(axis=0)  # distance from each landmark to its nearest agent
        coverage = float(min_dists.mean())
        collisions = 0
        for i in range(self.num_agents):
            for j in range(i + 1, self.num_agents):
                if np.linalg.norm(self.pos[i] - self.pos[j]) < self.collision_threshold:
                    collisions += 1
        team_reward = -coverage - self.collision_penalty * collisions
        rewards = np.full(self.num_agents, team_reward, dtype=np.float32)
        return rewards, coverage

    # ------------------------------------------------------------------ step
    def step(self, actions: np.ndarray):
        actions = np.asarray(actions, dtype=np.float64).reshape(self.num_agents, self.action_dim)
        actions = np.clip(actions, -1.0, 1.0)

        # Damped double-integrator dynamics: steady-state velocity = action.
        self.vel = 0.8 * self.vel + 0.2 * actions
        new_pos = self.pos + self.dt * self.vel
        clipped = np.clip(new_pos, -self.world_size, self.world_size)
        hit_boundary = clipped != new_pos
        self.vel[hit_boundary] = 0.0
        self.pos = clipped

        self.t += 1
        rewards, coverage = self._reward()
        done = self.t >= self.max_steps
        dones = np.full(self.num_agents, done, dtype=bool)
        obs = self._observations()
        info = {"mean_min_distance": coverage, "collisions": float(0.0)}
        return obs, self._global_state(obs), rewards, dones, info
