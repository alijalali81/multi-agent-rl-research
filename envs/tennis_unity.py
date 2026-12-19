"""Adapter exposing the Unity ML-Agents Tennis environment with our batched API.

Requires the optional ``unityagents`` package and the Tennis environment
binary (not installed by default on Apple Silicon). Set ``TENNIS_ENV_PATH`` or
pass ``file_name`` to the path of the Tennis environment executable.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np


class TennisUnityEnv:
    def __init__(
        self,
        file_name: Optional[str] = None,
        train_mode: bool = True,
        seed: int = 0,
        no_graphics: bool = False,
    ) -> None:
        try:
            from unityagents import UnityEnvironment  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "TennisUnityEnv requires the optional 'unityagents' package and the Tennis binary. "
                "Install unityagents and set TENNIS_ENV_PATH to the environment executable."
            ) from exc

        self.train_mode = bool(train_mode)
        self.num_agents = 2
        self.obs_dim = 24
        self.action_dim = 2
        self.state_dim = self.obs_dim * self.num_agents
        self.max_steps = 1000  # Unity Tennis episodes are variable length; informational only.

        if file_name is None:
            file_name = os.environ.get("TENNIS_ENV_PATH")
        if file_name is None:
            default_linux = "/data/Tennis_Linux_NoVis/Tennis"
            file_name = default_linux
        try:  # pragma: no cover - depends on optional package version
            self.env = UnityEnvironment(file_name=file_name, seed=seed, no_graphics=no_graphics)
        except TypeError:  # older unityagents does not accept no_graphics
            self.env = UnityEnvironment(file_name=file_name, seed=seed)
        self.brain_name = self.env.brain_names[0]
        self.created = True

    def reset(self, seed: Optional[int] = None):
        env_info = self.env.reset(train_mode=self.train_mode)[self.brain_name]
        obs = np.asarray(env_info.vector_observations, dtype=np.float32)
        return obs, obs.reshape(-1)

    def step(self, actions: np.ndarray):
        actions = np.asarray(actions, dtype=np.float32).reshape(self.num_agents, self.action_dim)
        env_info = self.env.step(actions)[self.brain_name]
        next_obs = np.asarray(env_info.vector_observations, dtype=np.float32)
        rewards = np.asarray(env_info.rewards, dtype=np.float32)
        dones = np.asarray(env_info.local_done, dtype=bool)
        return next_obs, next_obs.reshape(-1), rewards, dones, {}

    def close(self) -> None:
        if getattr(self, "created", False):
            self.env.close()
            self.created = False
