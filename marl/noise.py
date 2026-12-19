"""Exploration noise processes.

The baseline notebook used ``random.random()`` (uniform in [0, 1)) inside the
Ornstein-Uhlenbeck update. That is both non-zero-mean and non-Gaussian. The
correct OU discretisation uses zero-mean Gaussian increments:

    x_{t+1} = x_t + theta * (mu - x_t) * dt + sigma * sqrt(dt) * eps_t,
    eps_t ~ N(0, I)
"""

from __future__ import annotations

import numpy as np


class GaussianOUNoise:
    """Ornstein-Uhlenbeck process driven by zero-mean Gaussian noise."""

    def __init__(
        self,
        size: int,
        seed: int = 0,
        mu: float = 0.0,
        theta: float = 0.15,
        sigma: float = 0.2,
        dt: float = 1.0,
    ) -> None:
        self.size = int(size)
        self.mu = mu * np.ones(self.size, dtype=np.float64)
        self.theta = float(theta)
        self.sigma = float(sigma)
        self.dt = float(dt)
        self.rng = np.random.default_rng(seed)
        self.state = self.mu.copy()

    def reset(self) -> None:
        self.state = self.mu.copy()

    def sample(self) -> np.ndarray:
        noise = self.rng.standard_normal(self.size)
        self.state = (
            self.state
            + self.theta * (self.mu - self.state) * self.dt
            + self.sigma * np.sqrt(self.dt) * noise
        )
        return self.state.copy()


class GaussianNoise:
    """Independent zero-mean Gaussian action noise."""

    def __init__(self, size: int, seed: int = 0, sigma: float = 0.2) -> None:
        self.size = int(size)
        self.sigma = float(sigma)
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:  # pragma: no cover - API symmetry with OU noise
        return None

    def sample(self) -> np.ndarray:
        return self.sigma * self.rng.standard_normal(self.size)
