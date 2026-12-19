"""Lightweight multi-agent environments for reproducible algorithm testing."""

from .mpe import SimpleSpreadEnv
from .grid import CooperativeGridEnv


def make_env(name: str = "simple_spread", **kwargs):
    """Factory for built-in cooperative environments."""
    name = name.lower()
    if name in {"simple_spread", "spread", "mpe"}:
        return SimpleSpreadEnv(**kwargs)
    if name in {"cooperative_grid", "grid"}:
        return CooperativeGridEnv(**kwargs)
    if name in {"tennis", "tennis_unity"}:
        from .tennis_unity import TennisUnityEnv

        return TennisUnityEnv(**kwargs)
    raise ValueError(f"Unknown environment: {name}. Available: simple_spread, cooperative_grid, tennis")


__all__ = ["SimpleSpreadEnv", "CooperativeGridEnv", "make_env"]
