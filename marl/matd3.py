"""Multi-Agent Twin Delayed Deep Deterministic Policy Gradient (MATD3).

MATD3 extends MADDPG with:
  * twin centralised critics (clipped double-Q targets);
  * delayed actor and target updates (``policy_delay``);
  * target policy smoothing noise on the next joint action.

Reference: Ackermann et al., "Reducing Overestimation Bias in Multi-Agent
Domains Using Double Centralized Critics", NeurIPS 2019 Deep RL Workshop
(arXiv:1910.01465).
"""

from __future__ import annotations

from dataclasses import dataclass

from .maddpg import MADDPG, OffPolicyConfig


@dataclass
class MATD3Config(OffPolicyConfig):
    policy_delay: int = 2
    target_noise: float = 0.2
    target_noise_clip: float = 0.5
    use_twin_critics: bool = True


class MATD3(MADDPG):
    """MADDPG with TD3 stabilisation tricks and double centralised critics."""

    def __init__(self, config: MATD3Config) -> None:
        if not config.use_twin_critics:
            raise ValueError("MATD3 requires use_twin_critics=True")
        super().__init__(config)
