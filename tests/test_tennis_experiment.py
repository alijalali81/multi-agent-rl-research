import random
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.tennis_experiment import (  # noqa: E402
    OriginalMADDPG,
    OriginalReplayBuffer,
    rolling_mean,
    solve_episode,
)


class TestTennisExperimentHelpers(unittest.TestCase):
    def test_solve_episode(self):
        self.assertIsNone(solve_episode([0.0] * 100))
        self.assertEqual(solve_episode([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]), 6)
        self.assertEqual(solve_episode([0.0, 0.0, 1.0, 1.0], window=2, threshold=0.5), 3)
        self.assertEqual(solve_episode([0.5]), 1)

    def test_rolling_mean(self):
        np.testing.assert_allclose(rolling_mean([1.0, 2.0, 3.0], window=2), [1.0, 1.5, 2.5])
        np.testing.assert_allclose(rolling_mean([], window=2), [])

    def test_original_actor_and_noise_shapes(self):
        torch.manual_seed(0)
        random.seed(0)
        agent = OriginalMADDPG(num_agents=2, state_size=24, action_size=2, random_seed=0)
        obs = np.zeros((2, 24), dtype=np.float32)
        actions = agent.act(obs, add_noise=True)
        self.assertEqual(actions.shape, (2, 1, 2))
        self.assertTrue(np.all(np.abs(actions) <= 1.0))
        # Deterministic action has no exploration noise.
        det = agent.act(obs, add_noise=False)
        self.assertEqual(det.shape, (2, 1, 2))
        self.assertTrue(np.all(np.isfinite(det)))

    def test_original_replay_buffer_column_shapes(self):
        torch.manual_seed(0)
        random.seed(0)
        buf = OriginalReplayBuffer(action_size=2, buffer_size=10, batch_size=3, seed=0)
        for i in range(5):
            buf.add(
                np.zeros(24, dtype=np.float32),
                np.zeros((1, 2), dtype=np.float32),
                0.1,
                np.zeros(24, dtype=np.float32),
                False,
            )
        states, actions, rewards, next_states, dones = buf.sample()
        self.assertEqual(tuple(states.shape), (3, 24))
        self.assertEqual(tuple(actions.shape), (3, 2))
        self.assertEqual(tuple(rewards.shape), (3, 1))
        self.assertEqual(tuple(next_states.shape), (3, 24))
        self.assertEqual(tuple(dones.shape), (3, 1))


if __name__ == "__main__":
    unittest.main()
