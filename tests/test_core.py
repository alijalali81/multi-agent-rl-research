import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from marl.buffers import DiscreteReplayBuffer, MultiAgentReplayBuffer, RolloutBuffer  # noqa: E402
from marl.noise import GaussianNoise, GaussianOUNoise  # noqa: E402


class TestNoise(unittest.TestCase):
    def test_ou_noise_is_zero_mean(self):
        # The original notebook used random.random(), which biases noise positive.
        # A correct Gaussian OU process must have (near) zero sample mean.
        samples = []
        for seed in range(50):
            noise = GaussianOUNoise(size=1, seed=seed, mu=0.0, theta=0.15, sigma=0.2)
            for _ in range(200):
                samples.append(noise.sample()[0])
        mean = float(np.mean(samples))
        self.assertLess(abs(mean), 0.03, f"OU noise mean is biased: {mean}")

    def test_ou_noise_reset_and_finite(self):
        noise = GaussianOUNoise(size=4, seed=0)
        for _ in range(10):
            sample = noise.sample()
        self.assertEqual(sample.shape, (4,))
        self.assertTrue(np.all(np.isfinite(sample)))
        noise.reset()
        np.testing.assert_allclose(noise.state, np.zeros(4))

    def test_gaussian_noise_std(self):
        noise = GaussianNoise(size=1, seed=3, sigma=0.5)
        samples = np.array([noise.sample()[0] for _ in range(5000)])
        self.assertAlmostEqual(float(samples.std()), 0.5, delta=0.05)
        self.assertLess(abs(float(samples.mean())), 0.05)


class TestReplayBuffer(unittest.TestCase):
    def test_add_sample_wraparound(self):
        buf = MultiAgentReplayBuffer(
            capacity=3, num_agents=2, obs_dim=4, action_dim=2, seed=0
        )
        for i in range(5):
            obs = np.full((2, 4), i, dtype=np.float32)
            state = np.full(8, i, dtype=np.float32)
            actions = np.full((2, 2), i, dtype=np.float32)
            rewards = np.array([i, i + 0.5], dtype=np.float32)
            buf.add(obs, state, actions, rewards, obs + 1, state + 1, [False, False])
        self.assertEqual(len(buf), 3)
        # Wraparound keeps the most recent three transitions (i = 2, 3, 4).
        stored = sorted(set(buf.obs[:, 0, 0].tolist()))
        self.assertEqual(stored, [2.0, 3.0, 4.0])
        batch = buf.sample(3, device="cpu")
        self.assertEqual(tuple(batch["obs"].shape), (3, 2, 4))
        self.assertEqual(tuple(batch["state"].shape), (3, 8))
        self.assertEqual(tuple(batch["actions"].shape), (3, 2, 2))
        self.assertEqual(tuple(batch["rewards"].shape), (3, 2))
        self.assertEqual(tuple(batch["dones"].shape), (3, 2))

    def test_state_defaults_to_flattened_obs(self):
        buf = MultiAgentReplayBuffer(capacity=4, num_agents=2, obs_dim=3, action_dim=1, seed=0)
        obs = np.arange(6, dtype=np.float32).reshape(2, 3)
        buf.add(obs, None, np.zeros((2, 1)), np.zeros(2), obs, None, 0.0)
        np.testing.assert_allclose(buf.state[0], obs.reshape(-1))
        np.testing.assert_allclose(buf.dones[0], [0.0, 0.0])

    def test_sample_too_small_raises(self):
        buf = MultiAgentReplayBuffer(capacity=4, num_agents=1, obs_dim=2, action_dim=1)
        with self.assertRaises(ValueError):
            buf.sample(1)


class TestRolloutBuffer(unittest.TestCase):
    def test_gae_hand_computed(self):
        buf = RolloutBuffer(rollout_steps=2, num_agents=1, obs_dim=2, action_dim=1, state_dim=2)
        for t, (r, d) in enumerate([(1.0, 0.0), (1.0, 1.0)]):
            buf.add(
                obs=np.zeros((1, 2)),
                state=np.zeros(2),
                actions=np.zeros((1, 1)),
                log_probs=np.zeros(1),
                rewards=np.array([r]),
                dones=np.array([d]),
                values=np.array([0.5]),
            )
        buf.compute_gae(last_values=np.array([0.0]), gamma=0.9, gae_lambda=1.0)
        # t=1: delta = 1 + 0 - 0.5 = 0.5 ; return = 1.0
        # t=0: delta = 1 + 0.9*0.5 - 0.5 = 0.95 ; adv = 0.95 + 0.9*0.5 = 1.4 ; return = 1.9
        np.testing.assert_allclose(buf.advantages[:, 0], [1.4, 0.5], rtol=1e-5)
        np.testing.assert_allclose(buf.returns[:, 0], [1.9, 1.0], rtol=1e-5)

    def test_flatten_shapes_and_agent_ids(self):
        buf = RolloutBuffer(rollout_steps=3, num_agents=2, obs_dim=4, action_dim=2, state_dim=8)
        for t in range(2):
            buf.add(
                obs=np.zeros((2, 4)),
                state=np.zeros(8),
                actions=np.zeros((2, 2)),
                log_probs=np.zeros(2),
                rewards=np.ones(2),
                dones=np.zeros(2),
                values=np.zeros(2),
            )
        flat = buf.flatten()
        self.assertEqual(flat["obs"].shape, (4, 4))
        self.assertEqual(flat["actions"].shape, (4, 2))
        self.assertEqual(flat["state"].shape, (4, 8))
        self.assertEqual(flat["agent_ids"].tolist(), [0, 1, 0, 1])
        buf.reset()
        self.assertEqual(len(buf), 0)

    def test_full_buffer_raises(self):
        buf = RolloutBuffer(rollout_steps=1, num_agents=1, obs_dim=1, action_dim=1, state_dim=1)
        buf.add(np.zeros((1, 1)), np.zeros(1), np.zeros((1, 1)), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1))
        with self.assertRaises(RuntimeError):
            buf.add(np.zeros((1, 1)), np.zeros(1), np.zeros((1, 1)), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1))


class TestDiscreteReplayBuffer(unittest.TestCase):
    def test_sample_shapes(self):
        buf = DiscreteReplayBuffer(capacity=2, num_agents=2, obs_dim=3, state_dim=5, seed=0)
        for i in range(4):
            buf.add(
                np.full((2, 3), i, dtype=np.float32),
                np.full(5, i, dtype=np.float32),
                np.array([0, 1]),
                float(i),
                np.full((2, 3), i + 1, dtype=np.float32),
                np.full(5, i + 1, dtype=np.float32),
                False,
            )
        self.assertEqual(len(buf), 2)
        batch = buf.sample(2)
        self.assertEqual(tuple(batch["obs"].shape), (2, 2, 3))
        self.assertEqual(tuple(batch["actions"].shape), (2, 2))
        self.assertEqual(batch["actions"].dtype, torch.int64)
        self.assertEqual(tuple(batch["rewards"].shape), (2,))


if __name__ == "__main__":
    unittest.main()
