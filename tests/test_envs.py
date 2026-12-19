import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs import CooperativeGridEnv, SimpleSpreadEnv, make_env  # noqa: E402


class TestSimpleSpreadEnv(unittest.TestCase):
    def test_shapes_and_contract(self):
        env = SimpleSpreadEnv(num_agents=3, max_steps=5, seed=0)
        obs, state = env.reset(seed=0)
        self.assertEqual(obs.shape, (3, env.obs_dim))
        self.assertEqual(state.shape, (env.state_dim,))
        self.assertEqual(env.obs_dim, 18)
        self.assertEqual(env.state_dim, 54)
        self.assertEqual(env.action_dim, 2)

        for step in range(5):
            next_obs, next_state, rewards, dones, info = env.step(np.zeros((3, 2)))
            self.assertEqual(next_obs.shape, (3, env.obs_dim))
            self.assertEqual(next_state.shape, (env.state_dim,))
            self.assertEqual(rewards.shape, (3,))
            self.assertEqual(dones.shape, (3,))
            self.assertEqual(dones.dtype, bool)
            if step < 4:
                self.assertFalse(np.any(dones))
            else:
                self.assertTrue(np.all(dones))
            self.assertIn("mean_min_distance", info)
        # State is the concatenation of local observations.
        np.testing.assert_allclose(next_state, next_obs.reshape(-1), atol=1e-6)

    def test_deterministic_reset_and_shared_reward(self):
        env = SimpleSpreadEnv(num_agents=2, seed=1)
        obs1, state1 = env.reset(seed=7)
        obs2, state2 = env.reset(seed=7)
        np.testing.assert_allclose(obs1, obs2)
        np.testing.assert_allclose(state1, state2)
        # Cooperative team reward is shared by all agents.
        _, _, rewards, _, _ = env.step(np.ones((2, 2)) * 0.1)
        self.assertAlmostEqual(float(rewards[0]), float(rewards[1]))

    def test_actions_are_clipped(self):
        env = SimpleSpreadEnv(num_agents=2, max_steps=5, seed=0)
        env.reset(seed=0)
        # Huge actions should not produce NaNs or leave the world box.
        _, _, rewards, _, _ = env.step(np.full((2, 2), 100.0))
        self.assertTrue(np.all(np.isfinite(rewards)))
        self.assertTrue(np.all(np.abs(env.pos) <= env.world_size + 1e-8))

    def test_factory(self):
        env = make_env("simple_spread", num_agents=2)
        self.assertIsInstance(env, SimpleSpreadEnv)
        with self.assertRaises(ValueError):
            make_env("does_not_exist")


class TestCooperativeGridEnv(unittest.TestCase):
    def test_shapes_and_progress(self):
        env = CooperativeGridEnv(grid_size=4, num_agents=2, num_targets=2, max_steps=10, seed=0)
        obs, state = env.reset(seed=0)
        self.assertEqual(obs.shape, (2, env.obs_dim))
        self.assertEqual(state.shape, (env.state_dim,))
        self.assertEqual(env.n_actions, 5)
        self.assertEqual(env.covered.sum(), 0)

        # Agents and targets start on disjoint cells.
        agent_cells = {tuple(p) for p in env.agent_pos}
        target_cells = {tuple(p) for p in env.target_pos}
        self.assertTrue(agent_cells.isdisjoint(target_cells))

        _, _, rewards, dones, info = env.step(np.zeros(2, dtype=np.int64))
        self.assertTrue(np.all(np.isfinite(rewards)))
        self.assertEqual(info["newly_covered"], 0)
        self.assertFalse(np.any(dones))

    def test_target_visited_gives_positive_reward(self):
        env = CooperativeGridEnv(grid_size=3, num_agents=1, num_targets=1, max_steps=10, seed=0)
        obs, state = env.reset(seed=0)
        # Place target adjacent to the agent and step towards it.
        row, col = env.agent_pos[0]
        target_row = min(row + 1, env.grid_size - 1)
        if target_row == row:
            target_row = max(row - 1, 0)
            action = 1  # up (-1 row)
        else:
            action = 2  # down (+1 row)
        env.target_pos[0] = (target_row, col)
        _, _, rewards, dones, info = env.step(np.array([action]))
        self.assertEqual(info["newly_covered"], 1)
        self.assertTrue(info["all_covered"])
        self.assertGreater(float(rewards[0]), 0.0)
        self.assertTrue(bool(dones[0]))
        self.assertTrue(np.all(env.covered))


if __name__ == "__main__":
    unittest.main()
