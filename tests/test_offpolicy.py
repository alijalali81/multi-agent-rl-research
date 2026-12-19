import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from marl import MATD3, MADDPG, MATD3Config, OffPolicyConfig  # noqa: E402
from marl.networks import DeterministicActor, TwinQNetwork  # noqa: E402


def _make_batch(num_agents=2, obs_dim=5, action_dim=2, state_dim=10, batch_size=8, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "obs": torch.as_tensor(rng.normal(size=(batch_size, num_agents, obs_dim)), dtype=torch.float32),
        "state": torch.as_tensor(rng.normal(size=(batch_size, state_dim)), dtype=torch.float32),
        "actions": torch.as_tensor(rng.uniform(-1, 1, size=(batch_size, num_agents, action_dim)), dtype=torch.float32),
        "rewards": torch.as_tensor(rng.normal(size=(batch_size, num_agents)), dtype=torch.float32),
        "next_obs": torch.as_tensor(rng.normal(size=(batch_size, num_agents, obs_dim)), dtype=torch.float32),
        "next_state": torch.as_tensor(rng.normal(size=(batch_size, state_dim)), dtype=torch.float32),
        "dones": torch.zeros((batch_size, num_agents)),
    }


def _params(module):
    return [p.detach().clone() for p in module.parameters()]


class TestMADDPG(unittest.TestCase):
    def setUp(self):
        self.cfg = OffPolicyConfig(
            num_agents=2,
            obs_dim=5,
            action_dim=2,
            state_dim=10,
            hidden=(16, 16),
            batch_size=8,
            warmup_steps=8,
            buffer_size=100,
            seed=0,
        )

    def test_centralised_critic_input_dimensions(self):
        agent = MADDPG(self.cfg)
        critic = agent.agents[0].critic_local
        in_features = critic.net[0].in_features
        # Critic sees global state (state_dim) + all agents' actions.
        self.assertEqual(in_features, self.cfg.state_dim + self.cfg.num_agents * self.cfg.action_dim)

    def test_act_shapes_and_clipping(self):
        agent = MADDPG(self.cfg)
        obs = np.random.default_rng(0).normal(size=(2, 5)).astype(np.float32)
        actions_clean = agent.act(obs, add_noise=False)
        actions_noisy = agent.act(obs, add_noise=True)
        self.assertEqual(actions_clean.shape, (2, 2))
        self.assertTrue(np.all(np.abs(actions_clean) <= 1.0))
        self.assertTrue(np.all(np.abs(actions_noisy) <= 1.0))

    def test_update_updates_critics_actors_and_targets(self):
        agent = MADDPG(self.cfg)
        batch = _make_batch()
        actor0_before = _params(agent.agents[0].actor_local)
        critic0_before = _params(agent.agents[0].critic_local)
        target0_before = _params(agent.agents[0].critic_target)

        metrics = agent.update(batch)
        self.assertIsNotNone(metrics)
        self.assertTrue(np.isfinite(metrics["critic_loss"]))
        self.assertTrue(np.isfinite(metrics["actor_loss"]))
        self.assertTrue(np.isfinite(metrics["q_mean"]))
        for before, after in zip(actor0_before, _params(agent.agents[0].actor_local)):
            self.assertFalse(torch.allclose(before, after))
        for before, after in zip(critic0_before, _params(agent.agents[0].critic_local)):
            self.assertFalse(torch.allclose(before, after))
        # Soft target update should have moved targets, but by a small tau amount.
        for before, after in zip(target0_before, _params(agent.agents[0].critic_target)):
            self.assertFalse(torch.allclose(before, after))

    def test_store_and_maybe_update(self):
        agent = MADDPG(self.cfg)
        rng = np.random.default_rng(1)
        metrics = None
        for _ in range(self.cfg.warmup_steps):
            obs = rng.normal(size=(2, 5)).astype(np.float32)
            state = rng.normal(size=10).astype(np.float32)
            actions = agent.act(obs, add_noise=False)
            agent.store(obs, state, actions, np.array([0.1, 0.1]), obs, state, np.zeros(2, dtype=bool))
        metrics = agent.maybe_update()
        self.assertIsNotNone(metrics)
        self.assertEqual(len(agent.memory), self.cfg.warmup_steps)

    def test_save_load_roundtrip(self):
        agent = MADDPG(self.cfg)
        agent.update(_make_batch())
        obs = np.random.default_rng(2).normal(size=(2, 5)).astype(np.float32)
        before = agent.act(obs, add_noise=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "maddpg.pt")
            agent.save(path)
            restored = MADDPG(self.cfg)
            restored.load(path)
        after = restored.act(obs, add_noise=False)
        np.testing.assert_allclose(before, after, atol=1e-6)
        self.assertEqual(restored._step_count, 1)


class TestMATD3(unittest.TestCase):
    def _cfg(self, **overrides):
        cfg = MATD3Config(
            num_agents=2,
            obs_dim=5,
            action_dim=2,
            state_dim=10,
            hidden=(16, 16),
            batch_size=8,
            warmup_steps=8,
            buffer_size=100,
            seed=0,
        )
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg

    def test_defaults_and_twin_critics(self):
        agent = MATD3(self._cfg())
        self.assertTrue(agent.cfg.use_twin_critics)
        self.assertEqual(agent.cfg.policy_delay, 2)
        self.assertGreater(agent.cfg.target_noise, 0.0)
        critic = agent.agents[0].critic_local
        self.assertIsInstance(critic, TwinQNetwork)
        batch = _make_batch()
        with torch.no_grad():
            q1, q2 = critic(batch["state"], batch["actions"].reshape(8, -1))
        self.assertEqual(tuple(q1.shape), (8,))
        self.assertEqual(tuple(q2.shape), (8,))

    def test_delayed_actor_and_target_updates(self):
        agent = MATD3(self._cfg())
        batch = _make_batch()
        actor_before = _params(agent.agents[0].actor_local)
        target_actor_before = _params(agent.agents[0].actor_target)

        # Step 0: critic updates, actor update is skipped (delay=2).
        metrics0 = agent.update(batch)
        self.assertIsNotNone(metrics0)
        self.assertTrue(np.isnan(metrics0["actor_loss"]))
        for before, after in zip(actor_before, _params(agent.agents[0].actor_local)):
            self.assertTrue(torch.allclose(before, after))
        for before, after in zip(target_actor_before, _params(agent.agents[0].actor_target)):
            self.assertTrue(torch.allclose(before, after))

        # Step 1: actor and targets update.
        metrics1 = agent.update(batch)
        self.assertTrue(np.isfinite(metrics1["actor_loss"]))
        for before, after in zip(actor_before, _params(agent.agents[0].actor_local)):
            self.assertFalse(torch.allclose(before, after))
        for before, after in zip(target_actor_before, _params(agent.agents[0].actor_target)):
            self.assertFalse(torch.allclose(before, after))

    def test_requires_twin_critics(self):
        with self.assertRaises(ValueError):
            MATD3(self._cfg(use_twin_critics=False))

    def test_deterministic_actor_output_range(self):
        actor = DeterministicActor(4, 2, (8, 8))
        out = actor(torch.randn(5, 4))
        self.assertTrue(torch.all(out >= -1.0) and torch.all(out <= 1.0))


if __name__ == "__main__":
    unittest.main()
