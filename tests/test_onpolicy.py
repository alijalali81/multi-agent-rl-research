import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs import SimpleSpreadEnv  # noqa: E402
from marl import HAPPO, HAPPOConfig, IPPO, IPPOConfig, MAPPO, PPOConfig  # noqa: E402
from marl.buffers import RolloutBuffer  # noqa: E402


def _params(module):
    return [p.detach().clone() for p in module.parameters()]


def _collect(agent, env, steps, seed=0):
    obs, state = env.reset(seed=seed)
    for _ in range(steps):
        actions, log_probs, values = agent.select_actions(obs, state)
        next_obs, next_state, rewards, dones, _ = env.step(actions)
        agent.store_transition(obs, state, actions, log_probs, rewards, dones, values)
        obs, state = next_obs, next_state
    return obs, state


class TestRolloutBufferGAE(unittest.TestCase):
    def test_per_agent_done_masking(self):
        buf = RolloutBuffer(rollout_steps=2, num_agents=2, obs_dim=1, action_dim=1, state_dim=2)
        # Agent 0 continues, agent 1 terminates at t=0.
        buf.add(np.zeros((2, 1)), np.zeros(2), np.zeros((2, 1)), np.zeros(2), np.array([1.0, 1.0]), np.array([0.0, 1.0]), np.zeros(2))
        buf.add(np.zeros((2, 1)), np.zeros(2), np.zeros((2, 1)), np.zeros(2), np.array([1.0, 1.0]), np.array([1.0, 0.0]), np.zeros(2))
        buf.compute_gae(last_values=np.array([0.0, 0.0]), gamma=0.9, gae_lambda=1.0)
        # Agent 0: t=1 delta=1.0 -> adv=1.0; t=0 delta=1.0 -> adv=1.0 + 0.9*1.0 = 1.9
        # Agent 1: t=0 done -> adv = 1.0 only (no bootstrap from t=1)
        np.testing.assert_allclose(buf.advantages[:, 0], [1.9, 1.0], rtol=1e-5)
        np.testing.assert_allclose(buf.advantages[:, 1], [1.0, 1.0], rtol=1e-5)


class TestMAPPO(unittest.TestCase):
    def setUp(self):
        self.env = SimpleSpreadEnv(num_agents=3, max_steps=25, seed=0)
        self.base = dict(
            num_agents=3,
            obs_dim=self.env.obs_dim,
            action_dim=self.env.action_dim,
            state_dim=self.env.state_dim,
            hidden=(16, 16),
            rollout_steps=24,
            minibatch_size=12,
            ppo_epochs=2,
            seed=0,
        )

    def test_centralised_vs_local_critic_inputs(self):
        mappo = MAPPO(PPOConfig(**self.base))
        ippo = IPPO(IPPOConfig(**self.base))
        # MAPPO critic: global state + one-hot agent id.
        self.assertEqual(mappo.critic.net[0].in_features, self.env.state_dim + 3)
        self.assertIsNotNone(mappo.actor)
        # IPPO: local observations, separate actor per agent, no agent id in critic.
        self.assertEqual(ippo.critic.net[0].in_features, self.env.obs_dim)
        self.assertIsNone(ippo.actor)
        self.assertEqual(len(ippo.actors), 3)

    def test_select_actions_and_update(self):
        agent = MAPPO(PPOConfig(**self.base))
        obs, state = self.env.reset(seed=0)
        actions, log_probs, values = agent.select_actions(obs, state)
        self.assertEqual(actions.shape, (3, 2))
        self.assertEqual(log_probs.shape, (3,))
        self.assertEqual(values.shape, (3,))
        self.assertTrue(np.all(np.abs(actions) <= 1.0))
        det_actions, _, _ = agent.select_actions(obs, state, deterministic=True)
        self.assertTrue(np.all(np.abs(det_actions) <= 1.0))

        obs, state = _collect(agent, self.env, 24, seed=1)
        self.assertTrue(agent.buffer_full)
        actor_before = _params(agent.actor)
        critic_before = _params(agent.critic)
        metrics = agent.update(last_obs=obs, last_state=state)
        for key in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"):
            self.assertIn(key, metrics)
            self.assertTrue(np.isfinite(metrics[key]), key)
        for before, after in zip(actor_before, _params(agent.actor)):
            self.assertFalse(torch.allclose(before, after))
        for before, after in zip(critic_before, _params(agent.critic)):
            self.assertFalse(torch.allclose(before, after))
        self.assertEqual(len(agent.buffer), 0)

    def test_update_without_buffer_returns_empty(self):
        agent = MAPPO(PPOConfig(**self.base))
        self.assertEqual(agent.update(), {})

    def test_ippo_and_unshared_mappo_variants(self):
        ippo = IPPO(IPPOConfig(**self.base))
        actor_before = _params(ippo.actors[0])
        critic_before = _params(ippo.critic)
        obs, state = _collect(ippo, self.env, 24, seed=2)
        metrics = ippo.update(last_obs=obs, last_state=state)
        self.assertTrue(np.isfinite(metrics["policy_loss"]))
        for before, after in zip(actor_before, _params(ippo.actors[0])):
            self.assertFalse(torch.allclose(before, after))
        for before, after in zip(critic_before, _params(ippo.critic)):
            self.assertFalse(torch.allclose(before, after))

        cfg = PPOConfig(**self.base, share_actor=False, actor_id=True, critic_centralized=True, critic_id=True, value_clip=True)
        mappo_unshared = MAPPO(cfg)
        self.assertEqual(mappo_unshared.actors[0].net[0].in_features, self.env.obs_dim + 3)
        actor_params_before = [_params(a) for a in mappo_unshared.actors]
        obs, state = _collect(mappo_unshared, self.env, 24, seed=3)
        metrics = mappo_unshared.update(last_obs=obs, last_state=state)
        self.assertTrue(np.isfinite(metrics["value_loss"]))
        for params_before, actor in zip(actor_params_before, mappo_unshared.actors):
            for before, after in zip(params_before, _params(actor)):
                self.assertFalse(torch.allclose(before, after))

    def test_save_load_roundtrip(self):
        agent = MAPPO(PPOConfig(**self.base))
        obs, state = _collect(agent, self.env, 24, seed=4)
        agent.update(last_obs=obs, last_state=state)
        obs, state = self.env.reset(seed=5)
        before, _, _ = agent.select_actions(obs, state, deterministic=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "mappo.pt")
            agent.save(path)
            restored = MAPPO(PPOConfig(**self.base))
            restored.load(path)
        after, _, _ = restored.select_actions(obs, state, deterministic=True)
        np.testing.assert_allclose(before, after, atol=1e-6)


class TestHAPPO(unittest.TestCase):
    def test_sequential_update_and_shapes(self):
        env = SimpleSpreadEnv(num_agents=3, max_steps=25, seed=0)
        cfg = HAPPOConfig(
            num_agents=3,
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            state_dim=env.state_dim,
            hidden=(16, 16),
            rollout_steps=24,
            minibatch_size=12,
            ppo_epochs=2,
            seed=0,
        )
        agent = HAPPO(cfg)
        # Each agent owns a distinct actor (no parameter sharing).
        self.assertEqual(len(agent.actors), 3)
        self.assertIsNot(agent.actors[0], agent.actors[1])
        actor_params_before = [_params(a) for a in agent.actors]
        critic_before = _params(agent.critic)

        obs, state = _collect(agent, env, 24, seed=0)
        self.assertTrue(agent.buffer_full)
        metrics = agent.update(last_obs=obs, last_state=state)
        for key in ("critic_loss", "policy_loss", "entropy", "approx_kl", "clip_fraction"):
            self.assertIn(key, metrics)
            self.assertTrue(np.isfinite(metrics[key]), key)
        for params_before, actor in zip(actor_params_before, agent.actors):
            changed = any(not torch.allclose(b, a) for b, a in zip(params_before, _params(actor)))
            self.assertTrue(changed)
        critic_changed = any(not torch.allclose(b, a) for b, a in zip(critic_before, _params(agent.critic)))
        self.assertTrue(critic_changed)
        self.assertEqual(len(agent.buffer), 0)

    def test_update_order_is_seeded_and_valid(self):
        env = SimpleSpreadEnv(num_agents=2, max_steps=5, seed=0)
        cfg = HAPPOConfig(
            num_agents=2,
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            state_dim=env.state_dim,
            hidden=(8, 8),
            rollout_steps=4,
            minibatch_size=2,
            ppo_epochs=1,
            seed=1,
        )
        agent = HAPPO(cfg)
        obs, state = _collect(agent, env, 4, seed=0)
        metrics = agent.update(last_obs=obs, last_state=state)
        self.assertIn(metrics["update_order"], (0.0, 1.0))

    def test_save_load_roundtrip(self):
        env = SimpleSpreadEnv(num_agents=2, max_steps=25, seed=0)
        cfg = HAPPOConfig(
            num_agents=2,
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            state_dim=env.state_dim,
            hidden=(8, 8),
            rollout_steps=24,
            minibatch_size=12,
            ppo_epochs=2,
            seed=0,
        )
        agent = HAPPO(cfg)
        obs, state = _collect(agent, env, 24, seed=1)
        agent.update(last_obs=obs, last_state=state)
        obs, state = env.reset(seed=2)
        before, _, _ = agent.select_actions(obs, state, deterministic=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "happo.pt")
            agent.save(path)
            restored = HAPPO(cfg)
            restored.load(path)
        after, _, _ = restored.select_actions(obs, state, deterministic=True)
        np.testing.assert_allclose(before, after, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
