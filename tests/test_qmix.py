import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs import CooperativeGridEnv  # noqa: E402
from marl import QMIX, QMIXConfig  # noqa: E402
from marl.qmix import QMixer  # noqa: E402


def _cfg(**overrides):
    cfg = QMIXConfig(
        num_agents=2,
        obs_dim=8,
        state_dim=12,
        n_actions=5,
        hidden=(16, 16),
        mixing_embed_dim=8,
        batch_size=8,
        warmup_steps=8,
        target_update_interval=2,
        seed=0,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


class TestQMixer(unittest.TestCase):
    def test_monotonicity_in_each_agent_q(self):
        torch.manual_seed(0)
        mixer = QMixer(state_dim=6, num_agents=3, mixing_embed_dim=8)
        states = torch.randn(16, 6)
        qs = torch.randn(16, 3)
        base = mixer(qs, states)
        for agent_idx in range(3):
            qs_increased = qs.clone()
            qs_increased[:, agent_idx] += 1.5
            increased = mixer(qs_increased, states)
            # Non-negative mixing weights guarantee Q_tot is non-decreasing in Q_i.
            self.assertTrue(bool(torch.all(increased >= base - 1e-6)))
            qs_decreased = qs.clone()
            qs_decreased[:, agent_idx] -= 1.5
            decreased = mixer(qs_decreased, states)
            self.assertTrue(bool(torch.all(decreased <= base + 1e-6)))


class TestQMIX(unittest.TestCase):
    def test_act_and_epsilon_schedule(self):
        agent = QMIX(_cfg())
        obs = np.random.default_rng(0).normal(size=(2, 8)).astype(np.float32)
        greedy = agent.act(obs, epsilon=0.0)
        self.assertEqual(greedy.shape, (2,))
        self.assertTrue(np.all((greedy >= 0) & (greedy < 5)))
        # epsilon=1 always explores randomly (over many draws not all identical).
        rng_actions = np.array([agent.act(obs, epsilon=1.0) for _ in range(30)])
        self.assertGreater(len({tuple(a) for a in rng_actions}), 1)
        self.assertAlmostEqual(agent.epsilon_by_step(0), 1.0)
        self.assertAlmostEqual(agent.epsilon_by_step(agent.cfg.epsilon_decay_steps), agent.cfg.epsilon_end)

    def test_update_and_target_sync(self):
        env = CooperativeGridEnv(grid_size=4, num_agents=2, num_targets=2, max_steps=10, seed=0)
        agent = QMIX(_cfg(obs_dim=env.obs_dim, state_dim=env.state_dim))
        obs, state = env.reset(seed=0)
        for _ in range(8):
            actions = agent.act(obs, epsilon=0.2)
            next_obs, next_state, rewards, dones, _ = env.step(actions)
            agent.store(obs, state, actions, rewards[0], next_obs, next_state, bool(dones[0]))
            obs, state = next_obs, next_state

        online_before = [p.detach().clone() for p in agent.online_net.parameters()]
        target_before = [p.detach().clone() for p in agent.target_net.parameters()]
        metrics = agent.update()
        self.assertIsNotNone(metrics)
        self.assertTrue(np.isfinite(metrics["td_loss"]))
        self.assertTrue(np.isfinite(metrics["q_mean"]))
        self.assertEqual(agent.train_steps, 1)
        online_changed = any(not torch.allclose(b, a) for b, a in zip(online_before, [p.detach() for p in agent.online_net.parameters()]))
        self.assertTrue(online_changed)

        # target_update_interval=2: no sync after step 1, sync after step 2.
        for b, a in zip(target_before, agent.target_net.parameters()):
            self.assertTrue(torch.allclose(b, a))
        agent.update()
        self.assertEqual(agent.train_steps, 2)
        for online_p, target_p in zip(agent.online_net.parameters(), agent.target_net.parameters()):
            self.assertTrue(torch.allclose(online_p, target_p))

    def test_double_q_and_save_load(self):
        env = CooperativeGridEnv(grid_size=4, num_agents=2, num_targets=2, max_steps=10, seed=1)
        cfg = _cfg(obs_dim=env.obs_dim, state_dim=env.state_dim, double_q=True, batch_size=8)
        agent = QMIX(cfg)
        obs, state = env.reset(seed=1)
        for _ in range(8):
            actions = agent.act(obs, epsilon=0.1)
            next_obs, next_state, rewards, dones, _ = env.step(actions)
            agent.store(obs, state, actions, rewards[0], next_obs, next_state, bool(dones[0]))
            obs, state = next_obs, next_state
        agent.update()
        obs_test = np.random.default_rng(2).normal(size=(2, env.obs_dim)).astype(np.float32)
        before = agent.act(obs_test, epsilon=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "qmix.pt")
            agent.save(path)
            restored = QMIX(cfg)
            restored.load(path)
        after = restored.act(obs_test, epsilon=0.0)
        np.testing.assert_array_equal(before, after)
        self.assertEqual(restored.train_steps, 1)


if __name__ == "__main__":
    unittest.main()
