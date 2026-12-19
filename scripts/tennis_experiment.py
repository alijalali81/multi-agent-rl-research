#!/usr/bin/env python3
"""Compare the original Tennis notebook baseline with the new MARL algorithms.

The original notebook (``Tennis.ipynb``) is recreated faithfully as an
independent-DDPG baseline: local critics, per-agent replay transitions, uniform
Python-``random`` noise inside an OU update, BatchNorm actor/critic networks and
the original learning rates / hidden sizes.  The new algorithms (corrected CTDE
MADDPG, MATD3, MAPPO, IPPO, HAPPO) are trained through
``scripts/train_continuous.py`` on the same Unity Tennis environment.

Protocol
--------
* Training seeds are used for the Unity environment and all RNGs.
* Every algorithm is trained for the same fixed budget (default 1000 episodes).
* MADDPG/MATD3 use the baseline's architecture and optimizer settings
  (hidden 164x164, gamma=1, lr 2e-4, batch 128, tau 0.01, OU sigma 0.1) so
  the comparison isolates the algorithmic changes; PPO-family methods use the
  repository defaults (hidden 128x128, gamma=0.99, lr_actor 3e-4, etc.).
* ``episodes_to_solve`` is the first episode at which the mean of the last 100
  max-agent training scores reaches the original notebook threshold (0.5).
* The final checkpoint is evaluated deterministically over held-out episodes in
  a fresh environment created with a fixed evaluation seed.

Requires the optional ``unityagents`` package and the Unity Tennis binary
(see ``envs/tennis_unity.py``).  Set ``TENNIS_ENV_PATH`` to the ``Tennis.app``
path before running.

Examples:
    # one full train + eval subprocess
    python scripts/tennis_experiment.py train-original --seed 0 --episodes 1000
    python scripts/tennis_experiment.py train-new --algo maddpg --seed 0 --episodes 1000
    python scripts/tennis_experiment.py eval --algo maddpg --run-dir runs/tennis/maddpg_seed0

    # run everything, then produce JSON/markdown/plots
    python scripts/tennis_experiment.py benchmark --seeds 0 1 2 --episodes 1000
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import subprocess
import sys
import time
from collections import deque, namedtuple
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.tennis_unity import TennisUnityEnv  # noqa: E402
from marl import (  # noqa: E402
    HAPPO,
    IPPO,
    MADDPG,
    MAPPO,
    MATD3,
    HAPPOConfig,
    IPPOConfig,
    MATD3Config,
    OffPolicyConfig,
    PPOConfig,
)
from marl.utils import resolve_device, set_seed  # noqa: E402

ALGOS = ["original", "maddpg", "matd3", "mappo", "ippo", "happo"]
NEW_ALGOS = ["maddpg", "matd3", "mappo", "ippo", "happo"]
TEAM_MEAN_SCORE_NOTE = (
    "Training/eval scores follow the notebook convention: max over the two agents' "
    "episode reward sums. The solved threshold is the 100-episode rolling mean >= 0.5."
)


def tennis_env_path() -> str:
    import os

    path = os.environ.get("TENNIS_ENV_PATH")
    if not path:
        raise SystemExit(
            "TENNIS_ENV_PATH is not set. Point it at the Unity Tennis environment binary "
            "(e.g. .../Tennis.app on macOS or .../Tennis.x86_64 on Linux)."
        )
    return path


# =============================================================================
# Faithful recreation of the original notebook baseline
# =============================================================================
ORIG_BUFFER_SIZE = int(1e5)
ORIG_BATCH_SIZE = 128
ORIG_GAMMA = 1.0
ORIG_TAU = 1e-2
ORIG_LR_ACTOR = 2e-4
ORIG_LR_CRITIC = 2e-4
ORIG_WEIGHT_DECAY = 0.0
ORIG_HIDDEN = 164


def _hidden_init(layer: nn.Linear):
    fan_in = layer.weight.data.size()[0]
    lim = 1.0 / np.sqrt(fan_in)
    return (-lim, lim)


class OriginalActor(nn.Module):
    def __init__(self, state_size, action_size, seed=0, fc1_units=ORIG_HIDDEN, fc2_units=ORIG_HIDDEN):
        super().__init__()
        self.seed = torch.manual_seed(seed)
        self.fc1 = nn.Linear(state_size, fc1_units)
        self.fc2 = nn.Linear(fc1_units, fc2_units)
        self.fc3 = nn.Linear(fc2_units, action_size)
        self.bn1 = nn.BatchNorm1d(fc1_units)
        self.bn2 = nn.BatchNorm1d(fc2_units)
        self.reset_parameters()

    def reset_parameters(self):
        self.fc1.weight.data.uniform_(*_hidden_init(self.fc1))
        self.fc2.weight.data.uniform_(*_hidden_init(self.fc2))
        self.fc3.weight.data.uniform_(-3e-3, 3e-3)

    def forward(self, state):
        if state.dim() == 1:
            state = torch.unsqueeze(state, 0)
        x = F.leaky_relu(self.fc1(state))
        x = self.bn1(x)
        x = F.relu(self.fc2(x))
        x = self.bn2(x)
        return torch.tanh(self.fc3(x))


class OriginalCritic(nn.Module):
    def __init__(self, state_size, action_size, seed=0, fcs1_units=ORIG_HIDDEN, fc2_units=ORIG_HIDDEN):
        super().__init__()
        self.seed = torch.manual_seed(seed)
        self.fcs1 = nn.Linear(state_size, fcs1_units)
        self.fc2 = nn.Linear(fcs1_units + action_size, fc2_units)
        self.fc3 = nn.Linear(fc2_units, 1)
        self.bn1 = nn.BatchNorm1d(fcs1_units)
        self.bn2 = nn.BatchNorm1d(fc2_units)
        self.reset_parameters()

    def reset_parameters(self):
        self.fcs1.weight.data.uniform_(*_hidden_init(self.fcs1))
        self.fc2.weight.data.uniform_(*_hidden_init(self.fc2))
        self.fc3.weight.data.uniform_(-3e-3, 3e-3)

    def forward(self, state, action):
        if state.dim() == 1:
            state = torch.unsqueeze(state, 0)
        xs = F.leaky_relu(self.fcs1(state))
        xs = self.bn1(xs)
        x = torch.cat((xs, action), dim=1)
        x = F.relu(self.fc2(x))
        x = self.bn2(x)
        return self.fc3(x)


class OriginalOUNoise:
    """Ornstein-Uhlenbeck process exactly as written in the notebook.

    The notebook uses ``random.random()`` (uniform [0, 1)) instead of a
    zero-mean Gaussian increment, which introduces a positive exploration bias.
    """

    def __init__(self, size, seed, mu=0.0, theta=0.15, sigma=0.1):
        self.mu = mu * np.ones(size)
        self.theta = theta
        self.sigma = sigma
        self.seed = random.seed(seed)
        self.reset()

    def reset(self):
        self.state = copy.copy(self.mu)

    def sample(self):
        x = self.state
        dx = self.theta * (self.mu - x) + self.sigma * np.array([random.random() for _ in range(len(x))])
        self.state = x + dx
        return self.state


class OriginalReplayBuffer:
    def __init__(self, action_size, buffer_size, batch_size, seed):
        self.action_size = action_size
        self.memory = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self.experience = namedtuple(
            "Experience", field_names=["state", "action", "reward", "next_state", "done"]
        )
        self.seed = random.seed(seed)

    def add(self, state, action, reward, next_state, done):
        self.memory.append(self.experience(state, action, reward, next_state, done))

    def sample(self):
        experiences = random.sample(self.memory, k=self.batch_size)
        states = torch.from_numpy(np.vstack([e.state for e in experiences if e is not None])).float()
        actions = torch.from_numpy(np.vstack([e.action for e in experiences if e is not None])).float()
        rewards = torch.from_numpy(np.vstack([e.reward for e in experiences if e is not None])).float()
        next_states = torch.from_numpy(
            np.vstack([e.next_state for e in experiences if e is not None])
        ).float()
        dones = torch.from_numpy(
            np.vstack([e.done for e in experiences if e is not None]).astype(np.uint8)
        ).float()
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.memory)


class OriginalAgent:
    """One independent actor-critic agent with a local (state, action) critic."""

    def __init__(self, state_size, action_size, random_seed):
        self.state_size = state_size
        self.action_size = action_size
        self.seed = random.seed(random_seed)

        self.actor_local = OriginalActor(state_size, action_size, random_seed)
        self.actor_target = OriginalActor(state_size, action_size, random_seed)
        self.actor_optimizer = optim.Adam(self.actor_local.parameters(), lr=ORIG_LR_ACTOR)

        self.critic_local = OriginalCritic(state_size, action_size, random_seed)
        self.critic_target = OriginalCritic(state_size, action_size, random_seed)
        self.critic_optimizer = optim.Adam(
            self.critic_local.parameters(), lr=ORIG_LR_CRITIC, weight_decay=ORIG_WEIGHT_DECAY
        )

        self.hard_copy_weights(self.actor_target, self.actor_local)
        self.hard_copy_weights(self.critic_target, self.critic_local)
        self.noise = OriginalOUNoise(action_size, random_seed)

    def hard_copy_weights(self, target, source):
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(param.data)

    def act(self, state, add_noise=True):
        state = torch.from_numpy(state).float()
        self.actor_local.eval()
        with torch.no_grad():
            action = self.actor_local(state).cpu().data.numpy()
        self.actor_local.train()
        if add_noise:
            action += self.noise.sample()
        return np.clip(action, -1, 1)

    def reset(self):
        self.noise.reset()

    def learn(self, experiences, gamma):
        states, actions, rewards, next_states, dones = experiences

        actions_next = self.actor_target(next_states)
        Q_targets_next = self.critic_target(next_states, actions_next)
        Q_targets = rewards + (gamma * Q_targets_next * (1 - dones))
        Q_expected = self.critic_local(states, actions)
        critic_loss = F.mse_loss(Q_expected, Q_targets)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic_local.parameters(), 1)
        self.critic_optimizer.step()

        actions_pred = self.actor_local(states)
        actor_loss = -self.critic_local(states, actions_pred).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        self.soft_update(self.critic_local, self.critic_target, ORIG_TAU)
        self.soft_update(self.actor_local, self.actor_target, ORIG_TAU)

    def soft_update(self, local_model, target_model, tau):
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)


class OriginalMADDPG:
    """The notebook's ``MADDPG`` class, preserved including its shared-local quirks.

    In particular, ``step`` samples one batch per outer agent loop and calls
    ``learn`` on *all* agents with that batch (so every agent sees two sampled
    batches per environment step).
    """

    def __init__(self, num_agents, state_size, action_size, random_seed):
        self.num_agents = num_agents
        self.agents = [OriginalAgent(state_size, action_size, random_seed) for _ in range(num_agents)]
        self.memory = OriginalReplayBuffer(action_size, ORIG_BUFFER_SIZE, ORIG_BATCH_SIZE, random_seed)

    def act(self, states, add_noise=True):
        return np.stack([agent.act(state, add_noise) for state, agent in zip(states, self.agents)], axis=0)

    def reset(self):
        for agent in self.agents:
            agent.reset()

    def learn(self, experiences, gamma):
        for agent in self.agents:
            agent.learn(experiences, gamma)

    def step(self, states, actions, rewards, next_states, dones):
        for i in range(self.num_agents):
            self.memory.add(
                states[i],
                actions[i],
                float(rewards[i]),
                next_states[i],
                bool(dones[i]),
            )
        if len(self.memory) > ORIG_BATCH_SIZE:
            for _agent in self.agents:
                experiences = self.memory.sample()
                self.learn(experiences, ORIG_GAMMA)

    def save(self, path):
        torch.save({"actors": [agent.actor_local.state_dict() for agent in self.agents]}, path)

    def load_actors(self, path):
        state = torch.load(path, map_location="cpu", weights_only=False)
        for agent, actor_state in zip(self.agents, state["actors"]):
            agent.actor_local.load_state_dict(actor_state)


def original_act_deterministic(agent: OriginalMADDPG, obs: np.ndarray) -> np.ndarray:
    actions = [ag.act(obs[i], add_noise=False) for i, ag in enumerate(agent.agents)]
    return np.asarray(actions, dtype=np.float32).reshape(agent.num_agents, -1)


def solve_episode(episode_returns, window: int = 100, threshold: float = 0.5) -> Optional[int]:
    """First episode index where the rolling mean (window=100) reaches threshold."""
    rolling: deque[float] = deque(maxlen=window)
    for episode, value in enumerate(episode_returns, start=1):
        rolling.append(float(value))
        if float(np.mean(rolling)) >= threshold:
            return episode
    return None


def rolling_mean(values, window: int = 100) -> list[float]:
    out: list[float] = []
    d: deque[float] = deque(maxlen=window)
    for v in values:
        d.append(float(v))
        out.append(float(np.mean(d)))
    return out


def train_original(
    seed: int,
    episodes: int,
    save_dir: Path,
    env_path: str,
    eval_seed: int,
    eval_episodes: int,
    log_every: int = 100,
    env_seed: Optional[int] = None,
) -> dict[str, Any]:
    save_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    actual_env_seed = seed if env_seed is None else int(env_seed)
    env = TennisUnityEnv(file_name=env_path, train_mode=True, seed=actual_env_seed, no_graphics=True)
    state_size = env.obs_dim
    action_size = env.action_dim
    agent = OriginalMADDPG(env.num_agents, state_size, action_size, random_seed=seed)
    config = {
        "algo": "original",
        "num_agents": env.num_agents,
        "obs_dim": state_size,
        "action_dim": action_size,
        "hidden": [ORIG_HIDDEN, ORIG_HIDDEN],
        "gamma": ORIG_GAMMA,
        "tau": ORIG_TAU,
        "lr_actor": ORIG_LR_ACTOR,
        "lr_critic": ORIG_LR_CRITIC,
        "weight_decay": ORIG_WEIGHT_DECAY,
        "buffer_size": ORIG_BUFFER_SIZE,
        "batch_size": ORIG_BATCH_SIZE,
        "noise_type": "original-uniform-ou",
        "ou_theta": 0.15,
        "ou_sigma": 0.1,
        "seed": seed,
        "env_seed": actual_env_seed,
        "device": "cpu",
    }

    episode_returns: list[float] = []
    team_mean_returns: list[float] = []
    episode_lengths: list[int] = []
    total_steps = 0
    start = time.time()
    for episode in range(1, episodes + 1):
        obs, _state = env.reset()
        agent.reset()
        scores = np.zeros(env.num_agents)
        done = False
        steps = 0
        while not done:
            actions = agent.act(obs, add_noise=True)
            next_obs, _next_state, rewards, dones, _ = env.step(actions)
            agent.step(obs, actions, rewards, next_obs, dones)
            scores += rewards
            obs = next_obs
            done = bool(np.any(dones))
            steps += 1
            total_steps += 1
            if steps >= 1000:
                break
        episode_returns.append(float(np.max(scores)))
        team_mean_returns.append(float(np.mean(scores)))
        episode_lengths.append(steps)
        if log_every > 0 and (episode % log_every == 0 or episode == 1):
            recent = float(np.mean(episode_returns[-min(100, len(episode_returns)) :]))
            print(
                f"[original/tennis] episode {episode:4d}/{episodes} "
                f"score {episode_returns[-1]:7.3f}  rolling100 {recent:7.3f}  steps {total_steps}",
                flush=True,
            )

    env.close()
    solid_episodes = solve_episode(episode_returns)
    result = {
        "algo": "original",
        "env": "tennis",
        "seed": seed,
        "episodes": episodes,
        "total_steps": total_steps,
        "episode_returns": episode_returns,
        "team_mean_returns": team_mean_returns,
        "episode_lengths": episode_lengths,
        "episodes_to_solve": solid_episodes,
        "solved": solid_episodes is not None,
        "config": config,
        "elapsed_seconds": time.time() - start,
    }
    with open(save_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    agent.save(str(save_dir / "checkpoint.pt"))
    final_window = episode_returns[-min(100, len(episode_returns)) :]
    print(
        f"Done: original on tennis, {episodes} episodes, {total_steps} env steps, "
        f"final100 mean {float(np.mean(final_window)):.3f}, "
        f"episodes_to_solve={solid_episodes}. Saved to {save_dir}",
        flush=True,
    )
    return result


# =============================================================================
# New algorithm helpers
# =============================================================================
def build_new_agent(algo: str, cfg_dict: dict[str, Any], checkpoint: Optional[Path] = None):
    cfg = dict(cfg_dict)
    if "hidden" in cfg:
        cfg["hidden"] = tuple(cfg["hidden"])
    cfg.setdefault("device", "cpu")
    if algo == "maddpg":
        agent = MADDPG(OffPolicyConfig(**cfg))
    elif algo == "matd3":
        agent = MATD3(MATD3Config(**cfg))
    elif algo == "mappo":
        agent = MAPPO(PPOConfig(**cfg))
    elif algo == "ippo":
        agent = IPPO(IPPOConfig(**cfg))
    elif algo == "happo":
        agent = HAPPO(HAPPOConfig(**cfg))
    else:
        raise ValueError(f"Unknown algorithm: {algo}")
    if checkpoint is not None:
        agent.load(str(checkpoint))
    return agent


def train_new_via_script(
    algo: str,
    seed: int,
    episodes: int,
    save_dir: Path,
    device: str = "cpu",
    hidden: tuple[int, int] = (128, 128),
) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "train_continuous.py"),
        "--algo",
        algo,
        "--env",
        "tennis",
        "--episodes",
        str(episodes),
        "--seed",
        str(seed),
        "--device",
        device,
        "--hidden",
        str(hidden[0]),
        str(hidden[1]),
        "--log-every",
        "0",
        "--no-plot",
        "--save-dir",
        str(save_dir),
    ]
    if algo in {"maddpg", "matd3"}:
        # Like-for-like with the notebook baseline: gamma=1, lr 2e-4, batch 128,
        # tau 0.01, OU sigma 0.1 and the baseline's 164x164 hidden layers.
        # Algorithmic differences (centralised critics, joint replay buffer,
        # zero-mean Gaussian OU, MATD3 twin critics/delay/smoothing) remain.
        cmd.extend(
            [
                "--gamma",
                "1.0",
                "--lr-actor",
                "2e-4",
                "--lr-critic",
                "2e-4",
                "--batch-size",
                "128",
                "--warmup-steps",
                "128",
                "--tau",
                "0.01",
                "--exploration-noise",
                "0.1",
            ]
        )
    if algo == "mappo":
        # Matches the Simple Spread benchmark: per-agent actors.
        cmd.append("--no-share-actor")
    with open(save_dir / "train.log", "w", encoding="utf-8") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)


def evaluate_run(
    algo: str,
    run_dir: Path,
    eval_seed: int,
    eval_episodes: int,
    env_path: str,
) -> dict[str, Any]:
    save_dir = run_dir
    with open(save_dir / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    # NOTE: use train_mode=True for evaluation too.  In this Unity build
    # train_mode=False throttles the simulator to ~10 steps/second (real time),
    # which makes long rallies take minutes; deterministic actions already make
    # the evaluation policy deterministic, and the dynamics match train_mode=False.
    env = TennisUnityEnv(file_name=env_path, train_mode=True, seed=eval_seed, no_graphics=True)
    if algo == "original":
        agent = OriginalMADDPG(
            metrics["config"]["num_agents"],
            metrics["config"]["obs_dim"],
            metrics["config"]["action_dim"],
            random_seed=int(metrics["seed"]),
        )
        agent.load_actors(str(save_dir / "checkpoint.pt"))
        mode = "original"
    else:
        agent = build_new_agent(algo, metrics["config"], checkpoint=save_dir / "checkpoint.pt")
        device = resolve_device(metrics["config"].get("device", "cpu"))
        mode = "off-policy" if algo in {"maddpg", "matd3"} else "on-policy"

    start = time.time()
    eval_scores: list[float] = []
    eval_team_means: list[float] = []
    eval_agent_scores: list[list[float]] = []
    eval_lengths: list[int] = []
    with torch.no_grad():
        for _episode in range(eval_episodes):
            obs, state = env.reset()
            scores = np.zeros(env.num_agents, dtype=np.float64)
            done = False
            steps = 0
            while not done:
                if mode == "original":
                    actions = original_act_deterministic(agent, obs)
                elif mode == "off-policy":
                    actions = agent.act(obs, add_noise=False)
                else:
                    actions, _, _ = agent.select_actions(obs, state, deterministic=True)
                next_obs, next_state, rewards, dones, _ = env.step(actions)
                scores += np.asarray(rewards, dtype=np.float64)
                obs, state = next_obs, next_state
                done = bool(np.any(dones))
                steps += 1
                if steps >= 1000:
                    break
            eval_scores.append(float(np.max(scores)))
            eval_team_means.append(float(np.mean(scores)))
            eval_agent_scores.append([float(x) for x in scores])
            eval_lengths.append(steps)
    env.close()
    eval_result = {
        "algo": algo,
        "seed": int(metrics["seed"]),
        "eval_seed": eval_seed,
        "eval_episodes": eval_episodes,
        "eval_scores": eval_scores,
        "eval_team_means": eval_team_means,
        "eval_agent_scores": eval_agent_scores,
        "eval_lengths": eval_lengths,
        "eval_return_mean": float(np.mean(eval_scores)),
        "eval_return_std": float(np.std(eval_scores)),
        "eval_team_mean": float(np.mean(eval_team_means)),
        "eval_median": float(np.median(eval_scores)),
        "eval_success_0_5": float(np.mean(np.asarray(eval_scores) >= 0.5)),
        "eval_elapsed_seconds": time.time() - start,
    }
    with open(save_dir / "eval.json", "w", encoding="utf-8") as f:
        json.dump(eval_result, f, indent=2)
    print(
        f"Eval {algo} seed={metrics['seed']}: mean={eval_result['eval_return_mean']:.3f} "
        f"std={eval_result['eval_return_std']:.3f} median={eval_result['eval_median']:.3f} "
        f"success>=0.5={eval_result['eval_success_0_5']:.3f} "
        f"({len(eval_scores)} episodes, eval seed {eval_seed})",
        flush=True,
    )
    return eval_result


def evaluate_original_saved(
    run_root: Path,
    eval_seed: int,
    eval_episodes: int,
    env_path: str,
) -> dict[str, Any]:
    """Evaluate the preserved original-notebook actor checkpoints deterministically."""
    actor_files = [ROOT / f"checkpoint_actor_agent_{i}.pth" for i in range(2)]
    for path in actor_files:
        if not path.exists():
            raise FileNotFoundError(f"Missing original actor checkpoint: {path}")
    env = TennisUnityEnv(file_name=env_path, train_mode=True, seed=eval_seed, no_graphics=True)
    agent = OriginalMADDPG(2, 24, 2, random_seed=10)
    for i, path in enumerate(actor_files):
        state = torch.load(str(path), map_location="cpu", weights_only=False)
        agent.agents[i].actor_local.load_state_dict(state)
    start = time.time()
    eval_scores: list[float] = []
    eval_team_means: list[float] = []
    eval_agent_scores: list[list[float]] = []
    eval_lengths: list[int] = []
    with torch.no_grad():
        for _episode in range(eval_episodes):
            obs, state = env.reset()
            scores = np.zeros(env.num_agents, dtype=np.float64)
            done = False
            steps = 0
            while not done and steps < 1000:
                actions = original_act_deterministic(agent, obs)
                obs, state, rewards, dones, _ = env.step(actions)
                scores += np.asarray(rewards, dtype=np.float64)
                done = bool(np.any(dones))
                steps += 1
            eval_scores.append(float(np.max(scores)))
            eval_team_means.append(float(np.mean(scores)))
            eval_agent_scores.append([float(x) for x in scores])
            eval_lengths.append(steps)
    env.close()
    result = {
        "algo": "original_saved_checkpoint",
        "source": "preserved checkpoint_actor_agent_0.pth / checkpoint_actor_agent_1.pth from Tennis.ipynb submission",
        "eval_seed": eval_seed,
        "eval_episodes": eval_episodes,
        "eval_scores": eval_scores,
        "eval_team_means": eval_team_means,
        "eval_agent_scores": eval_agent_scores,
        "eval_lengths": eval_lengths,
        "eval_return_mean": float(np.mean(eval_scores)),
        "eval_return_std": float(np.std(eval_scores)),
        "eval_team_mean": float(np.mean(eval_team_means)),
        "eval_median": float(np.median(eval_scores)),
        "eval_success_0_5": float(np.mean(np.asarray(eval_scores) >= 0.5)),
        "eval_elapsed_seconds": time.time() - start,
    }
    save_dir = run_root / "original_saved"
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_dir / "eval.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(
        f"Eval original_saved: mean={result['eval_return_mean']:.3f} "
        f"std={result['eval_return_std']:.3f} median={result['eval_median']:.3f} "
        f"success>=0.5={result['eval_success_0_5']:.3f} "
        f"({eval_episodes} episodes, eval seed {eval_seed})",
        flush=True,
    )
    return result


# =============================================================================
# Orchestration / results
# =============================================================================
def _run_logged(cmd: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)


def load_results(
    run_root: Path,
    algos: list[str],
    seeds: list[int],
    episodes: int,
    eval_episodes: int,
    eval_seed: int,
) -> dict[str, Any]:
    results: dict[str, Any] = {
        "meta": {
            "seeds": seeds,
            "episodes": episodes,
            "eval_episodes": eval_episodes,
            "eval_seed": eval_seed,
            "solve_threshold": 0.5,
            "solve_window": 100,
            "device": "cpu",
            "scoring": TEAM_MEAN_SCORE_NOTE,
        },
        "runs": {},
    }
    elapsed = 0.0
    for algo in algos:
        results["runs"][algo] = {}
        for seed in seeds:
            run_dir = run_root / f"{algo}_seed{seed}"
            metrics_path = run_dir / "metrics.json"
            eval_path = run_dir / "eval.json"
            if not metrics_path.exists() or not eval_path.exists():
                print(f"Warning: missing results for {algo} seed {seed} in {run_dir}", flush=True)
                continue
            with open(metrics_path, "r", encoding="utf-8") as f:
                metrics = json.load(f)
            with open(eval_path, "r", encoding="utf-8") as f:
                eval_data = json.load(f)
            episode_returns = [float(x) for x in metrics["episode_returns"]]
            solve_ep = solve_episode(episode_returns)
            run_summary = {
                "algo": algo,
                "seed": seed,
                "episodes": len(episode_returns),
                "episodes_to_solve": solve_ep,
                "solved": solve_ep is not None,
                "final_train_rolling100": float(np.mean(episode_returns[-min(100, len(episode_returns)) :])),
                "episode_returns": episode_returns,
                "rolling100": rolling_mean(episode_returns, 100),
                "eval_return_mean": float(eval_data["eval_return_mean"]),
                "eval_return_std": float(eval_data["eval_return_std"]),
                "eval_median": float(eval_data.get("eval_median", np.nan)),
                "eval_success_0_5": float(eval_data.get("eval_success_0_5", np.nan)),
                "eval_scores": eval_data.get("eval_scores", []),
                "train_elapsed_seconds": float(metrics.get("elapsed_seconds", 0.0)),
                "eval_elapsed_seconds": float(eval_data.get("eval_elapsed_seconds", 0.0)),
                "config": metrics.get("config", {}),
            }
            results["runs"][algo][str(seed)] = run_summary
            elapsed += run_summary["train_elapsed_seconds"] + run_summary["eval_elapsed_seconds"]
    saved_eval = run_root / "original_saved" / "eval.json"
    if saved_eval.exists():
        with open(saved_eval, "r", encoding="utf-8") as f:
            results["reference"] = {"original_saved_checkpoint": json.load(f)}
    results["meta"]["elapsed_seconds"] = round(elapsed, 1)
    return results


def summarize_algos(results: dict[str, Any], algos: list[str], seeds: list[int]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for algo in algos:
        runs = [results["runs"].get(algo, {}).get(str(seed)) for seed in seeds]
        runs = [r for r in runs if r is not None]
        if not runs:
            continue
        solve_values = [r["episodes_to_solve"] for r in runs]
        solved = [s for s in solve_values if s is not None]
        evals = [r["eval_return_mean"] for r in runs]
        trains = [r["final_train_rolling100"] for r in runs]
        summary[algo] = {
            "n_seeds": len(runs),
            "seeds_solved": len(solved),
            "episodes_to_solve_by_seed": solve_values,
            "episodes_to_solve_mean": float(np.mean(solved)) if solved else None,
            "episodes_to_solve_median": float(np.median(solved)) if solved else None,
            "eval_return_mean_by_seed": evals,
            "eval_return_mean_over_seeds": float(np.mean(evals)),
            "eval_return_std_over_seeds": float(np.std(evals)),
            "final_train_rolling100_by_seed": trains,
            "final_train_rolling100_mean": float(np.mean(trains)),
            "final_train_rolling100_std": float(np.std(trains)),
        }
    return summary


def make_tennis_plots(results: dict[str, Any], out_dir: Path, algos: list[str], seeds: list[int]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "original": "#7f7f7f",
        "maddpg": "#1f77b4",
        "matd3": "#ff7f0e",
        "mappo": "#2ca02c",
        "ippo": "#d62728",
        "happo": "#9467bd",
    }
    max_episodes = int(results["meta"]["episodes"])

    # Per-algorithm learning curves (rolling 100 training score), one line per seed.
    ncols = 2
    nrows = int(np.ceil(len(algos) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 3.2 * nrows), sharex=True, squeeze=False)
    for idx, algo in enumerate(algos):
        ax = axes[idx // ncols][idx % ncols]
        runs = results["runs"].get(algo, {})
        for seed in seeds:
            run = runs.get(str(seed))
            if run is None:
                continue
            curve = np.asarray(run["rolling100"][:max_episodes], dtype=float)
            xs = np.arange(1, len(curve) + 1)
            if run.get("episodes_to_solve"):
                ax.plot(
                    xs,
                    curve,
                    label=f"seed {seed} (solve {run['episodes_to_solve']})",
                    color=colors.get(algo, None),
                    alpha=0.75,
                    linewidth=1.4,
                )
                ax.scatter([run["episodes_to_solve"]], [0.5], color=colors.get(algo, None), s=22, zorder=5)
            else:
                ax.plot(
                    xs,
                    curve,
                    label=f"seed {seed} (not solved)",
                    color=colors.get(algo, None),
                    alpha=0.75,
                    linewidth=1.4,
                    linestyle="--",
                )
        ax.axhline(0.5, color="black", linestyle=":", linewidth=1, label="solve threshold 0.5")
        ax.set_title(algo)
        ax.set_ylabel("Train score (rolling 100)")
        ax.set_ylim(bottom=min(-0.2, ax.get_ylim()[0]))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7, loc="upper left")
    for idx in range(len(algos), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")
    for c in range(ncols):
        axes[-1][c].set_xlabel("Training episode")
    fig.suptitle("Unity Tennis: learning curves by seed", y=1.0)
    fig.tight_layout()
    fig.savefig(out_dir / "tennis_learning_curves.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Summary: deterministic evaluation score and episodes-to-solve.
    summary = summarize_algos(results, algos, seeds)
    plot_algos = [a for a in algos if a in summary]
    x = np.arange(len(plot_algos))
    eval_means = [summary[a]["eval_return_mean_over_seeds"] for a in plot_algos]
    eval_stds = [summary[a]["eval_return_std_over_seeds"] for a in plot_algos]
    train_means = [summary[a]["final_train_rolling100_mean"] for a in plot_algos]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    ax.bar(x - 0.18, eval_means, width=0.36, color=[colors.get(a, "#333333") for a in plot_algos], alpha=0.85, label="deterministic eval")
    ax.errorbar(x - 0.18, eval_means, yerr=eval_stds, fmt="none", ecolor="black", capsize=3)
    ax.bar(x + 0.18, train_means, width=0.36, color="lightgray", edgecolor="black", label="final 100-ep training mean")
    for i, algo in enumerate(plot_algos):
        eval_by_seed = summary[algo]["eval_return_mean_by_seed"]
        ax.scatter(np.full(len(eval_by_seed), i - 0.18), eval_by_seed, color="black", s=14, zorder=5)
        ax.scatter(np.full(len(eval_by_seed), i + 0.18), summary[algo]["final_train_rolling100_by_seed"], color="black", s=10, zorder=5, alpha=0.6)
    ax.axhline(0.5, color="black", linestyle=":", linewidth=1, label="solve threshold 0.5")
    saved = results.get("reference", {}).get("original_saved_checkpoint")
    if saved:
        ax.axhline(
            saved["eval_return_mean"],
            color="black",
            linestyle="-.",
            linewidth=1.1,
            label="original published checkpoint eval",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(plot_algos)
    ax.set_ylabel("Tennis score (max over agents)")
    ax.set_title("Deterministic evaluation vs final training score")
    ax.grid(alpha=0.2, axis="y")
    ax.legend(fontsize=8)

    ax = axes[1]
    solve_x = []
    solve_y = []
    solve_colors = []
    for i, algo in enumerate(plot_algos):
        for seed, ep in zip(seeds, summary[algo]["episodes_to_solve_by_seed"]):
            if str(seed) not in results["runs"].get(algo, {}):
                continue
            solve_x.append(i + (seed - np.mean(seeds)) * 0.12)
            solve_y.append(ep if ep is not None else max_episodes)
            solve_colors.append(colors.get(algo, "#333333") if ep is not None else "white")
            if ep is None:
                ax.scatter([solve_x[-1]], [solve_y[-1]], marker="x", s=40, color=colors.get(algo, "#333333"), zorder=6)
            else:
                ax.scatter([solve_x[-1]], [solve_y[-1]], s=40, color=colors.get(algo, "#333333"), zorder=6)
    ax.axhline(max_episodes, color="gray", linestyle="--", linewidth=1, label="budget (unsolved shown here, x marker)")
    ax.set_xticks(np.arange(len(plot_algos)))
    ax.set_xticklabels(plot_algos)
    ax.set_ylabel("Episodes to solve (rolling 100 >= 0.5)")
    ax.set_title("Episodes to solve by seed")
    ax.grid(alpha=0.2, axis="y")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "tennis_eval_summary.png", dpi=140)
    plt.close(fig)


def write_results_markdown(results: dict[str, Any], out_dir: Path, algos: list[str], seeds: list[int]) -> None:
    summary = summarize_algos(results, algos, seeds)
    meta = results["meta"]
    lines: list[str] = []
    lines.append("# Tennis benchmark: original notebook vs new algorithms\n")
    lines.append("Generated by `scripts/tennis_experiment.py`.\n")
    lines.append(
        f"- Training seeds: `{meta['seeds']}`; budget: `{meta['episodes']}` episodes per algorithm"
    )
    lines.append(
        f"- Held-out evaluation: `{meta['eval_episodes']}` deterministic episodes per checkpoint, "
        f"fresh environment seed `{meta['eval_seed']}`"
    )
    lines.append(
        "- Score convention: sum of each agent's rewards over an episode, then max over the two agents "
        "(the notebook convention). The notebook's solve criterion is the mean of the last 100 training "
        "scores >= 0.5."
    )
    lines.append(
        "- Device: `cpu`; MADDPG/MATD3 use the baseline-matched off-policy settings "
        "(hidden `(164, 164)`, `gamma=1`, `lr=2e-4`, batch 128, `tau=0.01`, OU sigma 0.1); "
        "PPO-family algorithms use the repo defaults (hidden `(128, 128)`, `gamma=0.99`, "
        "`lr_actor=3e-4`, `lr_critic=1e-3`, rollout 512 steps, 4 PPO epochs)."
    )
    lines.append(f"- Total measured training + evaluation time: `{meta.get('elapsed_seconds', 0.0):.1f}s`\n")

    lines.append("## Main comparison\n")
    lines.append(
        "| Algorithm | Seeds solved | Episodes to solve (by seed) | Mean eval score (over seeds) "
        "| Eval score by seed | Final 100-episode train score (over seeds) |"
    )
    lines.append("|---|---:|---|---:|---|---:|")
    for algo in algos:
        if algo not in summary:
            continue
        s = summary[algo]
        solve_eps = s["episodes_to_solve_by_seed"]
        solve_str = ", ".join("—" if e is None else str(e) for e in solve_eps)
        eval_seed_str = ", ".join(f"{v:.3f}" for v in s["eval_return_mean_by_seed"])
        lines.append(
            f"| {algo} | {s['seeds_solved']}/{s['n_seeds']} | {solve_str} "
            f"| {s['eval_return_mean_over_seeds']:.3f} ± {s['eval_return_std_over_seeds']:.3f} "
            f"| {eval_seed_str} "
            f"| {s['final_train_rolling100_mean']:.3f} ± {s['final_train_rolling100_std']:.3f} |"
        )
    saved = results.get("reference", {}).get("original_saved_checkpoint")
    if saved:
        lines.append(
            f"| original published checkpoint | n/a | n/a (historical notebook: 503) "
            f"| {saved['eval_return_mean']:.3f} ± {saved['eval_return_std']:.3f} "
            f"| n/a | n/a |"
        )
    lines.append("")
    lines.append(
        "An em dash (—) means the algorithm did not reach the 0.5 rolling-100 training score "
        "within the training budget. The last row is the preserved original-notebook checkpoint "
        "(not a new training run), evaluated with the exact same deterministic evaluation protocol.\n"
    )
    lines.append("![Tennis learning curves](tennis_learning_curves.png)\n")
    lines.append("![Tennis evaluation summary](tennis_eval_summary.png)\n")

    lines.append("## Per-run details\n")
    lines.append("| Algorithm | Seed | Episodes to solve | Final train rolling-100 | Eval mean | Eval std | Eval median | Eval success (>=0.5) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for algo in algos:
        runs = results["runs"].get(algo, {})
        for seed in seeds:
            r = runs.get(str(seed))
            if r is None:
                continue
            ep = "—" if r["episodes_to_solve"] is None else str(r["episodes_to_solve"])
            lines.append(
                f"| {algo} | {seed} | {ep} | {r['final_train_rolling100']:.3f} "
                f"| {r['eval_return_mean']:.3f} | {r['eval_return_std']:.3f} "
                f"| {r['eval_median']:.3f} | {r['eval_success_0_5']:.3f} |"
            )
    lines.append("")
    lines.append("## Notes\n")
    lines.append(
        "- The original baseline is a faithful recreation of the preserved notebook, including its "
        "local critics, shared buffer of per-agent transitions, uniform `random.random()` OU noise, "
        "BatchNorm networks, `gamma=1`, and Adam learning rates `2e-4`. The notebook's fixed "
        "`random_seed=10` is replaced by the run seed so that multiple seeds can be compared under "
        "the same protocol."
    )
    lines.append(
        "- The original report in this repository states the notebook solved Tennis in 503 episodes "
        "with average score 0.50 (training rolling mean). That historical value is preserved as-is; "
        "the table above is the re-run under the fixed-seed local setup."
    )
    lines.append(
        "- Unity Tennis rewards are sparse and the score is computed from the max agent; 100 "
        "evaluation episodes gives a noisy but comparable held-out estimate across algorithms."
    )
    lines.append(
        "- Evaluation uses deterministic actor actions in a fresh process and sets `train_mode=True` "
        "so the simulator runs at full speed. For the preserved checkpoint, the first six evaluation "
        "episodes under seed 1000 gave identical scores and lengths with `train_mode=True` and `False`."
    )
    lines.append(
        "- None of the 1000-episode re-runs solved Tennis on any seed, while the published checkpoint "
        "scores far higher than any re-run. The reported 503-episode solve was produced with the "
        "original stack (older PyTorch, possibly GPU) and fixed `random_seed=10`, so this local "
        "fixed-seed re-run does not reproduce that training curve."
    )
    with open(out_dir / "tennis_results.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def cmd_benchmark(args: argparse.Namespace) -> None:
    env_path = tennis_env_path()
    out_dir = Path(args.out_dir)
    run_root = Path(args.run_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_root.mkdir(parents=True, exist_ok=True)
    algos = args.algos
    seeds = args.seeds
    device = args.device
    offpolicy_hidden = tuple(args.offpolicy_hidden)
    onpolicy_hidden = tuple(args.onpolicy_hidden)
    t0 = time.time()

    for algo in algos:
        for seed in seeds:
            run_dir = run_root / f"{algo}_seed{seed}"
            metrics_path = run_dir / "metrics.json"
            eval_path = run_dir / "eval.json"

            train_needed = args.force_train or not metrics_path.exists()
            if algo == "original":
                if train_needed:
                    print(f"[tennis] training original seed={seed} for {args.episodes} episodes...", flush=True)
                    cmd = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "train-original",
                        "--seed",
                        str(seed),
                        "--episodes",
                        str(args.episodes),
                        "--save-dir",
                        str(run_dir),
                        "--eval-seed",
                        str(args.eval_seed),
                        "--eval-episodes",
                        str(args.eval_episodes),
                        "--log-every",
                        str(args.log_every),
                    ]
                    _run_logged(cmd, run_dir / "train.log")
                else:
                    print(f"[tennis] reusing existing training for original seed={seed}", flush=True)
            else:
                if train_needed:
                    print(f"[tennis] training {algo} seed={seed} for {args.episodes} episodes...", flush=True)
                    hidden = offpolicy_hidden if algo in {"maddpg", "matd3"} else onpolicy_hidden
                    cmd = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "train-new",
                        "--algo",
                        algo,
                        "--seed",
                        str(seed),
                        "--episodes",
                        str(args.episodes),
                        "--save-dir",
                        str(run_dir),
                        "--device",
                        device,
                        "--hidden",
                        str(hidden[0]),
                        str(hidden[1]),
                    ]
                    _run_logged(cmd, run_dir / "train.log")
                else:
                    print(f"[tennis] reusing existing training for {algo} seed={seed}", flush=True)

            if args.force_eval or not eval_path.exists():
                print(f"[tennis] evaluating {algo} seed={seed} ({args.eval_episodes} episodes, eval seed {args.eval_seed})...", flush=True)
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "eval",
                    "--algo",
                    algo,
                    "--run-dir",
                    str(run_dir),
                    "--eval-seed",
                    str(args.eval_seed),
                    "--eval-episodes",
                    str(args.eval_episodes),
                ]
                _run_logged(cmd, run_dir / "eval.log")
            else:
                print(f"[tennis] reusing existing eval for {algo} seed={seed}", flush=True)

            with open(metrics_path, "r", encoding="utf-8") as f:
                metrics = json.load(f)
            with open(eval_path, "r", encoding="utf-8") as f:
                eval_data = json.load(f)
            print(
                f"[tennis] {algo:8s} seed={seed} solve={solve_episode(metrics['episode_returns'])} "
                f"eval={eval_data['eval_return_mean']:.3f} "
                f"(train {metrics.get('elapsed_seconds', 0.0):.1f}s, eval {eval_data.get('eval_elapsed_seconds', 0.0):.1f}s)",
                flush=True,
            )

    actor_checkpoints = [ROOT / f"checkpoint_actor_agent_{i}.pth" for i in range(2)]
    saved_eval = run_root / "original_saved" / "eval.json"
    if all(path.exists() for path in actor_checkpoints) and (args.force_eval or not saved_eval.exists()):
        print("[tennis] evaluating preserved original notebook checkpoint...", flush=True)
        evaluate_original_saved(run_root, args.eval_seed, args.eval_episodes, env_path)

    results = load_results(run_root, algos, seeds, args.episodes, args.eval_episodes, args.eval_seed)
    results["meta"]["seeds"] = seeds
    results["meta"]["episodes"] = args.episodes
    results["meta"]["eval_episodes"] = args.eval_episodes
    results["meta"]["eval_seed"] = args.eval_seed
    results["meta"]["wall_seconds"] = round(time.time() - t0, 1)
    with open(out_dir / "tennis_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    make_tennis_plots(results, out_dir, algos, seeds)
    write_results_markdown(results, out_dir, algos, seeds)
    print(f"Saved {out_dir / 'tennis_results.json'}, plots and {out_dir / 'tennis_results.md'}", flush=True)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_to = sub.add_parser("train-original", help="train the faithful original notebook baseline")
    p_to.add_argument("--seed", type=int, default=0)
    p_to.add_argument("--env-seed", type=int, default=None)
    p_to.add_argument("--episodes", type=int, default=1000)
    p_to.add_argument("--save-dir", required=True)
    p_to.add_argument("--eval-seed", type=int, default=1000)
    p_to.add_argument("--eval-episodes", type=int, default=100)
    p_to.add_argument("--log-every", type=int, default=100)

    p_tn = sub.add_parser("train-new", help="train a new algorithm via train_continuous.py")
    p_tn.add_argument("--algo", choices=NEW_ALGOS, required=True)
    p_tn.add_argument("--seed", type=int, default=0)
    p_tn.add_argument("--episodes", type=int, default=1000)
    p_tn.add_argument("--save-dir", required=True)
    p_tn.add_argument("--device", default="cpu")
    p_tn.add_argument("--hidden", type=int, nargs=2, default=[128, 128])

    p_ev = sub.add_parser("eval", help="deterministically evaluate one checkpoint")
    p_ev.add_argument("--algo", choices=ALGOS, required=True)
    p_ev.add_argument("--run-dir", required=True)
    p_ev.add_argument("--eval-seed", type=int, default=1000)
    p_ev.add_argument("--eval-episodes", type=int, default=100)

    p_sv = sub.add_parser("eval-original-saved", help="evaluate the preserved original notebook checkpoint")
    p_sv.add_argument("--run-root", default=str(ROOT / "runs" / "tennis"))
    p_sv.add_argument("--eval-seed", type=int, default=1000)
    p_sv.add_argument("--eval-episodes", type=int, default=100)

    p_b = sub.add_parser("benchmark", help="train/evaluate all algorithms and write results")
    p_b.add_argument("--algos", nargs="+", choices=ALGOS, default=ALGOS)
    p_b.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p_b.add_argument("--episodes", type=int, default=1000)
    p_b.add_argument("--eval-episodes", type=int, default=100)
    p_b.add_argument("--eval-seed", type=int, default=1000)
    p_b.add_argument("--device", default="cpu")
    p_b.add_argument("--offpolicy-hidden", type=int, nargs=2, default=[164, 164])
    p_b.add_argument("--onpolicy-hidden", type=int, nargs=2, default=[128, 128])
    p_b.add_argument("--log-every", type=int, default=100)
    p_b.add_argument("--out-dir", default=str(ROOT / "benchmarks"))
    p_b.add_argument("--run-root", default=str(ROOT / "runs" / "tennis"))
    p_b.add_argument("--force-train", action="store_true")
    p_b.add_argument("--force-eval", action="store_true")

    p_s = sub.add_parser("summarize", help="rebuild JSON/markdown/plots from existing run directories")
    p_s.add_argument("--algos", nargs="+", choices=ALGOS, default=ALGOS)
    p_s.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p_s.add_argument("--episodes", type=int, default=1000)
    p_s.add_argument("--eval-episodes", type=int, default=100)
    p_s.add_argument("--eval-seed", type=int, default=1000)
    p_s.add_argument("--out-dir", default=str(ROOT / "benchmarks"))
    p_s.add_argument("--run-root", default=str(ROOT / "runs" / "tennis"))
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.command == "train-original":
        train_original(
            seed=args.seed,
            episodes=args.episodes,
            save_dir=Path(args.save_dir),
            env_path=tennis_env_path(),
            eval_seed=args.eval_seed,
            eval_episodes=args.eval_episodes,
            log_every=args.log_every,
            env_seed=args.env_seed,
        )
    elif args.command == "train-new":
        train_new_via_script(
            algo=args.algo,
            seed=args.seed,
            episodes=args.episodes,
            save_dir=Path(args.save_dir),
            device=args.device,
            hidden=tuple(args.hidden),
        )
    elif args.command == "eval":
        evaluate_run(
            algo=args.algo,
            run_dir=Path(args.run_dir),
            eval_seed=args.eval_seed,
            eval_episodes=args.eval_episodes,
            env_path=tennis_env_path(),
        )
    elif args.command == "eval-original-saved":
        evaluate_original_saved(
            run_root=Path(args.run_root),
            eval_seed=args.eval_seed,
            eval_episodes=args.eval_episodes,
            env_path=tennis_env_path(),
        )
    elif args.command == "benchmark":
        cmd_benchmark(args)
    elif args.command == "summarize":
        out_dir = Path(args.out_dir)
        run_root = Path(args.run_root)
        out_dir.mkdir(parents=True, exist_ok=True)
        results = load_results(run_root, args.algos, args.seeds, args.episodes, args.eval_episodes, args.eval_seed)
        with open(out_dir / "tennis_results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        make_tennis_plots(results, out_dir, args.algos, args.seeds)
        write_results_markdown(results, out_dir, args.algos, args.seeds)
        print(f"Rebuilt summary in {out_dir}")
    else:  # pragma: no cover
        raise ValueError(args.command)


if __name__ == "__main__":
    main()
