#!/usr/bin/env python3
"""Train QMIX on the discrete cooperative grid-world."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs import CooperativeGridEnv  # noqa: E402
from marl import QMIX, QMIXConfig  # noqa: E402
from marl.utils import set_seed  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=int, default=800)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--save-dir", default=None)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--hidden", type=int, nargs=2, default=[64, 64])
    p.add_argument("--mixing-embed-dim", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--gamma", type=float, default=0.8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--buffer-size", type=int, default=50_000)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--target-update-interval", type=int, default=200)
    p.add_argument("--epsilon-start", type=float, default=1.0)
    p.add_argument("--epsilon-end", type=float, default=0.05)
    p.add_argument("--epsilon-decay-steps", type=int, default=3000)
    p.add_argument("--double-q", action="store_true")
    p.add_argument("--grid-size", type=int, default=4)
    p.add_argument("--num-agents", type=int, default=2)
    p.add_argument("--num-targets", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=25)
    p.add_argument("--distance-coef", type=float, default=0.02,
                   help="Dense shaping coefficient on mean target-to-nearest-agent distance.")
    return p.parse_args(argv)


def save_plot(returns, successes, path, window=25):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    returns = np.asarray(returns, dtype=np.float64)
    successes = np.asarray(successes, dtype=np.float64)
    rolling_return = np.array([returns[max(0, i - window + 1) : i + 1].mean() for i in range(len(returns))])
    rolling_success = np.array([successes[max(0, i - window + 1) : i + 1].mean() for i in range(len(returns))])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(returns, alpha=0.3, label="episode return")
    axes[0].plot(rolling_return, linewidth=2, label=f"moving average ({window})")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Team return")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].plot(successes, alpha=0.3, label="success (0/1)")
    axes[1].plot(rolling_success, linewidth=2, label=f"success rate ({window})")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("All targets covered")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    env = CooperativeGridEnv(
        grid_size=args.grid_size,
        num_agents=args.num_agents,
        num_targets=args.num_targets,
        max_steps=args.max_steps,
        distance_coef=args.distance_coef,
        seed=args.seed,
    )
    cfg = QMIXConfig(
        num_agents=env.num_agents,
        obs_dim=env.obs_dim,
        state_dim=env.state_dim,
        n_actions=env.n_actions,
        hidden=tuple(args.hidden),
        mixing_embed_dim=args.mixing_embed_dim,
        gamma=args.gamma,
        lr=args.lr,
        batch_size=args.batch_size,
        buffer_size=args.buffer_size,
        warmup_steps=args.warmup_steps,
        target_update_interval=args.target_update_interval,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        epsilon_decay_steps=args.epsilon_decay_steps,
        double_q=args.double_q,
        device=args.device,
        seed=args.seed,
    )
    agent = QMIX(cfg)
    out_dir = Path(args.save_dir) if args.save_dir else ROOT / "runs" / f"qmix_grid_seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    returns: list[float] = []
    successes: list[int] = []
    lengths: list[int] = []
    epsilons: list[float] = []
    update_history: list[dict] = []
    total_steps = 0
    start_time = time.time()

    for episode in range(1, args.episodes + 1):
        if episode == 1:
            obs, state = env.reset(seed=args.seed)
        else:
            obs, state = env.reset()
        done = False
        ep_return = 0.0
        ep_len = 0
        success = False
        epsilon = agent.cfg.epsilon_start
        while not done:
            epsilon = agent.epsilon_by_step(total_steps)
            actions = agent.act(obs, epsilon=epsilon)
            next_obs, next_state, rewards, dones, info = env.step(actions)
            agent.store(obs, state, actions, float(rewards[0]), next_obs, next_state, bool(dones[0]))
            metrics = agent.maybe_update()
            if metrics is not None:
                update_history.append({"total_steps": total_steps + 1, **metrics})
            obs, state = next_obs, next_state
            ep_return += float(rewards[0])
            ep_len += 1
            total_steps += 1
            done = bool(dones[0])
            success = bool(info["all_covered"])
        returns.append(ep_return)
        successes.append(int(success))
        lengths.append(ep_len)
        epsilons.append(epsilon)
        if args.log_every > 0 and (episode % args.log_every == 0 or episode == 1):
            w = min(50, len(returns))
            print(
                f"[qmix/grid] episode {episode:4d}/{args.episodes} return {ep_return:7.3f} "
                f"success {int(success)} recent_success {np.mean(successes[-w:]):.2f} "
                f"epsilon {epsilon:.2f} steps {total_steps}"
            )

    result = {
        "algo": "qmix",
        "env": "cooperative_grid",
        "seed": args.seed,
        "episodes": args.episodes,
        "total_steps": total_steps,
        "episode_returns": returns,
        "successes": successes,
        "episode_lengths": lengths,
        "epsilons": epsilons,
        "update_history": update_history,
        "config": asdict(agent.cfg),
        "elapsed_seconds": time.time() - start_time,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    agent.save(str(out_dir / "checkpoint.pt"))
    if not args.no_plot:
        save_plot(returns, successes, out_dir / "learning_curve.png")
    w = min(50, len(returns))
    print(
        f"Done: QMIX on cooperative_grid, {args.episodes} episodes, {total_steps} env steps, "
        f"recent success rate {np.mean(successes[-w:]):.3f}. Saved to {out_dir}"
    )


if __name__ == "__main__":
    main()
