#!/usr/bin/env python3
"""Train a continuous-control MARL agent on built-in cooperative testbeds.

Examples:
    python scripts/train_continuous.py --algo mappo --env simple_spread --episodes 400
    python scripts/train_continuous.py --algo matd3 --env simple_spread --episodes 400
    python scripts/train_continuous.py --algo happo --env simple_spread --episodes 400
    TENNIS_ENV_PATH=/path/to/Tennis python scripts/train_continuous.py --algo matd3 --env tennis --episodes 1000
"""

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

from envs import make_env  # noqa: E402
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
from marl.utils import set_seed  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=["maddpg", "matd3", "mappo", "ippo", "happo"], default="mappo")
    p.add_argument("--env", choices=["simple_spread", "tennis"], default="simple_spread")
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--save-dir", default=None)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--hidden", type=int, nargs=2, default=[128, 128])

    # Shared / optimizer hyperparameters
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--lr-actor", type=float, default=None)
    p.add_argument("--lr-critic", type=float, default=None)

    # Off-policy hyperparameters
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--warmup-steps", type=int, default=256)
    p.add_argument("--buffer-size", type=int, default=100_000)
    p.add_argument("--tau", type=float, default=0.01)
    p.add_argument("--exploration-noise", type=float, default=0.2)
    p.add_argument("--noise-type", choices=["ou", "gaussian"], default="ou")
    p.add_argument("--policy-delay", type=int, default=None)
    p.add_argument("--target-noise", type=float, default=None)
    p.add_argument("--target-noise-clip", type=float, default=0.5)
    p.add_argument("--noise-anneal-steps", type=int, default=0,
                   help="If >0, linearly decay exploration noise sigma to 10%% over this many env steps.")

    # On-policy hyperparameters
    p.add_argument("--rollout-steps", type=int, default=512)
    p.add_argument("--minibatch-size", type=int, default=256)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--value-clip", action="store_true")
    p.add_argument("--share-actor", action="store_true", default=None, help="Enable actor parameter sharing (on-policy).")
    p.add_argument("--no-share-actor", action="store_true", default=None, help="Disable actor parameter sharing (on-policy).")
    p.add_argument("--actor-id", action="store_true", help="Append one-hot agent ID to actor input (on-policy).")
    p.add_argument("--no-critic-id", action="store_true", help="Do not append one-hot agent ID to critic input.")

    # Environment parameters for simple_spread
    p.add_argument("--num-agents", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=25)
    return p.parse_args(argv)


def build_env(args):
    if args.env == "tennis":
        return make_env("tennis", seed=args.seed)
    return make_env("simple_spread", num_agents=args.num_agents, max_steps=args.max_steps)


def build_agent(args, env):
    hidden = tuple(args.hidden)
    common = dict(
        num_agents=env.num_agents,
        obs_dim=env.obs_dim,
        action_dim=env.action_dim,
        state_dim=env.state_dim,
        hidden=hidden,
        device=args.device,
        seed=args.seed,
    )
    on_policy = args.algo in {"mappo", "ippo", "happo"}
    if on_policy:
        common.update(
            lr_actor=args.lr_actor if args.lr_actor is not None else 3e-4,
            lr_critic=args.lr_critic if args.lr_critic is not None else 1e-3,
            gamma=args.gamma if args.gamma is not None else 0.99,
            gae_lambda=args.gae_lambda,
            clip_coef=args.clip_coef,
            ent_coef=args.ent_coef,
            ppo_epochs=args.ppo_epochs,
            minibatch_size=args.minibatch_size,
            rollout_steps=args.rollout_steps,
            value_clip=args.value_clip,
            critic_id=not args.no_critic_id,
        )
        if args.algo in {"mappo", "ippo"}:
            common["actor_id"] = bool(args.actor_id)
            if args.share_actor:
                common["share_actor"] = True
            if args.no_share_actor:
                common["share_actor"] = False
        if args.algo == "mappo":
            return MAPPO(PPOConfig(**common)), "on-policy"
        if args.algo == "ippo":
            return IPPO(IPPOConfig(**common)), "on-policy"
        return HAPPO(HAPPOConfig(**common)), "on-policy"

    common.update(
        lr_actor=args.lr_actor if args.lr_actor is not None else 1e-3,
        lr_critic=args.lr_critic if args.lr_critic is not None else 1e-3,
        gamma=args.gamma if args.gamma is not None else 0.95,
        tau=args.tau,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        warmup_steps=args.warmup_steps,
        noise_type=args.noise_type,
        exploration_noise=args.exploration_noise,
        ou_sigma=args.exploration_noise,
    )
    if args.algo == "matd3":
        cfg = MATD3Config(
            **common,
            policy_delay=args.policy_delay if args.policy_delay is not None else 2,
            target_noise=args.target_noise if args.target_noise is not None else 0.2,
            target_noise_clip=args.target_noise_clip,
        )
        return MATD3(cfg), "off-policy"

    cfg = OffPolicyConfig(**common)
    if args.policy_delay is not None:
        cfg.policy_delay = args.policy_delay
    if args.target_noise is not None:
        cfg.target_noise = args.target_noise
        cfg.target_noise_clip = args.target_noise_clip
    return MADDPG(cfg), "off-policy"


def save_plot(episode_returns, path, window=20):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    returns = np.asarray(episode_returns, dtype=np.float64)
    rolling = np.array([returns[max(0, i - window + 1) : i + 1].mean() for i in range(len(returns))])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(returns, alpha=0.35, label="episode return")
    ax.plot(rolling, linewidth=2, label=f"moving average (window={window})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Return")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    env = build_env(args)
    agent, mode = build_agent(args, env)
    out_dir = Path(args.save_dir) if args.save_dir else ROOT / "runs" / f"{args.algo}_{args.env}_seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    episode_returns: list[float] = []
    episode_lengths: list[int] = []
    update_history: list[dict] = []
    total_steps = 0
    start_time = time.time()
    base_noise = float(getattr(agent.cfg, "exploration_noise", 0.0)) if mode == "off-policy" else 0.0
    noise_anneal_steps = max(0, int(args.noise_anneal_steps))

    for episode in range(1, args.episodes + 1):
        if episode == 1:
            obs, state = env.reset(seed=args.seed)
        else:
            obs, state = env.reset()
        agent_scores = np.zeros(env.num_agents, dtype=np.float64)
        done = False
        steps = 0
        while not done:
            if mode == "off-policy":
                if noise_anneal_steps > 0:
                    frac = min(1.0, total_steps / float(noise_anneal_steps))
                    sigma = base_noise * (0.1 + 0.9 * (1.0 - frac))
                    for a in agent.agents:
                        a.noise.sigma = sigma
                actions = agent.act(obs, add_noise=True)
                next_obs, next_state, rewards, dones, _ = env.step(actions)
                agent.store(obs, state, actions, rewards, next_obs, next_state, dones)
                metrics = agent.maybe_update()
                if metrics is not None:
                    update_history.append({"total_steps": total_steps, **metrics})
            else:
                actions, log_probs, values = agent.select_actions(obs, state)
                next_obs, next_state, rewards, dones, _ = env.step(actions)
                agent.store_transition(obs, state, actions, log_probs, rewards, dones, values)
                if agent.buffer_full:
                    metrics = agent.update(last_obs=next_obs, last_state=next_state)
                    if metrics:
                        update_history.append({"total_steps": total_steps, **metrics})

            agent_scores += np.asarray(rewards, dtype=np.float64)
            obs, state = next_obs, next_state
            done = bool(np.any(dones))
            steps += 1
            total_steps += 1
            if steps >= getattr(env, "max_steps", 1000) and not done:
                break

        # Tennis baseline scoring: max over agents; cooperative tasks: team mean.
        score = float(np.max(agent_scores)) if args.env == "tennis" else float(np.mean(agent_scores))
        episode_returns.append(score)
        episode_lengths.append(steps)

        if args.log_every > 0 and (episode % args.log_every == 0 or episode == 1):
            recent = float(np.mean(episode_returns[-min(20, len(episode_returns)) :]))
            print(
                f"[{args.algo}/{args.env}] episode {episode:4d}/{args.episodes} "
                f"return {score:8.3f}  recent_mean {recent:8.3f}  steps {total_steps}"
            )

    # Flush any remaining on-policy rollout so short smoke runs still train.
    if mode == "on-policy" and len(agent.buffer) > 0:
        metrics = agent.update(last_obs=obs, last_state=state)
        if metrics:
            update_history.append({"total_steps": total_steps, **metrics})

    if hasattr(env, "close"):
        env.close()

    config = asdict(agent.cfg)
    result = {
        "algo": args.algo,
        "env": args.env,
        "seed": args.seed,
        "episodes": args.episodes,
        "total_steps": total_steps,
        "episode_returns": episode_returns,
        "episode_lengths": episode_lengths,
        "updates": len(update_history),
        "update_history": update_history,
        "config": config,
        "elapsed_seconds": time.time() - start_time,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    agent.save(str(out_dir / "checkpoint.pt"))
    if not args.no_plot:
        save_plot(episode_returns, out_dir / "learning_curve.png")
    recent = float(np.mean(episode_returns[-min(20, len(episode_returns)) :])) if episode_returns else float("nan")
    print(
        f"Done: {args.algo} on {args.env}, {args.episodes} episodes, {total_steps} env steps, "
        f"final20 mean {recent:.3f}. Saved to {out_dir}"
    )


if __name__ == "__main__":
    main()
