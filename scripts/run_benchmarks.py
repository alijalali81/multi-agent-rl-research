#!/usr/bin/env python3
"""Reproducible multi-seed benchmark for the built-in MARL algorithms.

Runs every continuous-control algorithm on ``SimpleSpreadEnv`` and QMIX on
``CooperativeGridEnv``, then evaluates the learned policies deterministically
on held-out environment seeds. Results (JSON + plots) are written to
``benchmarks/`` by default.

Example:
    python scripts/run_benchmarks.py --seeds 0 1 --episodes 2000 --qmix-episodes 800
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs import CooperativeGridEnv, SimpleSpreadEnv  # noqa: E402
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
    QMIX,
    QMIXConfig,
)

CONTINUOUS_ALGOS = ["maddpg", "matd3", "mappo", "ippo", "happo"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--episodes", type=int, default=2000, help="training episodes per continuous algorithm")
    p.add_argument("--qmix-episodes", type=int, default=800)
    p.add_argument("--eval-episodes", type=int, default=30)
    p.add_argument("--eval-seed-base", type=int, default=10_000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--hidden", type=int, nargs=2, default=[128, 128])
    p.add_argument("--out-dir", default=str(ROOT / "benchmarks"))
    p.add_argument("--run-root", default=str(ROOT / "runs" / "benchmarks"))
    p.add_argument("--algos", nargs="+", default=CONTINUOUS_ALGOS)
    p.add_argument("--skip-continuous", action="store_true")
    p.add_argument("--skip-qmix", action="store_true")
    p.add_argument("--plot-only", action="store_true", help="re-plot existing results.json")
    p.add_argument("--resume", action="store_true", help="reuse finished runs/metrics.json and keep existing results")
    return p.parse_args(argv)


# --------------------------------------------------------------------- helpers
def _run(cmd: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)


def _build_continuous_agent(algo: str, data: dict[str, Any]):
    cfg_dict = dict(data["config"])
    cfg_dict["hidden"] = tuple(cfg_dict["hidden"])
    if algo == "maddpg":
        agent = MADDPG(OffPolicyConfig(**cfg_dict))
        mode = "off-policy"
    elif algo == "matd3":
        agent = MATD3(MATD3Config(**cfg_dict))
        mode = "off-policy"
    elif algo == "mappo":
        agent = MAPPO(PPOConfig(**cfg_dict))
        mode = "on-policy"
    elif algo == "ippo":
        agent = IPPO(IPPOConfig(**cfg_dict))
        mode = "on-policy"
    elif algo == "happo":
        agent = HAPPO(HAPPOConfig(**cfg_dict))
        mode = "on-policy"
    else:  # pragma: no cover - argparse/train script guards this
        raise ValueError(algo)
    agent.load(str(Path(data["_run_dir"]) / "checkpoint.pt"))
    return agent, mode


def evaluate_continuous(
    algo: str,
    data: dict[str, Any],
    num_agents: int,
    eval_episodes: int,
    eval_seed_base: int,
) -> dict[str, float]:
    env = SimpleSpreadEnv(num_agents=num_agents, max_steps=25, seed=0)
    agent, mode = _build_continuous_agent(algo, data)
    returns: list[float] = []
    for ep in range(eval_episodes):
        obs, state = env.reset(seed=eval_seed_base + ep)
        done = False
        total = 0.0
        while not done:
            if mode == "off-policy":
                actions = agent.act(obs, add_noise=False)
            else:
                actions, _, _ = agent.select_actions(obs, state, deterministic=True)
            obs, state, rewards, dones, _ = env.step(actions)
            total += float(np.mean(rewards))
            done = bool(np.any(dones))
        returns.append(total)
    return {"det_return_mean": float(np.mean(returns)), "det_return_std": float(np.std(returns))}


def random_spread_baseline(num_agents: int, eval_episodes: int, eval_seed_base: int) -> dict[str, float]:
    env = SimpleSpreadEnv(num_agents=num_agents, max_steps=25, seed=0)
    returns = []
    for ep in range(eval_episodes):
        env.reset(seed=eval_seed_base + ep)
        done = False
        total = 0.0
        while not done:
            actions = env.rng.uniform(-1.0, 1.0, size=(num_agents, env.action_dim)).astype(np.float32)
            _, _, rewards, dones, _ = env.step(actions)
            total += float(np.mean(rewards))
            done = bool(np.any(dones))
        returns.append(total)
    return {"det_return_mean": float(np.mean(returns)), "det_return_std": float(np.std(returns))}


def oracle_spread_baseline(num_agents: int, eval_episodes: int, eval_seed_base: int) -> dict[str, float]:
    """Simple nearest-landmark PD heuristic (reference upper bound, not learned)."""
    env = SimpleSpreadEnv(num_agents=num_agents, max_steps=25, seed=0)
    returns = []
    for ep in range(eval_episodes):
        env.reset(seed=eval_seed_base + ep)
        done = False
        total = 0.0
        while not done:
            actions = []
            for i in range(num_agents):
                dists = np.linalg.norm(env.landmarks - env.pos[i], axis=1)
                target = env.landmarks[int(np.argmin(dists))]
                a = 3.0 * (target - env.pos[i]) - 2.0 * env.vel[i]
                actions.append(np.clip(a, -1.0, 1.0))
            _, _, rewards, dones, _ = env.step(np.asarray(actions, dtype=np.float32))
            total += float(np.mean(rewards))
            done = bool(np.any(dones))
        returns.append(total)
    return {"return_mean": float(np.mean(returns)), "return_std": float(np.std(returns))}


def run_continuous_one(args, algo: str, seed: int) -> dict[str, Any]:
    run_dir = Path(args.run_root) / f"{algo}_seed{seed}"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "train_continuous.py"),
        "--algo", algo,
        "--env", "simple_spread",
        "--episodes", str(args.episodes),
        "--seed", str(seed),
        "--device", args.device,
        "--hidden", str(args.hidden[0]), str(args.hidden[1]),
        "--log-every", "0",
        "--no-plot",
        "--save-dir", str(run_dir),
    ]
    # Per-agent actors are substantially stronger for MAPPO on this testbed;
    # the shared-actor variant remains available as PPOConfig(share_actor=True).
    if algo == "mappo":
        cmd.append("--no-share-actor")
    metrics_path = run_dir / "metrics.json"
    has_checkpoint = (run_dir / "checkpoint.pt").exists()
    if not args.plot_only:
        if not (args.resume and metrics_path.exists() and has_checkpoint):
            _run(cmd, run_dir / "train.log")
    with open(metrics_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["seed"] = seed
    data["update_history"] = data.get("update_history", [])[-50:]
    data["_run_dir"] = str(run_dir)
    eval_metrics = evaluate_continuous(algo, data, num_agents=3, eval_episodes=args.eval_episodes, eval_seed_base=args.eval_seed_base)
    data.update(eval_metrics)
    w = min(100, len(data["episode_returns"]))
    data["final_train_mean"] = float(np.mean(data["episode_returns"][-w:]))
    data["final_train_std"] = float(np.std(data["episode_returns"][-w:]))
    del data["_run_dir"]
    return data


def evaluate_qmix(agent: QMIX, env: CooperativeGridEnv, eval_episodes: int, eval_seed_base: int) -> dict[str, float]:
    successes, returns, covered = [], [], []
    for ep in range(eval_episodes):
        obs, state = env.reset(seed=eval_seed_base + ep)
        done = False
        total = 0.0
        info = {"all_covered": False, "targets_covered": 0}
        while not done:
            actions = agent.act(obs, epsilon=0.0)
            obs, state, rewards, dones, info = env.step(actions)
            total += float(rewards[0])
            done = bool(dones[0])
        successes.append(float(info["all_covered"]))
        covered.append(float(info["targets_covered"]))
        returns.append(total)
    return {
        "greedy_success_rate": float(np.mean(successes)),
        "greedy_targets_covered": float(np.mean(covered)),
        "greedy_return_mean": float(np.mean(returns)),
        "greedy_return_std": float(np.std(returns)),
    }


def random_grid_baseline(env: CooperativeGridEnv, eval_episodes: int, eval_seed_base: int) -> dict[str, float]:
    successes, returns, covered = [], [], []
    for ep in range(eval_episodes):
        env.reset(seed=eval_seed_base + ep)
        done = False
        total = 0.0
        info = {"all_covered": False, "targets_covered": 0}
        while not done:
            actions = env.rng.integers(0, env.n_actions, size=env.num_agents)
            _, _, rewards, dones, info = env.step(actions)
            total += float(rewards[0])
            done = bool(dones[0])
        successes.append(float(info["all_covered"]))
        covered.append(float(info["targets_covered"]))
        returns.append(total)
    return {
        "success_rate": float(np.mean(successes)),
        "targets_covered": float(np.mean(covered)),
        "return_mean": float(np.mean(returns)),
    }


def run_qmix_one(args, seed: int) -> dict[str, Any]:
    run_dir = Path(args.run_root) / f"qmix_seed{seed}"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "train_qmix.py"),
        "--episodes", str(args.qmix_episodes),
        "--seed", str(seed),
        "--device", args.device,
        "--hidden", str(args.hidden[0]), str(args.hidden[1]),
        "--log-every", "0",
        "--no-plot",
        "--save-dir", str(run_dir),
    ]
    metrics_path = run_dir / "metrics.json"
    has_checkpoint = (run_dir / "checkpoint.pt").exists()
    if not args.plot_only:
        if not (args.resume and metrics_path.exists() and has_checkpoint):
            _run(cmd, run_dir / "train.log")
    with open(metrics_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["seed"] = seed
    data["update_history"] = data.get("update_history", [])[-50:]
    cfg_dict = dict(data["config"])
    cfg_dict["hidden"] = tuple(cfg_dict["hidden"])
    agent = QMIX(QMIXConfig(**cfg_dict))
    agent.load(str(run_dir / "checkpoint.pt"))
    env = CooperativeGridEnv(grid_size=4, num_agents=2, num_targets=2, max_steps=25, distance_coef=0.02, seed=1)
    eval_metrics = evaluate_qmix(agent, env, args.eval_episodes, args.eval_seed_base)
    data.update(eval_metrics)
    rets = data["episode_returns"]
    succ = data["successes"]
    w = min(100, len(rets))
    data["final_train_return"] = float(np.mean(rets[-w:]))
    data["final_train_success_rate"] = float(np.mean(succ[-w:]))
    return data


# ---------------------------------------------------------------------- plots
def _moving_average(x: np.ndarray, window: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    csum = np.cumsum(np.insert(x, 0, 0.0))
    for i in range(len(x)):
        start = max(0, i - window + 1)
        out[i] = (csum[i + 1] - csum[start]) / (i + 1 - start)
    return out


def make_plots(results: dict[str, Any], out_dir: Path, smooth: int = 50) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cont = results.get("continuous", {})
    if cont:
        fig, ax = plt.subplots(figsize=(9, 5))
        for algo in CONTINUOUS_ALGOS:
            runs = cont.get(algo, [])
            if not runs:
                continue
            curves = np.array([np.array(r["episode_returns"], dtype=np.float64) for r in runs])
            # Align lengths before averaging across seeds.
            n = min(curves.shape[1], 2000)
            curves = curves[:, :n]
            mean = np.mean([_moving_average(c, smooth) for c in curves], axis=0)
            std = np.std([_moving_average(c, smooth) for c in curves], axis=0)
            xs = np.arange(1, n + 1)
            ax.plot(xs, mean, label=algo.upper(), linewidth=1.8)
            ax.fill_between(xs, mean - std, mean + std, alpha=0.12)
        ax.axhline(results["baselines"]["simple_spread_random"]["det_return_mean"], color="gray", linestyle="--", linewidth=1, label="random policy")
        ax.axhline(results["baselines"]["simple_spread_oracle"]["return_mean"], color="black", linestyle=":", linewidth=1.2, label="nearest-landmark heuristic")
        ax.set_xlabel("Training episode")
        ax.set_ylabel(f"Episode return (team mean, {smooth}-episode moving average)")
        ax.set_title("Simple Spread (3 agents): learning curves across seeds")
        ax.legend(fontsize=8, ncol=2)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / "continuous_learning_curves.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4.5))
        labels = [a for a in CONTINUOUS_ALGOS if cont.get(a)]
        means = [np.mean([r["det_return_mean"] for r in cont[a]]) for a in labels]
        stds = [np.std([r["det_return_mean"] for r in cont[a]]) for a in labels]
        ax.bar(labels, means, yerr=stds, capsize=4, color=["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3"][: len(labels)])
        ax.axhline(results["baselines"]["simple_spread_random"]["det_return_mean"], color="gray", linestyle="--", linewidth=1, label="random policy")
        ax.axhline(results["baselines"]["simple_spread_oracle"]["return_mean"], color="black", linestyle=":", linewidth=1.2, label="nearest-landmark heuristic")
        ax.set_ylabel("Deterministic evaluation return")
        ax.set_title("Simple Spread: final deterministic evaluation (mean ± std over seeds)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25, axis="y")
        fig.tight_layout()
        fig.savefig(out_dir / "continuous_summary.png", dpi=150)
        plt.close(fig)

    qmix = results.get("qmix", {})
    if qmix:
        runs = qmix.get("runs", [])
        if runs:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
            n = min(len(r["episode_returns"]) for r in runs)
            xs = np.arange(1, n + 1)
            ret_curves = np.array([r["episode_returns"][:n] for r in runs], dtype=np.float64)
            succ_curves = np.array([r["successes"][:n] for r in runs], dtype=np.float64)
            for ax, curves, ylabel, title in [
                (axes[0], ret_curves, "Team return", "QMIX return"),
                (axes[1], succ_curves, "All targets covered", "QMIX success rate"),
            ]:
                sm = np.array([_moving_average(c, 50) for c in curves])
                mean, std = sm.mean(axis=0), sm.std(axis=0)
                ax.plot(xs, mean, linewidth=1.8)
                ax.fill_between(xs, mean - std, mean + std, alpha=0.15)
                ax.set_xlabel("Training episode")
                ax.set_ylabel(f"{ylabel} (50-episode moving average)")
                ax.set_title(title)
                ax.grid(alpha=0.25)
            axes[1].set_ylim(-0.05, 1.05)
            fig.suptitle("Cooperative Grid (2 agents, 4x4): learning curves across seeds")
            fig.tight_layout()
            fig.savefig(out_dir / "qmix_learning_curves.png", dpi=150)
            plt.close(fig)




def write_results_markdown(results: dict[str, Any], out_dir: Path) -> None:
    """Write a compact human-readable summary next to results.json."""
    meta = results.get("meta", {})
    lines = [
        "# Benchmark results",
        "",
        "Generated by `scripts/run_benchmarks.py`.",
        "",
        f"- Seeds: `{meta.get('seeds')}`",
        f"- Continuous episodes per algorithm: `{meta.get('continuous_episodes')}`",
        f"- QMIX episodes: `{meta.get('qmix_episodes')}`",
        f"- Evaluation episodes: `{meta.get('eval_episodes')}` (deterministic policies, held-out reset seeds)",
        f"- Device: `{meta.get('device')}`, hidden sizes: `{meta.get('hidden')}`",
        "",
    ]
    baselines = results.get("baselines", {})
    if baselines:
        lines += ["## Reference baselines", "", "| Task / policy | Metric | Value |", "|---|---|---|"]
        rnd = baselines.get("simple_spread_random", {})
        orc = baselines.get("simple_spread_oracle", {})
        grd = baselines.get("cooperative_grid_random", {})
        if rnd:
            lines.append(f"| Simple Spread random policy | deterministic return | {rnd['det_return_mean']:.3f} ± {rnd['det_return_std']:.3f} |")
        if orc:
            lines.append(f"| Simple Spread nearest-landmark heuristic | return (reference upper bound) | {orc['return_mean']:.3f} ± {orc['return_std']:.3f} |")
        if grd:
            lines.append(f"| Cooperative Grid random policy | greedy success rate | {grd['success_rate']:.3f} |")
        lines.append("")

    cont = results.get("continuous", {})
    if cont:
        lines += [
            "## Simple Spread (3 agents, continuous control)",
            "",
            "| Algorithm | Deterministic eval return (mean ± std over seeds) | Final 100-episode training mean (mean ± std over seeds) |",
            "|---|---|---|",
        ]
        for algo in CONTINUOUS_ALGOS:
            runs = cont.get(algo, [])
            if not runs:
                continue
            eval_means = [r["det_return_mean"] for r in runs]
            train_means = [r["final_train_mean"] for r in runs]
            lines.append(
                f"| {algo.upper()} | {np.mean(eval_means):.3f} ± {np.std(eval_means):.3f} | "
                f"{np.mean(train_means):.3f} ± {np.std(train_means):.3f} |"
            )
        lines += [
            "",
            "Training means include exploration noise (off-policy) or stochastic policy sampling (on-policy); "
            "the deterministic evaluation uses the final checkpoint. MAPPO is evaluated with per-agent actors "
            "(`--no-share-actor`).",
            "",
            "![Continuous learning curves](continuous_learning_curves.png)",
            "",
            "![Continuous summary](continuous_summary.png)",
            "",
        ]

    qmix = results.get("qmix", {})
    if qmix.get("runs"):
        lines += [
            "## Cooperative Grid (QMIX, 2 agents, 4x4 grid)",
            "",
            "| Metric | Mean ± std over seeds |",
            "|---|---|",
        ]
        runs = qmix["runs"]
        succ = [r["greedy_success_rate"] for r in runs]
        ret = [r["greedy_return_mean"] for r in runs]
        tsucc = [r["final_train_success_rate"] for r in runs]
        lines += [
            f"| Greedy evaluation success rate | {np.mean(succ):.3f} ± {np.std(succ):.3f} |",
            f"| Greedy evaluation return | {np.mean(ret):.3f} ± {np.std(ret):.3f} |",
            f"| Final 100-episode training success rate | {np.mean(tsucc):.3f} ± {np.std(tsucc):.3f} |",
            "",
            "![QMIX learning curves](qmix_learning_curves.png)",
            "",
        ]
    (out_dir / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------- main
def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    if args.plot_only and results_path.exists():
        with open(results_path, "r", encoding="utf-8") as f:
            results = json.load(f)
        make_plots(results, out_dir)
        write_results_markdown(results, out_dir)
        print(f"Re-plotted {results_path} -> {out_dir}")
        return results

    t0 = time.time()
    results: dict[str, Any] = {
        "meta": {
            "seeds": args.seeds,
            "continuous_episodes": args.episodes,
            "qmix_episodes": args.qmix_episodes,
            "eval_episodes": args.eval_episodes,
            "eval_seed_base": args.eval_seed_base,
            "hidden": args.hidden,
            "device": args.device,
        },
        "baselines": {
            "simple_spread_random": random_spread_baseline(3, args.eval_episodes, args.eval_seed_base),
            "simple_spread_oracle": oracle_spread_baseline(3, args.eval_episodes, args.eval_seed_base),
        },
        "continuous": {},
    }
    if args.resume and results_path.exists():
        with open(results_path, "r", encoding="utf-8") as f:
            old = json.load(f)
        for algo, runs in old.get("continuous", {}).items():
            results["continuous"][algo] = runs
        if "qmix" in old:
            results["qmix"] = old["qmix"]
        results["baselines"].update(old.get("baselines", {}))
        old_seeds = set(old.get("meta", {}).get("seeds", []))
        results["meta"]["seeds"] = sorted(old_seeds | set(args.seeds))
    print("Baselines:", json.dumps(results["baselines"], indent=2), flush=True)

    def save_partial():
        present_seeds: set[int] = set()
        compute_seconds = 0.0
        for runs in results.get("continuous", {}).values():
            for r in runs:
                if "seed" in r:
                    present_seeds.add(int(r["seed"]))
                compute_seconds += float(r.get("elapsed_seconds", 0.0))
        for r in results.get("qmix", {}).get("runs", []):
            if "seed" in r:
                present_seeds.add(int(r["seed"]))
            compute_seconds += float(r.get("elapsed_seconds", 0.0))
        if present_seeds:
            results["meta"]["seeds"] = sorted(present_seeds)
        results["meta"]["elapsed_seconds"] = round(compute_seconds, 1)
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    if not args.skip_continuous:
        for algo in args.algos:
            existing = {int(r["seed"]): r for r in results["continuous"].get(algo, []) if "seed" in r}
            runs_by_seed: dict[int, dict[str, Any]] = dict(existing)
            for seed in args.seeds:
                if args.resume and seed in existing:
                    results["continuous"][algo] = [runs_by_seed[s] for s in sorted(runs_by_seed)]
                    print(f"[continuous] {algo:6s} seed={seed} reused cached result", flush=True)
                    continue
                t1 = time.time()
                run = run_continuous_one(args, algo, seed)
                runs_by_seed[seed] = run
                results["continuous"][algo] = [runs_by_seed[s] for s in sorted(runs_by_seed)]
                save_partial()
                print(
                    f"[continuous] {algo:6s} seed={seed} det_eval={run['det_return_mean']:.3f} "
                    f"train_final100={run['final_train_mean']:.3f} ({time.time() - t1:.1f}s)",
                    flush=True,
                )

    if not args.skip_qmix:
        env = CooperativeGridEnv(grid_size=4, num_agents=2, num_targets=2, max_steps=25, distance_coef=0.02, seed=0)
        results["baselines"]["cooperative_grid_random"] = random_grid_baseline(env, args.eval_episodes, args.eval_seed_base)
        existing_q = {int(r["seed"]): r for r in results.get("qmix", {}).get("runs", []) if "seed" in r}
        qruns_by_seed: dict[int, dict[str, Any]] = dict(existing_q)
        for seed in args.seeds:
            if args.resume and seed in existing_q:
                results["qmix"] = {"runs": [qruns_by_seed[s] for s in sorted(qruns_by_seed)]}
                print(f"[qmix] seed={seed} reused cached result", flush=True)
                continue
            t1 = time.time()
            run = run_qmix_one(args, seed)
            qruns_by_seed[seed] = run
            results["qmix"] = {"runs": [qruns_by_seed[s] for s in sorted(qruns_by_seed)]}
            save_partial()
            print(
                f"[qmix] seed={seed} greedy_success={run['greedy_success_rate']:.2f} "
                f"greedy_return={run['greedy_return_mean']:.3f} train_final100_success={run['final_train_success_rate']:.2f} "
                f"({time.time() - t1:.1f}s)",
                flush=True,
            )
        qruns = results["qmix"]["runs"]
        results["qmix"]["summary"] = {
            "greedy_success_rate_mean": float(np.mean([r["greedy_success_rate"] for r in qruns])),
            "greedy_success_rate_std": float(np.std([r["greedy_success_rate"] for r in qruns])),
            "greedy_return_mean": float(np.mean([r["greedy_return_mean"] for r in qruns])),
            "greedy_return_std": float(np.std([r["greedy_return_mean"] for r in qruns])),
        }

    save_partial()
    make_plots(results, out_dir)
    write_results_markdown(results, out_dir)
    print(f"Saved {results_path} and plots to {out_dir} in {time.time() - t0:.1f}s")
    return results


if __name__ == "__main__":
    main()
