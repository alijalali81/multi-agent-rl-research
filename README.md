# Multi-Agent RL Research: Tennis Baseline + Modern Cooperative MARL

A private research repository built on top of a preserved **Tennis MADDPG
baseline**, extended with clean from-scratch implementations of modern
multi-agent reinforcement learning algorithms, self-contained testbeds, unit
tests, reproducible training scripts and a research survey.

## Repository layout

```text
.
├── Tennis.ipynb                 # preserved Tennis collaboration/competition baseline
├── checkpoint_*_agent_*.pth     # preserved baseline checkpoints
├── Report.html, result.png      # preserved baseline report and training curve
├── file_path.png                # preserved baseline screenshot
├── marl/                        # from-scratch PyTorch algorithms
│   ├── maddpg.py                # corrected CTDE MADDPG
│   ├── matd3.py                 # MATD3 (twin critics, delay, target smoothing)
│   ├── mappo.py                 # MAPPO / IPPO (GAE, clipping, centralised critic)
│   ├── happo.py                 # HAPPO sequential per-agent updates
│   ├── qmix.py                  # QMIX with monotonic mixing network
│   ├── buffers.py               # joint replay, rollout/GAE, discrete replay
│   ├── networks.py, noise.py, utils.py
├── envs/                        # pure-NumPy testbeds + optional Unity adapter
│   ├── mpe.py                   # SimpleSpreadEnv (3 agents, continuous)
│   ├── grid.py                  # CooperativeGridEnv (discrete)
│   └── tennis_unity.py          # optional adapter for the Unity Tennis binary
├── scripts/
│   ├── train_continuous.py      # train MADDPG/MATD3/MAPPO/IPPO/HAPPO
│   ├── train_qmix.py            # train QMIX on CooperativeGridEnv
│   ├── tennis_experiment.py     # original-vs-new Tennis benchmark on Unity
│   └── run_benchmarks.py        # multi-seed benchmark + plots
├── tests/                       # unittest suite (no pytest required)
├── benchmarks/                  # committed benchmark results and plots
├── RESEARCH.md                  # baseline audit, design notes and 2022–2026 survey
├── requirements.txt
└── runs/                        # local scratch outputs (git-ignored)
```

## Preserved Tennis baseline

`Tennis.ipynb`, its checkpoints, `Report.html`, `result.png` and
`file_path.png` are kept intact as the historical baseline. The saved report
records the environment being solved in **503 episodes** with a 100-episode
average score of **0.50** (per-episode score = maximum summed reward over the
two agents) using the original DDPG-style implementation.

A code audit (details in [`RESEARCH.md`](RESEARCH.md)) found that the baseline
is not a true CTDE MADDPG: critics only see local state/action pairs, replay
entries are per-agent transitions rather than joint transitions, each agent
samples its own batch, and the "OU" noise uses uniform `random.random()`
samples instead of zero-mean Gaussian noise. The new `marl/` package fixes
these issues and provides a common interface for comparison.

The Unity Tennis binary and `unityagents` package are not bundled. Users who
have them can use `envs.tennis_unity.TennisUnityEnv` (set `TENNIS_ENV_PATH`).
The new algorithms are trained and tested on the built-in NumPy testbeds, so
no Unity installation is required.

## Implemented algorithms

| Algorithm | Type | Highlights |
|---|---|---|
| **MADDPG** | off-policy, continuous | Centralised critics over global state + joint actions, joint replay buffer, target networks, Gaussian OU/Gaussian exploration noise |
| **MATD3** | off-policy, continuous | Twin centralised critics, clipped double-Q targets, delayed actor/target updates, target policy smoothing |
| **MAPPO** | on-policy, continuous | GAE, PPO clipping, advantage normalisation, centralised value function with optional agent IDs, shared or per-agent actors |
| **IPPO** | on-policy, continuous | Independent PPO with local observations, local critics and per-agent actors |
| **HAPPO** | on-policy, continuous | Sequential random-order per-agent updates with preceding-agent likelihood-ratio products |
| **QMIX** | off-policy, discrete | Per-agent Q-networks and monotonic mixing network with non-negative hypernetwork weights |

### Built-in testbeds

* **`SimpleSpreadEnv`** (`envs/mpe.py`): 3 agents, 18-D local observations,
  2-D continuous actions in `[-1, 1]`, 54-D global state, 25-step episodes,
  shared cooperative reward (landmark coverage + collision penalty).
* **`CooperativeGridEnv`** (`envs/grid.py`): discrete cooperative grid-world
  where 2 agents must jointly cover all target cells; shared reward with
  target coverage and optional dense distance shaping. The QMIX training script
  defaults to a 4×4 grid with 25-step episodes and `gamma=0.8`.

## Setup

Tested with Python 3.12 and PyTorch 2.x (CPU is sufficient; MPS/CUDA are
supported when available).

```bash
python3 -m pip install -r requirements.txt
```

`requirements.txt` lists `numpy>=1.26`, `torch>=2.2` and `matplotlib>=3.8`.
`unityagents` is only needed for the optional Unity Tennis adapter.

## Training

Train a continuous-control algorithm on `SimpleSpreadEnv`:

```bash
python3 scripts/train_continuous.py --algo maddpg --episodes 2000 --seed 0
python3 scripts/train_continuous.py --algo matd3  --episodes 2000 --seed 0
python3 scripts/train_continuous.py --algo mappo --no-share-actor --episodes 2000 --seed 0
python3 scripts/train_continuous.py --algo ippo  --episodes 2000 --seed 0
python3 scripts/train_continuous.py --algo happo --episodes 2000 --seed 0
```

Notes:

* `--hidden 128 128`, `--device cpu`, etc. are configurable; see `--help`.
* MAPPO supports shared or per-agent actors (`--share-actor` /
  `--no-share-actor`), optional actor agent IDs (`--actor-id`), and optional
  value clipping (`--value-clip`). Per-agent actors performed notably better
  on `SimpleSpreadEnv`.
* Off-policy runs support noise annealing (`--noise-anneal-steps`) and
  `--noise-type {ou,gaussian}`.
* Outputs (`metrics.json`, `checkpoint.pt`, `learning_curve.png`) go to
  `runs/<algo>_<env>_seed<seed>/` unless `--save-dir` is given.

Train QMIX on the cooperative grid-world:

```bash
python3 scripts/train_qmix.py --episodes 800 --seed 0
```

Optional Unity Tennis run (requires `unityagents` and the Unity binary):

```bash
# train one algorithm through the generic trainer
TENNIS_ENV_PATH=/path/to/Tennis.app python3 scripts/train_continuous.py \
  --algo maddpg --env tennis --episodes 1000 --hidden 164 164

# full original-notebook vs new-algorithms benchmark (seeds 0 1 2, 1000 episodes,
# 100 deterministic held-out evaluation episodes, eval env seed 1000)
TENNIS_ENV_PATH=/path/to/Tennis.app python3 scripts/tennis_experiment.py benchmark \
  --algos original maddpg matd3 mappo ippo happo --seeds 0 1 2 \
  --episodes 1000 --eval-episodes 100 --eval-seed 1000
```

`scripts/tennis_experiment.py` recreates the notebook baseline (local critics,
per-agent replay buffer, uniform `random.random()` OU noise, BatchNorm,
`gamma=1`, `lr=2e-4`, `hidden=164`) and runs the new algorithms through
`scripts/train_continuous.py`. MADDPG/MATD3 use the same architecture and
optimizer settings as the baseline so the comparison isolates the algorithmic
changes; the PPO-family methods use the repository defaults (`hidden=128`,
`gamma=0.99`, `lr_actor=3e-4`, `lr_critic=1e-3`, 512-step rollouts, 4 PPO
epochs). On Apple Silicon the macOS x86_64 `Tennis.app` runs under Rosetta 2;
evaluation is run in a fresh process per checkpoint with deterministic actions
and `train_mode=True` for speed (verified identical to `train_mode=False` on
the first six seed-1000 episodes of the preserved checkpoint).

## Benchmarks

Run the multi-seed benchmark (results and plots are written to
`benchmarks/`):

```bash
python3 scripts/run_benchmarks.py --seeds 0 1 --episodes 2000 --qmix-episodes 800 --eval-episodes 30
```

### Committed benchmark snapshot

Results below come from `benchmarks/results.json` (also rendered in
[`benchmarks/RESULTS.md`](benchmarks/RESULTS.md)): 2 seeds (`0, 1`), 2,000
training episodes per continuous algorithm, and deterministic evaluation over 30
held-out reset seeds. Values are mean ± std over seeds.

**Simple Spread (3 agents, continuous control, 25-step episodes)**

| Policy | Deterministic eval return |
|---|---|
| Nearest-landmark heuristic (reference upper bound, not learned) | -7.42 ± 2.04 |
| Random policy | -19.18 ± 1.76 |
| **MADDPG** | **-11.98 ± 0.26** |
| MATD3 | -15.77 ± 1.16 |
| MAPPO (per-agent actors) | -14.37 ± 3.57 |
| IPPO | -18.62 ± 0.49 |
| HAPPO | -15.27 ± 3.46 |

**Cooperative Grid (QMIX, 2 agents, 4×4 grid, 800 episodes)**

| Policy | Metric |
|---|---|
| Random policy | 53.3% success rate |
| QMIX greedy evaluation | 91.7% ± 1.7% success, return 3.52 ± 0.02 |
| QMIX final 100 training episodes | 96.5% ± 0.5% success |

![Continuous learning curves](benchmarks/continuous_learning_curves.png)

![QMIX learning curves](benchmarks/qmix_learning_curves.png)

Interpretation: on this small, low-dimensional navigation testbed, corrected
MADDPG learns the most consistently within 2,000 episodes. HAPPO and MAPPO
both reach roughly -11 on seed 0 but one of the two seeds fails to converge
within this budget, so their seed variance is large; a longer budget and more
seeds are needed before drawing general conclusions. MATD3's stabilisation
tricks do not pay off on this short-horizon task at this budget, whereas QMIX
clearly solves the discrete cooperative grid-world. See
[`RESEARCH.md`](RESEARCH.md) for limitations and the survey.

### Unity Tennis benchmark: original notebook vs new algorithms

Full details are in [`benchmarks/tennis_results.md`](benchmarks/tennis_results.md)
(raw data in [`benchmarks/tennis_results.json`](benchmarks/tennis_results.json)).
Protocol: 3 training seeds (`0, 1, 2`), 1,000 episodes per algorithm, and
deterministic evaluation of each final checkpoint over 100 held-out episodes
with fresh environment seed `1000`. The training seed controls both the Unity
environment and all RNGs (the notebook's fixed `random_seed=10` is replaced by
the run seed). Episode score is the notebook convention,
`max(sum of agent rewards)`; `episodes_to_solve` is the first episode where
its 100-episode rolling mean reaches `0.5`.

| Policy | Seeds solved (of 3) | Episodes to solve (seeds 0,1,2) | Deterministic eval score (mean ± std over seeds) |
|---|---:|---|---:|
| Original notebook baseline (faithful re-run) | 0/3 | —, —, — | 0.010 ± 0.008 |
| Corrected MADDPG | 0/3 | —, —, — | 0.016 ± 0.022 |
| MATD3 | 0/3 | —, —, — | 0.000 ± 0.000 |
| MAPPO (per-agent actors) | 0/3 | —, —, — | **0.042 ± 0.026** |
| IPPO | 0/3 | —, —, — | 0.029 ± 0.017 |
| HAPPO | 0/3 | —, —, — | 0.023 ± 0.016 |
| Preserved original published checkpoint | n/a | n/a (historical notebook: 503) | **0.686 ± 1.062** |

An em dash (—) means the training rolling-100 score never reached `0.5`
within the 1,000-episode budget. The last row is not a new training run: it is
the preserved `checkpoint_actor_agent_*.pth` from the original submission,
evaluated under the same deterministic protocol (23% of its evaluation
episodes scored ≥ 0.5; median 0.1; max 2.7).

**Interpretation and caveats.** None of the 1,000-episode fixed-seed runs
solved Tennis, and all re-runs remain close to the initial policy (per-episode
training scores almost never exceed 0.1–0.2). Among the re-runs, MAPPO has the
highest mean evaluation score and corrected MADDPG/MATD3 show large seed
variance (MATD3 did not learn at all on this budget), so no new algorithm beats
the original policy in this comparison. The preserved checkpoint from the
original submission is far stronger than any 1,000-episode re-run, confirming
that the original notebook did learn a useful Tennis policy at some point. The
historical claim of solving in 503 episodes was not reproduced by the faithful
local re-run; likely contributing factors are the modern PyTorch/Unity stack,
CPU-only training, and replacing the notebook's fixed seed-10 run with seeds
0–2. Longer training budgets or per-algorithm tuning on Tennis are needed
before drawing conclusions about the relative merits of the new algorithms on
this environment.

![Tennis learning curves](benchmarks/tennis_learning_curves.png)

![Tennis evaluation summary](benchmarks/tennis_eval_summary.png)

## Tests

The unit tests use only the standard library `unittest` runner and cover
environment contracts, noise statistics, replay/rollout buffers and GAE,
centralised critic dimensions, parameter updates and target sync, save/load
round-trips, QMIX monotonicity, and end-to-end training smoke tests:

```bash
python3 -m unittest discover -s tests -v
```

## Research survey

[`RESEARCH.md`](RESEARCH.md) contains the baseline audit, implementation
design notes, limitations and a survey of 2022–2026 MARL research, including
MAPPO/IPPO, HAPPO/HARL, MATD3, QMIX, scaling and benchmark work (CAMAR, HeMAC),
recent policy-gradient and exploration methods (ACPO, quality-aware
exploration), inference-time coordination (ATLAS/COMPASS), and LLM-agent RL
(MARFT, MAPoRL, MAGRPO).
