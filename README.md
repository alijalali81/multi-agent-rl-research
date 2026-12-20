# Multi-Agent RL Research: Tennis Baseline + Modern Cooperative MARL

[![Tests](https://github.com/alijalali81/multi-agent-rl-research/actions/workflows/tests.yml/badge.svg)](https://github.com/alijalali81/multi-agent-rl-research/actions/workflows/tests.yml)

A reproducible research codebase for cooperative multi-agent reinforcement
learning (MARL), built around a preserved **Unity Tennis** baseline and clean,
from-scratch PyTorch implementations of **MADDPG**, **MATD3**, **MAPPO**,
**IPPO**, **HAPPO** and **QMIX**. It includes pure-NumPy testbeds, deterministic
evaluation, multi-seed benchmarks, unit tests, training scripts and a
2022–2026 research survey.

The repository has two goals:

1. **Preserve and audit the original Tennis solution.** The notebook,
   checkpoints and report are kept intact, and the notebook's implementation is
   recreated faithfully so its behaviour can be studied.
2. **Provide a clean modern baseline set.** Every algorithm is implemented from
   first principles with a shared interface, explicit configuration objects,
   seeded RNGs, checkpointing and reproducible evaluation.

## Contents

- [Highlights](#highlights)
- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [Problem setting and notation](#problem-setting-and-notation)
- [Environments](#environments)
- [Preserved Tennis baseline and audit](#preserved-tennis-baseline-and-audit)
- [Methods](#methods)
  - [MADDPG](#maddpg)
  - [MATD3](#matd3)
  - [MAPPO](#mappo)
  - [IPPO](#ippo)
  - [HAPPO](#happo)
  - [QMIX](#qmix)
  - [Shared components](#shared-components)
  - [Method comparison](#method-comparison)
- [Training](#training)
- [Evaluation protocol and benchmark results](#evaluation-protocol-and-benchmark-results)
- [Reproducing the benchmarks](#reproducing-the-benchmarks)
- [Tests](#tests)
- [Research notes and references](#research-notes-and-references)
- [Limitations and future work](#limitations-and-future-work)

## Highlights

- **Corrected CTDE MADDPG** with centralised critics over the global state and
  joint action, a shared joint-transition replay buffer, target networks and
  zero-mean Gaussian/OU exploration noise.
- **MATD3** with twin centralised critics, clipped double-Q targets, delayed
  policy updates and target policy smoothing.
- **MAPPO / IPPO** with GAE, PPO clipping, advantage normalisation, optional
  value clipping, shared or per-agent actors, optional agent IDs and a
  centralised or local critic.
- **HAPPO** with sequential random-order per-agent updates and the multi-agent
  advantage-decomposition likelihood-ratio product.
- **QMIX** with per-agent Q-networks and a monotonic hypernetwork mixing
  network for discrete cooperative tasks.
- **Three testbeds:** `SimpleSpreadEnv` (continuous), `CooperativeGridEnv`
  (discrete), and an optional Unity Tennis adapter.
- **Committed benchmark results** for Simple Spread, QMIX and Unity Tennis,
  including a faithful re-run of the original notebook baseline and an
  evaluation of its preserved published checkpoint.
- **44 unit tests** covering environments, buffers, noise, update rules,
  target synchronisation, checkpoint round-trips, monotonicity and end-to-end
  training smoke tests.

## Repository layout

```text
.
├── Tennis.ipynb                 # preserved original Tennis notebook
├── checkpoint_*_agent_*.pth     # preserved original actor/critic checkpoints
├── Report.html, result.png      # preserved original report and training curve
├── file_path.png                # preserved original screenshot
├── marl/                        # from-scratch PyTorch MARL algorithms
│   ├── maddpg.py                # corrected CTDE MADDPG
│   ├── matd3.py                 # MATD3 stabilisation tricks
│   ├── mappo.py                 # MAPPO and IPPO
│   ├── happo.py                 # HAPPO sequential updates
│   ├── qmix.py                  # QMIX value factorisation
│   ├── buffers.py               # joint replay, rollout/GAE, discrete replay
│   ├── networks.py              # actors, critics, value and Gaussian policies
│   ├── noise.py                 # Gaussian and Gaussian-OU exploration
│   └── utils.py                 # seeding, device, init and target updates
├── envs/                        # pure-NumPy testbeds + optional Unity adapter
│   ├── mpe.py                   # SimpleSpreadEnv
│   ├── grid.py                  # CooperativeGridEnv
│   └── tennis_unity.py          # optional Unity Tennis adapter
├── scripts/
│   ├── train_continuous.py      # train MADDPG/MATD3/MAPPO/IPPO/HAPPO
│   ├── train_qmix.py            # train QMIX on CooperativeGridEnv
│   ├── tennis_experiment.py     # original-vs-new Tennis benchmark
│   └── run_benchmarks.py        # multi-seed Simple Spread + QMIX benchmark
├── tests/                       # standard-library unittest suite
├── benchmarks/                  # committed results, JSON and plots
├── RESEARCH.md                  # baseline audit, design notes and survey
├── requirements.txt
└── runs/                        # local scratch outputs (git-ignored)
```

## Quick start

Tested with Python 3.12 and PyTorch 2.x. CPU is sufficient; CUDA and Apple MPS
are supported by PyTorch when available.

```bash
git clone https://github.com/alijalali81/multi-agent-rl-research.git
cd multi-agent-rl-research

python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt

# Run the full unit-test suite.
python3 -m unittest discover -s tests

# Train one algorithm on the built-in continuous testbed.
python3 scripts/train_continuous.py --algo maddpg --episodes 300 --seed 0
```

Outputs are written to `runs/<algo>_<env>_seed<seed>/` by default:
`metrics.json`, `checkpoint.pt` and `learning_curve.png`.

## Problem setting and notation

We consider a cooperative multi-agent task with `N` agents. At each step:

- agent `i` observes a local observation `o_i` (dimension `obs_dim`);
- agent `i` chooses a continuous action `a_i ∈ [-1, 1]^{action_dim}` or a
  discrete action `a_i ∈ {0, ..., A-1}`;
- the environment returns per-agent rewards `r_i`, next observations `o'_i`
  and per-agent done flags `d_i`;
- the global state `s` is the concatenation of all local observations by
  default, so `state_dim = N * obs_dim`.

The built-in environments use a shared team reward, i.e. `r_1 = ... = r_N`.
Tennis returns per-agent rewards and is scored with the notebook convention
`max_i(sum_t r_i,t)`.

Most methods use **centralised training with decentralised execution (CTDE)**:
critics or value functions may see the global state and joint actions during
training, while each actor executes using only its local observation. Off-policy
methods store joint transitions

```text
(o_1, ..., o_N, s, a_1, ..., a_N, r_1, ..., r_N, o'_1, ..., o'_N, s', d_1, ..., d_N)
```

in one shared replay buffer. On-policy methods store fixed-horizon rollouts and
compute GAE advantages per agent.

## Environments

### `SimpleSpreadEnv` — continuous cooperative navigation

`envs/mpe.py` is a pure-NumPy MPE-style `simple_spread` task. With the default
three agents:

| Property | Value |
|---|---|
| Agents | 3 |
| Local observation | 18-D: own position/velocity, landmark-relative positions, teammate-relative positions/velocities |
| Global state | 54-D (concatenated local observations) |
| Action | 2-D continuous velocity in `[-1, 1]` |
| Episode length | 25 steps |
| Reward | Shared `-mean(min distance from each landmark to its nearest agent) - 0.05 * collisions` |
| Dynamics | Damped double integrator: `v ← 0.8 v + 0.2 a`, `p ← p + 0.1 v`, clipped to the world |

Landmarks and agents are randomly placed on rings at every reset. The task
requires the agents to spread out and cover all landmarks, so it exposes
coordination and credit assignment while remaining CPU-friendly.

```python
from envs import SimpleSpreadEnv

env = SimpleSpreadEnv(num_agents=3, max_steps=25, seed=0)
obs, state = env.reset()
obs, state, rewards, dones, info = env.step(env.rng.uniform(-1, 1, size=(3, 2)))
```

### `CooperativeGridEnv` — discrete cooperative grid-world

`envs/grid.py` is a small discrete task where agents must jointly visit all
target cells. The training script defaults to a `4×4` grid, 2 agents, 2 targets
and 25-step episodes.

| Property | Value |
|---|---|
| Actions | 5: stay, up, down, left, right |
| Observation | One-hot agent cell, target-relative positions, teammate-relative positions, target-covered flags |
| Global state | One-hot agent cells, one-hot target cells, covered flags |
| Reward | `+1` per newly covered target, `-0.01` per step, `+2` completion bonus, optional dense distance shaping |
| Success | All targets covered |
| Episode length | 25 steps in the training script |

This environment is used by QMIX because value factorisation requires discrete
actions.

### `TennisUnityEnv` — optional Unity Tennis adapter

`envs/tennis_unity.py` wraps the original Unity ML-Agents Tennis binary behind
the same batched API. It requires the optional `unityagents` package and the
Tennis executable; neither is bundled here. Set `TENNIS_ENV_PATH` to the
environment binary:

```bash
export TENNIS_ENV_PATH=/path/to/Tennis.app   # macOS
# or /path/to/Tennis.x86_64 on Linux
```

Tennis has 2 agents, 24-D stacked observations, 2-D continuous actions and
variable-length episodes. On Apple Silicon the macOS x86_64 binary runs under
Rosetta 2.

## Preserved Tennis baseline and audit

`Tennis.ipynb`, its checkpoints, `Report.html`, `result.png` and
`file_path.png` are kept intact as the historical baseline. The report records
the environment being solved in **503 episodes** with a 100-episode average
score of **0.50**, where the per-episode score is the maximum summed reward over
the two agents.

Reading the notebook shows that the implementation, although named `MADDPG`, is
closer to **independent DDPG with a shared replay buffer** than to the CTDE
algorithm from Lowe et al. (2017):

| Aspect | Original notebook | Correct CTDE MADDPG | This repository |
|---|---|---|---|
| Critic input | Local `state_size + action_size` (24 + 2) per agent | Global state + joint action | `state_dim + N * action_dim` centralised critic |
| Replay data | One buffer, but each entry is a single-agent transition `(s_i, a_i, r_i, s'_i, d_i)` | Joint transitions for all agents | `MultiAgentReplayBuffer` with joint transitions |
| Sampling | Each agent samples its own minibatch | Shared joint minibatch | One joint batch per update |
| Exploration | Uniform `random.random()` inside the OU update, i.e. non-zero-mean noise | Zero-mean Gaussian or Gaussian OU | `GaussianOUNoise` / `GaussianNoise` |
| Discount | `GAMMA = 1` | Usually 0.95–0.99 | Configurable; default 0.95 |
| Targets | No target policy smoothing or twin critics | Target actors and critics; MATD3 adds twin critics and smoothing | MADDPG uses all target actors; MATD3 adds TD3 stabilisation |
| Networks | BatchNorm actor/critic, hidden `164×164` | Standard MLPs | Standard MLPs without BatchNorm |

Other observations from the audit:

- The notebook's `MADDPG.step` samples one batch per outer agent loop and calls
  `learn` on **all** agents with that batch, so each environment step applies
  two sampled batches to both agents (four agent updates per step).
- The original report's 503-episode solve is a preserved historical claim. The
  local fixed-seed re-run does **not** reproduce it; see
  [Unity Tennis results](#unity-tennis-results).
- `scripts/tennis_experiment.py` recreates the notebook classes and training
  loop. The recreated actor/critic state dicts and a synthetic `learn()` update
  were checked to be bit-identical to the notebook classes.

## Methods

### MADDPG

**Multi-Agent Deep Deterministic Policy Gradient** (Lowe et al., 2017) is an
off-policy actor-critic method for continuous cooperative, competitive or mixed
tasks. Each agent has a deterministic actor `μ_i(o_i)` and a centralised critic
`Q_i(s, a_1, ..., a_N)`. The critic is only used during training; execution is
decentralised.

**Critic target.** For agent `i`, the one-step target is

```text
y_i = r_i + γ (1 - d_i) Q'_i(s', μ'_1(o'_1), ..., μ'_N(o'_N))
```

and the critic minimises

```text
L_Q_i = E[(Q_i(s, a_1, ..., a_N) - y_i)^2].
```

**Actor objective.** Agent `i` maximises its own critic value with respect to
its own action only:

```text
L_μ_i = -E[Q_i(s, μ_1(o_1), ..., μ_i(o_i), ..., μ_N(o_N))].
```

The actions of the other agents are detached from the gradient. Target actors
and critics are updated softly:

```text
θ' ← τ θ + (1 - τ) θ'.
```

**Implementation notes.**

- One shared `MultiAgentReplayBuffer` stores joint transitions.
- Each agent owns an actor, a centralised critic and their target copies.
- Exploration uses zero-mean Gaussian noise or a Gaussian Ornstein–Uhlenbeck
  process, reset at episode boundaries.
- Gradient clipping is applied to actor and critic updates.
- `OffPolicyConfig` defaults: hidden `(128, 128)`, `gamma=0.95`, `tau=0.01`,
  `lr_actor=lr_critic=1e-3`, batch 256, warmup 256, buffer 100k, OU noise with
  `theta=0.15`, `sigma=0.2`, grad clip 1.0.

**Strengths and limitations.** MADDPG handles continuous actions and
non-stationary multi-agent dynamics through centralised critics, but can be
sample-inefficient and sensitive to critic overestimation. It is the basis for
MATD3 in this repository.

### MATD3

**Multi-Agent Twin Delayed DDPG** (Ackermann et al., 2019) adds three TD3
stabilisation mechanisms to MADDPG:

1. **Twin centralised critics.** Each agent has two critics `Q_i^(1)` and
   `Q_i^(2)`. The target uses the minimum:

   ```text
   y_i = r_i + γ (1 - d_i) min(Q_i^(1)'(s', a'), Q_i^(2)'(s', a')).
   ```

   The critic loss is the sum of the two MSE losses.

2. **Target policy smoothing.** Gaussian noise is added to the next joint
   action and clipped:

   ```text
   a' ← clip(a' + clip(ε, -c, c), -1, 1),   ε ~ N(0, σ²).
   ```

3. **Delayed updates.** Actors and target networks are updated every
   `policy_delay` critic updates (default 2), reducing the coupling between
   critic and actor errors.

**Implementation notes.**

- `MATD3Config` extends `OffPolicyConfig` with `policy_delay=2`,
  `target_noise=0.2`, `target_noise_clip=0.5`, `use_twin_critics=True`.
- `MATD3` is a thin subclass of `MADDPG`; the critic update and actor-update
  branch select the twin-critic and delay behaviour from the config.
- The shared replay buffer, centralised critics and decentralised actors are
  otherwise the same as MADDPG.

**Strengths and limitations.** MATD3 usually reduces overestimation and
stabilises training, at the cost of an extra critic and slower actor updates. On
short-horizon Simple Spread, the extra conservatism did not improve results at
the tested budget (see the benchmark table).

### MAPPO

**Multi-Agent PPO** (Yu et al., 2022) is an on-policy CTDE method. Each agent
has a stochastic Gaussian policy `π_θ_i(a_i | o_i)`, and a centralised value
function `V_φ(s, i)` is used during training. Execution is decentralised.

**Clipped policy objective.** For each agent (and each timestep),

```text
ρ_i = π_θ_i(a_i | o_i) / π_θ_old_i(a_i | o_i)

L^CLIP(θ) = E[min(ρ_i A_i, clip(ρ_i, 1 - ε, 1 + ε) A_i)].
```

An entropy bonus encourages exploration, and the value function minimises

```text
L_V(φ) = E[(V_φ(s, i) - R_i)^2],
```

where `R_i` is the GAE return. The implementation can optionally clip value
updates in the same style as PPO.

**GAE.** Advantages are computed backwards over each rollout:

```text
δ_t = r_t + γ (1 - d_t) V(s_{t+1}) - V(s_t)
A_t = δ_t + γ λ (1 - d_t) A_{t+1}
R_t = A_t + V(s_t).
```

**Architecture options.**

- `critic_centralized=True`: the critic sees the global state; otherwise it sees
  the local observation (IPPO).
- `share_actor=True`: one actor is shared by all agents; `False` gives each
  agent its own actor.
- `actor_id` appends a one-hot agent ID to the actor input; `critic_id` does the
  same for the critic (enabled by default for heterogeneous credit assignment).
- Actions come from a tanh-squashed Gaussian; log-probabilities include the
  tanh change-of-variables correction.

**Implementation notes.**

- `PPOConfig` defaults: hidden `(128, 128)`, `gamma=0.99`, `gae_lambda=0.95`,
  `clip_coef=0.2`, `ent_coef=0.01`, `vf_coef=1.0`, `lr_actor=3e-4`,
  `lr_critic=1e-3`, 4 PPO epochs, minibatch 256, rollout 512, advantage
  normalisation, grad clip 0.5.
- `RolloutBuffer` stores `(obs, state, actions, log_probs, rewards, dones,
  values)` and flattens the time and agent dimensions for minibatching.
- The Simple Spread benchmark uses per-agent actors (`--no-share-actor`) because
  they performed better there; shared actors remain available.

**Strengths and limitations.** MAPPO is stable and simple but on-policy, so it
needs many environment interactions. Its performance depends strongly on
rollout length, minibatch size, clipping and actor-sharing choices.

### IPPO

**Independent PPO** (de Witt et al., 2020) is the fully decentralised variant:
each agent has its own actor and its own **local** critic, and no global state
or agent ID is used. It is a strong baseline that tests whether centralised
training actually helps.

`IPPOConfig` overrides the MAPPO defaults:

```text
critic_centralized = False
share_actor       = False
critic_id         = False
```

The PPO objective, GAE, clipping, entropy bonus and value loss are identical to
MAPPO. IPPO is simpler and scales naturally to heterogeneous teams, but it
suffers more from non-stationarity and credit assignment because each critic
only sees a local view.

### HAPPO

**Heterogeneous-Agent PPO** (Kuba et al., 2022; HARL) performs **sequential**
per-agent updates in a random order. The key idea is the multi-agent advantage
decomposition. If the update order is `i_1, ..., i_N`, the objective for agent
`i_m` uses the likelihood-ratio product of all agents already updated:

```text
M^{i_1:m}(s, a) =
    (∏_{k < m} π^{i_k}_new(a^{i_k} | o^{i_k}) / π^{i_k}_old(a^{i_k} | o^{i_k}))
    * A^{i_m}_old(s, a).
```

In the clipped PPO approximation, the surrogate multiplier for agent `i_m` is

```text
(∏_{k < m} ρ_{i_k}) * A_{i_m},
```

where `ρ` is the probability ratio. Agents are updated one at a time; once an
agent has been updated, its new policy is used in the ratio product for
subsequent agents.

**Implementation notes.**

- `HAPPOConfig` defaults match MAPPO: hidden `(128, 128)`, `gamma=0.99`,
  `gae_lambda=0.95`, `clip_coef=0.2`, `ent_coef=0.01`, 4 PPO epochs, rollout
  512, minibatch 256.
- Every agent has a separate actor and optimizer, supporting heterogeneous
  observation/action spaces in principle.
- The critic is centralised and receives an optional one-hot agent ID.
- The update order is randomly permuted each training iteration.
- The implementation uses PPO clipping rather than a full HATRPO trust-region
  line search.

**Strengths and limitations.** HAPPO combines decentralised execution with
monotonic-improvement-style sequential updates and often improves coordination
over independent PPO. The guarantee is approximate here because the objective
uses PPO clipping instead of an exact trust region.

### QMIX

**QMIX** (Rashid et al., 2018) is an off-policy value-factorisation method for
discrete cooperative tasks. Each agent has a Q-network `Q_i(o_i, a_i)`, and a
mixing network combines the per-agent values into a joint action-value
`Q_tot(s, a)`.

**Monotonic mixing.** The mixer is conditioned on the global state and produces
non-negative weights via `abs`:

```text
Q_tot(s, a) = f_s(Q_1(o_1, a_1), ..., Q_N(o_N, a_N)),

∂Q_tot / ∂Q_i ≥ 0  for all i.
```

Monotonicity ensures that an argmax over each agent's `Q_i` is consistent with
an argmax over `Q_tot`, enabling decentralised greedy action selection.

**Training.** QMIX minimises the TD loss

```text
L(θ) = E[(Q_tot(s, a) - y)^2],

y = r + γ (1 - d) Q_tot'(s', argmax_a Q_tot'(s', a)),
```

using a target network, a shared replay buffer, epsilon-greedy exploration and
periodic hard target updates. An optional double-Q variant selects next actions
with the online network and evaluates them with the target network.

**Implementation notes.**

- `QMIXConfig` defaults: hidden `(64, 64)`, mixing embedding 32, `gamma=0.99`,
  `lr=5e-4`, batch 32, buffer 50k, warmup 200, target update interval 200,
  epsilon from 1.0 to 0.05 over 5000 steps, grad clip 5.0.
- `scripts/train_qmix.py` defaults to a `4×4` grid, 2 agents, 2 targets,
  25-step episodes and `gamma=0.8`.
- The mixer uses state-conditioned hypernetworks for both mixing layers.

**Strengths and limitations.** QMIX is sample-efficient for discrete tasks and
learns decentralised greedy policies, but the monotonicity constraint limits the
class of joint value functions it can represent. This implementation is the
feed-forward variant, not recurrent QMIX.

### Shared components

**Networks (`marl/networks.py`).**

- `DeterministicActor`: MLP with ReLU hidden layers and a tanh-bounded output.
- `QNetwork`: centralised critic taking `[state, joint_action]`.
- `TwinQNetwork`: two independent `QNetwork` critics.
- `ValueNetwork`: state-value MLP for PPO-family methods.
- `GaussianPolicy`: tanh-squashed Gaussian with learnable log-std and correct
  log-probability correction.

**Buffers (`marl/buffers.py`).**

- `MultiAgentReplayBuffer`: joint transitions with per-agent rewards and done
  flags; uniform sampling; seeded RNG.
- `RolloutBuffer`: fixed-horizon on-policy storage, per-agent GAE and
  time×agent flattening.
- `DiscreteReplayBuffer`: shared team-reward transitions for QMIX.

**Noise (`marl/noise.py`).**

- `GaussianNoise`: independent zero-mean Gaussian action noise.
- `GaussianOUNoise`: discretised Ornstein–Uhlenbeck process driven by zero-mean
  Gaussian increments; reset at episode boundaries.

**Utilities (`marl/utils.py`).**

- `set_seed` seeds Python, NumPy and PyTorch.
- `resolve_device`, `layer_init`, `soft_update` and `hard_update` are shared by
  all algorithms.

### Method comparison

| Method | Policy | Action space | Critic / value | Replay | Exploration | Key idea |
|---|---|---|---|---|---|---|
| **MADDPG** | Off-policy | Continuous | Centralised `Q_i(s, a_1..N)` | Joint replay | Gaussian / OU | CTDE actor-critic with joint-action critics |
| **MATD3** | Off-policy | Continuous | Twin centralised critics | Joint replay | Gaussian / OU | Clipped double-Q, delay and target smoothing |
| **MAPPO** | On-policy | Continuous | Centralised `V(s, i)` (optional local) | Rollouts + GAE | Stochastic Gaussian policy | PPO clipping with centralised value |
| **IPPO** | On-policy | Continuous | Local `V(o_i)` | Rollouts + GAE | Stochastic Gaussian policy | Fully independent PPO baseline |
| **HAPPO** | On-policy | Continuous | Centralised `V(s, i)` | Rollouts + GAE | Stochastic Gaussian policy | Sequential updates with ratio products |
| **QMIX** | Off-policy | Discrete | Per-agent `Q_i(o_i, a_i)` + monotonic mixer | Discrete replay | ε-greedy | Value factorisation with monotonic mixing |

## Training

### Continuous-control algorithms

```bash
# MADDPG
python3 scripts/train_continuous.py --algo maddpg --env simple_spread \
  --episodes 2000 --seed 0

# MATD3
python3 scripts/train_continuous.py --algo matd3 --env simple_spread \
  --episodes 2000 --seed 0

# MAPPO with per-agent actors (used in the benchmark)
python3 scripts/train_continuous.py --algo mappo --env simple_spread \
  --no-share-actor --episodes 2000 --seed 0

# MAPPO with a shared actor
python3 scripts/train_continuous.py --algo mappo --env simple_spread \
  --share-actor --episodes 2000 --seed 0

# IPPO
python3 scripts/train_continuous.py --algo ippo --env simple_spread \
  --episodes 2000 --seed 0

# HAPPO
python3 scripts/train_continuous.py --algo happo --env simple_spread \
  --episodes 2000 --seed 0
```

Useful flags:

| Flag | Meaning |
|---|---|
| `--episodes` | Number of training episodes |
| `--seed` | Seed for Python, NumPy, PyTorch and the environment |
| `--device` | `cpu`, `cuda`, `mps`, etc. |
| `--hidden 128 128` | Hidden layer widths |
| `--gamma`, `--lr-actor`, `--lr-critic` | Shared optimizer/discount overrides |
| `--batch-size`, `--warmup-steps`, `--buffer-size` | Off-policy replay settings |
| `--tau`, `--exploration-noise`, `--noise-type` | Off-policy target/exploration settings |
| `--policy-delay`, `--target-noise`, `--target-noise-clip` | MATD3 / TD3-style settings |
| `--noise-anneal-steps` | Linearly decay off-policy exploration noise |
| `--rollout-steps`, `--minibatch-size`, `--ppo-epochs` | On-policy rollout and PPO settings |
| `--gae-lambda`, `--clip-coef`, `--ent-coef` | PPO objective settings |
| `--share-actor` / `--no-share-actor` | MAPPO actor parameter sharing |
| `--actor-id`, `--no-critic-id`, `--value-clip` | MAPPO architecture/objective options |
| `--save-dir`, `--log-every`, `--no-plot` | Output and logging controls |

### QMIX

```bash
python3 scripts/train_qmix.py --episodes 800 --seed 0
```

The QMIX script exposes `--grid-size`, `--num-agents`, `--num-targets`,
`--max-steps`, `--gamma`, `--epsilon-decay-steps`, `--double-q` and related
options.

### Unity Tennis

```bash
export TENNIS_ENV_PATH=/path/to/Tennis.app

# Train one algorithm through the generic trainer.
python3 scripts/train_continuous.py --algo maddpg --env tennis \
  --episodes 1000 --hidden 164 164 --gamma 1.0 \
  --lr-actor 2e-4 --lr-critic 2e-4 --batch-size 128 \
  --warmup-steps 128 --exploration-noise 0.1

# Full original-notebook vs new-algorithm benchmark.
python3 scripts/tennis_experiment.py benchmark \
  --algos original maddpg matd3 mappo ippo happo \
  --seeds 0 1 2 --episodes 1000 --eval-episodes 100 --eval-seed 1000
```

`scripts/tennis_experiment.py` provides subcommands:

| Subcommand | Purpose |
|---|---|
| `train-original` | Train the faithful original-notebook baseline |
| `train-new` | Train one new algorithm via `train_continuous.py` |
| `eval` | Evaluate one checkpoint deterministically |
| `eval-original-saved` | Evaluate the preserved original actor checkpoints |
| `benchmark` | Train/evaluate all algorithms and write results |
| `summarize` | Rebuild JSON, markdown and plots from existing runs |

## Evaluation protocol and benchmark results

All reported evaluation scores use deterministic policies (no exploration
noise; Gaussian policies use their mean action) on held-out environment seeds
that were not used for training. The committed artifacts live in
[`benchmarks/`](benchmarks/).

### Simple Spread

Protocol: 2 seeds (`0, 1`), 2,000 training episodes per algorithm, 30
deterministic evaluation episodes on reset seeds `10000..10029`, hidden
`(128, 128)`, CPU. Values are mean ± std over seeds.

| Policy | Deterministic eval return |
|---|---:|
| Random policy | -19.18 ± 1.76 |
| Nearest-landmark heuristic (reference, not learned) | **-7.42 ± 2.04** |
| **MADDPG** | **-11.98 ± 0.26** |
| MATD3 | -15.77 ± 1.16 |
| MAPPO (per-agent actors) | -14.37 ± 3.57 |
| IPPO | -18.62 ± 0.49 |
| HAPPO | -15.27 ± 3.46 |

![Continuous learning curves](benchmarks/continuous_learning_curves.png)

![Continuous evaluation summary](benchmarks/continuous_summary.png)

**Interpretation.** Corrected MADDPG learns the most consistently within this
budget and beats the random policy by a wide margin, while remaining above the
hand-coded nearest-landmark heuristic. MATD3's conservatism does not pay off on
this short-horizon task at 2,000 episodes. MAPPO and HAPPO reach competitive
returns on some seeds but have large seed variance; IPPO is close to random,
showing the cost of fully local critics on this coordination task. Two seeds are
enough for a sanity check, not for broad statistical claims.

### Cooperative Grid (QMIX)

Protocol: 2 seeds (`0, 1`), 800 training episodes, greedy evaluation over 30
held-out reset seeds. Values are mean ± std over seeds.

| Metric | Value |
|---|---:|
| Random policy success rate | 53.3% |
| QMIX greedy evaluation success rate | **91.7% ± 1.7%** |
| QMIX greedy evaluation return | 3.52 ± 0.03 |
| QMIX final 100 training episodes success rate | 96.5% ± 0.5% |

![QMIX learning curves](benchmarks/qmix_learning_curves.png)

QMIX clearly solves this small discrete task, confirming that the monotonic
mixing implementation and target updates work as intended.

### Unity Tennis results

Protocol: 3 training seeds (`0, 1, 2`), 1,000 episodes per run, deterministic
evaluation over 100 held-out episodes with fresh environment seed `1000`. The
training seed controls the Unity environment and all RNGs; the notebook's fixed
`random_seed=10` is replaced by the run seed. Episode score is the notebook
convention, `max(sum of agent rewards)`; `episodes_to_solve` is the first
episode where the 100-episode rolling training mean reaches `0.5`.

| Policy | Seeds solved | Episodes to solve | Deterministic eval score (mean ± std over seeds) |
|---|---:|---|---:|
| Original notebook baseline (faithful re-run) | 0/3 | — | 0.010 ± 0.008 |
| Corrected MADDPG | 0/3 | — | 0.016 ± 0.022 |
| MATD3 | 0/3 | — | 0.000 ± 0.000 |
| MAPPO (per-agent actors) | 0/3 | — | **0.042 ± 0.026** |
| IPPO | 0/3 | — | 0.029 ± 0.017 |
| HAPPO | 0/3 | — | 0.023 ± 0.016 |
| Preserved original published checkpoint | n/a | n/a (historical notebook: 503) | **0.686 ± 1.062** |

An em dash (—) means the algorithm did not reach the 0.5 rolling-100 training
score within 1,000 episodes. The last row is **not** a new training run: it is
the preserved `checkpoint_actor_agent_*.pth` from the original submission,
evaluated under the same deterministic protocol. It scored at least 0.5 in 23%
of evaluation episodes (median 0.1, max 2.7).

![Tennis learning curves](benchmarks/tennis_learning_curves.png)

![Tennis evaluation summary](benchmarks/tennis_eval_summary.png)

**Interpretation and caveats.**

- No 1,000-episode fixed-seed run solved Tennis, including the faithful original
  notebook re-run. All re-runs remain close to the initial policy, with
  per-episode training scores rarely exceeding 0.1–0.2.
- MAPPO has the highest re-run evaluation score, but the differences among the
  re-runs are small relative to their variance. MATD3 did not learn on this
  budget.
- The preserved original checkpoint is far stronger than any re-run, confirming
  that the original notebook did learn a useful Tennis policy at some point.
- The historical 503-episode solve is not reproduced locally. Likely
  contributors are the modern PyTorch/Unity stack, CPU-only training and the
  change from the notebook's fixed seed-10 run to seeds 0–2.
- Evaluation uses `train_mode=True` for speed. For the preserved checkpoint, the
  first six seed-1000 evaluation episodes gave identical scores and lengths with
  `train_mode=True` and `False`, so this does not change the reported
  comparison.

## Reproducing the benchmarks

### Simple Spread and QMIX

```bash
python3 scripts/run_benchmarks.py \
  --seeds 0 1 --episodes 2000 --qmix-episodes 800 \
  --eval-episodes 30 --eval-seed-base 10000
```

This writes `benchmarks/results.json`, `benchmarks/RESULTS.md` and the plots.
Use `--resume` to reuse finished runs and `--plot-only` to regenerate plots from
an existing `results.json`.

### Unity Tennis

```bash
export TENNIS_ENV_PATH=/path/to/Tennis.app

python3 scripts/tennis_experiment.py benchmark \
  --algos original maddpg matd3 mappo ippo happo \
  --seeds 0 1 2 --episodes 1000 \
  --eval-episodes 100 --eval-seed 1000

# Rebuild the summary and plots from existing run directories.
python3 scripts/tennis_experiment.py summarize \
  --algos original maddpg matd3 mappo ippo happo \
  --seeds 0 1 2 --episodes 1000 \
  --eval-episodes 100 --eval-seed 1000
```

The Tennis benchmark uses baseline-matched settings for MADDPG/MATD3 (hidden
`164×164`, `gamma=1`, `lr=2e-4`, batch 128, `tau=0.01`, OU sigma 0.1) and the
repository defaults for the PPO-family methods. See
[`benchmarks/tennis_results.md`](benchmarks/tennis_results.md) for the complete
per-seed table and protocol notes.

## Tests

The unit tests use only the standard-library `unittest` runner and do not
require Unity, Gymnasium or pytest:

```bash
python3 -m unittest discover -s tests -v
```

Coverage includes:

- environment reset/step contracts, observation/state dimensions, determinism
  and reward/success behaviour;
- replay, rollout and GAE buffers;
- Gaussian and OU noise statistics and reset behaviour;
- centralised critic input dimensions and twin-critic outputs;
- parameter updates, target synchronisation and gradient flow;
- MAPPO/IPPO/HAPPO policy and value updates;
- QMIX monotonicity and greedy action selection;
- save/load round-trips;
- end-to-end training smoke tests for every algorithm;
- Tennis helper functions and the faithful baseline's buffer/noise shapes.

Current status: **44 tests pass**.

## Research notes and references

[`RESEARCH.md`](RESEARCH.md) contains a longer baseline audit, implementation
design notes, limitations and a survey of 2022–2026 MARL research, including
scaling and benchmark work (CAMAR, HeMAC), policy-gradient and exploration
methods (ACPO, quality-aware exploration), inference-time coordination
(ATLAS/COMPASS) and LLM-agent RL (MARFT, MAPoRL, MAGRPO).

Core references for the implemented methods:

- **MADDPG** — Lowe et al., *Multi-Agent Actor-Critic for Mixed
  Cooperative-Competitive Environments*, NeurIPS 2017.
  [arXiv:1706.02275](https://arxiv.org/abs/1706.02275)
- **MATD3** — Ackermann et al., *Reducing Overestimation Bias in Multi-Agent
  Domains Using Double Centralized Critics*, NeurIPS 2019 Deep RL Workshop.
  [arXiv:1910.01465](https://arxiv.org/abs/1910.01465)
- **MAPPO** — Yu et al., *The Surprising Effectiveness of PPO in Cooperative
  Multi-Agent Games*, NeurIPS 2022 Datasets & Benchmarks.
  [arXiv:2103.01955](https://arxiv.org/abs/2103.01955)
- **IPPO** — de Witt et al., *Is Independent Learning All You Need in the
  StarCraft Multi-Agent Challenge?*, 2020.
  [arXiv:2011.09533](https://arxiv.org/abs/2011.09533)
- **HAPPO / HARL** — Kuba et al., *Trust Region Policy Optimisation in
  Multi-Agent Reinforcement Learning*, ICLR 2022.
  [arXiv:2109.11251](https://arxiv.org/abs/2109.11251);
  Zhong et al., *HARL*, [arXiv:2304.09870](https://arxiv.org/abs/2304.09870)
- **QMIX** — Rashid et al., *QMIX: Monotonic Value Function Factorisation for
  Deep Multi-Agent Reinforcement Learning*, ICML 2018.
  [arXiv:1803.11485](https://arxiv.org/abs/1803.11485)

## Limitations and future work

- The built-in testbeds are deliberately small and CPU-friendly. They are useful
  for verifying update rules and relative behaviour, not for claiming
  state-of-the-art results.
- Simple Spread uses 2 seeds and 2,000 episodes; the Tennis comparison uses 3
  seeds and 1,000 episodes. More seeds, longer budgets and per-algorithm tuning
  are needed for statistically strong conclusions.
- QMIX is the feed-forward variant, not recurrent QMIX/QTRAN/QPLEX.
- HAPPO uses PPO clipping and random update orders rather than an exact HATRPO
  trust-region line search.
- The Unity Tennis binary and `unityagents` are optional external dependencies;
  they are not bundled and are not required for the unit tests or built-in
  benchmarks.
- Possible extensions include FACMAC, ACPO, recurrent QMIX, heterogeneous-agent
  benchmarks (HeMAC), continuous multi-agent pathfinding (CAMAR), and
  LLM-agent fine-tuning experiments.

## Acknowledgements

The preserved Tennis notebook, checkpoints and report are included as the
historical baseline for this research repository. All new algorithm,
environment and benchmark code in `marl/`, `envs/` and `scripts/` was written
from scratch for this project.
