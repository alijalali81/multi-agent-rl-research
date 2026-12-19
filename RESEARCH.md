# Multi-Agent Reinforcement Learning: Baseline Audit, Algorithm Notes and 2022–2026 Research Survey

This document accompanies the code in `marl/`, `envs/`, `scripts/` and `tests/`.
It records (1) what the preserved Tennis baseline actually implements, (2) the
literature that informed the new implementations, (3) design decisions and
known limitations, and (4) a survey of recent multi-agent RL (MARL) work,
including the rapidly growing intersection with large language models (LLMs).

---

## 1. Audit of the preserved Tennis baseline

The preserved notebook `Tennis.ipynb` (with its checkpoints, `Report.html`,
`result.png` and `file_path.png`) is a two-agent Unity Tennis solution. Its
saved report states that training solved the environment in **503 episodes**
with a 100-episode average score of **0.50** (the per-episode score is the
maximum summed reward over the two agents).

Reading the notebook cells shows that the implementation, although named
"MADDPG" in the notebook, is closer to **independent DDPG with a shared
replay buffer** than to the CTDE algorithm in Lowe et al. (2017):

| Aspect | Baseline notebook | Correct CTDE MADDPG | New implementation |
|---|---|---|---|
| Critic input | Local `state_size + action_size` (24 + 2) for each agent | Global state + joint action of all agents | `state_dim + N * action_dim` centralised critic |
| Replay data | One `ReplayBuffer`, but each entry is a single-agent tuple `(s_i, a_i, r_i, s'_i, d'_i)` | Joint transitions `(s, a, r, s', d)` for all agents | `MultiAgentReplayBuffer` storing joint transitions |
| Sampling | Every agent calls `sample()` separately, so agents train on different minibatches | Shared joint minibatch for all centralised critics | One joint batch per update |
| Exploration noise | `np.array([random.random() ...])` inside the OU update, i.e. uniform [0, 1) noise with mean 0.5 | Zero-mean Gaussian (or Gaussian OU) noise | `GaussianOUNoise` / `GaussianNoise` with zero mean |
| Discount | `GAMMA = 1` | Usually 0.95–0.99 | Configurable, default 0.95 for continuous control |
| Target policy / next action | Each target actor sees only its own next local state; no target noise or twin critics | Target actors for all agents, ideally twin critics and target smoothing | MADDPG uses all target actors; MATD3 adds twin critics, delayed updates, target smoothing |

Other practical observations:

* The baseline README links to the Unity Tennis binaries and mentions a
  `requirements.txt`, which was absent from the original repository. The new
  repo adds a `requirements.txt` for the research code; Unity Tennis itself is
  an optional, external dependency.
* The original `Actor` and `Critic` rely on BatchNorm and `GAMMA=1`, which
  works for the low-dimensional Tennis task but is fragile as a general MARL
  baseline. The new networks use standard MLP initialisation and no
  BatchNorm, with gradient clipping and explicit target networks.
* The notebook is preserved untouched so its reported result remains
  reproducible in its original environment. The new algorithms are tested on
  self-contained NumPy testbeds rather than requiring the Unity binary.

**Conclusion:** the baseline is a useful historical artefact and a compact
Tennis demo, but it does not provide the centralised-critic / joint-transition
machinery that makes MADDPG work on general cooperative tasks. `marl/maddpg.py`
implements that machinery properly and serves as the basis for MATD3 and the
other algorithms.

### 1.1 Local re-run on Unity Tennis

`scripts/tennis_experiment.py` recreates the notebook baseline and compares it
with the new algorithms on the original Unity `Tennis.app` binary. For the
recreated baseline, actor and critic state dicts and a synthetic `learn()`
update were checked to be bit-identical to the notebook classes. Protocol:
training seeds `0, 1, 2` (environment seed and all RNGs set from the seed; the
notebook's fixed `random_seed=10` is replaced), 1,000 episodes per algorithm,
and deterministic evaluation of each final checkpoint over 100 held-out
episodes with fresh environment seed `1000`. MADDPG and MATD3 use the
baseline's architecture and optimizer settings (`hidden=164`, `gamma=1`,
`lr=2e-4`, batch 128, `tau=0.01`, OU sigma 0.1) so the comparison isolates the
algorithmic changes; the PPO-family methods use the repository defaults.

| Policy | Seeds solved | Episodes to solve | Eval score (mean ± std over seeds) |
|---|---:|---|---:|
| Original notebook baseline (re-run) | 0/3 | — | 0.010 ± 0.008 |
| Corrected MADDPG | 0/3 | — | 0.016 ± 0.022 |
| MATD3 | 0/3 | — | 0.000 ± 0.000 |
| MAPPO (per-agent actors) | 0/3 | — | 0.042 ± 0.026 |
| IPPO | 0/3 | — | 0.029 ± 0.017 |
| HAPPO | 0/3 | — | 0.023 ± 0.016 |
| Preserved original published checkpoint | n/a | n/a (historical: 503) | 0.686 ± 1.062 |

No 1,000-episode run under this protocol reached the notebook's solve
criterion (rolling-100 training score ≥ 0.5). The preserved original
checkpoints from the submission, evaluated with the identical deterministic
protocol, achieved 0.686 ± 1.062 (median 0.10, max 2.70, 23% of episodes
≥ 0.5), confirming that the published policy is far stronger than any local
1,000-episode re-run. Evaluation sets `train_mode=True` for speed; for the
preserved checkpoint the first six seed-1000 episodes produced identical
scores and lengths with `train_mode=True` and `False`. The notebook's reported
503-episode solve at average score 0.50 remains a preserved historical claim,
not a locally reproduced training curve. Likely contributors are the modern
PyTorch/Unity stack, CPU-only training, and the change from a fixed seed-10
run to seeds 0–2. Results, plots and per-seed details are in
`benchmarks/tennis_results.md` and `benchmarks/tennis_results.json`.

---

## 2. Implemented algorithms and design notes

All algorithms live in `marl/` and use PyTorch networks with a small shared
utility layer (`marl/utils.py`, `marl/networks.py`, `marl/buffers.py`).

| Algorithm | File | Key ideas implemented |
|---|---|---|
| **MADDPG** | `marl/maddpg.py` | CTDE; one deterministic actor per agent; centralised critic `Q_i(s, a_1, ..., a_N)`; shared joint replay buffer; target actors/critics with soft updates; Gaussian OU or Gaussian exploration noise. |
| **MATD3** | `marl/matd3.py` | MADDPG + twin centralised critics and clipped double-Q targets, delayed actor/target updates (`policy_delay=2`), target policy smoothing noise clipped to `target_noise_clip`. Implemented as a thin subclass of MADDPG. |
| **MAPPO** | `marl/mappo.py` | PPO with clipped surrogate objective, GAE, advantage normalisation, optional value clipping; centralised critic conditioned on global state plus optional one-hot agent ID. Actor can be shared or per-agent. |
| **IPPO** | `marl/mappo.py` | Independent PPO: local observations for both actor and critic, per-agent actors, no agent IDs. Implemented by an `IPPOConfig` overriding the MAPPO defaults. |
| **HAPPO** | `marl/happo.py` | Heterogeneous-agent PPO with sequential per-agent updates in a random order. After agent `m` is updated, subsequent agents' likelihood ratios include the ratio product of preceding agents, following the multi-agent advantage decomposition of Kuba et al. (2022). |
| **QMIX** | `marl/qmix.py` | Discrete-action cooperative value factorisation: per-agent Q-networks, monotonic mixing network with non-negative hypernetwork weights, epsilon-greedy exploration, target network sync, optional double-Q target. |

Shared components:

* `marl/networks.py`: `DeterministicActor` (tanh-bounded actions), `QNetwork`,
  `TwinQNetwork`, `ValueNetwork`, and a tanh-squashed `GaussianPolicy` with
  correct log-probability correction for the squashing transform.
* `marl/buffers.py`: `MultiAgentReplayBuffer` (off-policy joint replay),
  `RolloutBuffer` (on-policy per-agent GAE with per-agent done masking and
  flattening over time × agents), and `DiscreteReplayBuffer` (QMIX).
* `marl/noise.py`: zero-mean Gaussian noise and Gaussian Ornstein–Uhlenbeck
  noise; both are seedable and reset at episode boundaries.
* `scripts/train_continuous.py` and `scripts/train_qmix.py`: training loops that
  log metrics and plots (`metrics.json`, `learning_curve.png`,
  `checkpoint.pt`) under `runs/` (ignored by Git).
* `scripts/run_benchmarks.py`: multi-seed benchmark runner and plotting script.

### Testbeds

* **`SimpleSpreadEnv`** (`envs/mpe.py`) — a pure-NumPy MPE-style cooperative
  navigation task with `N` agents and `N` landmarks (default 3 agents). Each
  observation is the agent's position, velocity, and relative positions of the
  landmarks and other agents (18-dimensional for `N=3`), actions are 2-D
  continuous velocities in `[-1, 1]`, the global state is the concatenation of
  local observations (54-D), and all agents receive a shared reward combining
  negative landmark distance and collision penalties. Episodes last 25 steps.
* **`CooperativeGridEnv`** (`envs/grid.py`) — a small discrete cooperative
  grid-world where agents must jointly visit all target cells (default 5×5,
  2 agents, 2 targets, 5 actions). It provides one-hot cell observations,
  relative target/teammate features, a shared reward for newly covered targets
  plus an optional dense distance-shaping term, and an all-covered success
  signal. Observation/state dimensions depend on grid size, agent count and
  target count.

* **`TennisUnityEnv`** (`envs/tennis_unity.py`) — optional adapter around the
  original Unity Tennis binary (`TENNIS_ENV_PATH`), which is used by
  `scripts/tennis_experiment.py` for the 2-agent tennis comparison above.

These tasks deliberately expose coordination and credit assignment while
keeping experiments CPU-friendly and deterministic for fixed seeds. They are
not substitutes for standard benchmarks (SMAC, MPE, Google Research Football,
Hanabi, CAMAR, HeMAC), but they make the repository self-contained and let
unit tests verify every update rule.

### Known limitations

* The optional `envs/tennis_unity.py` adapter requires `unityagents` and the
  Unity Tennis binary, neither of which is bundled in the repository or needed
  for the unit tests. The committed Tennis results were produced locally with
  `unityagents 0.4.0`, PyTorch CPU, and the original macOS `Tennis.app` binary
  under Rosetta 2 in a separate environment; modern `torch`/`numpy` versions
  were used, so they are not a byte-for-byte reproduction of the original
  notebook environment.
* QMIX is feed-forward, not the recurrent QMIX / QTRAN / QPLEX family.
* HAPPO uses a practical PPO-style clipped objective and random update orders;
  it does not implement a trust-region line search (HATRPO).
* The benchmark uses small MLPs, two seeds and a fixed episode budget; the
  numbers below are a sanity check of relative behaviour, not a
  state-of-the-art leaderboard.
* Parameter-shared MAPPO with no agent ID underperformed per-agent MAPPO on
  `SimpleSpreadEnv`, so the benchmark uses the per-agent actor variant; both
  variants and the `--actor-id` option remain available for study.
* ACPO, FACMAC, heterogeneous-agent benchmarks and LLM-agent fine-tuning are
  described below as future work rather than implemented here.

---

## 3. Survey: recent MARL research (2022–2026)

### 3.1 Cooperative CTDE and policy-gradient methods

* **MAPPO (Yu et al., 2022, arXiv:2103.01955).** A carefully tuned PPO with a
  centralised critic and shared actor reaches strong results on MPE, SMAC,
  Google Research Football and Hanabi with minimal domain-specific changes.
  This motivates `PPOConfig`'s shared/per-agent actor, agent-ID and
  centralised-critic options and the GAE rollout buffer.
* **IPPO (de Witt et al., 2020, arXiv:2011.09533).** Independent PPO with local
  critics showed that independent learning is a strong baseline in SMAC
  (with enough environment samples), motivating our `IPPO` comparison.
* **HAPPO / HATRPO and HARL (Kuba et al., 2022, arXiv:2109.11251; Zhong et al.,
  arXiv:2304.09870).** The multi-agent advantage decomposition lemma yields
  sequential trust-region updates that guarantee monotonic joint improvement
  under assumptions, and HAPPO adapts the idea to PPO with random update order.
  HAPPO is now a standard heterogeneous-agent baseline. Our `marl/happo.py`
  implements the sequential random-order likelihood-ratio product and a shared
  centralised critic, but uses PPO clipping rather than trust-region line
  search.

### 3.2 Off-policy and value factorisation methods

* **MADDPG (Lowe et al., 2017, arXiv:1706.02275)** remains the canonical
  centralised-critic actor-critic baseline; its critic sees the joint action
  and global state while actors execute decentrally.
* **MATD3 (Ackermann et al., 2019, arXiv:1910.01465)** adds double
  centralised critics, delayed policy updates and target policy smoothing,
  reducing Q-value overestimation in cooperative and competitive tasks. Our
  benchmark includes it to test the effect on `SimpleSpreadEnv`.
* **QMIX (Rashid et al., 2018, arXiv:1803.11485)** factorises a joint action
  value into per-agent utilities through a monotonic mixing network conditioned
  on the global state. Our `QMIX` is the feed-forward version and includes a
  unit test for the monotonicity property.

### 3.3 Benchmarks, scaling and exploration

* **Scaling MARL survey (Geng et al., ACM Computing Surveys 2026,
  DOI:10.1145/3817113).** Surveys algorithms and challenges for scaling MARL
  to large agent teams and long-horizon tasks, including sample inefficiency,
  non-stationarity and credit assignment. This is a useful map for extending
  the small testbeds here.
* **CAMAR (Pshenitsyn et al., 2025, arXiv:2508.12845).** A new MARL benchmark
  for continuous-action multi-agent pathfinding with cooperative/competitive
  settings, a three-tier evaluation protocol, and RRT/RRT*-based planners as
  baselines/hybrid components. It is a natural next benchmark for testing
  MATD3/HAPPO beyond simple MPE-like tasks.
* **The Heterogeneous Multi-Agent Challenge (HeMAC) (Dansereau et al., 2025,
  arXiv:2509.19512).** Addresses the lack of a standardised heterogeneous-MARL
  (HeMARL) testbed where agents differ in sensors, resources or capabilities,
  analogous to what ALE and SMAC provided for single-agent and homogeneous MARL.
* **Quality-Aware Exploration Budget Allocation (Oh et al., 2026,
  arXiv:2605.01865).** Studies intrinsic-motivation exploration in cooperative
  MARL and proposes a return-conditioned sigmoid schedule for the global
  exploration intensity plus a per-agent Reward Signal Quality metric that
  concentrates exploration budget on agents with reliable intrinsic signals.
  This targets coordination collapse caused by poorly scaled novelty bonuses.

### 3.4 Stabilising joint policy gradients

* **ACPO: Agent-Chained Policy Optimisation (Matsunaga et al., 2026,
  arXiv:2606.30072).** Starts from an exact decentralised decomposition of the
  joint policy gradient into per-agent terms built from per-agent score
  functions and decentralised critics, and trains actors independently so that
  their updates together form a single joint policy step. It aims to bridge
  independent updates (weak joint-improvement guarantees) and alternating
  best-response updates (which can converge to suboptimal Nash equilibria).
  ACPO is a strong candidate for a future on-policy implementation in this
  repository.

### 3.5 Inference-time search and test-time coordination

* **ATLAS / COMPASS (Rajaonarivonivelomanantsoa et al., 2026,
  arXiv:2612.18577).** COMPASS builds a continuous family of policies
  conditioned on latent vectors that can be searched at inference time, but
  requires all agents to share one latent vector. ATLAS lets each agent
  condition on its own latent vector while still optimising a joint objective,
  enlarging the reachable joint-policy space with negligible extra cost and no
  additional training. This line of work suggests a complementary test-time
  scaling axis to training-time MARL improvements.

### 3.6 LLM-based multi-agent systems and MARL

A fast-growing 2025–2026 direction applies RL and MARL ideas to collaborative
LLM agents, treating each LLM as a policy in a cooperative game:

* **MARFT: Multi-Agent Reinforcement Fine-Tuning (Liao et al., 2025,
  arXiv:2504.16129).** Formalises LLM-based multi-agent systems as a Flexible
  Markov Game and proposes predecessor-conditioned policy optimisation with a
  centralised critic, parameter-efficient adapters and token-level credit
  assignment, contrasting classical MARL assumptions with autoregressive LLM
  agents.
* **MAPoRL: Multi-Agent Post-Co-Training (Park et al., ACL 2025,
  DOI:10.18653/v1/2025.acl-long.1459).** Uses multi-agent RL to post-train
  collaborative LLMs so that agents improve jointly rather than through purely
  individual rewards.
* **MAGRPO / LLM Collaboration with MARL (Liu et al., AAAI 2026,
  DOI:10.1609/aaai.v40i38.40487).** Models LLM collaboration as a cooperative
  MARL problem and develops Multi-Agent Group Relative Policy Optimisation
  (MAGRPO), combining multi-agent group-relative RL with multi-turn
  collaboration.

The common thread is the migration of CTDE-style credit assignment, critic
centralisation and group-relative policy optimisation into LLM-agent systems,
where the main challenges are partial observability, autoregressive action
spaces, heterogeneous roles and expensive rollouts.

### 3.7 References

1. R. Lowe, Y. Wu, A. Tamar, J. Harb, P. Abbeel, I. Mordatch. *Multi-Agent
   Actor-Critic for Mixed Cooperative-Competitive Environments.* NeurIPS 2017.
   https://arxiv.org/abs/1706.02275
2. J. Ackermann, V. Gabler, T. Osa, M. Sugiyama. *Reducing Overestimation Bias
   in Multi-Agent Domains Using Double Centralized Critics.* NeurIPS 2019 Deep RL
   Workshop. https://arxiv.org/abs/1910.01465
3. T. Rashid, M. Samvelyan, C. Schroeder de Witt, G. Farquhar, J. Foerster,
   S. Whiteson. *QMIX: Monotonic Value Function Factorisation for Deep
   Multi-Agent Reinforcement Learning.* ICML 2018.
   https://arxiv.org/abs/1803.11485
4. C. Yu, A. Velu, E. Vinitsky, J. Gao, Y. Wang, A. Bayen, Y. Wu. *The
   Surprising Effectiveness of PPO in Cooperative, Multi-Agent Games.* NeurIPS
   2022 Datasets & Benchmarks. https://arxiv.org/abs/2103.01955
5. C. Schroeder de Witt, T. Gupta, D. Makoviichuk, V. Makoviychuk, P. H. S.
   Torr, M. Sun, S. Whiteson. *Is Independent Learning All You Need in the
   StarCraft Multi-Agent Challenge?* 2020. https://arxiv.org/abs/2011.09533
6. J. G. Kuba, R. Chen, M. Wen, Y. Wen, F. Sun, J. Wang, Y. Yang. *Trust Region
   Policy Optimisation in Multi-Agent Reinforcement Learning.* ICLR 2022.
   https://arxiv.org/abs/2109.11251
7. Y. Zhong, J. G. Kuba, X. Feng, S. Hu, J. Ji, Y. Yang. *Heterogeneous-Agent
   Reinforcement Learning.* 2024/2023. https://arxiv.org/abs/2304.09870
8. M. Geng, S. Pateria, B. Subagdja, A.-H. Tan. *Scaling Up Multi-Agent
   Reinforcement Learning for Large Agent Teams and Long-Horizon Tasks: A
   Survey.* ACM Computing Surveys, 2026. https://doi.org/10.1145/3817113
9. A. Pshenitsyn, A. Panov, A. Skrynnik. *CAMAR: Continuous Actions
   Multi-Agent Routing.* 2025. https://arxiv.org/abs/2508.12845
10. C. Dansereau, J.-S. Lopez-Yepez, K. Soma, A. Fagette. *The Heterogeneous
    Multi-Agent Challenge.* 2025. https://arxiv.org/abs/2509.19512
11. D. E. Matsunaga, J. Na, T. W. Guntara, S. Sanner, P. Poupart, J. Lee.
    *ACPO: Agent-Chained Policy Optimization for Multi-Agent Reinforcement
    Learning.* 2026. https://arxiv.org/abs/2606.30072
12. D. Rajaonarivonivelomanantsoa, O. Hidaoui, R. Shabe, N. De Nicola,
    C. Formanek, R. de Kock. *Coordinating RL Agents through Scalable
    Inference-Time Search.* 2026. https://arxiv.org/abs/2612.18577
13. D. Oh, M. Yoon, H. J. Kim. *Quality-Aware Exploration Budget Allocation for
    Cooperative Multi-Agent Reinforcement Learning.* 2026.
    https://arxiv.org/abs/2605.01865
14. J. Liao, M. Wen, J. Wang, W. Zhang. *MARFT: Multi-Agent Reinforcement
    Fine-Tuning.* 2025. https://arxiv.org/abs/2504.16129
15. H. Park, S. Han, F. Guo, A. Ozdaglar. *MAPoRL: Multi-Agent Post-Co-Training
    for Collaborative Large Language Models with Reinforcement Learning.*
    ACL 2025. https://doi.org/10.18653/v1/2025.acl-long.1459
16. S. Liu, Z. Liang, X. Lyu, C. Amato. *LLM Collaboration with Multi-Agent
    Reinforcement Learning.* AAAI 2026. https://doi.org/10.1609/aaai.v40i38.40487

---

## 4. Benchmark snapshot

The benchmark is reproducible with:

```bash
python scripts/run_benchmarks.py --seeds 0 1 --episodes 2000 --qmix-episodes 800 --eval-episodes 30
```

See `benchmarks/RESULTS.md`, `benchmarks/results.json` and the PNG plots in
`benchmarks/` for the latest local run. The evaluation returns are computed
deterministically on held-out environment seeds; the continuous curves show
training-time (stochastic/exploratory) episode returns, and the heuristic
reference is only a sanity upper bound for `SimpleSpreadEnv`, not a learned
policy.
