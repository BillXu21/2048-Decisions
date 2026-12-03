# RWD.4 — Audit repair, exact resume, and partial 250k comparison

**The audit repair passed. The experiment stopped at 262,144 committed transitions per arm for a separate GPU telemetry fault.** Both arms completed the 249,856-transition greedy evaluation on 64 development seeds. Neither established a gain over frozen KBC.2 or the archived raw-score policy. The 500k–1M milestones and fresh 256-game panel did not run.

## Numerical repair and recovery

The [original attempt](packet-rwd4.md) stopped at a `2e−4` tolerance on the cumulative FP32 audit. The new audit sums **actual GPU-emitted FP32 increments in host FP64**, separately checks every increment against the integer-mass and float64 `log1p` oracle, and compares every terminal total with the independent endpoint potential difference at a **stricter `2e−5` limit**. It checks both objectives on both policy trajectories. The audit is not a learner input. The legacy FP32 accumulator remains bitwise intact for comparison; its error no longer determines the new audit result.

- The CPU long-tail fixture reproduced a failing FP32 total across 2,046 tiny tail increments; the FP64 total passed, and removing one actual increment was detected. Production-shape CPU rollouts from the actual sealed policy states checked 4,096 transitions per actor, with max individual error below `8e−8` and inherited terminal suffix error below `2e−10`.
- The 48-chunk checkpoint did not include the historical emitted increments for its live games. The repaired audit starts those games at their **continuation-boundary board**, checking only the suffix through their terminal board. All later games get a full audit. No discarded prefix was reconstructed from the expected potential.
- From both sealed states, the repaired and original CUDA learner operations produced bitwise identical rollout data, GAE, permutations, and next state excluding only the added audit. A separate process then reproduced the entire next state, including the audit, for both arms. No critic warmup, optimizer reset, reward change, or repeat of committed training.

| Repaired training through 262,144 cumulative | Top-three policy | Quadratic policy |
|---|---:|---:|
| New chunks / transitions / updates | 16 / 65,536 / 768 | 16 / 65,536 / 768 |
| Audited full episodes / inherited suffixes | 9 / 23 | 8 / 23 |
| Maximum FP64 terminal error, either objective | `1.495e−7` | `1.135e−7` |
| Maximum individual emitted-increment error, either objective | `7.060e−8` | `7.060e−8` |
| Legacy FP32 max quadratic terminal error | `1.888e−4` | **`2.031e−4`** |

The retained legacy diagnostic would have stopped again: on the repaired quadratic trajectory its terminal residual exceeded the old limit while the new audit matched both the individual increments and terminal total. This confirms the accumulation failure mechanism on a committed rollout, though the first attempt's failing trace was not saved.

## First matched greedy milestone

Complete games on the locked development panel `6120000–6120063`. Intervals are pointwise 95% intervals from 10,000 shared-seed bootstrap resamples. Archived raw means come from the compatible near-greedy trajectory but are not a contemporaneous control. The raw archive did not retain terminal boards here, so its tile mass/utility entries cannot be recovered from the score or max tile.

| Policy | Mean / median raw score | Mean moves | ≥2048 / ≥4096 / ≥8192 (of 64) | Change vs. frozen BC | Change vs. archived raw 250k |
|---|---:|---:|---:|---|---|
| Frozen KBC.2 | 46,684 / 34,956 | 2,244 | 44 / 25 / 5 | — | — |
| Archived raw 250k | 45,372 / 38,462 | 2,221 | 53 / 22 / 2 | — | — |
| Log top-three 250k | **50,862 / 49,192** | **2,434** | 48 / 32 / 4 | +4,177 [−7,770, +15,832] | +5,490 [−3,280, +14,612] |
| Log quadratic 250k | 47,714 / 41,802 | 2,310 | 48 / 28 / 2 | +1,030 [−10,313, +12,535] | +2,342 [−8,132, +13,359] |

Top-three minus quadratic: **+3,148 [−8,362, +14,084]**. Raw-score point improvements over BC were +8.95% / +2.21%; neither is resolved. No 16384 tiles.

| 250k policy | Mean top-three mass / log utility | Mean squared mass / quadratic log | Δ mean log top-three vs. BC | Δ mean log quadratic vs. BC |
|---|---:|---:|---|---|
| BC | 4,311 / 11.7882 | 14,050,219 / 11.2886 | — | — |
| Top-three | 4,640 / 11.9143 | 14,931,215 / 11.4160 | +.126 [−.245, +.482] (+1.07%) | +.127 [−.256, +.500] (+1.13%) |
| Quadratic | 4,378 / 11.8326 | 12,865,558 / 11.3274 | +.044 [−.290, +.377] (+.38%) | +.039 [−.306, +.381] (+.34%) |

Neither its own nor the other log objective showed a resolved gain. Uncertainty and relative changes for raw mass, max tile and length are retained in the local closeout.

### Drift and learning diagnostics

On the same 4,717 fixed boards (4,000 with game-held-out imitation labels), top-three/quadratic at 250k had **154/115 greedy flips**, equal-temperature T=1 forward KL **.00369/.00268**, and T=.25 KL **.01726/.01129** from BC. T=1 entropy was **.4978/.5000** (BC **.4976**); median legal logit margin **1.724/1.721** (BC **1.715**). Imitation accuracy/CE **79.98%/.4622** and **80.30%/.4621** versus **80.50%/.4586** at BC.

Through 249,856, mean behavioral post-chunk KL was **.000511/.000485** and unnormalized GAE SD **.121/.152** in native objectives. No trained full-return critic assessment or independent common-tape evaluation ran. The [original warm common-tape evidence](packet-rwd4.md#common-warm-trajectories) distinguishes sparse top-three rewards from dense but tiny quadratic rewards, not critic accuracy after training.

## Safety and evidence

- The authorized continuation `overnight-20261203-145455` used one elevation. WSL rejected stale/out-of-order telemetry and the Windows owner reported a lost watchdog heartbeat. No repaired telescoping check failed. Setup, restoration and post-restore queries exited 0; the worker and clock owner exited nonzero because of the safety stop. No further launch.
- Retry **1,324.41 s**; both attempts **4,746.61 s (1 h 19 m 7 s)** against the six-hour combined cap. Retry **1,520** valid samples, **1,800 MHz** max and **71 °C** peak. Original and continuation checkpoints are preserved. No historical final seeds were used.
- Thirteen focused tests passed. Offline verification rechecked the original seal, both fresh-process proofs, the 64-chunk paired ledger, fixed divisors and the development scores and contrasts. The offline verifier required a path-only correction to locate the original run during recomputation; the live worker, reward, audit, learning and safety code were not changed after launch. No successful live result was written.
- Local `jax_experiments/attention_pair_active/runs/overnight-20261203-145455/rwd4/offline-closeout.json` SHA-256 `dd40438fc8f06c7eea7480283d11cb726319e8f1a3d30aee73e157ec842cc022`. Raw rows and checkpoints stay local. No reward or policy adoption.
