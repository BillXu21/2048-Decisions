# TPU.1A — 2048 PPO on one Colab v5e device

**Status: partial.** Single-device correctness and component timing were established; no complete resident PPO chunk or portable training checkpoint was produced. The historical full-D4 reference and frozen deployment actor are unchanged. Related context: [historical PPO protocol](../../.agents/notes/implemented/architecture/2026-11-18-ppo-reference-protocol.md), [optimizer parity boundary](../../.agents/notes/implemented/architecture/2026-11-18-ppo-optimizer-parity.md), [CUDA performance and failed exact target substitutions](performance.md), and the [KBC.4 actor origin](../kbc4-concurrent-bc.md). No earlier TPU-specific packet was found in the reviewed decisions tree.

## Method and environment

- Colab session `tpu-1a-2048-qualification`, explicitly requested `v5e1`; observed one `TPU v5 lite`, one JAX device/process, 16,909,336,064 bytes addressable device memory (15.75 GiB), CPU affinity 0–23, and `MemTotal=49334440 kB` (47.05 GiB) with no cgroup memory cap reported. Linux `6.6.159+`, Python 3.13.18, JAX and jaxlib 0.11.2, libtpu 0.0.50, Optax 0.2.9, NumPy 2.4.6. Benchmark and replay subprocesses explicitly requested the TPU backend; CPU was used only for reference fixtures.
- Existing 396,081-parameter attention architecture at seed 283 and existing 1,038,849-parameter KBC.4 attention actor after 21,999,872 BC decisions; only the sealed actor (`f8529d028c87a35c7b783ee520754e37a3b1dee88ddb3c7b2ad7ae9d4c1de9c5`) was uploaded. That is 22M **decisions**, not 22M parameters. Reused the 2048 exponent simulator, full-D4 scorer, independent critic, γ=1/λ=.98, PPO clip `[.85,1.15]`, and clipped Adam.
- A separate adapter in `jax_experiments/tpu_qualification/` keeps collection, GAE, device shuffles and PPO updates resident. It reuses raw (not log-probability) rollout scores for the critic, changes bootstrap batching, and uses FP32 epoch-prefix KL and JAX permutations. The differences from the historical float64/NumPy host reference are intentional for this qualification; this is not interchangeable with the historical run.
- Count live rows for rollout/PPO, optimization samples for update timings, and active moves for evaluation. Separate compilation from warm measurements, compiler temporary memory from process HBM allocation, and host submission from synchronized wall time. Compare any alternative minibatch/horizon as changed learner geometry.

## Setup and validation failures

- Initial hardware probe initialized TPU in the notebook parent process and held the PJRT device lock; the first worker got `ABORTED: The TPU is already in use`. The dedicated qualification kernel was restarted; subsequent TPU work ran in fresh child processes without loading JAX into the parent.
- A strict initial `3e−6` absolute gate on the synthetic NumPy float64 PPO arithmetic failed on TPU at `6.34e−5` (maximum across loss, ratio extrema and KL). The cell was rerun with a documented `1e−4` TPU absolute tolerance; the fixture’s ratios are not near clip/stop boundaries. This is a numerical portability gate, not a claim of cross-platform bitwise equivalence.
- After that correction an overly tight `1e−5` absolute FP32 gradient gate flagged 8 of 1,038,849 KBC.4 gradient elements; the rejected entries differed by up to `3.80e−5`. The retest used `5e−5` absolute plus `1e−3` relative elementwise and a separate `1e−3` relative L2 limit to guard against aggregate drift.
- The initial 1M BF16 rotation comparison accidentally changed shape from 9 to 72 boards and measured a `2.61e−3` maximum difference. The shape-matched retest passed without changing the D4 tolerance. Batch-shape changes still cannot be treated as numerically exact.

## Qualified correctness

- Integer candidate states, all four legal slots and rewards matched the independent simulator on 128 boards, including large tiles and two post-spawn terminals after legal moves. CPU and TPU fixtures agreed on keyed spawn/reset results; 8,192 keyed spawns over four empty cells gave rates 24.38%, 25.59%, 25.04%, and 25.00%, with 9.56% tile-4. A forced terminal lane in the actual collector carried the reset board and next RNG key correctly.
- All eight views were evaluated and legal masks matched. Fixed-shape D4 maximum reorientation errors were ≤`9.54e−7`; CPU/TPU FP32 legal-logit max errors were `1.07e−6` / `1.02e−4` for 396k / 1M. Relative FP32 gradient L2 errors were `2.72e−5` / `3.73e−5`. BF16 max logit errors were `7.00e−4` / `3.33e−2`, relative gradient errors 1.00% / 1.28%, and max policy KL `2.39e−8` / `1.27e−4`. These are fixture bounds, not training equivalence.
- NumPy GAE with terminal masks and bootstrap, the clipped surrogate, ratios, and two clipped Adam steps for each optimizer passed. On a 1M BF16 resident sample, replaying the same policy at a different minibatch shape gave ratios `0.99453–1.00263`; deliberate KL `0.4420` stopped after one update. Reusing scores versus recomputing at target batch shape changed normalized advantages by at most `3.80e−5` and value targets by `2.24e−8` on that fixture.

## Performance and bottleneck

Three warmed executions per component, medians below, except where separately noted. Rollout sweep uses 16 ticks at all widths, so rows per dispatch change. Simulator includes selection, spawn, terminal and reset but no network. Actor inference includes full D4 candidates and counts boards, not D4 images.

| Live lanes | Simulator transitions/s | 396k BF16 rollout/s | 1M BF16 rollout/s | 396k FP32 rollout/s | 1M FP32 rollout/s |
|---:|---:|---:|---:|---:|---:|
| 32 | 159,915 | 28,812 | 19,137 | 20,464 | 10,232 |
| 128 | 182,778 | 22,118 | 12,655 | — | — |
| 512 | 174,668 | 18,091 | 10,759 | 14,296 | 7,209 |
| 1,024 | 181,813 | 17,625 | 10,281 | — | — |
| 2,048 | 181,766 | 17,188 | 10,333 | — | — |

- At 32 lanes, 396k inference was 25,260 BF16 / 18,857 FP32 boards/s; 1M was 17,186 / 9,548. The BF16 rollout gains at this fixed geometry were 1.41× and 1.87×, respectively. Widening to 2,048 **reduced** sustained live rollout throughput on both models.
- Simulator-only wall was 18.0% / 12.0% of the 396k / 1M BF16 32-lane rollout wall and 9.5% / 5.7% at 2,048 lanes. Separate executable times are not an additive trace, but there is no indication the simulator warrants moving the environment to CPU; no hybrid or multiprocessing prototype was run.
- Standalone GAE processed 4,096 rows in 0.363 ms; resident critic values, bootstrap and GAE together took 9.88–11.87 ms per 4,096 rows in the checked configurations.

| Minibatch | 396k BF16 PPO samples/s | 1M BF16 PPO samples/s | 396k FP32 PPO samples/s |
|---:|---:|---:|---:|
| 64 | 7,301 | 4,102 | — |
| 128 | 6,284 | 3,510 | — |
| 256 | 5,941 | 3,177 | 4,295 |
| 512 | 5,631 | 3,164 | — |

- **Differentiated actor is the primary measured bottleneck.** At batch 256, isolated 1M BF16 actor and critic updates took 78.41 ms and 2.26 ms. For 396k BF16 they took 40.74 ms and 2.44 ms; the 396k FP32 actor took 57.53 ms. These are not end-to-end transitions/s or a decomposition of a compiled full chunk. Batch 64 was fastest per update sample in both BF16 sweeps, but would quadruple optimizer steps per epoch versus batch 256 at fixed rollout rows.
- At 32 lanes, dispatch returned in 0.11–0.20 ms for actor inference and 0.25–0.58 ms for rollouts, measured separately from synchronization. Batch-256 complete update dispatch was 1.04–1.22 ms. These are host submission latencies, not total CPU overhead; the historical host-loop control did not run.
- Actor/rollout compiler time at 32 lanes ranged from 3.37 to 9.53 s; completed combined-update compilations took 32.98–63.56 s. The lane/learner phase recorded 683 s of compilation before the unfinished 1M FP32 update cell. Cold compile breadth, not sustained execution, exhausted the qualification window.
- The 2,048-lane 1M BF16 rollout compiler reported 11.61 GiB of temporaries (inference 12.20 GiB); batch-512 BF16 update temporaries were 3.15 / 4.22 GiB for 396k / 1M. The largest allocator `peak_bytes_in_use` reported in completed cells was 219.0 MiB; that counter is not total TPU HBM usage and clearly does not account for all compiler-assigned scratch. Do not add these numbers or treat the allocator counter as a guarantee of fit.
- Separate 32-lane greedy gameplay timing, two warm repeats: 396k BF16 produced 3,013 active moves at **16,007 moves/s**, 32/32 games finished, 3.87 s compile. The 1M KBC.4 BF16 actor produced 83,522 active moves at **12,581 moves/s**, 27/32 games finished at the 4,096-tick limit, 4.36 s compile. No illegal actions in either checked cell. Different episode lengths and occupancy preclude a controlled architecture comparison; neither FP32 gameplay cell completed within the final reserve.

## What did not qualify

- The 860 s sweep deadline fired while completing the 1M FP32 combined-update cell, before the end-to-end matrix or three-chunk pilot. The attempted fresh process found no checkpoint. The split-update worker’s separate 190 s cap then expired before the 1M FP32 actor timing and historical host-loop comparison. No end-to-end TPS, convergence, gameplay improvement, or checkpoint recovery claim.
- Colab confirmed the runtime terminated and reported no active assignments on the final session listing. Local source and compact results: `jax_experiments/tpu_qualification/`, `results-20261203.zip`, and `gameplay-20261203.zip`. Run05 source-manifest SHA-256 `85e492e25581396314b992386465010710f1da584495219410677257d17856e4`; benchmark/gameplay archive SHA-256 `b5109afdbd9b4378f3076a7955c98dcbac475257a291ee31d2820adab52fe1ba` / `1b7ca64a758865b58c59218603881ee6bdeb96d9f170724698b75166ebd74ded`. No checkpoint or raw fixture is published here.

## v5e-8 follow-up design

1. On one v5e again, cold-compile **one** 1M BF16 32×128, batch-256 resident chunk first. Complete three chunks, export and download actor/full state, and reserve an independent fresh process for one resumed chunk before adding comparison shapes. Measure the matching FP32 and historical host controls next. Consider compiler-cache reuse only after recording unambiguous cold build times.
2. Once single-device replay passes, repeat the fixture on the target Kaggle runtime. Shard only the rollout lanes first; keep each lane's board, key, environment scan and GAE local, and derive lane keys from global lane IDs. Keep replicated FP32 parameters and optimizer state; explicitly verify global advantage normalization, reduced gradients, global clipping, and one consistent KL-stop decision.
3. Benchmark one fixed global PPO geometry before increasing the global batch; compare live transitions, actual minibatch exposures and optimizer steps, warm versus cold costs, and device memory/collective overhead. Changing global lanes or minibatch alone is not a scaling result. No Kaggle work was launched.
