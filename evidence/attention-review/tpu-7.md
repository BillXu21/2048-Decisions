# TPU.7 — Distributed production efficiency audit

**The original TPU.3 learner reproduced at 26,937 transitions/s on one Kaggle v5e-8 slice.** The newer stack reached **27,582/s** (+2.40%) and passed both numerical comparison fixtures and exact fresh-process recovery. Preserve [TPU.3](tpu-3.md) as the production reference. This audit used disposable states and did not train or promote a production checkpoint.

## Matched production geometry

Eight v5e chips, one JAX device per chip (ranks 0–7), four lanes per chip, 128 steps, **4,096 transitions/chunk**, one epoch with **16 actual updates per optimizer**, global batch 256/local 32, full D4 with the original 1,038,849-parameter actor. Both arms used identical sealed starting weights/state, BF16 actor operands, FP32 masters and Adam, and original objective, rates, and safeguards. The pinned private version 1 finished in **1,051 notebook seconds** after start, excluding Kaggle queue time.

| Stack | Synchronized samples | Transitions/s, aggregate | Chunk median / p95 | Lowering / cold compile+load / first call | Compiler scratch |
|---|---:|---:|---:|---:|---:|
| JAX/JAXlib `0.11.0`, libtpu `0.0.17` | 100 | **26,937** | 151.99 / 152.83 ms | 1.85 s / 119.11 s / 332.56 ms | 204.87 MiB |
| JAX/JAXlib `0.11.2`, libtpu `0.0.50` | 100 | **27,582** | 148.20 / 148.80 ms | 1.70 s / 14.98 s / 213.84 ms | 214.56 MiB |
| Matched random 1,080,193-parameter two-head actor, newer stack | 30 | **33,915** | 120.78 / 121.51 ms | 1.91 s / 16.28 s / 186.16 ms | 120.57 MiB |

- The old stack was **+0.66%** versus TPU.3's historical 26,759/s. The new stack cut instrumented cold compile/load by **7.95×** in one run per stack, at the cost of **+4.73%** compiler scratch. TPU allocator peaks on rank 0 were **191.90 → 284.62 MiB**, cumulative per process rather than per-chunk footprints. Volume dumps were enabled for both cold comparisons. Neither compile variance nor output of a clean production campaign was measured.
- The new stack passed a CPU import/native-link check on Kaggle before entering the slice, then an eight-chip collective probe (sum 28). It ran from a separate environment/process; NumPy also differed (`2.5.5` vs `2.4.6`). Treat this as a stack comparison, not an isolated JAX-version intervention.
- Cross-stack numerical parity passed on the sealed origin and an identical old-stack nonzero-Adam input, **not bitwise**. Actor and actor-Adam relative deviations versus update displacement were **3.89% / 11.01%** at origin and **2.94% / 3.89%** at nonzero Adam. Discrete state, RNG and counters matched exactly. Each stack independently replayed **197/197 leaves bitwise** in a fresh process from nonzero Adam.
- The random matched actor was **+22.96%** vs the same-stack original, with 30 measured chunks and no matched-actor replay or gameplay qualification. It is a candidate for a later matched experiment, not a production replacement.

## Production monolith timeline

The notebook exported native XPlane and XPlane-derived JSON. The streamed timeline identified three profiling calls on **each of all eight TPU ranks** per stack. The table reports medians on the slowest-finishing rank for each call; named loop spans are **inclusive**. Native HLO source mapping identifies the resident rollout scan and one-epoch optimizer loop. Profiled host times are distinct from the 100-call unprofiled benchmark.

| Traced interval | Original stack | Newer stack |
|---|---:|---:|
| Whole device program | 142.70 ms | 142.34 ms |
| Resident rollout loop | 35.80 ms | 36.45 ms |
| Optimizer loop (indexing, actor/critic, reductions, clipping and Adam) | **104.72 ms** | **103.77 ms** |
| Visible blocking collective events | 9.49 ms | 3.06 ms |
| Formatting category, across stages | 33.93 ms | 35.54 ms |
| Host submit-and-wait annotation | 159.15 ms | 155.83 ms |

The optimizer loop, not host housekeeping, is the largest traced stage. The host annotation exceeds the device span by roughly 16.52 / 13.50 ms; that envelope includes launch, waiting and profile instrumentation and is not a standalone data-transfer time.

- **Exposed collective timing:** 9.49 → 3.06 ms (about **6.6% → 2.2%** of the profiled device interval), computed from trace events after excluding enclosing while/conditional scopes from overlap. The trace shows **1,108 → 68** named main-track all-reduce events and four named gathers per chunk on the selected ranks. This is not a packet count or a sum across devices. No collective overlap was resolved on the async track; this does not establish that the hardware overlapped nothing. The 6.42 ms change in observed collective time did not translate one-for-one into a shorter device interval.
- **Newer-stack source attribution:** about **88.00 ms** actor-gradient work, **4.10 ms** critic-gradient work, **1.58 ms** targets/GAE, **0.045 ms** noncollective gather/permutation/index work, **1.30 ms** identifiable Adam/apply work, and **0.17 ms** validation/counter formatting. Named collective roles included **2.69 ms** gradient reductions, **0.30 ms** scalar metric reductions, **0.059 ms** training-row gathers and **0.013 ms** advantage normalization. Global norm clipping was not separately resolved from the fused optimizer work; older source metadata did not support the same leaf breakdown. Formatting is a separate trace category that crosses these stages; do not add it to them. Further decomposition requires better attribution, not assumptions about unassigned time.

## Host cost and CPU rollout feasibility

Host: AMD EPYC 7B13, 112 physical cores / 224 logical CPUs, affinity 0–223, 377.84 GiB RAM and 190 GiB shared memory. Advertised relevant ISA includes AVX2, FMA, SSE4.1/4.2, BMI1/2, AES and SHA; no AVX-512 or AMX was advertised. Mean benchmark process CPU was **42.9% / 32.2% of one logical CPU** old/new; observed whole-host nonidle time was about **0.84%** in both timing windows.

| Per-chunk host cost, median | Original stack | Newer stack |
|---|---:|---:|
| Metrics and counter transfers | 2.80 ms | 5.45 ms |
| Host validation | 0.067 ms | 0.091 ms |
| Chunk logging | 0.162 ms | 0.218 ms |
| Window wall rate including those operations and residual overhead | 25,252/s | 25,480/s |

Separately measured on the original stack: empty already-ready synchronization median **0.248 ms**; actor device-to-host copy **2.56 ms**; rollout tape/next-env upload **4.91 ms** for **515,872 bytes**. A disposable immutable 25.28 MiB capture took **11.67 ms** device-to-host, **21.22 ms** serialization, **15.56 ms** hashing, and **15.49 ms** local write (no fsync claim). Warm **64-game** evaluation took **3.17 / 3.29 / 1.69 s** at temperatures 0 / .5 / 1; first greedy and calibrated .5 passes took **9.34 / 10.81 s**, including compilation. The 4,096-row imitation check took **6.39 s first**, **0.048 s warm**. These diagnostic events are not charged to each benchmark chunk.

The separately compiled collection/suffix diagnostic matched the actual monolith **bitwise** on its tested chunk. It measured **38.21 ms** for resident TPU collection and **117.43 ms** for targets, gather/permutation and optimization together, versus **153.07 ms** end to end. Split timing is not additive inside a fused executable. For a serialized CPU collector to break even, those measurements leave **35.64 ms** per 4,096 moves without transfers or **28.17 ms** with actor and tape transfers: **114,914/s** or **145,413/s**. At actual 32×128 geometry, CPU-only full-D4 policy plus simulator gave **404/s** (10.14 s median), and the simulator-only diagnostic **63,128/s** without policy inference. The full CPU collector missed the modeled requirement by **284–360×**. No hybrid implementation is justified.

## Optimization priorities

1. **Vet the faster stack separately from adoption.** Its clearest win is cold compile/load; the warm gain is modest. Recheck parity and recovery on additional sealed boundaries before any runtime change.
2. **Investigate actor efficiency end to end.** The matched actor's hardware result is the largest observed throughput difference, but random weights and the shorter, unreplayed screen do not support adopting it.
3. **Keep the resident collector and current collective schedule.** CPU rollout is far below break-even; observed collectives are a small part of the newer-stack chunk. Static HLO lists **73 all-reduce / 13 all-gather** instructions on the old stack and **8 / 13** on the new stack, but use measured trace intervals, not static counts, to assess communication.
4. **Manage evaluation cadence before reworking ordinary host validation or logging.** A warm 64-game three-mode panel costs about eight seconds, whereas ordinary per-chunk validation and logging are sub-millisecond at the median.

## Artifact handoff

The local runbook, `jax_experiments/tpu_qualification/TPU7.md`, and `jax_experiments/tpu_qualification/tpu7-run-v1/` contain the prior queue observations, downloaded receipt, raw synchronized timings, native profiles, optimized HLO, buffer assignments, and verified summary. The 51-member archive SHA-256 is `efcbd84618c068ef2f74d448cedf5df8a6a25253c829898d97478ff5f309ba5e`. Raw traces and sealed inputs remain private.
