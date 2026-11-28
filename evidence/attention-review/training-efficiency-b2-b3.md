# B2/B3 — reference trace completed; CUDA memory fault stopped the comparisons

The 396k explicit-TF32 **reference profile completed** at the hash-checked Adam-16 and selected 5B BC boundaries. The following no-rematerialization comparison process failed during `jit_bc_step` with `CUDA_ERROR_OUT_OF_MEMORY` while loading an in-memory CUBIN. No variant completed its comparison; **no learner replacement was accepted**.

## Measured reference

| Measurement | Result |
|---|---:|
| First PPO chunk including cold work | 22.556 s |
| Warm profiled PPO chunk, 4,096 transitions and 48 minibatches | 12.892 s / **317.7 transitions/s** |
| Actor update / critic update | 7.799 s / 3.276 s |
| Rollout / targets / separately timed transfer checks | 0.498 s / 1.106 s / 0.122 s |
| First BC minibatch including cold work | 3.061 s |
| Warm profiled BC minibatch, 256 verified next expert rows | 0.161 s / **1,593 decisions/s** |
| Reference process allocator high-water mark | 1,632 MiB in use |

The profile is one warm trace, not an unprofiled median or a before/after comparison. Actor updates took about 61% of the chunk and critic updates 25%, in line with the [earlier cost audit](performance.md). The trace combines a PPO chunk and a BC minibatch. The captured GPU activity occupied 12.411 of 13.046 s of the device-event span (95.1%). About 4.731 s of event duration had cuDNN convolution symbols, 3.047 s had GEMM symbols and 2.272 s had transpose symbols; these are grouped event durations, not an exclusive wall-time attribution or a split by actor/critic. Dedicated H2D and D2H tracks recorded only about **2.39 ms combined**. This does not measure Python marshalling or the cost of fences; the roughly 10.7 s under host `checked` includes waiting for dispatched kernels, not 10.7 s of copy overhead.

The trace supports prioritizing differentiated compute over transfer/fusion complexity. It does not locate enough avoidable launch idle time to justify a fused update, BC indexing rewrite or buffer donation. Lazy epoch index uploads and scalar finite checks reproduced a complete small-actor CPU PPO chunk and an injected float64 KL stop after an epoch boundary; they have no 396k CUDA performance or recovery evidence.

## Stop and disposition

- The initial UAC cancellation (`overnight-20261128-190745`) was reviewed as pre-start with no owner/worker markers, prior verified reset and operator confirmation of no intervening changes. Original files were preserved. A single fresh attempt was separately UAC-approved inside the original campaign deadline.
- `overnight-20261128-200012` then ran **228.66 s all-in**, at loaded **1,800 MHz**, peaking at **65°C** and **2,823 MiB** in sampled telemetry; maximum telemetry gap **1.16 s**. The worker exited 1; the clock owner exited 0, and reset and post-reset query both returned 0. The stop was triggered by the CUDA worker failure, not a sampled thermal or clock threshold. Sampled memory does not establish peak transient module or allocator demand.
- The failure occurred in the `store` comparison stage, which co-hosted reference and candidate executables; the exception does not identify the failing arm or establish how much memory `store` needs alone. The per-executable compiler preflight did not prevent the module-load failure. The stage published no comparison; selective rematerialization, rollout-score reuse, compact bootstrap, accepted-combination testing, and 1M weren’t run. There was no automatic retry, no scientific update committed, no final seed used, and no production default changed.
- If a future attempt is separately authorized, first isolate reference and candidate **arms** in fresh processes and account for resident executables/module-load overhead as well as compiler-modeled buffers. Do not interpret this error as a benchmark of an isolated arm or raise a memory/safety limit to obtain a result.

Local profile: `overnight-20261128-200012/efficiency/profile.json` (SHA-256 `ab56220f7c0aed939b637518b9dc3ac906bb373298fffb8b5a892338f82a973f`); Perfetto trace SHA-256 `baee7269eb6a7837706df786adc57b1f44d07353447096e904fcacbbec5db1a4`. RTX 4070 Laptop, driver 592.00, Ubuntu WSL, JAX/jaxlib 0.11.1; data, checkpoints, traces and raw logs stay local.

## Follow-up preparation — CPU only

A staged harness (`isolated_benchmark.py`, `isolated_benchmark_worker.py`) runs one arm per fresh process in three AB/BA/AB timing rounds and stops on a failed child or headroom rejection. Six distinct CPU processes completed the real small-actor PPO/BC fixture for lazy epoch-index uploads with identical first actor gradients, full next-state/trace, BC state/optimizer/metrics and an injected float64 KL stop just after an epoch boundary. Separate focused tests reject over-budget compilation/dispatch, invalid driver readings, duplicate process evidence, and automatic retry. This is **not** parity or performance evidence for CUDA or the other variants.

The staged CUDA seam combines fresh observed device headroom with compiler-modeled incremental buffers/code and a separate 1,024 MiB reserve for driver/module demand inside the existing 6,500 MiB watchdog envelope. The read-only WSL query parsed successfully; no CUDA workload tested the admission rule. It is a conservative check, not a residency guarantee. The launcher was not enabled for this harness; any new CUDA packet needs explicit authorization, the existing independent watchdog and fresh UAC within the original deadline.

**Later integration:** `BenchmarkIsolatedEfficiency` now wires the harness into the existing watchdog. Offline tests verify explicit, single-variant admission after the fault, the original campaign cutoff, and fail-closed handling of partial or modified evidence. No isolated CUDA attempt was registered or launched. Neither the tests nor the new mode constitute operator authorization or CUDA recovery evidence.

**Separately authorized measurement:** The [isolated `save_dots` follow-up](selective-remat-b2.md) completed after fresh UAC. Its exact 396k TF32 fixture was 2.7% faster for PPO. It did not replay the co-hosted `store` fault or measure the other variants.
