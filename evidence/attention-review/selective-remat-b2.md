# B2 isolated follow-up — selective activation saving passes the 396k fixture

`save_dots` (JAX `dots_with_no_batch_dims_saveable`) made the checked 396k TF32 PPO chunk **2.7% faster** without changing its gradient, next state or trace. It increased process allocator high-water by **445 MiB**. Retain as an **opt-in for the measured workload**, not a new training default and not evidence for 1M.

| Metric | Reference block checkpointing | `save_dots` |
|---|---:|---:|
| Warm PPO chunk, median [range] | 12.852 s [12.783, 12.862] | 12.514 s [12.501, 12.524] |
| PPO throughput, 4,096 transitions / median | 318.7 transitions/s | 327.3 transitions/s |
| Warm BC minibatch, median [range] | .1962 s [.1736, .2407] | .1747 s [.1650, .1770] |
| BC throughput, 256 decisions / median | 1,305 decisions/s | 1,465 decisions/s |
| Summed lowering + compilation, median per child | 17.61 s | 17.95 s |
| Compiler-estimated incremental actor-step buffers/code | 1,593.0 MiB | 1,926.5 MiB |
| Allocator peak over child, observed range | 1,632–1,633 MiB | 2,078 MiB |
| Lowest observed dispatch slack beyond the 1,024 MiB reserve | 1,653.0 MiB | 1,319.5 MiB |

PPO timing ranges did not overlap. The BC ranges **did** overlap; there is no resolved BC throughput gain from these three minibatches, nor did the candidate trip the predeclared BC loss screen. Allocator high-water and sampled whole-device memory are different measures: sampled device high-water was **2,233 MiB** for both arms, not evidence that actual transient peaks were identical.

## Parity, scope and guard

- Fresh, sequential AB/BA/AB rounds; six distinct CUDA processes, one arm per process. Same immutable populated Adam-16 input and same next three expert minibatches from the frozen 5B cursor. Each process warmed its fixture and rewound before timing.
- First-minibatch actor gradient, full PPO next-state and captured trace (including optimizer, environment, RNG and permutation order), and BC resulting state/optimizer/metrics fingerprints matched exactly. The injected float64 epoch-prefix KL stop on the first minibatch of the second epoch also matched state and trace. This establishes fresh-process parity **on the tested boundary**, not all-checkpoint or 1M equivalence.
- Preserved full D4, raw pre-update critic inputs, fixed minibatches and reference update order. No scientific updates or final seeds. No separate greedy evaluation was executed with the variant, and no combined all-in speedup with [B1](eval-shape-b1.md) was measured.
- Run `overnight-20261128-203538`, sealed result `d0900d0e124c4d8bc2d16090d4cdd6c26a40d4aafe3f581949419110daca86be` (SHA-256). RTX 4070 Laptop, driver 592.00, JAX/jaxlib 0.11.1, Ubuntu WSL. All six leg seals, inputs and release hashes reverified. Loaded 1,800 MHz; **9m44s** all-in, **71°C** peak, **1.57 s** largest recorded telemetry gap. Worker and owner exited 0; clock reset and post-reset query both returned 0.

## Remaining work

The [co-hosted `store` fault](training-efficiency-b2-b3.md) remains a failed attempt, not an isolated memory comparison. Compact bootstrap and host-transfer variants have no CUDA throughput or recovery result. For raw score reuse, a read-only check of D2's captures found changes in **919/920** legal scores at origin and **925/925** at Adam-16 between the 32-lane rollout and the standalone 256-board first-minibatch scorer (absolute maxima 9.16×10⁻⁵ / 1.07×10⁻⁴). The shuffled minibatch scorer is not the exact time-major target preparation leg. These findings warn against assuming exact reuse; compare the actual raw inputs, targets and next-state bytes before considering substitution. No fusion, donation, 1M extension, or PPO fork follows from this result.

**B3 preparation (CPU only):** `BenchmarkTargetReuse` now requires exact actual time-major critic inputs, bootstrap, values, normalized advantages, returns and disposable next-state/trace before timing. The real small-actor CPU fixture captured the same rollout and bootstrap in both arms but detected changes in raw inputs, values, advantages, returns and state/trace. Offline tests proved that even a raw-input-only mismatch blocks timing and that only exact preflight dispatches timed arms. This is a validation of the gate, not a 396k CUDA comparison. No B3 CUDA request was registered, and separate authorization and fresh UAC are still required.
