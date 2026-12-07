# KBC.9L — local qualification of data-parallel BC

No cloud allocation or submission, production BC, or PPO. The proposed
collective is a qualification candidate, not a production replacement.

## What the historical discrepancy was

[KBC.3](kbc3-throughput.md) failed the original parameter threshold at
global batch 256: `2.011e-4 > 1.5e-4`, despite reduced-gradient relative
L2 `1.335e-6`, largest gradient discrepancy `1.281e-8`, Adam-state
maximum `1.281e-9`, and CE difference `1.192e-7`. At global batch 512 its
first update passed narrowly (`1.467e-4`); that did not establish
multi-update or recovery parity. The saved T4 diagnostic lacks offending
parameter coordinates, so the exact historical outlier remains unverified.

The unchanged KBC.3 executable was replayed using the same sealed row
order and initialization in JAX 0.11.1/Optax 0.2.8 on two virtual CPU
devices:

| Incoming Adam state | Max local gradient difference vs isolated shard | Reduced gradient relative L2 | Max Adam-state difference | Max parameter difference | Largest-coordinate path |
|---|---:|---:|---:|---:|---|
| Fresh | `3.73e-9` | `5.30e-7` | `6.52e-9` | `2.56e-5` | final scalar head bias |
| Four real prior updates | `1.49e-8` | `1.56e-6` | `9.69e-8` | `1.54e-5` | final scalar head bias |

Clipping did not activate in these raw comparisons: preclip norms were
about 0.210 and 0.966. A separate active-clipping fixture reduced a
global norm of about 1,486 to exactly 1.0 and passed the update gate.
In the fresh raw replay, the largest coordinate's gradients were 0
and `−9.313e-10`; Adam's second moment was `0` vs `8.67e-22`, and bias
correction gave `m_hat = 0` vs `−9.31e-10` and `v_hat = 0` vs `8.67e-19`.
The `sqrt(v_hat) + 1e-8` denominator was `1.00e-8` vs `1.093e-8`.
The first step therefore turned the residue into a `2.556e-5` bias update.
After four real updates, the new gradients differed in sign, but the
retained moment history changed both bias-corrected ratios and reduced
the gap to `1.535e-5`. The explicit primitive-by-primitive trace
predicted the fused CPU result to FP32 rounding.

The bias shifts every legal logit by the same amount; legal-action
cross-entropy is mathematically invariant to that shift. FP32 summation
order leaks a nonzero derivative into this null direction. For zero
moments Adam's first-step map near the origin is approximately
`−LR · g/(abs(g) + epsilon)`: a `1e-8` discrepancy can produce a
parameter difference near the historical `2e-4` scale. This demonstrates
the mechanism without claiming that the archived T4 outlier was captured.
For example, with LR `3e-4` and a gradient gap of `1.281e-8`, the
first-step formula permits a parameter gap up to `2.34e-4` when the
gradients straddle zero; changing the threshold is not a numerical fix.
The candidate zeroes only that analytical-null gradient, leaving forward
values, exported parameter shape and existing optimizer history intact.
The original raw reference and thresholds remain unchanged.

The local RTX 4070 Laptop reproduced a threshold failure in FP32 when
the two shards ran sequentially on a single GPU. At the same shared
head bias, the first-step gradients were `−6.17e-9` and `+7.92e-9`,
creating a `2.47e-4` parameter gap. Four alternating full/partial updates
reached `5.22e-4` raw versus `4.86e-6` with the zero derivative. The
raw FP16 first-step outlier was instead a convolutional stem weight:
gradients `−4.846e-7` and `+4.472e-7` give near-opposite LR-sized
Adam updates (`5.87e-4` gap at stem coordinate `[0,1,4,133]`, with
preclip norms still about 0.210). Those stem gradients are not an analytical
null direction. The FP16 maximum gap across four updates was `1.70e-3`
raw and `1.81e-3` with the zero derivative; both variants failed.
This localizes the immediate FP16 failure to a small-gradient sign change
before Adam, separate from the scalar-bias issue; the CUDA reduction and
mixed-precision accumulation changes that caused it are not fully isolated.
The guarded no-clock-change run finished all four cases despite an allocator
warning. This was not an all-reduce run or a measurement of dual-GPU scaling.

The FP16 virtual-CPU trajectories also need separate interpretation:
on one logical device, the full five-update comparison reached
`2.74e-4`, but changing the comparison to start from the *same* incoming
state on the failing update made the parameter, optimizer and CE
differences exactly zero. The history diverged from small earlier
differences after the uneven 11-example update; an exact standalone
step is not evidence for sustained update parity. On two logical devices,
the first full-batch update already failed from the same incoming state:
the largest coordinate was a QKV weight, with gradients `+2.910e-7`
versus `−2.384e-7` and a `5.780e-4` parameter gap. Thus FP16 sign changes
are not confined to the stem, to uneven tails, or to inherited state
divergence. They remain visible after the shared-bias correction.

## Virtual CPU checkpoint and update tests

The test uses identical ordered Yeth batches, alternating 16 actual
examples with an 11-example padded update, and compares five accepted
updates with a direct global-batch reference. On two devices the valid
shards are `[8,8]` or `[8,3]`. Checks cover actual-count weighting,
FP32 accumulation/master/Adam, replica equality, all-empty rejection,
and continuation through the test sampler's epoch boundary and a
validation-driven LR reduction. The fresh process restores after
update two and must reach the uninterrupted update-five state exactly,
including scheduler, sampler, actor and optimizer. FP16 overflow is
deliberately injected and must leave state unchanged; a retry at the
normal scale must succeed. Portable actor and state digests were
independently checked after both processes.

| Logical CPUs | Precision | Max parameter gap vs direct | Original numerical gate | Exact fresh-process recovery |
|---:|---|---:|---|---|
| 1 | FP32 | `1.64e-6` | Pass | Pass |
| 1 | FP16 | `2.74e-4` | Fail | Pass |
| 2 | FP32 | `5.70e-6` | Pass | Pass |
| 2 | FP16 | `1.21e-3` | Fail | Pass |

Both FP16 overflow/rollback/retry tests passed. FP16's inability to meet
the comparison tolerance is separate from same-layout deterministic
recovery. Four virtual devices were optional and not needed.

## Prepared benchmark

The locally staged Jupytext notebook (`artifacts/kbc9l-qualification-staged/`
under the BC directory) embeds its source pins, uses sealed Yeth v1,
and was schema/syntax validated without cloud submission. The grid covers
the original, matched two-head and matched single-head actors in FP32/FP16
at local batches 16/32/64/128/256/512 where feasible.
Notebook SHA-256: `02635c70af34e42d19609b18d452ff9757c4e101b85103d3cd0fc991ed8c5be2`.

- Strong scaling pairs equal global batches; weak scaling pairs equal local
  batches. The separate independent sweep compares concurrent no-collective
  learners with each device's standalone rate at the same physical batch.
- Same-session numerical controls use the original CE/Adam/parameter bounds
  and include actual-example partial weighting. Compilation and first
  dispatch are separate from resident and mmap-to-update timing. Missing
  or failed cells are recorded instead of inferred.
- Local virtual-CPU smoke exercised both collective and independent
  benchmark update/timing paths; CPU
  timings and sequential single-GPU shard simulation are not scaling
  evidence. Require actual T4 numerical qualification and bitwise recovery
  in fresh processes at the selected batch, dtype and topology before any
  production BC campaign.
