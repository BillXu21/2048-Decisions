# TPU.15 — native KBC.11 BC and PPO qualification

**Blocked before Colab TPU assignment.** The single authorized v5e-1
request at **2026-12-09 07:43:37 UTC** hit a **120-second** assignment
read timeout (CLI exit 1). The server check afterward returned **no
active sessions**. No files were uploaded, no TPU code executed, and
no retry, fallback, Kaggle submission, or production run took place.
The operational receipt is local at
`jax_experiments/tpu_qualification/tpu15-colab-v5e1/operations.log`.

## Local evidence

- Sealed the final adapted [KBC.11](../kbc11-native-bc.md) actor and
  its separate CUDA recovery state without modifying either file.
  Restored its FP32 weights and Adam at **186,904 updates**, the cursor
  at the end of the **47,847,400-example** first pass, and the plateau
  state at LR `1e-4` (15 prior checks, no reduction).
- The actual Yeth migration fixture generated a CPU arithmetic witness
  for the first 256 examples in the deterministic second pass. Native
  CE for that batch was **0.44474450**. The two-logical-CPU collective
  on that inherited state matched the direct CPU update with maximum
  parameter gap **`1.33e-6`**, Adam gap **`4.66e-9`**, and CE gap
  **`2.98e-8`**. This is not a measured CUDA-versus-TPU next update.
- The two-rank CPU fixture checked the actual 232-example first-pass
  tail, a distinct deterministic reshuffle, actual-count weighting,
  native legal slots and null bias, and four resumed updates with a
  maximum parameter gap of **`5.35e-6`**. A separate process reproduced
  the state bytes after restoring the nonzero-Adam intermediate witness.
  Counters reached 186,908 updates and 47,848,424 exposures; these
  are disposable CPU proof steps, not a continuation campaign.
- Sealed 112 source/fixture entries and the full compressed Yeth
  input. Verified local hashes and extracted BC/PPO worker imports.
  The **disabled** Kaggle notebook was schema/syntax validated with
  108 pinned source entries; notebook SHA-256
  `0055721407bcaff98971e1db25a6876f5ec41ead9bdc8f80ddc2023698200736`.
  It was not executed. The planned BC→PPO handoff preserves optimizer
  and sampler state for BC, then uses fresh PPO Adam, a native-warmed
  eight-view critic, advisory temperature calibration and gated LR.

## What remains blocked

No physical TPU migration or recovery result, real BC batch sweep,
dataset residency measurement, warmed native/full-D4 PPO comparison,
FP32/BF16 hardware conclusion, or defensible eight-chip throughput
projection exists. The one-chip plan reserved a longer compile window
than TPU.13 and distinct fresh-process replay; it did not run. Do not
reuse TPU.13's full-D4 throughput as a native estimate. The staged
Kaggle path requires separate authorization and actual **eight-chip**
numerics and recovery before any training. Neither the TPU.3 reference
nor the frozen KBC.11 checkpoint is changed. Broader TPU.12 architecture
work was out of scope for this allocation.

## Separately authorized Colab retry — 2026-12-09 14:57:28 UTC

The unchanged sealed TPU.15 bundle was used for one more v5e-1 request.
The Colab assignment endpoint again hit its **120-second** read timeout
(CLI exit 1), and the post-request server check showed **no active sessions**.
No upload or compute took place. No further retry, fallback, or Kaggle
submission was made. Local receipt:
`jax_experiments/tpu_qualification/tpu15-colab-v5e1-retry/operations.log`.

## Separately authorized Colab retry — 2026-12-09 20:17:45 UTC

One v5e-1 assignment request using the refreshed sealed qualification
bundle (`d82454b9…`) hit the same **120-second** read timeout (CLI exit 1).
Colab confirmed **no active sessions** afterward. The earlier launcher
invocation stopped before contacting Colab because its local receipt
folder already existed; it did not count as an allocation request.
No inputs uploaded, no TPU code ran, and no further retry, fallback,
or Kaggle submission occurred. Local receipt:
`jax_experiments/tpu_qualification/tpu15-colab-v5e1-20261209-201731/operations.log`.

## Rapid qualification request — 2026-12-09 22:50:46 UTC

**Blocked before hardware assignment.** The sole newly authorized Colab
v5e-1 request ran with retries disabled and a 60-minute hard deadline.
The assignment endpoint again returned a **120-second read timeout**
(CLI exit **1**). The read-only checks immediately before and after
both reported **no active sessions**. This is an allocation failure,
not a TPU numerical, compilation, or throughput result.

The refreshed 112-member source bundle (`d82454b9…`), archived KBC.11
actor and continuation state, and Yeth archive were verified locally
and unchanged. The rapid driver reserves longer native anchor/replay
windows and seals completed phase receipts incrementally, but **never
ran remotely**. No upload, BC/PPO measurement, optimizer update,
hardware replay, BF16 result, or eight-chip projection exists for this
attempt. No fallback, resubmission, Kaggle run, or production change.

Verified local operations receipt:
`jax_experiments/tpu_qualification/tpu15-colab-v5e1-rapid-20261209-225038/operations.log`,
SHA-256 `e80a207e96a923783a43f37709c6a7834db1d5f8a84d437af610c48641e2b203`.
