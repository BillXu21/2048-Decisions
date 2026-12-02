# KBC.3 — Kaggle BC throughput, disposable states

**Recommendation:** For a future separately authorized 1M BC run, test
FP16 at **batch 256** first: 431–442 decisions/s vs 384–390 FP32 in
the same campaign, preserving batch and update count. Keep FP32 as the
reproducibility reference. FP16 is not bitwise-equivalent to FP32.
For independent CNN and attention runs, one device per model is feasible
on this allocation. Do not move the production pipeline to dual-device
attention without passing its numerical gate.

## Provenance and allocation

- [Private benchmark v1](https://www.kaggle.com/code/billll/2048-kbc3-benchmark),
  verified KBC.1 dataset v1, no scientific checkpoint inputs. Yeth is the
  original author of the published AI model, training code and dataset.
  Frozen input-order SHA-256
  `780977ec9799a18c48b1a3d8b320700838c2e6b4a424e21b824f32dde67d3de3`.
- Two 15,360-MiB T4s (SM 7.5); `PHB` PCIe topology, CUDA peer capability
  both directions (capability is not evidence that collectives use P2P).
  Four logical CPUs in affinity and cgroup, 30 GiB cgroup RAM, near 31.35 GiB
  reported physical total. Driver 580.178.04, CUDA driver API 13.0,
  JAX/JAXLIB 0.11.1 and Optax 0.2.8. No TF32/BF16 acceleration assumed or tested.
- FP16 uses the existing 6A scorer, static loss scaling (128), unscale before
  gradient clipping, FP32 master weights, Adam and sensitive reductions.
  FP32 uses the existing 5B `highest` path; neither uses a modified architecture.

## Single GPU

Synchronized kernel windows used eight cycling device-resident batches,
without host indexing/transfer in the timed loop. End-to-end used real mmap
rows and per-step host checks, normally ≥30 s; repeated leading/baseline
cells used ≥50 s. Different windows are independent, so their difference is
not an exact overhead estimate. `Temp` is XLA executable temporary storage,
not maximum physical GPU consumption.

| Batch | FP32 kernel / end-to-end decisions/s | FP16 kernel / end-to-end decisions/s | FP32 / FP16 temp (GiB) |
|---:|---:|---:|---:|
| 32 | 412 / 425 | 488 / 451 | 0.29 / 0.29 |
| 64 | 426 / 393 | 482 / 461 | 0.59 / 0.58 |
| 128 | 424 / 393 | 468 / 450 | 1.18 / 1.16 |
| 256 | 403 / 384 | 450 / 431 | 2.36 / 2.32 |
| 512 | 381 / 355 | 428 / 405 | 4.72 / 4.64 |
| 1024 | Runtime OOM | Runtime OOM | — |
| 2048 | Skipped after OOM | Skipped after OOM | — |

Repeat end-to-end: FP32 batch 32 **408**, FP32 batch 256 **390**, FP16
batch 64 **464**, FP16 batch 256 **442**. Noise is material at small batch
sizes; batch 64 has the best measured rate, not necessarily the best learning.
FP32 at 256 recorded **2.42 GiB** JAX peak active allocation; 512 swept
shapes raised the cumulative peak to **4.77 GiB**. `nvidia-smi` saw up to
**11,325 MiB** reserved/used after large-shape attempts (allocator pooling;
not active model memory). Each JAX allocator limit was 10.92 GiB. The OOMs
are for this runtime and allocation history; fresh-process maximum capacity
was not measured.

## Baseline phase and loader audit

Batch 256 FP32 synchronized probes: indexing and batch preparation **0.35 ms**,
H2D **0.38 ms**, independent legality **0.21 ms**, standalone candidate+D4
**0.23 ms**, forward **142 ms**, forward+backward **573 ms**, isolated Adam
**1.40 ms**, dispatch enqueue **1.91 ms**, completed stats read/check **0.10 ms**,
full synchronized update **612 ms**. These are isolated probes, not additive.
Compilation was **4.44 s**; a 2,048-row validation including first call was
**2.84 s**, disposable checkpoint export **0.13 s**, and restore plus exact
state/next-update checks **6.64 s**. Median GPU utilization was **100%**, memory
utilization **47%** and process CPU about **0.014 core equivalents** during
the FP32 batch-256 end-to-end interval. Dominant cost is on-device model
forward/backward. These counters do not establish a compute-vs-bandwidth
roofline or exclude device-side memory pressure.

| FP32 batch 256 loader trial | Decisions/s |
|---|---:|
| Mmap serial in loader block | 315 |
| RAM serial | 377 |
| RAM prefetch, 1 / 4 workers | 399 / 401 |
| Device compact gather, sync each / every 8 | 394 / 395 |
| Device compiled scan, 8 updates | 319 |

RAM copy took **0.29 s**. The loader-block mmap observation was materially
slower than the independent **384–390** batch-256 mmap runs, so the apparent
prefetch gain is not a clean estimate. All loader fixtures preserved the
ordered examples; the compiled scan passed the checked exact update/loss
sequence but was slower. Keep mmap as default. Treat one-worker prefetch
as an optional candidate pending interleaved retest; do not materialize
afterstates/D4, add extra workers, cache the whole dataset on device, or
change checkpoint behavior based on these results.

## Numerical checks and independent jobs

- Matched FP16/FP32 batch 256: max legal-logit difference `8.62e-5`,
  initial CE difference `1.19e-7`, gradient relative L2 difference
  `9.74e-4`. Last 16 of 64 matched updates averaged CE **0.79764 FP16 /
  0.79769 FP32**. FP32 master and optimizer dtypes, finite updates and
  portable actor round trip passed; the disposable baseline resume
  reproduced the next update exactly.
- Equal 32,768 examples, FP16 batch 256 vs 512 (128 vs 64 steps): last
  eight minibatch CE **0.7480 / 0.7841**. Those tails cover different numbers
  of decisions; this is not a matched validation or a tuned scaling result.
- Historical V3 CNN architecture and update, one-hot hard labels and
  common benchmark Adam schedule. At batch 128 on the same 10,240 source
  decisions/model, attention was **385 standalone / 398 concurrent** and
  CNN **271 / 245** decisions/s. CNN slowdown **9.7%**; apparent attention
  improvement **3.3%** is not a reliable gain. Aggregate to both fixed jobs
  completing was **490 decisions/s**; neither rate is a production claim.
  Devices and allocators were isolated within a shared process with readonly
  mmap; GPU 1's active JAX peak was **0.62 GiB**.

## Data-parallel attention

[Private parallel audit v1](https://www.kaggle.com/code/billll/2048-kbc3-parallel-audit)
used the same dataset, row order, seeds and allocation class. The benchmark
used `jax.shard_map`, replicated FP32 params/Adam, batch sharding, and
`pmean` before clipping/Adam. Comparisons to single-GPU timings are across
sessions; no claim of superlinear scaling. One-update parity was checked
in the same session using the exact same global batch.

| Global batch (per GPU) | Single / dual decisions/s | Speedup / apparent efficiency | Gradient relative L2 | Max parameter difference | Verdict |
|---:|---:|---:|---:|---:|---|
| 256 (128) | 384 / 820 | 2.14× / 107% | 1.33e−6 | 2.01e−4 | Failed predeclared 1.5e−4 bound |
| 512 (256) | 355 / 656 | 1.85× / 92% | 1.51e−6 | 1.47e−4 | First update passed; larger-batch candidate only |

For global batch 256, max gradient difference was `1.28e−8`, Adam state
`1.28e−9`, update relative L2 `6.64e−4`, and max CE difference over 32
matched updates `1.19e−7`. The discrepancy is concentrated in the update
relative to the tiny gradient differences; these results do not diagnose
the exact source of the parameter outlier or override the original gate.
For global batch 512, update relative L2 was `4.89e−4`; there was no
matched multi-update curve at that shape. Neither result establishes exact
checkpoint continuation across device counts.

The executable contained all-reduce; a synchronized isolated FP32 reduction
of one actor-sized gradient took **1.55–1.56 ms** versus **312–780 ms**
per measured training step. The isolated measurement is not the full
collective cost of the actual learner. Cumulative active JAX allocator
peaks were GPU 0/1 **2.44/1.25 GiB** after global 256 and **4.80/2.44 GiB**
after global 512; GPU 0 also ran the single-GPU reference. The batch-512
rate was 1.71× the single-GPU batch-256 rate, but has half as many updates
at equal exposure. Do not substitute it for the batch-256 recipe.

Both notebooks completed. Kaggle's reported consumption rose from
6.29 h to 6.79 h across the campaign (about **30 accelerator minutes**).
No local RL, production BC, PPO, or gameplay campaign ran.

## Wall estimates, training-only

Hours at representative end-to-end rates, excluding repeat setup,
validation and checkpointing. Short measurement extrapolation, not
guaranteed completion times. Eligible full train excludes RL reserves.

| Configuration | 8M | 16M | Eligible 47.85M | Raw upstream train 48.59M* |
|---|---:|---:|---:|---:|
| FP32 batch 256, 387/s | 5.74 | 11.48 | 34.34 | 34.88 |
| FP16 batch 256, 437/s | 5.09 | 10.17 | 30.41 | 30.89 |
| FP16 batch 64, 462/s | 4.81 | 9.62 | 28.77 | 29.22 |
| Dual FP32 global 512, 656/s (different step count) | 3.39 | 6.78 | 20.26 | 20.58 |

*Size projection only; do not train on reserved games. Full-corpus exposure
would require multiple sessions and could exceed a weekly quota. Batch 64
changes optimizer steps and schedule position at a fixed exposure.

The two runs' sealed settings, timing tables, telemetry samples, and loss
curves are in their private Kaggle outputs under `kbc3/`. Local download
copies: `jax_experiments/kaggle_bc/artifacts/{benchmark-output,parallel-output}/kbc3/`.
