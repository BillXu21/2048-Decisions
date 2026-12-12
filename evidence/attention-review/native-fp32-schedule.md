# Native FP32 PPO scheduling — 2026-12-12

**Retain `dispatch_late` as a local raw-Adam engineering candidate.** On eight
WSL CPU devices its median synchronized rate was **345.1 vs 136.7 transitions/s**
(2.52×) in six paired complete chunks. **No physical TPU result.** The
production default stays fixed. Only this candidate went through fresh recovery.

## Scope and provenance

- Decisions base `7ff6327`. [TPU.14](tpu-14.md) is full-D4; [TPU.16](tpu-16.md)
  measured 42.8 ms optimizer vs 16.0 ms tape in isolation and 75,156 synchronized
  / 58,866 inclusive transitions/s in long native training. Those numbers are
  context, not denominators. The faster sweeps changed cadence. [PPO.18L](ppo18l.md)
  and [PPO.19L](ppo19l.md) motivate checking nonzero moments, displacements and
  avoiding expensive observers in the timed path. [TPU.5](tpu-5.md) packing and
  [TPU.6](tpu-6-v5e.md) selective FFN saving lost end-to-end; neither result
  licenses extrapolation from a kernel or memory estimate.
- Local source branch `native-lab` / `perf/native-fp32`, snapshot
  `df34f365dc1528648cfc5dd49dd2c5d57f0b9bbd`, implementation
  `30906f75573b80ec169c7c7cd8ddb16b15d25915`. No original source Git history
  was present. Extracted a separate copy of the [fixed v4 packet](tpu-17-fixed-experiment.md)
  `23b38e4c62191a77cafec4871f6b019a91407e53b8bc559a76c1793324885470`;
  checked the archive and per-file pins. No access to the running allocation.
- WSL Ubuntu, JAX/JAXlib 0.11.2, Optax 0.2.9, eight logical CPU devices on
  one host, OPENBLAS/OMP threads 1 in final pairs. Continued BC actor, warm
  input critic (not the running fitted critic), seed 1717, actor LR 4e-6,
  critic LR 3e-4. Fixed raw Adam engineering fixture, not calibration or
  inference about A–J outcomes. Native FP32 actor, eight-view independent
  CNN, T=.5, reward /128, value scale 100, gamma 1, lambda .98,
  .85–1.15 ratio, .5 global clips, .02 KL prefix. 8×4 lanes ×128; 4,096
  rows, one shuffled epoch of 16 updates at 32 local / 256 global.

## Investigation

The critic already consumes the actor's scores and legal mask; the networks
do not share weights. Baseline CPU phase warm samples: tape 1.64/1.55 s,
optimizer 28.86/28.25 s. An offline compile overlapped part of the initial
exploration; all selection pairs ran separately. A full CPU trace export
failed; no trace attribution is claimed. The later controlled distributed
probes on the same first minibatch measured actor forward ~.10 s / gradient
~.58 s, critic ~.03 / .10 s including reduction. One full gradient+Adam
step took .789/.804 s, versus 5.42/5.18 s for three in a scan. These are
isolated probes, not additive costs. Moving the update across the compilation
boundary and varying the location of the conditional tested this finding.

Two-pair screens (baseline → candidate synchronized seconds/chunk, separate
runs; ordering indicative only):

| Change | CPU | Disposition |
|---|---:|---|
| Keep all three actor blocks for reverse mode | 33.81 → 32.77 | Small alone; use only inside the retained combination |
| Flatten gradients before pmean | 29.73 → 30.60 | Reject; already coalesced reductions |
| Keep + reduce-scatter gradients, shard Adam moments, gather weights | 30.54 → 30.92 | Reject combination; no isolated sharding claim |
| Split with host prefix check and kept activations | 29.80 → 12.12 | Reject 16 host checks |
| Split with whole-step device condition and kept activations | 29.95 → 29.93 | Reject; lost CPU gain |
| Split with late device condition and kept activations | 30.74 → 11.51 | Advance; trim redundant state forwarding |

An earlier WSL host-check run ended after warmup with a WSL service error;
an independent Windows CPU screen (JAX 0.11.1, Optax 0.2.8, stock remat)
measured 27.51 → 11.33 s; never pooled. No CUDA or Muon qualification.

The retained path reuses the pinned local tape, computes one permutation,
submits 16 calls to the same compiled update and finishes counters/metrics.
Local actor and critic gradients are outside the conditional. After a stop
pure local work can be wasted, but reduction, clipping, Adam, counts and
metrics are guarded on device. No per-step stop transfer. It uses the raw
unbounded critic/Adam route only; other settings invalidate the result.
The measured gain belongs to the combination, not specifically to removing
rematerialization. The CPU control-flow effect need not exist on TPU.

## Final paired run

Baseline and candidate lower/compile **1.426/7.213 s** and **.833/7.299 s**
(candidate sums four stages). Separate first executions **30.271/13.482 s**.
Each pair rewound to the **same baseline Adam-16** state and environment.
Order alternated AB/BA. Synchronized seconds include dispatch and full
output barrier. Inclusive adds the actual Cell audit and host observations;
neither includes setup, checkpoint I/O, evaluation or campaign logging.

| Pair | Base sync | Trial sync | Base inclusive | Trial inclusive |
|---:|---:|---:|---:|---:|
| 1 | 29.976 | 11.787 | 29.978 | 11.789 |
| 2 | 30.280 | 11.798 | 30.283 | 11.799 |
| 3 | 29.925 | 12.083 | 29.928 | 12.086 |
| 4 | 29.947 | 11.715 | 29.951 | 11.717 |
| 5 | 29.819 | 12.077 | 29.821 | 12.079 |
| 6 | 29.993 | 11.941 | 29.997 | 11.942 |
| Median | **29.961** | **11.869** | **29.965** | **11.871** |

Repeated workloads on one host and seed, not independent training samples.

## Correctness and recovery

- Separate same-batch probes at nonzero Adam: all 13 tape leaves and actor
  scores, legality and values byte-identical. Independent float64 GAE max
  error 2.13e-6 (no terminals in this sample). Reduced actor gradient relative
  L2 3.05e-8, max 3.73e-9, Adam state relative 1.69e-8, weights max 1.86e-9.
  Critic gradient, weights and Adam identical. Replica audit passed. Uniform
  legal behavior forced both learners to stop after one update (max difference
  1.49e-8). The probes expose gradients separately; the timed path returns no gradients.
- Fresh and nonzero complete chunks: all environment and discrete leaves exact,
  16 updates each, all finite. Cross-schedule **not bitwise**: max absolute
  1.65e-6 fresh / 9.54e-7 nonzero, actor Adam relative ≤4.15e-6, critic Adam
  ≤2.30e-7. Actor displacement relative ≤2.76e-4, critic ≤1.27e-6.
  Gates: max absolute and per-tree relative L2 <2e-5, displacement relative
  <1e-3. No long-run trajectory or gameplay equivalence claimed.
- Candidate's own Adam-16 saved with `resident.save`, uninterrupted next
  chunk vs different PID `resident.restore` and resumed execution: **216/216**
  byte-exact (198 state/environment plus 18 metrics), Adam 32. This tests
  checkpoint arithmetic, not asynchronous publication or accelerator ownership.

## Compiler receipt and minimum physical gate

CPU-hosted libtpu 0.0.50 virtual `v5e:2x4`, no device execution. Nonfatal
hostname/huge-page diagnostics. Base 148 static HLO convolution sites, 8
all-reduces, 13 all-gathers, 42,473,472 temporary bytes; kept-block monolith
133/8/13 and 42,250,240. Final prepare/start/advance/finish compiled in
16.65/3.44/36.41/1.27 s. Advance has 79 convolution sites, 4 all-reduces,
0 all-gathers, 44,808,704 temporary bytes; prepare 54/4/5 and 7,242,752.
Static counts are **not** dynamic work or runtime. Keeping intermediates
removes recomputation but increases liveness; repeated dispatch and buffer
copies may dominate. No speed projection.

Reproduce with `bash native-lab/bench.sh` followed by `bench`, `profile`,
`pair dispatch_late pair`, `pair dispatch_late resume`, `parity dispatch_late`,
`offline base` and `offline dispatch_late` in separate invocations; see local
`NATIVE_PERF.md`. Minimum future test: one separately authorized physical
v5e-8 session, no training campaign. Run the same raw fixture and numerical
gates, warm both, alternate six AB/BA pairs of identical Adam-16 chunks,
record compile, sync and audited wall plus dispatch profile. Reap before
fresh recovery. Require exact within-arm replay, parity, no count/stop
drift and a repeatable inclusive gain (screen threshold 5% median with
at least five wins); otherwise stop. Any promotion requires further
multi-origin, terminal, storage and long-horizon validation.
