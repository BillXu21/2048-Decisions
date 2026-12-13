# Native attention PPO: offline v5e-8 scaling analysis, 2026-12-13

**Prioritize throughput, not the largest compilable batch.** Keep the
primary at global 256, four environments/chip, 128 steps. After sealing,
measure global 256, 512, 1,024 and 2,048 first, alternating with 4, 16,
32, 64 and 128 environments/chip. Stop when throughput flattens, the
memory checks fail or time runs short. A useful joint candidate is
1,024 × 64 or 128 lanes if the isolated measurements confirm those knees.
These are hypotheses for hardware, not measured attention-critic speed.

## Method

[Google's v5e specification](https://docs.cloud.google.com/tpu/docs/v5e)
gives **16 GiB physical HBM**, 819 GB/s HBM bandwidth, 400 GB/s
bidirectional ICI and 197 TFLOP/s peak **BF16** per chip. The eight-chip
mesh is 2×4. Runtime reservations reduce usable memory; never budget
128 GiB as if one chip could address the whole slice. FP32 highest
precision throughput cannot be read from the BF16 peak.

Use `critic_offline.py` on the CPU host with JAX/JAXlib 0.11.2, libtpu
0.0.50 and Optax 0.2.9. Build native large actor, attention critic,
actual optimizer pytrees and sharded inputs as abstract arrays. Compile
for `v5e:2x4`, never dispatch to it. Report JAX `memory_analysis()` as
**arguments + outputs − aliases + temporary bytes**, divided by 2²⁰,
per chip. No donation; zero reported alias bytes. These are executable
estimates, not allocator readings. The physical runtime, loaded executables,
other arrays, asynchronous overlap and fragmentation are additional.

## Fixed and marginal storage

Let `b=B/8` be local minibatch, `L` lanes per chip, `T=128`. The local
tape is `128L` rows; the gathered tape has `1024L`. Require `B` to
divide `1024L`. The full state is replicated; environments are sharded.

* Actor 1,038,849 FP32 parameters (4,155,396 bytes); critic 814,849
  (3,259,396 bytes). Actor Muon routes 921,600 matrix entries to one
  momentum buffer. Other entries have two Adam moments. Its optimizer
  occupies 4,624,412 bytes including scalar state. Critic Muon routes
  808,704 entries (HWIO stem, eight block matrices and hidden), giving
  3,283,996 optimizer bytes. Adam uses two moments for all critic leaves
  (6,518,796 bytes, 17.70 MiB total logical state with actor Muon).
  A Muon worker does **not** necessarily have a larger persistent state:
  Newton–Schulz uses temporary Gram/product buffers. For example, the
  2,056×192 hidden matrix has a 192×192 short-side Gram. Five iterations
  add work and scratch, not five persistent copies. W decay is stateless.
* Dual Muon logical training state ≈14.61 MiB; baseline compiled chunk
  input and output ≈15.77 and 15.78 MiB. FP32 gradient payload for both
  roles is 7.07 MiB before tiling. One environment shard is `84L+20`
  bytes. A gathered training row has 64 board bytes, 4 action, 16 old
  log probabilities, 4 advantage and 4 return: 92 bytes or 92 KiB per
  lane per chip, plus permutation, gathers and temporaries.
* The actor scores four native afterstates per board, not four complete
  orientations. `[4b,16,160]` is 40 KiB per local row. Per block, QKV
  is 120 KiB, `[4b,5,16,16]` logits 20 KiB and FF expansion 160 KiB
  per row. The three actor blocks use `jax.checkpoint`: block inputs
  survive, but internal values can be recomputed during reverse mode.
  Critic `[b,16,128]` residuals are 8 KiB/row, QKV 24 KiB, four-head
  logits 4 KiB, FF 32 KiB per block, two blocks without rematerialization.
  Dense inputs and pre-readout units are 2,056 and 192 floats. These
  shapes describe individual buffers; summing every forward and backward
  tensor would misstate their lifetime. Stop-gradient decouples the roles.
* The rollout scan reuses per-step actor scratch, retaining observations
  across 128 steps rather than every activation. Values are mapped in
  128-board groups; bootstrap covers all lanes. The optimizer reuses its
  workspace across minibatches. Tape and backward peaks need not coincide.
  Short-sequence tiling, fusion, copies, collectives and compiler schedule
  changes make extrapolation nonlinear.

## Offline compilation, MiB/chip

`M/M` = actor/critic Muon, `M/A` = actor Muon and critic Adam. `batch`
isolates optimizer work on a replicated fixed tape; `tape` includes
diagnostic outputs. Neither is a substitute for the fused `chunk`.

| Roles | Program | Global B | L | Temp | Total |
|---|---|---:|---:|---:|---:|
| M/M | chunk | 256 | 4 | 47.83 | 79.39 |
| M/M | chunk | 1,024 | 16 | 219.33 | 250.89 |
| M/M | chunk | 4,096 | 16 | 745.37 | 776.93 |
| M/M | chunk | 1,024 | 128 | 258.84 | 290.40 |
| M/M | batch | 16,384 | 16 | 3,076.66 | 3,109.63 |
| M/M | tape | 256 | 32 | 26.33 | 37.34 |
| M/M | tape | 256 | 128 | 80.08 | 101.36 |
| M/M | tape | 256 | 512 | 839.23 | 901.65 |
| M/A | chunk | 256 | 4 | 47.50 | 85.46 |
| M/A | chunk | 1,024 | 128 | 258.33 | 296.28 |
| M/A | chunk | 1,024 | 512 | 870.94 | 908.96 |
| M/A | batch | 2,048 | 16 | 424.69 | 464.06 |
| M/A | batch | 8,192 | 16 | 1,596.23 | 1,635.60 |
| M/A | batch | 16,384 | 16 | 3,074.53 | 3,113.89 |
| M/A | tape | 256 | 256 | 327.46 | 362.46 |

The seven M/A cross-checks came after the initial M/M estimate. All
fit inside the same planning envelope. At B=16,384 M/M required 2.13
MiB more temporary space but **4.27 MiB less total** than M/A. At the
primary geometry M/M used 6.07 MiB less total. The extra Newton–Schulz
scratch did not outweigh the saved second moments in these programs.
The M/A fixed-tape slope was 1.53 MiB per local row from 256→1,024
local, then 1.44 from 1,024→2,048. Host lowering + compilation ranged
from 20 to 155 seconds across all 15 samples; this does not predict
TPU compilation time. The CPU-only virtual topology emitted hostname
and huge-page warnings; each listed executable returned memory analysis.

## Capacity estimates, not launch targets

Holding L=16 fixed, M/M fused peak rises **1.37 MiB per local
minibatch row** from b=128 to 512. Holding b=128 fixed, L=16→128
costs **0.353 MiB per extra lane** in the fused chunk. At b=2,048
the isolated optimizer occupies 1.52 MiB/row including fixed costs.
Tape-only grows from .67 MiB/lane (32→128) to 2.08 (128→512).
So a single global linear fit would hide a layout/schedule change.

For scale intuition use `64 + 1.50b + .36L` MiB for the training-dominated
region, not the large-L rollout regime. With 16 GiB physical and L=128
the algebraic intercept with capacity is **B≈86,800**. The controller
uses a higher, deliberately additive planning envelope instead:

```
rollout estimate  = 32 + 2L                      MiB
learning estimate = 96 + 1.65(B/8) + 2L           MiB
available         = 0.5 × min(16 GiB, smallest chip limit) − resident
```

At L=128 the padded estimate yields **B≈77,700** at full physical
capacity (ignoring runtime reservations) or **≈38,000** at half.
TPU.16 reported an allocator limit of 16.91 GB (~15.75 GiB) on v5e-8.
Using that limit gives **≈37,400** at half before resident allocations,
or **≈32,400** with an illustrative 1 GiB already resident. The latter
permits at most **16,384** on a power-of-two ladder at L=128; at L=64
the algebraic bound is ~33,000, barely covering 32,768. Do not schedule
32,768 on this extrapolation. At L=4 the tape itself limits global B
to 4,096 regardless of HBM.

Inverting the rollout-only envelope gives ~8,176 lanes/chip at physical
capacity, ~4,016 at half the historical allocator limit or ~3,504 with
the same 1 GiB reservation. Those are **low-confidence linear projections**,
not qualified lane counts. At B=16,384 the joint envelope instead leaves
~1,782 lanes with that reservation. For comparison the proposed joint
maximum (16,384, 512) budgets 4,499 MiB. No execution near those
intercepts is justified. All beyond-range figures extrapolate past
the compiler samples; divisibility, compiler tiling and allocation
behavior can invalidate them.

The controller checks previous peak plus next estimated footprint,
then current usage plus the estimate before lowering, then compiler
memory and allocator headroom before execution. These are conservative
vetoes, not claims that those overlapping counters are disjoint.
Require valid telemetry from every device. Stop an axis after two
successive gains ≤5% over the previous best, or a drop >10% below
the best. Missing telemetry, unsafe compilation or a failed worker
ends optional execution. Do not let the inference of abundant HBM
override these gates.

## Throughput and cadence

The [TPU.16 hardware screen](tpu-16.md#throughput-and-geometry) used
the native actor but an eight-view CNN critic and different optimizer.
At four lanes/chip synchronized throughput rose from 76.8k to 85.8k
and 89.6k transitions/s at B=256/512/1,024, then fell to 83.7k and
80.2k at 2,048/4,096. At global 256 the 32/64/128/256-lane series
gave 95.5k/99.6k/101.9k/101.4k. Combined 1,024 × 128 reached 117.4k.
This suggests **B≈512–2,048 and L≈64–128** as likely knee regions,
not guaranteed optima. The new critic and Newton–Schulz costs may shift
the batch knee upward.

Counting dense/conv/attention matmuls with two FLOPs per multiply-add,
actor forward ≈124M FLOPs per board and critic ≈14M. A rough roll +
learn cost is 0.67 GFLOP/transition including actor-block recomputation,
excluding optimizer, normalization, simulator, tiling and padding.
Increasing batch amortizes optimizer and collective latency. A ring-equivalent
gradient reduction would send ≈12.4 MiB/chip/update (`2×7/8` times
the raw payload); actual XLA collective algorithms differ. Neither 400
GB/s bidirectional ICI nor 819 GB/s HBM bandwidth implies achievable
kernel speed. Once MXUs fill, short reductions, activation traffic,
weight rereads, collective startup and 128 sequential game steps matter.

Even at b=32 the token GEMMs have 2,048 actor and 512 critic rows;
larger batches do not fix the 16-token attention length or 32-wide
heads. In an unfused FP32 160→640 projection, compulsory input/output
traffic alone bounds intensity at `2×160×640 / [4×(160+640)] = 64`
useful FLOPs/byte even with perfectly amortized weights. The nominal
BF16 ridge is ~241 FLOPs/byte; FP32 decomposition, on-chip reuse and
fusion preclude using that as a definitive bottleneck test. The same
actor projection at rollout L=4 has only 256 token rows, so increasing
lanes can help even after the optimizer batch saturates. Measure both.

Refresh interval is `1024L` transitions, updates/refresh `1024L/B`
before KL stops, updates per million rows `1e6/B`. B=1,024 and L=64
means 65,536 transitions and 64 updates per refresh vs 4,096 and 16
in the primary. B=16,384 on the isolated tape is only one update.
Recalibrate and compare matched learning at equal transitions **and**
time before considering a change.
