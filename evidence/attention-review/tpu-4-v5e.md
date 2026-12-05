# TPU.4 — Colab v5e-1 hardware audit

**Result (2026-12-05):** the single-chip reference, exact replay, three distinct architecture cells, and two accumulation sweeps passed. KBC.7 joint D4 failed the preregistered BF16 score/symmetry gate before timing; it is not ranked. The [initial record](tpu-4.md) contains the checkpoint inventory, tensor dimensions, and earlier allocation failures.

One dedicated v5e-1, 15.75 GiB reportable HBM, JAX/JAXlib `0.11.2`, libtpu `0.0.50`, Optax `0.2.9`, NumPy `2.4.6`. Worker-group time was **27m 18s** excluding provisioning and downloads. Colab confirmed release. No production training ran; source checkpoints did not change.

## Reference and numerical qualification

- Reused the TPU.3 warm critic, full-D4 BF16 actor/FP32 master and optimizer, T=.5, raw score, one epoch, and 16 updates per optimizer. The single-device `32×128 / batch 256` chunk reached **2,765 live transitions/s**, median **1.482 s**, p95 **1.482 s**; 58.2 s cold compile/load excluding lowering; **2.08 GiB** compiler scratch. Fresh-process next state matched all **197 leaves exactly**. This checks single-device restart, not parity with TPU.3's distributed executable.
- The isolated TPU.3 per-chip shapes are **different** workloads: 32 PPO actor-gradient decisions took median **6.678 ms** (4,792 decisions/s); four resident lanes reached **13,758 live transitions/s**. No collectives or eight-chip scaling were measured in this packet.
- Original KBC.4/KBC.6, larger KBC.6, and wide KBC.7 passed legality, symmetry (roughly `1e−6` max BF16 D4 score error), finite updates and tolerance against original FP32 scoring. Max legal score delta was `.043–.082`; max behavior KL was `.00032–.00155`. KBC.4 and KBC.6 original weights shared an inference executable. The failed joint run did not log the three separate gate values before raising; do **not** attribute the failure to a particular threshold. The diagnostic now emits all values before rejecting the cell, without loosening the gate.

## Physical padding and operation attribution

The original short attention block uses width 160, five 32-wide heads, 16 tokens and 32 candidate/orientation streams per board. In compiler dumps, individual FP32 attention-score/softmax buffers with tiled layout `T(8,128)` show:

| Input decisions | Logical tensor | Dense bytes | Assigned span | Excess per such span |
|---:|---|---:|---:|---:|
| 32 | `f32[1024,5,16,16]` | 5 MiB | 40 MiB | 35 MiB |
| 256 | `f32[8192,5,16,16]` | 40 MiB | 320 MiB | 280 MiB |

That is **8× assigned storage** for those specific shapes, not 8× padded arithmetic. Buffers alias and reuse spans: **do not sum these excesses** or divide them by the compiled scratch size to claim a peak-padding fraction. XProf Memory Viewer could not reconstruct matching peak logical/physical heaps from the exported data; peak padding remains unavailable.

XProf 2.24.3 decoded three executions of PPO module `17979136440015387549`: **4.4385 s** of tracked device execution and **4.4382 s** of HLO self time. Ranked compiler categories: convolution fusion **53.0%**, data formatting **16.8%**, output fusion **14.5%**, loop fusion **8.2%**, copy completion **2.9%**. XLA labels some lowered actor matmuls as convolutions; this does not identify the stem or the critic as 53% of runtime. A separate first-source-location grouping attributed **16.3%** to the actor softmax/QK source line (including fused/associated work). Rematerialization-tagged work accounted for **19.8%**, overlapping other categories and not equivalent to removable time.

Isolated batch-32 timing: actor forward/backward **6.678 ms**, Adam-only **1.121 ms**, critic forward/backward **0.626 ms**. With 32 lanes, simulator-only took **23.7 ms** versus **210.1 ms** for policy rollout. These standalone timings are not additive shares of the fused PPO chunk; they do not justify moving the simulator off-device.

XProf explicitly flagged hardware utilization unavailable and its kernel-counter result contained no devices. **Actual MXU busy fraction, useful/padded FLOP ratio, and physical HBM/on-chip bytes are unavailable.** The whole mixed trace's *roofline estimates* were 220.6 GiB/s HBM, 124.5 GiB/s VMEM read, and 79.7 GiB/s VMEM write; these are not measured traffic or a PPO-only roofline.

## Throughput and geometry

Warm medians in original board decisions/s (rollout and complete chunk count live environment transitions). No architecture ranking by gameplay strength.

| Actor | Inference b32 | Actor fwd/bwd b32 | BC+Adam b32 | PPO+Adam b32 / 128 / 256 | Rollout l4 / 32 / 128 | Full PPO l32,b256 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 17,135 | 4,872 | 4,792 | **4,394** / 3,480 / 3,164 | 13,766 / **19,492** / 12,728 | **2,765** |
| KBC.6 larger | 7,840 | 2,130 | 2,067 | **1,915** / 1,479 / 1,397 | 6,752 / **10,112** / 5,473 | 1,242 |
| KBC.7 wide | 12,066 | 2,881 | 2,759 | **2,587** / 2,032 / 1,990 | 11,329 / **13,457** / 8,334 | 1,727 |
| KBC.7 joint | — | — | — | Numerical gate failed | — | — |

Wide beat conventional larger despite a larger parameter count; that compares actual trained architectures, not an isolated head-width experiment. Full chunk compiler scratch was 2.08/3.09/2.55 GiB (original/larger/wide); original PPO+Adam scratch rose from 207 MiB at b32 to 2,095 MiB at b256. Full chunk medians/p95s were 1.481/1.482, 3.298/3.299, and 2.372/2.372 s. All cells' compile, scratch, and synchronized sample distributions are preserved in the machine-readable results.

All four eligible weight sets finished 32 greedy games. Live moves/s and live-lane fraction were KBC.4 **9,465 / 48.0%**, KBC.6 original **8,764 / 44.4%**, KBC.6 larger **5,004 / 49.2%**, and KBC.7 wide **5,806 / 42.7%**. The two original actors shared the gameplay executable; their rates include different lane tails and are not an architecture speed difference.

## Effective batches and next experiment

FP32 accumulation at physical **32**, with actual-row weighting and exactly one clip/Adam step per optimizer; the 255-row tail also passed. Complete accumulation plus update rates at effective **256 / 1,024 / 4,096 / 16,384**: original **4,977 / 5,124 / 5,157 / 5,167** decisions/s; wide **2,972 / 3,029 / 3,045 / 3,050**. At effective 1,024, separately compiled gradient-only and gradient-plus-Adam median times differed by **0.71 ms** and **0.89 ms**, respectively; this is an implementation estimate, not a fused-kernel breakdown. A faster effective-256 isolated step does not establish an end-to-end PPO speedup. Higher effective batches change update semantics.

**Recommendation for the next eight-chip engineering run:** keep the qualified TPU.3 `32 total lanes × 128`, global 256, local 32 configuration as the anchor. Profile the original b32/l4 local workloads and their corresponding sharded kernels. First compare whether a genuinely block-sparse or packed independent score reduces softmax/layout costs; the dense packed `128×128` ablation is semantically distinct from true joint attention and does not guarantee skipping masked arithmetic. A local BF16 dense block-diagonal prototype passed legality/probability, actor/critic gradient and one-Adam-step checks (0.141% relative actor gradient difference), but has **no TPU speed, full learner parity, or recovery result**. Also try selective rematerialization after storage costs are measured. Require same-board, gradient, Adam, and learner/RNG parity before timing or adopting a replacement. Separately diagnose joint-D4 precision; no automatic training or architecture change.

### Artifact handoff

Three independently verified exports: priority **246** files, comparison **12**, effective batches **6**. Preserve them alongside decoded XProf tables and the fused-module self-time ranking. No binaries or traces are published in this text report.

| Archive | SHA-256 |
|---|---|
| `priority.zip` | `6bbfd56ef711e9d3ac7eee7d63a1a55e6db1c2888109769fb38a8396dfd844e9` |
| `compare.zip` | `b64dd49c33c29f18693842457454db788c2d01b667a3245289bb5fb82c86a8d4` |
| `effective.zip` | `6d422f57e5fa2734e2c2179f5413eb5587c7ebf7d91fe885a325254a952e7286` |
