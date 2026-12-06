# TPU.5 — Short-sequence attention padding on Colab v5e-1

**Recommendation: keep the original fused-QKV actor and qualified TPU.3 distributed baseline.** No tested drop-in attention layout improved end-to-end PPO. Dense block-diagonal packing reduced compiler scratch and matched the original state bitwise on the tested chunks, but left the largest attention buffer unchanged and slowed the full learner. The KBC.7 joint actor's stock BF16 failure was specifically **D4 score symmetry**; FP32 attention operands cleared that gate without changing its threshold.

## Run and qualification

The main run (`tpu5-audit-v5e1-dec05`, 2026-12-05) used one free v5e-1: JAX/JAXlib `0.11.2`, libtpu `0.0.50`, Optax `0.2.9`, 15.75 GiB reportable HBM. The three worker groups took **44m 11s** total, excluding allocation, archive creation and transfers. The assignment was released. The baseline used the sealed KBC.4 1,038,849-parameter actor, TPU.3 warm critic, BF16 actor with FP32 master/optimizer state, original per-orientation scalar scores, and T=.5. No production training or modification of trained checkpoints; updates and recovery witnesses were disposable.

Full learner comparisons use 32 resident lanes × 128 steps = 4,096 live transitions, one epoch, and **128 / 32 / 16** Adam steps per optimizer at physical batch **32 / 128 / 256**. These are three separate same-batch comparisons, not equivalent update policies across batch sizes. At each batch, packed and reference complete next states matched **bitwise over all 197 leaves** on the tested chunk. Each of the six model/batch pairs also reproduced all **197 leaves exactly** from its own nonzero-Adam state in a fresh process. These are fixed-fixture properties, not general bitwise equivalence or an eight-chip result.

## Timing and storage

Nine synchronized full-chunk samples per configuration; compiler scratch is from XLA memory analysis, not allocator peak. Percentages compare median throughput to the original at the same physical batch.

| Physical batch | Reference / packed transitions/s | Packed throughput change | Reference / packed median, p95 (s) | Scratch, reference → packed (MiB) | Cold compile/load, reference / packed (s) |
|---:|---:|---:|---|---:|---:|
| 32 | **4,055** / 3,998 | −1.4% | 1.0102, 1.0105 / 1.0244, 1.0245 | 230.5 → 167.4 (−27.3%) | 48.80 / 48.63 |
| 128 | **3,035** / 2,720 | −10.4% | 1.3495, 1.3496 / 1.5059, 1.5061 | 1,053.7 → 942.6 (−10.5%) | 57.95 / 57.33 |
| 256 | **2,765** / 2,452 | −11.3% | 1.4816, 1.4818 / 1.6707, 1.6710 | 2,126.9 → 1,910.7 (−10.2%) | 57.98 / 58.07 |

**Batch 32 remained the fastest tested physical batch** for the original and packed learner. The original b256 matched the [TPU.4 reference](tpu-4-v5e.md). The packed layout did not justify testing a larger batch.

- **Original vs. dense packed:** Optimized HLO and assignments show `f32[32B,5,16,16]` and `f32[4B,5,128,128]`, respectively, with `T(8,128)`. Largest representative assigned square score spans were **40 / 160 / 320 MiB for both**. The original's useful logical scores occupy **5 / 20 / 40 MiB**. Packed HLO still has a dense `128×128` result and mask select; positions outside the eight `16×16` diagonal blocks occupy 7/8 of that logical square. This exchanges tile padding for dense masked entries, not proof that the compiler skipped masked work. Some other temporaries did shrink: isolated b32 PPO+Adam scratch went from **207.4 to 135.4 MiB**.
- **Key-major and folded heads:** b32 score, legal probability, actor/critic gradient and one-step Adam checks were bitwise on the TPU screen. The compiler swapped score axes for key-major and folded the batch to `[5120,16,16]` for folded heads, but both kept the **40 MiB** span and `T(8,128)`. Key-major had no isolated optimizer scratch reduction; folded heads saved **3.8%**. Optimizer throughput fell **4.3% / 4.8%** respectively; neither advanced.
- **Query streaming:** optimized HLO lowered the one-query map to loops, with `[1024,5,16]` slabs; the b32 Adam assignment contains a **4 MiB** slab in place of the sampled **40 MiB** square shape, not zero total attention storage. Scratch rose to **455.4 MiB** and optimizer throughput fell to **1,471 decisions/s** (reference **4,496**). It also missed fixed score (`.03963` vs `.02`), probability (`.02516` vs `.004`), actor gradient (`2.30%` vs `2%` relative L2) and critic parameter-step (`7.15e−5` vs `3e−5`) gates. It was not advanced.
- **Matched b32 XProf:** programs `13914632998244515488` (reference) and `480670952992993065` (packed) each appeared three times; HLO self-time sums agreed with device duration to within 0.02%. `data formatting` rose from **221 to 506 ms/chunk** while `output fusion` fell from **226 to 54 ms** and `convolution fusion` from **443 to 372 ms**. These are XProf categories, not one-to-one op correspondences or physical traffic. The net device duration rose from **1.008 to 1.023 s/chunk**. Neither trace exposed hardware utilization counters. The exports do not establish peak live padding, actual MXU arithmetic, or traffic by memory space; reused spans cannot be summed.

## Parameter-matched hardware comparison

The fresh independent model has width 128, two 64-wide heads, five transformer blocks, FF expansion ×4, and 16 tokens per orientation. It exactly matches the joint checkpoint's **1,080,193 parameters**, but not its cross-orientation attention or learned weights. This is an isolated hardware comparison, not a quality test, precision-controlled architecture ablation, or full-learner ranking. Rates are median original board decisions/s at **32 / 128 / 256** (seven synchronized samples per cell).

| Actor | Inference | Actor forward/backward | PPO+Adam | PPO+Adam scratch (MiB) | PPO+Adam cold compile/load (s) |
|---|---:|---:|---:|---:|---:|
| Original BF16, 1.04M | 17,598 / 13,387 / 11,378 | 4,807 / 3,682 / 3,279 | 4,496 / 3,511 / 3,165 | 207 / 1,185 / 2,095 | 31.6 / 41.5 / 42.2 |
| Original weights, packed BF16 | 17,118 / 11,286 / 9,455 | 4,754 / 3,201 / 2,835 | 4,263 / 3,070 / 2,753 | 135 / 953 / 1,959 | 32.9 / 41.6 / 42.6 |
| Matched independent BF16, random 1.08M | 19,431 / **21,046** / 13,974 | 6,076 / 4,931 / 3,651 | **4,736** / **4,551** / **3,477** | 104 / 603 / 1,374 | 28.4 / 38.3 / 49.3 |
| KBC.7 joint 1.08M, FP32 attention operands | 16,095 / 10,329 / 8,695 | 3,675 / 2,931 / 2,532 | 3,180 / 2,811 / 2,479 | 125 / 801 / 1,760 | 29.7 / 41.7 / 48.7 |
| KBC.7 wide independent BF16, 3.34M | 12,024 / 8,934 / 7,685 | 2,926 / 2,100 / 2,026 | 2,674 / 2,040 / 1,988 | 331 / 1,204 / 2,586 | 35.1 / 42.3 / 49.2 |

The matched independent model used representative **16 / 64 / 128 MiB** score spans, still eight times the logical short-array size with two heads. It achieved lower absolute memory and faster isolated optimizer steps than the original; it did **not** remove the compiler padding ratio. Batch 128 led its inference sweep, but not its optimizer sweep. No trained replacement is implied.

## Joint-D4 precision diagnosis

The uninstrumented sealed stock BF16 joint actor failed only self-symmetry on the original 136-board panel (eight transforms of 16 boards plus terminal); legality passed. The table records the main run's behavior KL in the **reverse** direction, `KL(FP32‖candidate)`, because an audit logger used the opposite direction from TPU.4. The largest stock legal score deviation (`.07177`, T=.5) bounds KL **in either direction** by `(2 × .07177 / .5)²/8 ≈ .01031` on this common legal support; the same bound stays below `.012` for every row. The direction correction therefore does not alter which gates passed. Full FP32 was the shape-matched numerical control, not a timed configuration.

The logger now records both directions and gates on `KL(candidate‖FP32)`, with a focused CPU regression. The diagnosis-only v5e-1 follow-up (`tpu5-audit-v5e1-kl`) received `Service Unavailable` before allocation; no runtime was left active. Exact candidate-to-FP32 KL values were not collected on TPU, so the historical-direction conclusion relies on the bound, not the reverse values in the table.

| Precision mode | D4 max abs (≤.01) | Legal score error vs FP32 (≤.25) | Main run: reverse KL | Gate outcome |
|---|---:|---:|---:|---|
| Stock BF16 (original scorer) | **.011012** | .071771 | .001287 | D4 only |
| FP32 QK and probability–V operands | .005886 | .070782 | .001723 | Pass |
| FP32 QKV and both attention contractions | .007160 | .068440 | .000221 | Pass |
| FP32 context projection operands only | **.011924** | .074457 | .001389 | D4 only |
| All FP32 | .00000191 | 0 | 0 | Pass |

The baseline already used FP32 softmax, residual addition, and orientation-mean accumulation; widening those was not an available precision change. Instrumented same-shape four-board comparisons found relative L2 drift against FP32 of **0.347% → 0.302%** in block-0 logits and **0.460% → 0.386%** in its softmax when attention operands were widened. These intermediate graphs can change fusion and rounding, so they support localization but do not isolate one faulty contraction. QK and probability–V were widened together; one-at-a-time attribution was not measured. The timed joint mode remains mixed precision and is not a stock-BF16 datapoint.

## Astra handoff

1. Keep the TPU.3 eight-chip `32 total lanes × 128`, global-256/local-32 learner as the reference. Do not switch to packed attention or interpret single-chip batch 32 as a recommendation to change the global effective batch.
2. For a next microbenchmark, consider one genuinely tiled/fused 16-token forward **and backward** implementation (e.g. Pallas), keeping scores/softmax on-chip and never issuing a dense `128×128` masked contraction. Test one isolated batch-32 update first; require a reduction in assigned spans or formatting **and** faster synchronized updates with original weights before paying for full replay and a sharded run. No custom kernel was compiled in TPU.5.
3. If pursuing joint D4 separately, start from the recorded FP32-attention-operand mode and requalify at the actual sharded shape. Keep joint attention distinct from packed-independent scoring.

`jax_experiments/tpu_qualification/tpu5-colab-v5e1/` holds sealed exports, `verified-summary.json`, decoded XProf tables, and `xprof-decoded/b32-program-comparison.json`. ZIPs retain optimized HLO and buffer assignments, numerical and timing distributions, and two native XPlane/Perfetto traces under `full-{reference,packed}-b32/`. No binaries, traces, or weights are published here.

| Export | Verified members | SHA-256 |
|---|---:|---|
| `priority.zip` | 68 | `a86e866f06ba3268e9b3da35e0764f822e5c81030627d2787bf3c2db6cc1c2e3` |
| `screen.zip` | 371 | `74caaf1a8c95c81a5ef910036e2773d5e0870c904e36490f06be6e0d12948826` |
| `final.zip` | 142 | `b38166c40309d656bc75892b54089f92b4a073879e16bdc95bbce88da1039c2f` |

Main run input bundle: `41fbcb8c74a5ae285632d79d4bfad96210af872c0d5e7d97688f4a189271f4fa` (57 sealed members).
