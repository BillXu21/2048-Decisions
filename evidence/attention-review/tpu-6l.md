# TPU.6L — Astra local preparation

**TPU.3 remains the production reference.** TPU.6L used CPU execution for correctness and WSL's virtual TPU topology for compilation only. No physical TPU, CUDA, Colab, or Kaggle job ran, and no production checkpoint was written. This packet does not establish TPU throughput or a deployable replacement.

The separate completed Astra review was not available in the accessible workspace or decisions repository. P0/P2/P3 below follow the requirements in the TPU.6L packet and the published [TPU.5 evidence](tpu-5.md); they have not been checked against a separate Astra document.

## WSL compile-only support

Two isolated Linux x86-64 environments pinned the recorded JAX, JAXlib, libtpu, NumPy, and Optax versions. Python **minor** versions match; host patch releases differed. Windows CPU correctness used JAX/JAXlib `0.11.1`, Python `3.13.1`.

| Reference stack | WSL Python / runtime | Requested topology |
|---|---|---|
| TPU.4/5 Colab v5e-1 | `3.13.14`, JAX/JAXlib `0.11.2`, libtpu `0.0.50` | `v5e:1x1`, host bounds `(1,1,1)` |
| TPU.3 production | `3.12.13`, JAX/JAXlib `0.11.0`, libtpu `0.0.17` | `v5e:2x4`, host bounds `(2,4,1)` |

- The Colab-stack **minimal v5e-1 fixture passed** via `jax.experimental.topologies.get_topology_desc` and abstract `NamedSharding`: optimized TPU HLO, buffer assignment, compiler memory analysis and a **13,503-byte** persistent cache entry. A second fresh WSL process reached that same cache entry but could not deserialize a *loaded* executable: `PjRtCompiler must be constructed with a Client to call DeserializeLoadedExecutable`. This establishes cache **creation**, not local reload or a Cloud TPU cache hit.
- TPU.3's eight virtual device IDs, coordinates, cores and process indices exactly matched the production runtime receipt, including rank order. The `0.11.0` topology lacks public `serialize()`. After guarding that call, the old stack emitted optimized HLO, buffer assignment, a memory report and a **9,817-byte** cache entry for the tiny eight-chip fixture, then crashed in `CompileOnlyIfRtClient::GetDefaultPjRtLayout`. A native dump surviving a client crash is **partial** compiler evidence.
- The sharded graph probe uses the TPU.3 notebook's embedded source ZIP (`947d7b66e36367aac1eb7e3cb41617a10a633f14b3e00ed3b4f4a6005fe0351e`), checked against all 40 members of the archived input manifest, not mutable workspace imports or executed notebook cells.
- **Actual TPU.3 graph, on both stacks:** the pinned production stack left optimized HLO, buffer assignments, and a **321.94 MiB** total-assignment report (largest preallocated temporary **160.47 MiB**), but the subprocess exited before an API memory receipt or target cache file. The Colab stack targeting the same 2×4 topology completed with **188.23 MiB per-executable scratch**, a **16,907,804-byte** cache entry and **7 all-reduce / 10 all-gather** optimized instructions (old native HLO: **73 / 10**). Compiler copies/fusions and instruction counts are not runtime collective cost. Neither stack ran the executable; the newer cache is not reusable across the older production stack.
- **Cache handoff requirements:** same pre-optimization program, argument shapes/dtypes/shardings, ordered topology and host bounds, matching Python minor and JAX/JAXlib/libtpu, relevant XLA/compile flags, and the same cache compression/key configuration. Match `TPU_ACCELERATOR_TYPE` and set `LIBTPU_INIT_ARGS=--xla_tpu_use_enhanced_launch_barrier=true` before importing JAX on both hosts. One later hardware canary must log an actual cache hit; do not infer it from a file name or silently falling back to compile. No cache binaries are in the public report or staged qualification ZIP.
- **b32 cache setup:** the benchmark helper disables caching during CPU fixture setup, and JAX memoizes its first cache-eligibility decision. Re-enabling the configuration alone left no target file. Resetting the **in-process** cache state after CPU preparation, then setting a new local cache directory and both persistence minimums to `-1`, produced reference actor-gradient and PPO+Adam cache entries of **10,684,741** and **15,599,091** bytes without changing compiler memory. This does not delete cache files.

## P0: costs identified from the existing TPU.5 b32 trace

Matched program `13914632998244515488` to the scheduled reference HLO and buffer assignment. The table divides XProf **self time** over three complete chunks. These are selected instruction groups, not estimates of achievable speedup. Projection identities come from weight/output shape, convolution dimension labels, and the actual fused subgraph; `precision_actor.py:23` alone is generic matmul attribution.

| Operation and scheduled anchors | Phase | Self ms/chunk |
|---|---|---:|
| FFN `160→640` expansion and GELU, e.g. `fusion.181` | Learner forward / rollout | 13.88 / 13.88 |
| FFN `160→640` expansion before GELU, `convolution_add_fusion.1–3` | Checkpoint recomputation | **11.78** |
| Fused QKV `160→480`, `fusion.207–209` / `.204–206` | Learner forward / checkpoint recomputation | 9.95 / 9.69 |
| Attention output `160→160`, `.1383/.1385/.1387` | Checkpoint recomputation | 3.49 |
| FFN `640→160` contraction, e.g. `.1375`; transpose convolution `.1388–1390` | Learner forward / activation adjoint | 6.83 / **50.39** |
| FFN expansion / contraction / fused QKV weight gradients, e.g. `.492/.499/.535` | Learner backward, not projection replay | 22.00 / 21.85 / 20.69 |
| Attention QK, `convolution_multiply_fusion{,.1,.2}` | Checkpoint recomputation | 5.73 |
| Attention probability–value mix, `fusion.222/.230/.238` | Checkpoint recomputation | 9.54 |
| Softmax max/subtract/exp, e.g. `.1373` / `.1382` | Learner forward / checkpoint recomputation | **76.19 / 75.37** |

**Paid projection-to-attention conversion (P2 trigger):** 39 BF16 head-shape copies accounted for **158.34 ms/chunk** (rollout **47.58**, learner forward **47.58**, checkpoint recomputation **46.94**, backward **15.86**, and target calculation **0.37**). For example, `copy.2785` changes `[1024,16,5,32]` from `{0,3,2,1}` to `{3,1,2,0}` before QK fusion `.21`; it has a **20 MiB** assigned span for **5 MiB** of logical values. Copies are real scheduled instructions, not the preceding bitcasts. Time is known from the old trace; actual traffic, peak live overlap and padded arithmetic are not. Do not add assigned spans or interpret their sizes as transfer counts.

**What changed locally:** B saves only the post-bias, pre-GELU **FP32** FFN expansion (the most expensive identified repeated projection; softmax is not a projection). C disables explicit block remat, without disabling compiler heuristics. P2 makes the fused QKV contraction expose distinct head and Q/K/V result axes to address the observed copy boundary. It leaves the `[W,3HD]` master weights and Adam schema intact. Each candidate is opt-in and tested alone.

In the matched v5e-1 b32 actor-gradient HLO, selective saving kept the three forward `160→640` expansion convolutions and removed all **three** corresponding recomputation clones. The compiler assigns FP32 `[1024,16,640]` spans of **40 MiB** each; scratch increased from **172.2 to 240.1 MiB**. Spans can reuse storage, and this is a scratch delta, not measured HBM peak or implied speedup.

All eight b32 compiler cells produced optimized HLO, native buffer assignments, and API memory analysis on the Colab stack. `Actor / Adam` compile wall time is WSL compilation only, not a runtime benchmark.

| b32 arm | Actor gradient scratch (MiB) | PPO+Adam scratch (MiB) | Actor / Adam compile (s) | Decision |
|---|---:|---:|---:|---|
| Reference | 172.19 | 207.39 | 15.66 / 22.49 | Stage |
| Save FP32 FFN expansion | 240.13 | 266.34 | 16.75 / 24.88 | Stage; removes 3 FFN expansion clones in both graphs |
| No explicit block remat | 494.00 | 520.59 | 15.28 / 22.48 | Not staged; component parity failed despite compiler memory feasibility |
| QKV layout | 172.86 | 207.90 | 15.31 / 23.63 | Not staged; no matching-copy reduction |

**P2 negative result:** counting only the original `[1024,16,5,32]` spelling made the target copy class look smaller. Including its permutations, such as `[1024,5,32,16]`, retained **12** BF16 head-shape `copy` instructions in each of learner forward, checkpoint recompute, and actor backward, in both b32 graphs. In PPO+Adam, **all scheduled `copy`** instruction counts in those three phase labels rose **23→29**, **12→21**, and **14→26**, including weight/bias permutations and gradient-side formatting. This was not a demonstrated producer–consumer layout improvement. No candidate copy-count delta was converted into milliseconds or transferred bytes.

## Sealed CPU parity and replay

The same KBC.4 FP32 weights, warm critic, frozen b32 board/action fixture and original PPO arithmetic were used for every arm. All arms matched legal scores and probabilities on the b32 panel, had D4 max error `1.91e−6`, and matched the standalone critic gradient. Complete comparisons used 4 lanes × 128 steps, b32, one epoch and 16 Adam steps in each optimizer. Floating complete-state comparisons are relative to the reference update displacement; integer, environment and RNG state must match exactly.

| Arm | Actor gradient relative L2 | One-update CPU gate | Complete state vs. original | Fresh-process replay |
|---|---:|---|---|---|
| A: reference | 0 | Pass | Bitwise | 197/197 exact |
| B: save FP32 FFN expansion | 0.655% | Pass | Numerical; actor displacement error 3.65% | 197/197 exact |
| C: no explicit block remat | **5.552%** | **Fail** | Numerical on this fixture; actor displacement error 12.50% | 197/197 exact |
| P2: QKV layout | 0.234% | Pass | Numerical; actor displacement error 3.01% | 197/197 exact |

No-remat also exceeded the one-update critic-parameter tolerance (`1.84e−4` vs `3e−5`) in the fused Adam graph; equal standalone critic gradients did not make that graph equivalent. Its within-implementation bitwise replay and looser complete-state pass do **not** override either component failure. No threshold was relaxed.

## Fixed-16 feasibility (P3)

The experimental Pallas kernel maps independent `(candidate, orientation, head)` streams onto 128 vector lanes. Each FP32 softmax normalizes only the 16 keys of its own stream. It preserves BF16 Q/K/V and probability operand casts, accumulates in FP32, and uses an explicit VJP with FP32 upstream cotangents and cast-boundary gradients. The Pallas backward recomputes the per-query softmax and accumulates dK/dV for each lane; there is no dense 128-token cross-orientation score matrix.

CPU Pallas interpretation passed a nonuniform-cotangent tile-boundary/tail fixture, cross-stream isolation in both directions, uniform and large finite logits, and the native **sealed fused QKV and output projection** boundaries including weight and input gradients. The arbitrary-cotangent max forward error was `2.38e−7`; max per-leaf relative VJP error was **0.169%** across the standalone fixtures and **0.048%** across the native projection boundary. This is numerical parity, not bitwise VJP equivalence or TPU execution evidence.

The combined forward-and-VJP microfixture compiled for v5e-1 with **two TPU custom calls** and retained optimized HLO and assignments. Zero reported **XLA temporary bytes** for its wrapper does not mean zero kernel-local working memory. With the whole sealed actor and b32 fixture under CPU interpretation, the variant **failed**: legal score max error **.05160** (limit `.02`), probability max error **.02306** (limit `.004`), actor gradient relative L2 **5.48%** (limit `2%`). Keep fixed-16 experimental and **out of the qualification bundle**; single-kernel parity and codegen were not enough to qualify repeated integration.

## Handoff

Only **reference → selective FP32 FFN saving** advance to the next separately authorized v5e-1 screen. Start at **b32** and **l4**; compare synchronized optimizer throughput and rollout against the same-allocation baseline, then require full local learner and exact fresh-process recovery before moving to the sharded executable. The stage rule is at least 2% isolated optimizer gain without more than 3% rollout loss, after component parity and memory checks. Keep layout, no-remat, and fixed-16 independent experiments, not combinations or defaults.

Local evidence is under `jax_experiments/tpu_qualification/tpu6l-local/`: `p0-final.json`, `offline-comparison-final.json`, `colab-*` / `production-*` compiler directories (including `colab-cache-reset-*-reference/`), `cpu-parity/{parity,replay}.json`, and `fixed16-actor-cpu.json`. The private staged archive contains only sealed sources, original KBC.4 and warm-critic inputs, the frozen fixture, and the qualification plan; no cache binaries, updated weights, or recovery witnesses are published.

Private `tpu6-qualification.zip`: **59 sealed members**, SHA-256 `699e2987b4bab3af0ba0d97968330688b0e59f01337cea2f6e16878423d70522`. Member seals, staged CPU imports and the baseline actor/fixture and promotion rules were checked from the extracted archive. No transfer to an accelerator service was made.
