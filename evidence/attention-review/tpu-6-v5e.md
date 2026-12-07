# TPU.6 — Measured v5e-1 hardware qualification

**Keep the original TPU.3 learner.** Selective FP32 FFN activation saving removed all three expansion recomputation clones and improved isolated b32 PPO+Adam throughput by **3.19%**, but the complete l4/b32 learner was **2.62% slower** and used **26.77% more compiler scratch**. Both implementations passed exact within-arm recovery. This is a single-chip result, not evidence for replacing the eight-chip production reference.

The [first attempt](tpu-6.md) timed out during assignment. The one explicitly authorized retry used the unchanged [TPU.6L](tpu-6l.md) bundle on one free Colab v5e-1 on Dec 6 local time (Dec 7 UTC), with no automatic retries or hardware fallbacks. JAX/JAXlib `0.11.2`, libtpu `0.0.50`, NumPy `2.4.6`, Optax `0.2.9`, Python `3.13.18`. Verified worker groups used **10m 40s**, and the allocation request through confirmed release took **11m 02s**. No other architecture ran, no production training ran, and no input checkpoint was changed.

## Matched timing and memory

One original trained actor and one precision-preserving selective-save implementation; same decisions and disposable state. b32 work counts original board decisions; l4 runs count live transitions (four resident lanes × 128). Full learner: one epoch, **16 updates per optimizer**. Each cell has nine synchronized samples. Compile/load time below excludes lowering and uses the cache-disabled benchmark path, not the canary. Compiler scratch is not allocator peak.

| Workload | Reference → selective median rate (/s) | Median / p95, ref → selective (ms) | Compiler scratch, ref → selective (MiB) | Compile/load, ref → selective (s) |
|---|---:|---|---|---|
| b32 inference | 17,084 → 17,072 | 1.873 / 1.971 → 1.874 / 1.947 | 2.87 → 2.87 | 3.35 → 3.58 |
| b32 actor gradient | 4,775 → 4,833 | 6.702 / 6.800 → 6.621 / 6.650 | 172.19 → 240.13 | 19.14 → 21.73 |
| b32 PPO+Adam | 4,224 → **4,359** | 7.575 / 7.826 → 7.341 / 7.535 | 207.39 → 266.34 | 33.52 → 35.73 |
| l4 rollout | 13,772 → 13,788 | 37.176 / 37.305 → 37.135 / 37.305 | 3.45 → 3.45 | 2.54 → 2.49 |
| Full l4/b32 PPO | **3,699** → 3,602 | 138.428 / 138.613 → 142.148 / 142.531 | 212.18 → 268.98 | 43.73 → 49.81 |

The candidate exceeded **1.02×** original isolated PPO+Adam throughput and kept **1.001×** original rollout throughput (floor **0.97×**), so the full learner and replay stages ran. The observed optimizer gain did not carry over to the fused learner. Process-scope HBM allocator peaks were **222.81 → 318.54 MiB** in the screen and **156.18 → 236.23 MiB** in the full-stage processes. These pools include other work in their process (including parity checks) and do not establish per-operation HBM peak, traffic or padding.

## Numerical qualification and recomputation

- **b32 components:** legal scores and probabilities matched exactly, D4 max absolute error was `9.54e−7`, the critic gradient was bitwise equal and actor gradient relative L2 difference was **0.0545%**. One-step actor parameter max absolute difference was `3.97e−6`; critic state and critic Adam matched exactly. Actor Adam relative difference was **0.1195%**. No threshold changed.
- **Full learner:** the candidate passed the preset complete-next-state tolerances, but did **not** match bitwise across arms. Environment, RNG, counters and learning rate agreed exactly; actor update displacement relative L2 difference was **12.38%** and actor Adam **13.31%**, both under the **15%** limits. Actor parameter max absolute difference was `3.86e−5`. These fixture results are not general bitwise equivalence.
- **Fresh process:** both implementations replayed **197/197 state leaves bitwise** from their own sealed nonzero-Adam witness. Updated weights and recovery witnesses were disposable and not exported.
- **Optimized TPU HLO:** matched the BF16-operand/FP32-output `160→640` forward expansion by output `[1024,16,640]` and `io` contraction labels, not the FFN contraction adjoint with `oi`. Both hardware-compiled b32 actor-gradient and PPO+Adam graphs retained three forward expansions. The original had **three** checkpoint recomputation clones; the selective graphs had **zero**. This is a targeted projection result, not elimination of all rematerialization.
- **On-device XProf confirmation:** over three separately profiled optimizer calls, the reference program (`14324772711651885080`) executed each of its three recomputation fusions three times: **9 occurrences**, totaling **276.24 µs** device self time (92.08 µs/call). The selective program (`1517822798120995412`) retained all nine forward expansion occurrences and had **zero** recomputation occurrences. The traced device interval averaged **6.226 → 6.445 ms/call**, opposite the direction of the unprofiled synchronized host medians. The three profiled calls confirm operation removal, not a repeat of the warm throughput benchmark or a durable kernel-level speedup.

## Hardware cache canary: miss, no fallback

One cache-only lookup used the exact TPU.6L offline artifact for the BF16 `128×128` matmul/tanh, not a learner binary. The native lookup requested a different key (offline suffix `90e6fb95…3c`, hardware `f866df9e…cf`) despite matching runtime package versions and the single-device shape. Cause of the key divergence was not isolated. The lookup took **0.229 ms** (whole cache-only request **2.604 ms**, excluding lowering). **Nothing was deserialized or executed, and compilation was blocked.**

A separate fresh process with caching explicitly disabled ran the **cold control**: lowering **19.99 ms**, compile/load **216.80 ms**, first synchronized execution **3.89 ms**, expected output verified. This is not a fallback or a cache-hit timing. WSL can produce cache entries, but portable reuse on physical TPU remains unproven.

## Artifact handoff

The local `jax_experiments/tpu_qualification/tpu6-colab-v5e1-retry/` directory contains `operations.log`, `verified-summary.json`, `xprof-decoded/trace-attribution.json`, and two sealed archives. Only aggregate results are published; no weights, cache binaries or traces are included here.

| Archive | Verified files | SHA-256 |
|---|---:|---|
| `screen.zip` | 115 | `e5e56e25e0c7522d0b84d7abf06dc0602e1000d90fe3bf008030b74c1bbca149` |
| `full.zip` | 45 | `1b11c14ed2241549e1674a5b8a5592309d45a40f62b2d387bfee76837195bcae` |
