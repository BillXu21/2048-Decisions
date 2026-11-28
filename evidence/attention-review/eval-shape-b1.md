# B1 — 128 lanes cut exact 396k greedy evaluation time in half

Accept the 128-capacity evaluator for the **checked 396k explicit-TF32 greedy comparison**. On the exact 128 PPO development seeds, both the frozen BC origin and Adam-61 matched the historical 256-capacity scores, lengths and maximum tiles for **every seed**, at both shapes. Three warmed comparisons per checkpoint gave a **2.09×** median speedup with no overlap between timing ranges.

| Frozen checkpoint | 256 lanes, median [range] | 128 lanes, median [range] | Speedup | Active / allocated lane-steps, 256 → 128 |
|---|---:|---:|---:|---:|
| BC origin | 253.77 s [253.66, 253.81] | 121.51 s [121.34, 121.70] | 2.088× | 235,515 / 1,470,464 → 235,515 / 735,232 |
| Adam-61 | 186.61 s [186.55, 186.83] | 89.37 s [89.24, 89.39] | 2.088× | 197,130 / 1,081,344 → 197,130 / 540,672 |

Both capacities used 128 live lanes (`6120000–6120127`), existing per-seed keys, full D4, lowest-legal-index greedy ties, 16-step scan blocks, terminal/padding masks, and the original move limit. No lane refill, kernel rewrite, training, or final seeds. The reference and candidate first made one complete parity pass per checkpoint; three warmed paired rounds then alternated execution order with exact outcomes rechecked. Lowering plus compilation took 2.32 s (256) and 2.12 s (128). Compiler-reported temporary buffers fell from 504.25 to 252.17 MiB; this is not a per-arm measured device peak.

**Adoption boundary:** the opt-in `eval_shape_candidate.py` path keeps the pinned 256-lane default and reference executable available; the result does not establish interchangeability for other actors, devices, precision, sampled selection, or 1M. Use the same shape within a new comparison; require explicit parity before reusing historical game rows for an unverified checkpoint or runtime. BC/PPO learner throughput is unchanged by this evaluation-only test.

**Verification:** `overnight-20261128-181903/eval-shape/` on the RTX 4070 Laptop, driver 592.00, Ubuntu WSL, JAX/jaxlib 0.11.1. [D1](frozen-policy-7a.md) and [D2](advantage-audit-d2.md) were sealed before launch. The result and cell seals were rechecked after exit (`result.json` SHA-256 `f1cd8c75563ca2cb0740afea1a4ea3c799b6045ec96907b3c5c78a39a082a93d`). Measured both shapes on the same 1,800 MHz capped GPU, 44m11s all-in of 55m; sampled peak 80°C and 687 MiB for the attempt, largest telemetry gap 1.32 s. No watchdog stop; worker and owner exited successfully, reset and post-reset query both returned 0. Local per-game rows, weights and logs were not published.
