# Combined B1/B2 — exact fixed workload in roughly half the time

The accepted `save_dots` and 128-lane greedy evaluator worked together on the scoped 396k explicit-TF32 fixture. The median sum of one warm **4,096-transition PPO chunk, 256-decision BC step, and 128-game frozen-origin greedy evaluation** fell from **266.95 to 134.23 seconds (1.99×)**. Most of the difference is evaluation; this is not a 1.99× learner speedup or a full training-run wall-time claim.

| Warm component | Reference median [range] | Combined median [range] |
|---|---:|---:|
| PPO chunk | 12.740 s [12.714, 12.794] | 12.471 s [12.417, 12.503] |
| PPO throughput | 321.5 transitions/s | 328.4 transitions/s (+2.2%) |
| BC minibatch | .1833 s [.1675, .1851] | .1635 s [.1616, .1681] |
| Frozen greedy block | 253.966 s [253.726, 254.534] | 121.559 s [121.349, 121.595] |
| Fixed workload sum | 266.946 s [266.633, 267.432] | 134.226 s [133.934, 134.228] |

BC timing ranges overlap; the median is not an established BC gain. Total per-process lowering and compilation median was **15.91 → 16.24 s**; timed components exclude warm-up, compilation and proof checks. The compiler-estimated incremental evaluation allocation halved (**504.27 → 252.18 MiB**), while the wider workload's process allocator peak rose **1,633 → 2,078 MiB** because of training activations. These are different measures; the observed whole-device peak for the attempt was 2,235 MiB.

## Scope and verification

- Three sequential matched rounds (AB/BA/AB), six fresh CUDA processes, one arm per process. Same Adam-16 input and verified next expert BC batches. Greedy uses the immutable selected BC origin, not a post-update policy. Every score, length and max tile matched the historical 256-lane rows on `6120000–6120127`.
- Actor gradient, full PPO next state/trace, BC optimizer/metrics and the injected float64 KL-stop state/trace matched exactly. Both [rollout-score reuse](target-reuse-b3.md) and [compact bootstrap](compact-bootstrap-b3.md) stayed off; no adjacent production default changed. Scope is the checked 396k TF32 boundary, origin, seeds and runtime, not other checkpoint sizes or sampled play.
- `overnight-20261128-210644` completed in **29m09s** all-in of 40m. Loaded 1,800 MHz verified, peak **73°C**, maximum telemetry gap **1.28 s**. Both processes exited successfully; reset and post-reset query returned 0. The six leg seals/release, published prerequisites and combined seal SHA-256 `49b61c9d92443f44005b8c04ef80233812c2625bedb8aa79ab2577e27d6b75cd` were rechecked. No parameters were committed and no final seeds used.

Retain the opt-ins for this scope. Keep the padded target path, production defaults, frozen attention BC reference and historical V3 CNN strength reference. Raw checkpoints, game rows and telemetry are local.
