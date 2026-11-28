# B3 — compact bootstrap is not an exact replacement

**Keep the padded final-board bootstrap.** On the 396k TF32 Adam-16 fixture, scoring the final 32 boards directly instead of tiling to 256 changed bootstrap inputs, values, targets and the disposable next state. The time-major score recomputation and its critic values were bit-identical. The packet rejected interchangeability before timing.

| Checked input or output | Differed | Maximum absolute difference |
|---|---:|---:|
| Time-major critic inputs and values | None | 0 |
| Legal logits on the 32 consumed bootstrap boards | 112 / 112 | 9.92×10⁻⁵ |
| Bootstrap values (reward/128 units) | 26 / 32 | 3.05×10⁻⁵ |
| Normalized advantages | 3,870 / 4,096 | 4.41×10⁻⁶ |
| Returns (network units) | 1,781 / 4,096 | 3.58×10⁻⁷ |

The rollout, legal masks and bootstrap argmax matched. The comparison ignored the reference's duplicate padding: the digest compared only inputs to the 32 consumed predictions. The change failed exact next-state/trace parity; there is **no measured speed or learning result**. [Rollout-score reuse](target-reuse-b3.md) was separately rejected, not combined with this experiment.

Run `overnight-20261128-210205` used two separately supervised CUDA audit workers; no timing worker, committed optimizer update, or final seed. Seal SHA-256 `810aa886c044e5eaf659d6423d363cbebafa75c4901813a06a75c6af167c3020`. **98.30 s** all-in, loaded **1,800 MHz**, peak **67°C / 2,805 MiB**, maximum telemetry gap **1.01 s**. Worker and owner exited 0; reset and post-reset query both returned 0. Local source and capture seals verified; raw arrays and logs stay local.
