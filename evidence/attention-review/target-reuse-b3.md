# B3 — rollout-score reuse is not an exact replacement

**Keep target-side score recomputation.** The 396k TF32 Adam-16 audit found that feeding the critic raw scores directly from the 32-lane rollout instead of recomputing in time-major 256-board batches changed every board's raw score vector and the complete disposable PPO next state. The packet stopped at its parity gate; **there is no measured speedup**.

| Checked input or output | Differing elements | Maximum absolute difference |
|---|---:|---:|
| Raw legal scores | 14,662 / 14,681 | 1.20×10⁻⁴ |
| Critic values (reward/128 units) | 3,050 / 4,096 | 4.58×10⁻⁵ |
| Normalized advantages | 4,029 / 4,096 | 6.20×10⁻⁶ |
| Returns (network units) | 2,166 / 4,096 | 2.38×10⁻⁷ |
| Live boundary bootstrap | 0 / 32 | 0 |

The rollout, time-major board order, legal masks, tiled bootstrap inputs, and bootstrap values matched. No greedy choice changed on these 4,096 boards. That does not make the raw inputs interchangeable: the critic receives absolute scores, and advantages, returns and next-state/trace all failed exact parity. This was the actual target input path, not the [earlier shuffled-minibatch probe](selective-remat-b2.md). No learning comparison establishes whether the numerical differences affect gameplay; no numerical variant is promoted.

Run `overnight-20261128-205709` used two separate untimed CUDA workers from the same Adam-16 boundary, with original rematerialization and bootstrap unchanged. Result seal SHA-256 `1c9bbae9039b77f69034c0b19d42c5063160cf95d8fd1694ddc76fb8f4551898` verified with both local capture hashes. No timing workers, committed updates or final seeds. All-in **120.46 s**, loaded **1,800 MHz**, peak **66°C / 2,803 MiB**, maximum telemetry gap **1.11 s**. Worker and owner exited successfully; clock reset and post-reset query returned 0. Raw inputs, checkpoints and telemetry remain local.

Compact bootstrap is a separate change. Its own gate must hold the time-major scoring path fixed and compare the semantic 32 bootstrap rows (the rows consumed from the reference's 256 padded batch) before timing.
