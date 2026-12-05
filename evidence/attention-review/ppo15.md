# PPO.15 — Exact raw complete-episode continuation

**Completed on the separately authorized retry:** refresh **64**, **5,372,046** cumulative transitions and **358** Adam steps per optimizer. The 512-game panel did not replicate the refresh-16 greedy gain suggested by PPO.14, and did not establish additional improvement from continuation. No reward, deployment, or benchmark change.

## Independent 512-game endpoint

Panel root `9152000`, game ordinals `0–511`, locked on CPU before elevation. All three greedy and all three T=.375 sampled cells finished. Intervals below are pointwise 95% paired bootstrap intervals (12,000 resamples of the same game IDs); this is one training seed, not a test of equivalence.

| Policy | Greedy mean | T=.375 sampled mean | Greedy ≥4096 / ≥8192 | Sampled ≥4096 / ≥8192 |
|---|---:|---:|---:|---:|
| Frozen KBC.4 BC | 61,900 | **57,400** | 294 / 76 | 290 / 53 |
| PPO.14 raw, refresh 16 | 59,409 | 57,032 | 284 / 59 | 270 / 52 |
| PPO.15 raw, refresh 64 | **61,932** | 56,359 | 303 / 66 | 287 / 48 |

| Paired contrast | Greedy Δ [95% CI] | Sampled Δ [95% CI] |
|---|---:|---:|
| Refresh 16 − BC (replication) | −2,491 [−6,785,+1,927] | −368 [−4,583,+3,853] |
| Refresh 64 − BC (net gain) | +32 [−4,370,+4,539] | −1,042 [−5,157,+3,103] |
| Refresh 64 − refresh 16 (added gain) | +2,523 [−1,764,+6,810] | −674 [−4,905,+3,604] |

The earlier **+8,997** greedy point estimate for refresh 16 on 64 games was inconclusive; it was not a previously established win. Its negative point estimate on 512 new games is also inconclusive. Continuing to refresh 64 improved on refresh 16 by point estimate in greedy mode but did not resolve that difference, and the final mean was essentially level with frozen BC. These development/endpoint panels do not replace the historical CNN confirmation.

## Development curve and diagnostics

Original PPO.14 32-game development panel (root `9141000`). BC/restart rows are archived. Policy drift uses 1,741 fixed boards and forward KL at T=.375; flips are changes in greedy actions. Imitation uses T=1 logits on 10,000 held-out labeled decisions. Critic calibration uses each checkpoint's own sampled games, every 32nd retained decision; RMSE and bias are in remaining raw points. Neither imitation nor critic fit is a gameplay proxy.

| Refresh | Cumulative transitions / Adam steps | Greedy / sampled mean | KL from BC / r16 | Flips from BC / r16 | Imitation accuracy / CE | Critic EV / bias / RMSE |
|---:|---:|---:|---:|---:|---:|---:|
| 0 (BC) | 0 / 0 | 57,795 / 57,422 | .00000 / — | 0 / — | 84.11% / .37695 | .271 / −8,004 / 24,044 |
| 16 (restart) | 1,324,572 / 88 | 64,744 / 43,410 | .00882 / .00000 | 54 / 0 | 83.72% / .38178 | .125 / +11,783 / 27,489 |
| 24 | 1,997,528 / 132 | 73,127 / 51,821 | .00923 / .00231 | 54 / 38 | 83.88% / .38102 | .201 / +6,280 / 26,283 |
| 32 | 2,657,602 / 175 | 62,470 / 51,104 | .01069 / .00601 | 70 / 60 | 83.96% / .38110 | .288 / +1,811 / 21,540 |
| 48 | 4,012,061 / 266 | 58,643 / 69,761 | .02685 / .02008 | 111 / 100 | 83.60% / .38518 | .228 / −3,174 / 30,023 |
| 64 | 5,372,046 / 358 | 62,102 / 50,530 | .02680 / .01905 | 97 / 85 | 83.35% / .38437 | .101 / −4,760 / 31,781 |

No gameplay result triggered a stop or selected a checkpoint. Across 48 new refreshes, mean post-refresh behavioral KL had median **.000120** and max **.000258**; this compares each refresh against its collecting policy, not against BC. Actor-gradient group-mean trace variance had median **72.1** (43.9–141.7), using PPO.14's four disjoint eight-game groups and 16 spread-out rows per game. Mean ratio clipping across refreshes was **0.0134%**; actor norm clipped **270/270** updates, critic **266/270**. No KL stop. All intermediate decisions were kept; actual final effective-batch sizes ranged **803–16,342**.

## Exact continuation, throughput and safety

- CPU revalidation matched the sealed PPO.14 refresh-16 actor, critic, Adam counters, and RNG. The same PPO.14 raw-only learner ran: 32 complete games per refresh, physical 256/effective 16,384, exact-count tails, one epoch, T=.375, actor LR `4.5e−6`, critic LR `3e−4`, γ=λ=1, full D4 TF32 actor/highest critic, full-refresh normalization and unchanged clipping. No warm reset, alternative arm, or recalibration.
- Independent CUDA workers reproduced the complete refresh-17 tape (**89,188** decisions) and next state bitwise from the nonzero checkpoint. Offline readback matched refresh 64's state fingerprint, **358 steps in each Adam state**, and next seed `9146064`. Nine focused tests passed before the retry; the CPU endpoint evaluator fixture matched the original tape collector in both modes.
- **1,536 new complete games**, **4,047,474 new decisions**, **270 new Adam steps** per optimizer. Occupancy **44.30%** (pooled); collection **1,657 live decisions/s**; optimization **648 rows/s**; complete refreshes **438 decisions/s** and **326 decisions/s all-in** including recovery and evaluation. Longest new game **7,130** moves. Largest compact host tape **6.27 MiB**, bounded working arrays **54.94 MiB** (not process RSS).
- Run `overnight-20261204-213233`, **12,409.44 s (3 h 26 m 49 s)** all-in, one authorized retry after a confirmed zero-GPU cancellation. **14,368** telemetry samples, **1,800 MHz**, **77°C**, **4,666 MiB** peaks, no watchdog aborts; worker, clock restore and post-restore queries exited zero. No historical final seeds, KBC.6 or Kaggle TPU.3 operations.
- Local `jax_experiments/attention_pair_active/runs/overnight-20261204-213233/ppo15/`: result SHA-256 `1e103265f8c052ad62b4e7c1b0160b2afd59e04002e0edf519a6c4c5bd7f5746`, boundary 64 `34f2a651b759015cc20267ca2618fcda4a9bdcf7a2f0df78f301b12f8d5183d8`, recovery `447b3a2c7ee2e18ac98c6fbaa7092144ced57fbf8aec19d8208d876d73cb1775`. Recomputed with `python -B summarize_ppo15.py overnight-20261204-213233`; weights and per-game records remain local.

## First attempt: pre-start cancellation

**No GPU execution, training, or evaluation.** Windows returned `The operation was canceled by the user` on the single requested clock-owner elevation for `overnight-20261204-200341`. The verified `no-owner.json` marker and absence of owner readiness, clock application, CUDA preflight and worker artifacts establish that the launch stopped before GPU ownership. Clocks were not changed; no retry was started. No KBC.6 or Kaggle TPU.3 operation was performed.

CPU preparation restored the exact sealed [PPO.14](ppo14.md) raw-score refresh 16, not BC: **1,324,572 cumulative transitions**, **88 Adam updates per optimizer**, next refresh seed `9146016`, shuffle key `[2761676670,430058262]`. The full state fingerprint matched the sealed parent, including actor, critic and optimizer tensors. The strictly inherited schedule is 32 complete games, 256 physical / 16,384 effective rows with actual-count tails, one epoch, T=.375, actor LR `4.5e−6`, critic LR `3e−4`, raw complete returns, γ=λ=1, full D4. Eight focused tests passed; a CPU fixture reproduced scores, lengths, tiles, exploration counts and lane accounting between the full-tape and terminal-only evaluators. CUDA recovery was not attempted.

The request sealed the existing 32-game development panel (`9141000`) and new 512-game panel (`9152000`, game ordinals 0–511) before elevation. Neither replication (refresh 16 versus BC) nor continuation improvement (final versus refresh 16) has new evidence. No historical final seeds were used. The last valid checkpoint and the PPO.14 disposition are unchanged.

Local request SHA-256 `0443212c870949c8a9ffe854ef6ecf656dfade6c1352d8cb9c62921e157cb7fb` and CPU receipt SHA-256 `17ee3d87f4fcf104a2a755d2c77c7c70b745916f6bd4ce3f0806576d62ee32d8`. Recheck with `python -B summarize_ppo15.py overnight-20261204-200341` from `jax_experiments/attention_pair_active/`. Weights and logs remain local.
