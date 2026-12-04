# PPO.14 — Local large-batch complete-episode PPO

**Completed: 16 paired policy refreshes and the independent endpoint.** Raw PPO finished at **1,324,572** transitions; log-quadratic PPO at **1,352,077**. Neither established a gain over frozen KBC.4 BC on the fresh panel, in greedy or sampled play. Keep raw merge score as the default objective; this run qualifies the local complete-episode path, not a reward or deployment change.

## Contract and recovery

- Sealed [KBC.4](../kbc4-concurrent-bc.md) attention actor at 21,999,872 BC decisions, 1,038,849 parameters, SHA-256 `f8529d028c87a35c7b783ee520754e37a3b1dee88ddb3c7b2ad7ae9d4c1de9c5`. Full D4, explicit TF32 actor and highest-precision independent critics on the pinned RTX 4070 Laptop CUDA runtime. Both arms started from the same frozen bytes, with fresh PPO Adam states. Credit to Yeth for the upstream data, model and training code.
- Reused the TPU.1C collector and masked PPO gradient. Each arm admits 32 games across 32 lanes and keeps its actor frozen until all games finish. Every live intermediate decision is used once. `γ=λ=1`, no bootstrap; raw complete return scaled by `/12,800`; quadratic `Φ(s)=0.5 log₂ Σtile²` uses the complete return `Φ(terminal)−Φ(pre-action)`, which is equivalent to terminal-only utility with the corresponding state-dependent baseline. The critics are separate. Maximum production telescope residual was **2.79e−12** in native units; the longest game (**7,336 moves**) was retained.
- Kept compact boards, actions, old probabilities in log form, score features and targets in host RAM. Normalize advantages over all live rows of the refresh. Transfer physical **256-row** minibatches, sum gradients in FP32 without retaining activations across transfers, divide by each actual effective count, then clip at `.5` and apply one Adam update per optimizer per effective batch. **Exactly one epoch**; effective size **16,384** plus the actual last partial batch. PPO ratio clip `.85–1.15`, row-weighted pre-update KL cap `.02`, critic LR `3e−4`; no aborted or partially trained refreshes in the ledger.
- Before elevation, the existing TPU.1D schedule repair was exercised on the actual seal-bound TPU.1C archive: migration retained one epoch, physical 256/effective 16,384, raw objective and divisor, both Adam states, refresh seed and shuffle state. That is an exact metadata/tensor migration, not a claim of TPU floating-point parity on CUDA. The real CPU streamed gradient matched a direct masked fixture at **3.90e−7** relative L2; a `[8,1]` effective tail yielded two Adam updates and exact restore/replay. Nine focused tests passed. Two unrelated legacy RWD.4 resume tests rejected the changed shared-supervisor digest; the historical release gates were not relaxed.
- On CUDA, after the first complete refresh per arm (92,798 rows and six updates each), a fresh process restored both nonzero Adam states and reproduced the **entire next tape and next state** bitwise. Replay rows were **87,954 raw / 94,900 quadratic**, six more updates per optimizer. Only then were the first two pairs committed. A separate CPU readback restored the final checkpoints with both Adam counts at **88 raw / 90 quadratic**, refresh 16, next seed `9146016` and identical shuffle key `[2761676670,430058262]`. The training tape remains local.

## Temperature, rates and value calibration

- Separate 32-game frozen sweep at `9143000`. Greedy mean **58,016**; T=.375 mean **61,439** (105.9% of greedy on this panel, **6.32%** nongreedy moves). T=.125/.25 had 2.41%/4.45% nongreedy; T=.5 had 8.88% but only 80.2% greedy retention. `.375` was the highest meeting the locked ≥85% retention and 5–20% nongreedy screen. A point estimate above greedy is not an established temperature advantage.
- Warmed on independent complete games at `9144000`, game-disjoint 24/8 (59,166 fit / 23,455 holdout rows), both selected epoch 2. Holdout full-return EV raw **.097**, quadratic **.663**; normalized target-unit RMSE **3.081** (raw `/12,800`) and **.934** (quadratic native). This is value prediction, not action ranking.
- Disposable trials at `9145000` trained once over the same 85,189 complete rows; KL used 1,024 held-out positions from the frozen sweep. Rates `.5e−6 / 1.5e−6 / 4.5e−6` yielded raw KL `.0000177 / .0001483 / .0004771` and quadratic `.0000150 / .0001393 / .0005741`. Independent grids plus the matching rule selected **`4.5e−6` for both**, below `.002` and near `.0005`. Disposable updates were discarded.

## Gameplay

All entries are raw-score means. Development: 32 independently keyed games from root seed `9141000`. Fresh endpoint: 64 games from `9142000`, distinct from all training, warmup, calibration and development keys. No historical final seeds, and no selection of a “best” development checkpoint. One training seed.

| Panel / refresh | Raw transitions / updates | Quadratic transitions / updates | Frozen BC greedy / sampled | Raw PPO greedy / sampled | Quadratic PPO greedy / sampled |
|---|---:|---:|---:|---:|---:|
| Development / 0 | 0 / 0 | 0 / 0 | 57,795 / 57,422 | — | — |
| Development / 4 | 332,484 / 22 | 348,009 / 23 | — | 53,600 / 58,719 | 77,542 / 49,605 |
| Development / 8 | 661,603 / 44 | 680,017 / 45 | — | 57,313 / 53,818 | 61,164 / 52,813 |
| Development / 12 | 989,558 / 66 | 1,008,849 / 66 | — | 66,215 / 51,212 | 70,756 / 57,278 |
| Development / 16 | 1,324,572 / 88 | 1,352,077 / 90 | — | 64,744 / 43,410 | 74,517 / 66,196 |
| Fresh / 0 | 0 / 0 | 0 / 0 | 53,104 / 57,197 | — | — |
| Fresh / 16 | 1,324,572 / 88 | 1,352,077 / 90 | — | 62,100 / 52,792 | 54,788 / 56,447 |

| Fresh contrast | Greedy raw-score Δ [95% CI] | Sampled raw-score Δ [95% CI] | Greedy log-quadratic Δ [95% CI] | Sampled log-quadratic Δ [95% CI] |
|---|---:|---:|---:|---:|
| Raw PPO − BC | +8,997 [−3,886,+22,504] | −4,405 [−15,259,+6,705] | +.162 [−.154,+.485] | −.195 [−.524,+.154] |
| Quadratic PPO − BC | +1,684 [−10,072,+13,093] | −751 [−11,292,+10,199] | +.043 [−.271,+.349] | −.051 [−.369,+.273] |
| Quadratic PPO − raw PPO | −7,312 [−18,147,+3,379] | +3,655 [−6,505,+13,875] | −.118 [−.404,+.171] | +.144 [−.160,+.436] |

Intervals are pointwise paired 95% intervals from 8,000 source-game resamples. Quadratic's development end sampled advantage over raw (**+22,787** [+4,729,+39,786]) did not hold on the independent panel. Raw had the higher fresh greedy mean, without a resolved gain over BC. Fresh greedy counts reaching 4096 were **30 / 34 / 33** out of 64 for BC/raw/quadratic; sampled **37 / 32 / 35**. Different development/endpoint seed sets and evaluator preclude using these means to displace the historical confirmed CNN reference.

## Learning and resource diagnostics

| Metric | Raw | Quadratic |
|---|---:|---:|
| Committed games | 512 | 512 |
| Pooled collection occupancy / live moves/s | 44.74% / 1,678 | 42.84% / 1,599 |
| Optimizer live rows/s (excludes collection, advantage prediction) | 648 | 647 |
| Last effective minibatch real rows, min–max across refreshes | 1,418–14,895 | 11–16,191 |
| Median actor-gradient trace variance across 4 game groups (range) | 63.1 (43.4–88.7) | 84.2 (32.0–229.8) |
| Median within-refresh behavior KL (max) | .000145 (.000360) | .000147 (.000443) |
| Mean ratio clipping across refreshes | .0393% | .0273% |
| Actor / critic norm clipping, updates | 88/88 / 85/88 | 90/90 / 89/90 |
| Refresh-16 KL from frozen BC at T=.375 / greedy flips on 1,741 boards | .00882 / 54 | .00751 / 60 |
| Fresh full-return EV, warm BC → refresh 16 | .170 → .190 | .694 → .809 |
| Fresh full-return bias / RMSE, native units at refresh 16 | +4,484 / 27,534 points | −.026 / .676 log units |
| Max compact host tape / bounded working arrays | 5.75 / 50.44 MiB | 5.88 / 51.58 MiB |

Gradient variance is measured before optimization across four disjoint eight-game groups, 16 spread-out decisions per game, using whole-tape normalized advantages. It is trace variance of group-mean gradients, not per-transition variance. Critic calibration is on each checkpoint's own sampled decisions, every 32nd retained row, not a common visitation or counterfactual action test.

Disposable collector: **57.0% occupancy, 2,152 live moves/s**; selected effective updates **~649 rows/s**. Compiler temporary estimate at physical 256 was **2.28 GiB**; no fallback to 128 was needed. CUDA allocator peak **2.49 GiB**; process-level host RSS was not sampled (table gives retained array bytes and a conservative working-array bound). Peak device VRAM in watchdog telemetry was **4,385 MiB**.

## Verification and safety

- `overnight-20261204-170825`, one guarded elevation and launch, **9,227.33 s (2 h 33 m 47 s)** all-in, **10,716** valid telemetry samples, **1,800 MHz** peak, **76°C** peak, zero watchdog aborts, verified zero exits for restoration/post-restore query. No retry or extension.
- Independent offline recomputation verified both next-state/tape fingerprints, every paired checkpoint and evaluation, and all effective-batch counters. Local `jax_experiments/attention_pair_active/runs/overnight-20261204-170825/ppo14/result.json` SHA-256 `8df571e07b1687f3b627662d166a80084627bfab8f341f718b0e0d739391e4b9`; `recovery.json` SHA-256 `eea311564b979adca006ca8769983b47c642813c6d0cdf21deaf73c5dda8bfda`. CPU seal `99ca4a6b4a4e7de38afdb7ee2f1ebf77b4eefbcf4c7f66bbc7c2346ecaa37860`. Weights, raw rows and datasets stay local.
