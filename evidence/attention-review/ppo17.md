# PPO.17 — Large-batch fixed-LR PPO and long-horizon GAE

**Training and evaluation complete; verified offline after a reporting-only failure.** All three arms reached 2.62–2.69M transitions and all eight endpoint cells finished. No arm established a gain over frozen KBC.4 on the fresh 256-game panel. Increasing the actor LR measurably increased drift and clipping, but did not establish better play. The long-GAE arm collected more efficiently, without a resolved gameplay difference versus the higher-LR MC arm.

## Locked recipe and exposure

All arms started from the sealed [KBC.4 22M BC actor](../kbc4-concurrent-bc.md) with fresh actor and critic Adam states; raw merge returns `/12,800`, T=.375, full D4 explicit TF32 actor and highest critic precision, physical 256/effective 65,536 with actual-count tails, one epoch, full-refresh advantage normalization, FP32 gradient sums, actor/critic norm clip `.5`, ratio clip `.85–1.15`, row-weighted KL cap `.02`, critic LR `3e−4`.

| Arm | Collection and target | Fixed actor LR | Final transitions | Refreshes / Adam steps per optimizer | Completed games |
|---|---|---:|---:|---:|---:|
| A | 128 complete games, refill 32 lanes; MC (`γ=λ=1`) | `4.5e−6` | 2,686,500 | 8 / 46 | 1,024 |
| B | Same as A | `2e−5` | 2,662,935 | 8 / 45 | 1,024 |
| C | 32 lanes × 8,192 contiguous moves; GAE (`γ=1, λ=.999`) | `2e−5` | 2,621,440 | 10 / 40 | 975 |

C reset at true terminals and carried live boards, keys, scores and episode clocks between refreshes. It collected 64 resident blocks of 128 moves, then computed one reverse GAE pass across all 8,192 moves, masked true terminals and bootstrapped the live rollout boundary. All 32 games were live at each saved boundary; final state readback preserved all 32, not counted among the 975 completed games. No MC games were truncated. Sequential scheduling used the least-exposed eligible arm and first whole-refresh crossings of 900k and 2.36M; the final exposure spread was 65,060 moves (about 2.5%). No score-based checkpoint selection or early stop.

### Separate critic warmups and disposable smoke

Separate A/B critics fitted identical complete-MC targets (same 32 frozen games with 24/8 fit/validation and every fourth row, 14,761/5,769 rows); the selected weights matched bitwise. C fitted a fixed unfit-critic λ-return label on a separate 32-lane, 8,192-step span with 24/8 disjoint fit/validation lanes and time stride 8 (24,576/8,192 rows). All chose fitted epoch 2, including epoch 0 as a candidate. Validation RMSE in scaled units **A/B 3.274→1.327**, **C 1.281→.569**; selected EV **.484/.484/.047**, on different targets for C.

One disposable 65,536-row Adam step per arm, on fresh tapes and scored on 1,024 excluded rows, produced behavior KL **.0000596 / .0011605 / .0011360** for A/B/C. A/B shared the same smoke tape, shuffle and gradient; only LR differed. C used a separate GAE tape. The tests did not select or tune any LR; all disposable updates were discarded.

## 128-game development curve

Common development root `9177000`; entries are greedy means at the two fixed exposure crossings, not selection results.

| Arm | First evaluation (moves / mean) | Final development evaluation (moves / mean) |
|---|---:|---:|
| A | 1,027,198 / 61,063 | 2,686,500 / 69,405 |
| B | 1,020,460 / 58,202 | 2,662,935 / 58,631 |
| C | 1,048,576 / 61,424 | 2,621,440 / 64,058 |

## Independent 256-game endpoint

Root `9178000`, game ordinals 0–255, sealed before elevation. All modes used full D4. Greedy used the terminal-only projection of the shared collector; sampled used the same collector and keys, with full tapes retained for trained-critic diagnostics. Pointwise paired 95% intervals use 10,000 game-ID bootstraps. One training seed; these are not equivalence tests.

| Policy | Greedy mean | T=.375 sampled mean | Greedy ≥4096 / ≥8192 | Sampled ≥4096 / ≥8192 |
|---|---:|---:|---:|---:|
| Frozen BC | **64,443** | 56,598 | 153 / 42 | 133 / 28 |
| A | 60,726 | 55,843 | 148 / 34 | 134 / 28 |
| B | 61,399 | **57,587** | 155 / 33 | 142 / 28 |
| C | 58,658 | 56,223 | 127 / 34 | 141 / 19 |

| Contrast | Greedy Δ [95% CI] | T=.375 sampled Δ [95% CI] |
|---|---:|---:|
| A − BC | −3,718 [−10,482, +3,077] | −755 [−6,470, +4,953] |
| B − BC | −3,045 [−9,632, +3,739] | +988.5 [−4,873, +6,971] |
| C − BC | −5,786 [−12,309, +943] | −375 [−5,979, +5,287] |
| B − A (actor LR only) | +673 [−5,369, +6,939] | +1,744 [−3,730, +7,170] |
| C − B (compound) | −2,741 [−8,880, +3,485] | −1,364 [−6,841, +4,211] |

No interval excluded zero. A's 69,405 development result did not carry over as a fresh gain. A/B isolate the fixed actor LR at matched design and near-matched exposure; realized rollouts and update counts differ. C/B also change warm-target definition, refill versus carried lanes, bootstrap, λ, refresh size and the resulting Adam-step count. The latter cannot identify an isolated λ effect.

## Learning and resources

| Diagnostic | A | B | C |
|---|---:|---:|---:|
| Nongreedy training moves / mean completed game length | 6.69% / 2,624 | 6.61% / 2,601 | 6.47% / 2,639 |
| Collection occupancy / live moves per second | 74.79% / 2,786 | 76.58% / 2,859 | 100% / 3,894 |
| Optimization rows/s / complete refresh moves/s | 650 / 499 | 651 / 502 | 651 / 526 |
| Post-refresh behavioral KL, median / max | .000151 / .000309 | .000507 / .000942 | .000452 / .000921 |
| Mean ratio clipping across refreshes | .0419% | .8268% | .5902% |
| Actor / critic norm clipped updates | 6 / 46 of 46 | 25 / 40 of 45 | 8 / 34 of 40 |
| Game-group gradient trace variance, median | 57.55 | 56.60 | 59.05 |
| Pairwise group cosine, median (positive pairs) | .024 (26/48) | .012 (28/48) | .023 (38/60) |
| Cosine to pooled probe gradient, median (positive) | .508 (32/32) | .470 (32/32) | .518 (38/40) |
| Final T=.375 KL from BC / greedy flips out of 1,741 | .00179 / 22 | .00594 / 50 | .00878 / 66 |
| Imitation accuracy / CE on 10,000 decisions | 84.21% / .37820 | 84.07% / .38108 | 84.01% / .38004 |
| Fresh full-return critic EV / bias / RMSE (raw points) | .149 / −542 / 28,739 | .164 / −1,700 / 28,615 | .179 / +2,874 / 27,855 |

Group metrics use four disjoint groups of games (C: disjoint lane groups), at most four spread-out states per game with full-refresh advantage normalization. “Pooled” means the row-weighted gradient on the union of the probed rows, not every optimizer row; each group contributes to its aggregate, so agreement is not independent. BC imitation baseline was **84.11% / .37695**. Critic metrics use complete remaining raw score on each final policy's own sampled tape; for C that is an external calibration target rather than its training λ-return. No KL stop. Longest completed games were **7,347 / 7,123 / 6,888** moves. C always used four full effective batches per refresh; partial MC tails ranged **4,813–61,714** (A) and **2,974–64,612** (B).

## Recovery, reporting correction and safety

- CPU checks verified finite admission, terminal masks with a live bootstrap across scan blocks, `[8,1]` partial batches, an actual gradient comparison (`5.98e−7` relative L2), carried live state and exact restore for all arms. Separate CUDA processes replayed the full refresh-2 tape and learner state bitwise after restoring nonzero Adam: **341,391 / 341,372 / 262,144** rows (A/B/C). Final CPU readback matched all three state fingerprints and both Adam counts per arm. Nine focused tests passed including the reporting regression test.
- One elevation and one run `overnight-20261205-063436`; **20,848.35 s (5 h 47 m 28 s)** all-in. **23,950** telemetry samples, **1,800 MHz / 75°C / 4,292 MiB** peaks, no watchdog abort, restoration and post-restore queries exited 0. CUDA logged allocator allocation warnings but later work and evaluations completed; the terminal worker error was not an allocator or safety stop. No retry, extension or use of historical final seeds.
- The live result writer did not finish: the endpoint writer stored `refreshes`, but the offline projection used `refresh`. The correction compares that field under the writer's spelling, while still checking the actual count, transition and update totals, and all boundary digests. No training or evaluation was rerun; no successful `result.json` was fabricated. The corrected verifier rechecked every boundary and endpoint cell. Local `jax_experiments/attention_pair_active/runs/overnight-20261205-063436/ppo17/offline-closeout.json` SHA-256 `63499499f34278512ca3aca7d217a5281baade54f613df6e5f3ebc890c97f50c`; endpoint `d0f94752bed97b78c0d464270dc74e2a344caa0f43f9a360b153711a382565f7`; exact replay record `d6e00ff588eddeacdd1e50c221f6463db19eb3bc8574aec9bde1f100d02f6fb7`. Weights and raw records stay local.
