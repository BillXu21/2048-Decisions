# Packet RC.3 — Post-training policy behavior

**Disposition:** PPO did not improve the best mean score observed across temperatures. Frozen greedy BC led on both panels; no tested logit blend exceeded it. PPO sharpened the policy **and** changed action preferences, mostly on boards where BC was less confident. Expert imitation accuracy and cross-entropy worsened on the held-out demonstrations despite higher mean probability on the expert action. Retain frozen greedy BC, with no training, curriculum progression or deployment change.

## A — Temperature curves and paired inference

Compare frozen 396k BC, RC.1 at 252,173 transitions, and RC.2 at 377,683 and 510,907. All use the same TF32 full-D4 actor and UDLR legality/tie convention. At positive T, divide the aggregated legal logits by T before categorical sampling; preserve the illegal sentinel. The archived compatible T=0 and T=1 RC.2 cells were reused. All other cells used the same 128 ordinary development seeds and RC.2's 128 expert starts with two independent continuation draws per start, paired across settings. Expert scores are additional merge points; source-game points are not credited.

Scores and survival below are **mean score / median score / mean moves**. Tile figures for all cells follow separately.

| Ordinary | T=0 | T=.1 | T=.25 | T=.5 | T=.75 | T=1 |
|---|---|---|---|---|---|---|
| Frozen BC | **36,836 / 29,576 / 1,840** | 30,139 / 27,472 / 1,558 | 32,097 / 29,654 / 1,658 | 25,333 / 20,076 / 1,362 | 21,096 / 18,402 / 1,168 | 16,944 / 16,088 / 972 |
| RC.1 | **33,351 / 30,130 / 1,710** | 29,725 / 26,564 / 1,557 | 27,187 / 22,190 / 1,444 | 27,862 / 23,028 / 1,469 | 21,596 / 16,958 / 1,190 | 19,493 / 16,228 / 1,081 |
| RC.2 intermediate | **29,303 / 24,626 / 1,539** | 26,250 / 20,610 / 1,404 | 27,975 / 22,106 / 1,476 | 26,393 / 23,314 / 1,416 | 22,827 / 16,868 / 1,241 | 22,598 / 17,854 / 1,224 |
| RC.2 endpoint | **30,486 / 24,078 / 1,582** | 28,741 / 23,914 / 1,518 | 27,935 / 21,328 / 1,470 | 24,849 / 19,846 / 1,337 | 23,764 / 18,958 / 1,288 | 20,706 / 17,634 / 1,153 |

| Expert starts | T=0 | T=.1 | T=.25 | T=.5 | T=.75 | T=1 |
|---|---|---|---|---|---|---|
| Frozen BC | **9,263 / 5,270 / 447** | 8,441 / 5,090 / 419 | 7,594 / 5,420 / 387 | 6,765 / 4,654 / 348 | 4,372 / 2,900 / 240 | 4,240 / 2,526 / 225 |
| RC.1 | **8,693 / 5,180 / 422** | 8,506 / 5,068 / 428 | 8,317 / 4,684 / 413 | 7,671 / 4,818 / 381 | 5,951 / 3,562 / 317 | 5,029 / 3,038 / 268 |
| RC.2 intermediate | 8,273 / 5,234 / 420 | 8,230 / 5,168 / 404 | **9,045 / 5,520 / 434** | 7,232 / 5,196 / 376 | 6,065 / 3,658 / 316 | 4,803 / 3,458 / 270 |
| RC.2 endpoint | **8,695 / 5,202 / 423** | 7,540 / 5,232 / 388 | 7,282 / 4,498 / 378 | 6,870 / 4,384 / 356 | 6,672 / 3,844 / 337 | 6,069 / 3,138 / 308 |

**Tile achievement**, counts in order T=0, .1, .25, .5, .75, 1. At expert starts, count actual increases beyond the starting maximum rather than giving credit for tiles already present.

| Policy | Ordinary ≥4096, out of 128 | Expert max-exponent increase, out of 256 |
|---|---|---|
| Frozen BC | 34 / 22 / 20 / 11 / 6 / 4 | 15 / 10 / 10 / 6 / 3 / 3 |
| RC.1 | 28 / 21 / 15 / 17 / 8 / 6 | 12 / 10 / 13 / 10 / 5 / 3 |
| RC.2 intermediate | 16 / 15 / 17 / 12 / 10 / 12 | 9 / 12 / 14 / 6 / 7 / 0 |
| RC.2 endpoint | 21 / 17 / 17 / 12 / 11 / 5 | 12 / 6 / 7 / 7 / 10 / 8 |

### Accounting for temperature selection

Use 6,000 paired bootstrap samples over the 128 ordinary seeds or the 128 expert source games (average the two continuations within each expert game). A single bootstrap band per panel covers all pairwise mean differences on its 24 cells; use the 95th percentile of the range of centered bootstrap errors as the half-width (ordinary **8,575**, expert **2,877** points). This also covers the comparison of the maxima over the tested grid; it is not a claim about untested temperatures, a fresh deployment test, or training-seed uncertainty.

| PPO checkpoint | Best observed T, ordinary; gain vs BC's best [simultaneous 95%] | Best observed T, expert; gain vs BC's best [simultaneous 95%] |
|---|---|---|
| RC.1 | 0; −3,485 [−12,060, +5,091] | 0; −570 [−3,447, +2,307] |
| RC.2 intermediate | 0; −7,533 [−16,108, +1,043] | .25; −218 [−3,095, +2,659] |
| RC.2 endpoint | 0; −6,350 [−14,925, +2,226] | 0; −568 [−3,445, +2,309] |

Frozen BC's observed optimum was **T=0 on both panels**. On the expert panel, intermediate RC.2 at .25 was **+772 [−967, +2,656]** relative to its own greedy result (unadjusted); .25 won 74.7% of paired bootstrap resamples. RC.1 expert greedy won only 49.6%, so the precise temperature ranking there is uncertain.

**The warm-temperature advantage did not carry down the curve.** At matched T=1, endpoint PPO was +3,763 ordinary and +1,829 expert vs BC, with unadjusted paired intervals [+1,022, +6,544] and [+690, +3,019]; the grid-adjusted intervals include zero. At .75 it was +2,669 and +2,300; at .5, −485 and +105; at .25, −4,162 and −311; and at .1, −1,399 and −901. Even at .75, where the expert-panel unadjusted interval was [+1,200, +3,602], the grid-adjusted lower bound was −577. No trained policy raised the best observed mean above BC's.

## B — Fixed-board behavior

Panels: 40 distinct frozen ordinary games per phase (<192 / 192–639 / ≥640 moves) sampled from the sealed V.4 audit source trace, one board per game and 120 game-disjoint positions overall; all 128 RC.2 selected starts; and 4,096 held-out Yeth demonstration positions from the 5B validation archive (an archived validation set, not an untouched final corpus). The ordinary probe is phase-balanced and restricted to multi-legal boards. Top-2 agreement below compares **sets** on multi-legal boards; the local report also keeps ordered agreement and legal pair-order changes.

Each triplet below is **T=1 entropy / median legal top-two logit margin / forward KL(BC→policy)**. Greedy flips relative to BC are reported separately.

| Panel | BC | RC.1 | RC.2 intermediate | RC.2 endpoint |
|---|---|---|---|---|
| Early | .682 / 1.123 / 0 | .624 / 1.292 / .031 | .621 / 1.359 / .039 | .625 / 1.361 / .052 |
| Middle | .510 / 1.147 / 0 | .455 / 1.484 / .034 | .464 / 1.655 / .041 | .447 / 1.817 / .056 |
| Late | .508 / 1.689 / 0 | .426 / 2.208 / .035 | .408 / 2.188 / .056 | .393 / 2.750 / .075 |
| Expert starts | .492 / 1.642 / 0 | .413 / 2.120 / .030 | .398 / 2.197 / .042 | .378 / 2.340 / .068 |
| Demonstrations | .480 / 1.740 / 0 | .421 / 2.096 / .031 | .412 / 2.125 / .045 | .403 / 2.204 / .060 |

| Panel | Greedy flips RC.1 / mid / end (out of n) | Top-2 set agreement RC.1 / mid / end |
|---|---:|---|
| Early (40) | 5 / 5 / 5 | 95.0 / 92.5 / 87.5% |
| Middle (40) | 4 / 3 / 4 | 100.0 / 95.0 / 97.5% |
| Late (40) | 3 / 3 / 3 | 97.5 / 95.0 / 95.0% |
| Expert starts (128) | 8 / 10 / 10 | 96.1 / 96.1 / 93.7% |
| Demonstrations (4,096) | 297 / 362 / 388 | 95.1 / 94.4 / 93.3% |

Endpoint greedy agreement with BC was **87.5 / 90.0 / 92.5%** across ordinary phases, **92.2%** on expert starts, and **90.5%** on demonstrations. Late ordinary boards had the largest entropy drop and KL, but not the most top-1 changes. Endpoint flips by BC T=1 top probability **<.6 / .6–<.9 / ≥.9** were **5/12, 0/23, 0/5** early; **2/6, 2/20, 0/14** middle; **2/10, 1/13, 0/17** late; and **276/797, 112/1,718, 0/1,580** on multi-legal demonstration boards. These small phase strata do not settle when the rollout loss arose.

| Labeled panel | BC expert CE / accuracy / mean probability | RC.1 | RC.2 intermediate | RC.2 endpoint |
|---|---|---|---|---|
| Demonstrations | .483 / 78.78% / .712 | .510 / 78.08% / .723 | .524 / 77.44% / .722 | .537 / 77.20% / .723 |
| Expert starts | .563 / 72.66% / .679 | .590 / 75.78% / .704 | .609 / 77.34% / .706 | .656 / 74.22% / .705 |

On demonstrations the endpoint lost **210** previously correct top actions and gained **145**. Mean expert probability rose by **.0105**, but the 5th and 95th percentiles of the changes were **−.200 and +.204**. Thus top-1 fidelity and mean log loss worsened; it is not correct to say expert-action probability uniformly decreased. On the smaller expert-start panel, accuracy rose while cross-entropy worsened.

**Sharpening explains part of the change, not all of it.** After removing action-independent offsets, the endpoint's centered logits fit a BC multiplier of **1.32–1.38** across panels, with residual RMS **.52–.64** logit units. Cooling BC to match endpoint mean entropy required **T=.857/.790/.688** on early/middle/late probes, **.705** on expert starts and **.787** on demonstrations. Mean entropy matching still left **.050–.057** KL, with genuine rank changes that a single positive temperature cannot reproduce. Comparing the nearest tested common cooling control, endpoint T=1 versus BC T=.75 was **−389 [−3,396, +2,634]** ordinary and **+1,697 [+731, +2,768]** expert (unadjusted; neither excludes zero after grid adjustment). This is not exact on-trajectory entropy matching. The ordinary sampled gains are consistent with a substantial sharpening component; the audit does not isolate how much came from reordering or establish that reordered actions are better.

## C — Greedy logit interpolation

Blend projected, full-D4 legal logits between BC and the RC.2 endpoint with common masks; choose the lowest legal UDLR action on ties. The two unblended ends reuse the same RC.2 ordinary greedy evaluation. Each intermediate arm plays the same 128 ordinary seeds; use a separate simultaneous paired band over all five alphas.

| PPO weight | Mean / median score | Mean moves | ≥4096 / ≥8192 (of 128) | vs BC, simultaneous 95% | vs endpoint, simultaneous 95% |
|---:|---|---:|---|---|---|
| 0 | **36,836 / 29,576** | 1,840 | 34 / 4 | 0 | +6,350 [−1,223, +13,922] |
| .25 | 32,195 / 23,998 | 1,664 | 22 / 2 | −4,641 [−12,214, +2,932] | +1,709 [−5,864, +9,281] |
| .5 | 29,172 / 26,514 | 1,536 | 16 / 0 | −7,664 [−15,236, −91] | −1,314 [−8,887, +6,259] |
| .75 | 32,807 / 28,706 | 1,689 | 23 / 2 | −4,029 [−11,602, +3,544] | +2,321 [−5,252, +9,893] |
| 1 | 30,486 / 24,078 | 1,582 | 21 / 2 | −6,350 [−13,922, +1,223] | 0 |

No intermediate blend beat BC by point estimate, and none established an improvement over the standalone PPO endpoint. Blending did not recover a stronger greedy policy on this grid.

## Verification and stop

- Run `overnight-20261202-024934` completed **32 new temperature cells, 16 reused endpoint cells, 5 fixed-board groups, and 3 new blends plus 2 reused ends**. New temperature collection took **2,231.05 s** and new blend collection **607.77 s**; guarded all-in **2,918.39 s (48 min 38 s)**, including initialization, diagnostics, report generation and restoration. Maximum **1,800 MHz**, peak **75 °C**, **3,411** telemetry samples without abort; worker and clock restoration exited cleanly.
- **21 focused tests** plus actual CPU actor checks for temperature and interpolation arithmetic, expert-action/legal masks and sharpening diagnostics passed. Offline verification rechecked the frozen checkpoint/release seals and recomputed all gameplay summaries and paired bands. The evaluation worker ran with no updates; original checkpoints and historical final seeds were preserved.
- Local result `jax_experiments/attention_pair_active/runs/overnight-20261202-024934/rc3_behavior/result.json`, SHA-256 `4a0f26d77db8db1d4128cc5cd711bcf68b1e8e36ee2ae6e3a61a426199985e6f`. Complete per-cell tile rates, length quantiles and intervals are local. No further training or evaluation was launched.
