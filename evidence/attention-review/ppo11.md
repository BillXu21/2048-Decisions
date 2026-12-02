# Packet PPO.11 — KBC.2 origin and policy-space-calibrated PPO

**Disposition:** All three arms reached **249,856 transitions** and completed every greedy milestone. Neither standard PPO, reduced-update PPO, nor near-greedy PPO established a greedy gain over the frozen KBC.2 actor. Smaller updates reduced policy drift and had better endpoint greedy point estimates than standard PPO, but their paired endpoint intervals included zero. A Windows telemetry fault stopped the remaining secondary evaluations after the full endpoint grid. Keep the actor frozen; no adoption, extension or retry.

## A. Frozen temperature qualification

Use the [KBC.2](../kbc2-gameplay.md) 1,038,849-parameter actor selected at 8M exposures (SHA-256 `a503106cd3a42ddcca5479fad3873bdce6523014ea3330c4120a895b2034dfde`). All gameplay in this packet uses the same **64 ordinary development seeds, 6120000–6120063**, with 64 live lanes. This is a fixed subset of the older PPO panel, not the KBC.2 selection panel and not a final test. Full eight-way D4 averages logits before masking; T=0 uses lowest legal UDLR argmax for ties. Entropy and action disagreement are weighted by live moves. Tile counts are out of 64, for ≥2048 / ≥4096 / ≥8192; no 16384 was reached.

| T | Mean / median score | Mean / median moves | Tiles | Entropy (nats) | Non-greedy moves | Score retention |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 46,684 / 34,956 | 2,244 / 1,802 | 44 / 25 / 5 | 0 | 0% | 100% |
| .1 | 49,622 / 38,624 | 2,384 / 2,040 | 53 / 29 / 3 | .0581 | 2.41% | 106.3% |
| .25 | 43,785 / 33,776 | 2,130 / 1,794 | 46 / 24 / 3 | .1419 | **6.03%** | **93.79%** |
| .5 | 34,360 / 27,822 | 1,745 / 1,481 | 37 / 16 / 0 | .2769 | 11.81% | 73.6% |
| 1 | 24,369 / 21,212 | 1,307 / 1,251 | 28 / 6 / 0 | .4933 | 21.56% | 52.2% |

**T=.25 uniquely qualified** (≥85% retention and ≥5% non-greedy moves). T=.1 had the highest observed frozen mean, but missed the exploration criterion and its gain over greedy was unresolved (+2,938 [−7,373, +13,338]). At the selected T=.25, the frozen mean difference from greedy was −2,899 [−15,339, +9,250]. Qualification uses point estimates, not a noninferiority claim.

## B. Disposable policy-space calibration

For each behavior, collect three 32×128 batches from the frozen actor, starting at rollout ticks 0, 384 and 896 under a separate seed stream; include ordinary resets. Every LR/matching batch starts from the frozen actor and fresh clipped Adam with the same permutation stream for that batch, holding rollout, warmed-critic GAE targets and action probabilities fixed across LRs. Run the historical update schedule, compare pre/post categorical policies on **all 4,096** rollout positions, and separately compare them at **T=1** on the same 590 fixed boards. No gameplay entered the LR choice. Critic updates were unnecessary for the disposable trials because targets are fixed and gradients are separate. Discard all resulting actor and optimizer states.

**KL values below are ×10⁻³.** Choose the smallest LR whose median behavioral KL is within `[.5, 1.0]` in these units; the selected settings also fell within the band on each of the three batches.

| Behavior T | Actor LR | Behavioral KL: three batches | Median | Median fixed T=1 KL |
|---:|---:|---:|---:|---:|
| 1 | 1e−6 | .262 / .273 / .246 | .262 | .133 |
| 1 | **2e−6** | .887 / .744 / .809 | **.809** | .443 |
| 1 | 4e−6 | 1.884 / 1.387 / 1.937 | 1.884 | .977 |
| 1 | 6e−6 | 2.358 / 1.976 / 2.630 | 2.358 | 1.282 |
| .25 | 4e−7 | .214 / .158 / .215 | .214 | .0246 |
| .25 | **1e−6** | .733 / .516 / .648 | **.648** | .0630 |
| .25 | 2e−6 | 1.403 / 1.218 / 1.498 | 1.403 | .113 |
| .25 | 4e−6 | 2.850 / 3.724 / 3.518 | 3.518 | .260 |

The two selected behavioral medians are similar; their common-T=1 changes are not. This calibrates steps at the frozen origin, not a closed-loop KL constraint during training.

## C. Matched training and gameplay

- **A / standard:** T=1, actor LR `1e−5`. **B / reduced:** T=1, `2e−6`. **C / near-greedy:** T=.25, `1e−6`. Separate critic/optimizer states; the two T=1 critics start from identical copies of their behavior-specific warm fit. Each warm fit uses 64 complete frozen games, 56/8 game-disjoint fit/validation, eight epochs on truncated-50 raw merge rewards `/12800`. T=1 selected epoch 4 (70,448 / 8,399 rows, MSE .001740); T=.25 selected epoch 6 (124,100 / 16,375, MSE .002900). PPO starts with fresh moments.
- Explicit TF32 actor and highest-precision independent historical CNN critic (FP32 parameters/optimizer) across all arms. Ordinary 32×128 lanes, reward `/128`, γ=1, λ=.98, value scale 100, raw detached critic features, three permutations and epochs of 256-row minibatches, separate clipped Adam (.5 global norm, critic LR `3e−4`). Ratio clip `.85–1.15`, historical epoch-prefix KL stop `.02`, no entropy bonus or BC retention penalty. Temperature scales legal logits in collection **and** the actor loss/gradient, ratios and KL, not critic features. Actual post-chunk KL uses the saved behavior density and rescores the updated actor on the same rollout boards.

### Primary: frozen greedy play

Scores and moves use the same units as section A. All intervals below resample the 64 paired seeds 10,000 times, **pointwise**, without multiple-look or training-seed adjustment.

| Transitions | Arm | Mean / median score | Mean moves | Tiles | Change vs. frozen greedy [95% CI] |
|---:|---|---:|---:|---:|---:|
| 0 | Common origin | 46,684 / 34,956 | 2,244 | 44 / 25 / 5 | — |
| 65,536 | A | 37,858 / 33,900 | 1,893 | 45 / 18 / 1 | −8,826 [−18,279, +473] |
| 65,536 | B | 46,385 / 39,084 | 2,236 | 47 / 28 / 3 | −300 [−10,906, +9,610] |
| 65,536 | C | 43,261 / 36,342 | 2,100 | 45 / 23 / 3 | −3,423 [−15,004, +8,002] |
| 131,072 | A | 40,403 / 35,928 | 2,015 | 52 / 16 / 1 | −6,281 [−15,929, +3,159] |
| 131,072 | B | 43,752 / 38,390 | 2,144 | 46 / 25 / 1 | −2,932 [−13,180, +7,108] |
| 131,072 | C | 48,783 / 40,776 | 2,362 | 50 / 27 / 3 | +2,098 [−8,556, +12,831] |
| 249,856 | A | 38,024 / 32,982 | 1,910 | 45 / 17 / 0 | **−8,660 [−18,475, +685]** |
| 249,856 | B | 44,816 / 39,500 | 2,186 | 48 / 29 / 1 | **−1,869 [−11,977, +7,797]** |
| 249,856 | C | 45,372 / 38,462 | 2,221 | 53 / 22 / 2 | **−1,313 [−12,091, +9,225]** |

| Transitions | B − A | C − A | C − B |
|---:|---:|---:|---:|
| 65,536 | +8,527 [+397, +16,827] | +5,403 [−3,892, +14,533] | −3,124 [−12,576, +6,532] |
| 131,072 | +3,349 [−5,248, +11,706] | +8,380 [+395, +16,579] | +5,030 [−5,508, +15,605] |
| 249,856 | +6,791 [−1,306, +14,815] | +7,347 [−612, +15,210] | +556 [−7,477, +8,988] |

Endpoint greedy changes vs. origin were **−18.5% / −4.0% / −2.8%**. No arm established improvement or noninferiority to BC. C's positive intermediate point estimate is unresolved and did not persist. A's large negative point estimate is directionally consistent with earlier 396k/5B-1M trials, but its interval includes zero on this smaller panel. The 396k, [1M and CNN](ppo10.md) runs are historical references only.

### Secondary: sampled play at training and common temperatures

Compare each policy with **frozen BC at the same temperature**, not with greedy BC. Start cells are in section A. Full-return critic EV/bias are measured against own-policy sampled games every 32 moves and are not an action-ranking test.

| Transitions | Arm / T | Mean / median score | Mean moves | Tiles | Change vs. same-T BC [95% CI] | Full-return EV / bias |
|---:|---|---:|---:|---:|---:|---:|
| 131,072 | A / 1 | 21,510 / 19,072 | 1,171 | 24 / 4 / 0 | −2,859 [−7,461, +1,653] | .086 / −3,653 |
| 131,072 | B / 1 | 26,637 / 23,424 | 1,404 | 32 / 7 / 0 | +2,268 [−3,264, +7,839] | .078 / −4,761 |
| 131,072 | C / .25 | 41,921 / 39,236 | 2,051 | 45 / 25 / 1 | −1,864 [−10,553, +6,516] | .026 / −11,579 |
| 249,856 | A / 1 | 22,418 / 19,262 | 1,208 | 26 / 5 / 0 | −1,951 [−6,631, +2,787] | .033 / −1,226 |
| 249,856 | B / 1 | 29,167 / 26,412 | 1,523 | 36 / 7 / 0 | +4,798 [−670, +10,406] | .140 / −519 |
| 249,856 | C / 1 | 22,414 / 16,994 | 1,211 | 21 / 6 / 0 | −1,955 [−6,504, +2,593] | .058 / +15,175 |
| 249,856 | A / .25 | 29,232 / 27,550 | 1,521 | 36 / 10 / 0 | −14,553 [−23,344, −5,695] | .066 / −5,395 |
| 249,856 | B / .25 | 44,288 / 36,990 | 2,171 | 46 / 22 / 2 | +503 [−9,722, +10,604] | .101 / −12,193 |
| 249,856 | C / .25 | 38,266 / 33,134 | 1,930 | 41 / 18 / 0 | −5,519 [−13,959, +2,998] | .112 / +3,362 |

B beat A under sampling at the endpoint at both T=1 (**+6,749 [1,137, 12,495]**) and T=.25 (**+15,056 [7,460, 22,785]**), but did not establish improvement over the frozen policy at either temperature. C's lower drift did not translate into more score than its own training-temperature baseline. Five planned cells are missing: all four 65k sampled cells (A/B at 1, C at .25 and 1) and C at 131k, T=1.

## D. Policy drift and critic diagnostics

Fixed-board diagnostics use 717 archived ordinary snapshots plus 4,000 game-held-out demonstration rows, always the same 4,717 boards. Entropy, legal top-two median margin and cumulative forward KL from BC are computed at **common T=1**; imitation accuracy and cross-entropy (CE) use the 4,000 labeled boards only. Greedy flips are counts; centered-logit slope fits one multiplier to the BC logits after removing each board's common legal-logit offset.

| Transitions | Arm | Entropy / median margin | Flips / KL | Imitation accuracy / CE | Slope / residual RMS |
|---:|---|---:|---:|---:|---:|
| 0 | BC | .498 / 1.715 | 0 / 0 | 80.50% / .459 | 1.000 / 0 |
| 65,536 | A | .474 / 1.809 | 404 / .02991 | 78.90% / .486 | 1.028 / .532 |
| 65,536 | B | .472 / 1.875 | 152 / .00613 | 80.25% / .460 | 1.076 / .217 |
| 65,536 | C | .499 / 1.709 | 83 / .00088 | 80.23% / .460 | .994 / .080 |
| 131,072 | A | .426 / 2.149 | 499 / .06474 | 77.93% / .511 | 1.188 / .935 |
| 131,072 | B | .433 / 2.105 | 203 / .01861 | 80.33% / .465 | 1.210 / .422 |
| 131,072 | C | .490 / 1.746 | 103 / .00178 | 80.15% / .460 | 1.014 / .105 |
| 249,856 | A | .379 / 2.514 | 584 / .14011 | 76.93% / .591 | 1.483 / 1.624 |
| 249,856 | B | .419 / 2.174 | 365 / .03893 | 79.58% / .490 | 1.299 / .553 |
| 249,856 | C | .489 / 1.750 | 170 / .00437 | 79.73% / .463 | .990 / .178 |

A and B sharpened and reordered some actions; C mostly preserved BC's confidence scale, but was not unchanged. At its own T=.25, C's endpoint fixed-board KL from BC was **.01875**, versus **.00437** at T=1. Lower drift and better imitation retention are not evidence of successful deployment improvement.

**Training diagnostics:** The interval endpoints below are in thousands of transitions. KL and TV compare behavior distributions; ratio clip is the fraction outside the PPO ratio range. Advantage SD is for unnormalized GAE in raw-score units. The fit EV uses the first 256 rollout rows against the same chunk's bootstrapped critic targets, not held-out true returns. Δθ is the mean per-chunk actor L2 displacement as a percent of pre-chunk parameter norm.

| Arm | Interval end | Mean post-KL | Mean TV | Ratio clip | Actor grad norm | Δθ | Advantage SD | Fit EV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 65.5 | .002733 | .02032 | 3.39% | 2.61 | .106% | 655 | .643 |
| A | 131.1 | .002989 | .01975 | 3.79% | 2.49 | .103% | 1,510 | .836 |
| A | 249.9 | .003303 | .02000 | 4.03% | 2.71 | .100% | 1,537 | .904 |
| B | 65.5 | .000535 | .00862 | .22% | 3.00 | .026% | 768 | .584 |
| B | 131.1 | .000493 | .00789 | .19% | 2.89 | .025% | 1,408 | .845 |
| B | 249.9 | .000600 | .00844 | .29% | 3.03 | .025% | 1,997 | .942 |
| C | 65.5 | .000516 | .00482 | .53% | 5.49 | .012% | 665 | .709 |
| C | 131.1 | .000473 | .00452 | .47% | 4.49 | .012% | 1,307 | .868 |
| C | 249.9 | .000475 | .00448 | .43% | 4.64 | .012% | 2,149 | .935 |

- All actor gradients triggered norm clipping, no critic gradients did, and no chunk hit the KL stop. Mean post-chunk KL over the run was **.003071 / .000555 / .000485** (A/B/C); **0 / 34 / 22** of 61 chunks were in the calibration band. Calibrating once controlled the scale but did not hold every step in-band.
- At the warm start, 16 separate behavior-matched games gave 50-step EV **.547/.740** (T=1/.25) but full-return EV approximately zero, with biases **−15,494/−30,557** points. At the endpoint, full-return EV in the training modes was only **.033/.140/.112** and RMSE **14,114/15,361/20,141**, despite higher rollout-fit EV. On rollout positions with an observed terminal in the last interval, the pre-update critic overestimated remaining points by **6,764/9,512/16,375** on average; mean raw GAE was **+127/+130/+297**, before normalization. These are different behavior distributions and target definitions; critic error alone does not identify the cause of the greedy result.

## Operations and verification

- Run `overnight-20261202-194252`: **61 chunks and 2,928 updates per arm**, no early score gate. Charged chunk times A/B/C were **1,465.92 / 1,450.22 / 1,449.32 s** (170.4 / 172.3 / 172.4 transitions/s); baseline, warm-up, calibration and direct replay preparation took **1,788 s**. Both processes produced identical next-state/rollout/GAE/permutation hashes for all three arms.
- Windows returned `[GPU access blocked by the operating system]` in a required telemetry query. The watchdog reaped the worker and clocks were restored (`set_exit=restore_exit=after_exit=0`). All-in **7,858.10 s (2 h 10 m 58 s)**, max graphics/SM **1,800 MHz**, peak **77 °C**, **9,131** valid telemetry samples before the abort. No second launch, final seeds or Kaggle benchmark changes.
- Seven focused tests passed; reduced real KBC actor CPU updates matched the historical Optax Adam implementation exactly at T=1 and T=.25. After shutdown, rechecked all 20 release hashes and four input hashes, every paired state commit, the first-chunk CUDA replay proof, gameplay summaries and intervals. The worker exited 1 and **did not write a live result**. The separate offline closeout records the failed operational status and recomputed primary/sampled evidence.
- Local `jax_experiments/attention_pair_active/runs/overnight-20261202-194252/ppo11/offline-closeout.json`, SHA-256 `dd53ad70520633a579945fffe613e2136e00af723381bbde1cd13fac702a71b8`; `summarize_ppo11.py` reruns verification. Weights and per-game rows remain local.
