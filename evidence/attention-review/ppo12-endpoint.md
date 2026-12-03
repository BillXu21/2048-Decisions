# Packet PPO.12 — Completed training and fresh-panel endpoint

**Neither arm established a greedy gain over frozen KBC.2 or its own PPO.11 starting checkpoint on the fresh 256-game panel.** Near-greedy C reached 51,408 on the development panel, but its fresh mean of 45,328 was below its own 250k checkpoint's 46,143. Reduced-update B improved by 1,522 points over its own start on the fresh panel but remained 662 points below frozen BC. These are point estimates with paired intervals spanning zero, not proof of improvement or degradation.

## Exact continuation and coverage

The authorized retry `overnight-20261203-030230` resumed the sealed 512,000-transition pair from the [earlier telemetry stop](ppo12.md), not the preceding gameplay snapshot at 499,712. The next CUDA traces matched in fresh processes; weights, critic and both Adam states, simulator state, RNG streams and counters were preserved. No change to the PPO.11 update, precision, reward, schedules, or watchdog. B remains T=1 / `2e−6`; C remains T=.25 / `1e−6`. Standard PPO was not resumed. Starting at 249,856, the two PPO.12 launches added **749,568 transitions and 8,784 updates per arm**, reaching 999,424 cumulative transitions.

All three greedy development milestones and all five fresh greedy cells finished, as did the three fresh T=.25 cells. The three T=1 sampled cells were not started because the time forecast did not leave enough margin for another complete cell and cleanup. No historical final seeds were used.

## Development learning curve

The same 64 seeds throughout (`6120000–6120063`). Frozen mean **46,684**. Pointwise 95% paired intervals use 10,000 seed-level resamples; they do not account for training-seed uncertainty or milestone selection. Tile counts are numbers reaching ≥2048 / ≥4096 / ≥8192; none reached 16384.

| Cumulative transitions | Arm | Mean / median score | Mean moves | Tiles | Change vs. frozen BC [95% CI] | Change vs. own 250k start [95% CI] |
|---:|---|---:|---:|---|---|---|
| 249,856 | B | 44,816 / 39,500 | 2,186 | 48 / 29 / 1 | −1,869 [−12,096, +7,969] | — |
| 249,856 | C | 45,372 / 38,462 | 2,221 | 53 / 22 / 2 | −1,313 [−12,239, +9,390] | — |
| 499,712 | B | 47,493 / 38,454 | 2,295 | 51 / 27 / 3 | +808 [−8,286, +9,996] | +2,677 [−6,293, +12,101] |
| 499,712 | C | 44,159 / 34,548 | 2,151 | 42 / 21 / 4 | −2,526 [−14,301, +9,755] | −1,213 [−9,696, +7,504] |
| 749,568 | B | 39,836 / 32,854 | 1,970 | 44 / 22 / 1 | −6,848 [−17,490, +3,229] | −4,980 [−13,358, +3,417] |
| 749,568 | C | 46,406 / 37,868 | 2,247 | 50 / 28 / 2 | −279 [−10,482, +9,659] | +1,034 [−7,175, +9,129] |
| 999,424 | B | 47,730 / 39,680 | 2,315 | 51 / 25 / 3 | +1,046 [−9,846, +11,668] | +2,915 [−6,299, +12,435] |
| 999,424 | C | 51,408 / 48,338 | 2,451 | 53 / 32 / 3 | +4,724 [−6,884, +16,445] | +6,036 [−2,955, +15,104] |

C minus B was **−3,334 [−13,541, +7,218]**, **+6,570 [−1,746, +15,121]**, and **+3,678 [−5,949, +13,434]** at 500k, 750k and 1M. Neither curve is a monotonic degradation or a demonstrated late improvement.

## Fresh endpoint — 256 paired ordinary games

Locked seeds `8312000–8312255`, 12,000 paired bootstrap resamples, pointwise 95% intervals. The 250k rows are held-out evaluations of the **PPO.11** checkpoints, not older development results.

| Greedy policy | Mean / median score | Mean moves | Tiles | Change vs. frozen BC [95% CI] | Change vs. own 250k start [95% CI] |
|---|---:|---:|---|---|---|
| Frozen KBC.2 | 43,276 / 36,898 | 2,118 | 179 / 89 / 10 | — | — |
| B at 250k | 41,092 / 34,654 | 2,029 | 180 / 84 / 6 | −2,184 [−6,966, +2,474] | — |
| C at 250k | **46,143** / 38,868 | 2,246 | 191 / 107 / 6 | +2,867 [−1,732, +7,555] | — |
| B at 1M | 42,614 / 36,510 | 2,105 | 181 / 86 / 6 | **−662 [−5,185, +3,869]** | **+1,522 [−3,000, +6,070]** |
| C at 1M | 45,328 / 38,562 | 2,211 | 180 / 101 / 8 | **+2,052 [−2,835, +7,068]** | **−815 [−5,543, +3,994]** |

At 1M, C minus B was **+2,714 [−1,861, +7,337]**. C's fresh gain versus BC was +4.7% by point estimate, but C at 250k had the highest observed mean and 4096 reach. Frozen BC had the most 8192 games; these small counts do not establish a tail ranking.

| Sampled at T=.25 | Mean / median score | Mean moves | Tiles | Non-greedy moves | Change vs. same-T BC [95% CI] |
|---|---:|---:|---|---:|---|
| Frozen KBC.2 | 44,467 / 37,176 | 2,166 | 189 / 100 / 8 | 6.02% | — |
| B at 1M | 44,369 / 37,462 | 2,160 | 188 / 98 / 11 | 4.33% | −97 [−4,543, +4,346] |
| C at 1M | 45,367 / 39,068 | 2,208 | 191 / 110 / 6 | 6.26% | +900 [−3,762, +5,377] |

C minus B under sampling: **+998 [−3,601, +5,449]**. There is no same-temperature fresh sampled continuation contrast because the 250k checkpoints were evaluated greedy only. B's training-temperature sampled result and in-distribution endpoint critic calibration are unavailable on this panel; the common T=.25 result is off-distribution relative to B's T=1 training.

## Diagnostics and disposition

Same 4,717 fixed boards as PPO.11, including 4,000 labeled demonstration positions. Entropy, margin and cumulative KL are at **common T=1**; accuracy/CE are on labeled positions only.

| Arm | Cumulative transitions | Entropy / median margin | Greedy flips / KL from BC | Imitation accuracy / CE |
|---|---:|---:|---:|---:|
| BC | 0 | .498 / 1.715 | 0 / 0 | 80.50% / .459 |
| B | 249,856 | .419 / 2.174 | 365 / .03893 | 79.58% / .490 |
| B | 499,712 | .419 / 2.180 | 371 / .04379 | 79.60% / .498 |
| B | 749,568 | .386 / 2.466 | 426 / .07499 | 79.50% / .524 |
| B | 999,424 | .375 / 2.553 | 422 / .08315 | 78.75% / .537 |
| C | 249,856 | .489 / 1.750 | 170 / .00437 | 79.73% / .463 |
| C | 499,712 | .499 / 1.705 | 222 / .00638 | 79.83% / .461 |
| C | 749,568 | .501 / 1.686 | 218 / .00879 | 79.85% / .463 |
| C | 999,424 | .512 / 1.644 | 278 / .01320 | 79.55% / .467 |

B sharpened (centered-logit slope **1.563** at 1M); C softened (slope **.894**) and had substantially less drift at common T=1. C still reordered actions and accumulated **.05771** KL at its own T=.25. The changes are not explained by a uniform rescaling of logits.

| Arm / interval end | Post-chunk behavioral KL | Actor / critic grad norm | Critic norm clipped | Actor relative L2 per chunk | Raw GAE mean / SD | Bootstrapped fit EV |
|---|---:|---:|---:|---:|---:|---:|
| B / 500k | .000556 | 3.035 / .093 | 0% | .0248% | −140 / 2,524 | .947 |
| B / 750k | .000601 | 3.149 / .075 | .10% | .0249% | −77 / 2,222 | .967 |
| B / 1M | .000561 | 3.138 / .094 | .14% | .0248% | −49 / 2,531 | .961 |
| C / 500k | .000486 | 4.663 / .172 | 3.45% | .0119% | −3 / 3,582 | .971 |
| C / 750k | .000498 | 4.760 / .218 | 6.97% | .0119% | −248 / 3,977 | .965 |
| C / 1M | .000473 | 4.687 / .242 | 9.46% | .0120% | −120 / 3,515 | .971 |

All actor steps triggered norm clipping; no chunk hit the KL stop. In the final interval, ratio clipping was **.304% / .420%** (B/C), and mean unscaled actor L2 displacement was **.01893 / .00914**. Pre-update critic bias on rollout rows with observed terminals was **+12,971 / +24,994** points in that interval. Fresh T=.25 complete returns gave EV **.153 / .171**, bias **−6,142 / +11,423**, and RMSE **24,219 / 24,798** for B/C (17,407 / 17,781 positions, one per 32 moves). The high in-sample bootstrapped fit EV is not evidence of accurate full-return prediction or action ranking.

**Retain frozen KBC.2 as the comparison anchor, with no policy adoption or further extension.** The data show that smaller updates control per-chunk policy movement while allowing different long-run changes. They do not establish that those updates merely postponed harm or ultimately created a better greedy policy.

## Cost and verification

- First elevation canceled without GPU work. Initial active launch stopped at **3,451.38 s**; exact continuation completed in **10,625.36 s**, for **14,076.74 s (3 h 54 m 37 s)** total out of four hours. No watchdog stop on the continuation. Peak **78 °C**, max **1,800 MHz**, restoration and post-restore checks exited 0 in both launches. No Kaggle workstream change.
- Combined committed chunk cost **4,381.76 s** for B (171.1 transitions/s) and **4,360.40 s** for C (171.9 transitions/s), excluding proofs, evaluation and cleanup. Fresh frozen gameplay ran 2,048 finished games; critic scoring added no gameplay.
- Both recovery proofs and all durable checkpoints, game rows, paired summaries, release/input hashes and clock records verified offline. Local `jax_experiments/attention_pair_active/runs/overnight-20261203-030230/ppo12/result.json`, SHA-256 `17a35ae2ca95af5a98e352598cd0a179600413ec25b9818918784b1a0ca3ddda`; recompute with `summarize_ppo12.py`. All raw rows and weights remain local.
