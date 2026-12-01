# Packet RWD.1 — Alternative terminal reward targets

**Result:** No alternative established a more useful action signal than raw score. Log score and log top-5 mass mostly preserve raw choices; next-tile success often ties or saturates; multiple-tile milestones discriminate better than maximum tile alone, but did not establish a gain. Keep raw score as the objective. If separately authorized, use log score as a supervised control and test one small multi-tile probability head as an exploratory comparison—not a replacement reward.

CPU-only readout of sealed, previously used panels. The frozen 396k TF32 full-D4 greedy actor, its checkpoint and tie-break, and the historical final seeds were not changed or used for new evaluation. No replay, collection, fitting, training, or gameplay ran.

## What survives in the archives

| Packet and local run | Complete forced-action outcomes | Other archived data |
|---|---|---|
| F.1 `overnight-20261129-222655` | **2,888 scores and exact terminal boards:** 2,144 discovery, 624 selective confirmation, 120 all-arm holdback | 128 own-policy source traces. Eight expert-origin roots have verified teacher prefixes, followed by the same frozen greedy actor on forced branches; kept separate. |
| V.2 `overnight-20261130-002653` | **1,376 independent terminal score draws, no branch boards.** Four-draw full decisions retain 172 arm means, not individual draws. | 128 source-game scores and maximum tiles, no source board traces. Original full/ridge action scores are available. |
| V.4 `overnight-20261130-013511` | **3,164 complete branch score draws, no branch boards:** 704 fit, 348 dev, 704 full-decision, 1,408 independent audit scoring. | 512 source-game traces. A further 198/2,816 prefix jobs genuinely stopped by move 128 and retained exact points only; the rest are censored. Terminal-only prefix rows are not an all-arm comparison. |

- Verified original seals, legal root slides and merge clocks. For F.1 also checked the terminal boards, recorded maximums, and saved sparse transitions. The V.2/V.4 worker discarded branch boards; their outcome scores cannot substitute for the missing tile labels. Keyed seed descriptions and checkpoints are replay inputs, not proof that CPU replay reproduces the original TF32 trajectories. No replay was needed or attempted.
- Raw uses final points; differences subtract the common root total. Natural `log1p` uses **final cumulative** score on every draw. For V.2, board mass divided by two minus `(step + 2)` is the number of 4 spawns; the other spawns were 2s. Every merge increases `sum(exponent × tile value)` by its reward; subtract the spawn contribution to recover points already earned. This clock agreed with every F.1/V.4 source step and with all eight linked expert prefix sums. Neither `log` of remaining return nor `log` of an action's arithmetic mean was substituted.
- F.1 and V.4 source traces support **exact target values on all 640 games**, not always the exact last tile. Enumerate the last 2/4 spawn and require a terminal board: 94 games allow both outcomes, but both agree on maximum, all milestone counts studied, and top-3/5 mass. These source endpoints are not counterfactual labels. V.2's source record supports maximum but not top-k mass or multiplicities.

## Fixed comparison

- Tile thresholds `j=9…15` (512 through 32768), multiplicities `m=1,2,3`; retain all empirical frequencies, including zeros. Max-dist uses the sum of cumulative maximum-tile indicators in this band; multi-dist sums all 21 indicators equally. These are explicit scalar readouts of the empirical distributions, not fits; other weights were not searched. Next-tile success uses `M >= root max + 1` on every arm. Top-3/5 uses `log2` of each board's summed tile mass, not the log of a pooled mean.
- F.1 discovery and audit **source game splits stay separate**. Within each, use pre-existing all-arm discovery draws 0–3 for choices and 4–7 for scoring; these have disjoint random keys, not the historical confirmation role. The eight presampled high-rep roots separately compare discovery 0–7 to 8–15 (paired), and to the original four-draw, arm-independent holdback. The original F.1 raw nominations can be scored on their selective confirmation stream, but it cannot score arbitrary new actions. V.2 similarly uses a 4/4 split of the old scoring bank for raw/log; its original full/ridge vs eight fresh-to-those-decisions scores are reported separately. V.4 selects on the original full-decision draws and scores on the separate eight-draw audit stream; ranking metrics match at four per side. V.4 fit and dev 2/2 diagnostics stay separate and do not select objectives. None is fresh confirmation for RWD.1.
- Every query keeps the incumbent if tied for best, otherwise uses lowest action in UDLR order among tied best. The original saved full/ridge controls retain their archived rule. No-ops contribute exactly zero. Rank agreement counts only strict equal signs/unique equal winners; pair/top ties are reported, not converted into agreement. Raw alignment compares a decision-stream candidate to **scoring-stream** raw rank. Summaries weight each root/game equally, then each within-root pair equally.
- `SNR₄` uses the cross-stream product of mean paired gaps to estimate squared signal and the average within-stream pair variance divided by four as noise. A negative estimated signal is clipped to zero for display; a zero denominator is undefined. This standardizes units, not tail preferences. Ranking and SNR intervals bootstrap roots with draw panels fixed. Gain intervals resample roots and scoring replicates jointly, preserving within-draw arm pairing or resampling arms separately for the F.1 arm-independent holdback. Decisions stay fixed; intervals are exploratory, not adjusted for multiplicity.

## F.1: tile targets on the 28 own-policy audit roots

All percentages below are root-weighted. Strict agreement counts matches over **all** comparisons; a high rate conditional on both streams breaking ties is not enough. Raw alignment is strict decision-target sign agreement with the scoring-stream raw sign.

| Target | SNR₄ [95% interval] | Strict pair / top agreement | Decision paired-draw / mean-pair / top ties | All-arm constant roots | Raw alignment |
|---|---:|---:|---:|---:|---:|
| Raw score | 0.66 [0.24, 0.99] | 60% / 32% | 25% / 4% / 11% | 0% | 60% |
| Log score | 0.73 [0.38, 1.02] | 60% / 32% | 25% / 4% / 11% | 0% | 60% |
| Maximum exponent | 0.65 [0.28, 0.92] | 39% / 21% | 53% / 27% / 36% | 14% | 45% |
| Next-tile probability | 0.93 [0.31, 1.33] | 17% / 4% | 84% / 67% / 82% | 46% | 21% |
| Maximum milestone sum | 0.66 [0.31, 0.93] | 39% / 21% | 53% / 27% / 36% | 14% | 45% |
| Multiple-tile milestone sum | 0.72 [0.40, 1.01] | 46% / 14% | 39% / 16% / 36% | 0% | 55% |
| Log top-3 mass | 0.71 [0.34, 0.99] | 54% / 25% | 36% / 9% / 21% | 0% | 57% |
| Log top-5 mass | 0.73 [0.38, 1.02] | 59% / 29% | 29% / 4% / 11% | 0% | 60% |

Next-tile decision draws were **all hits on 32%** of roots and **all misses on 14%**; only 23% of pairs had strict preferences in both streams, vs 95% for raw. Its higher SNR is driven by the subset with signal, not uniformly better action ranking. The maximum milestone sum selected the same actions as the maximum exponent on both F.1 own-policy splits; clipping the rare sub-256 tails changed some values but not those decisions.

**Choices and independent gains:** score all roots, compare with keeping the actor's move and with selecting by raw rollouts. Own utility below is in natural log-score units, exponent steps, next-hit probability, unit-weight milestone counts, or base-2 log mass, as applicable. Intervals are 95%.

| Selector | Changed vs greedy / vs raw (of 28) | Raw points/query vs greedy | Raw points/query vs raw selector | Own utility/query vs greedy | Own utility/query vs raw selector |
|---|---:|---:|---:|---:|---:|
| Raw | 13 / 0 | −199 [−4,988, +4,252] | 0 | same raw points | 0 |
| Log score | 12 / 2 | −566 [−5,318, +3,795] | −367 [−1,467, 0] | −.002 [−.141, +.126] | −.019 [−.071, 0] |
| Maximum exponent | 13 / 4 | −424 [−5,245, +3,996] | −226 [−1,582, +1,184] | +.027 [−.170, +.214] | −.036 [−.134, +.018] |
| Next-tile probability | 5 / 11 | −150 [−2,561, +2,945] | +49 [−3,623, +4,438] | .000 [−.045, +.045] | −.009 [−.054, +.036] |
| Maximum milestone sum | 13 / 4 | −424 [−5,245, +3,996] | −226 [−1,582, +1,184] | +.027 [−.170, +.214] | −.027 [−.107, +.018] |
| Multiple-tile milestone sum | 11 / 4 | +61 [−4,355, +4,205] | +260 [−1,195, +1,910] | −.009 [−.402, +.366] | +.027 [−.089, +.170] |
| Log top-3 mass | 12 / 3 | −578 [−5,343, +3,795] | −379 [−1,493, 0] | +.001 [−.177, +.166] | −.026 [−.092, 0] |
| Log top-5 mass | 12 / 2 | −566 [−5,318, +3,795] | −367 [−1,467, 0] | −.002 [−.174, +.156] | −.024 [−.085, 0] |

- **F.1 discovery (separate 28 roots):** raw, log, max, multi-tile, next, top-3 and top-5 strict pair agreement was **54%, 52%, 30%, 40%, 22%, 45%, 52%**, respectively. Multi-tile's raw result was **−5,306 [−11,785, −138]** vs greedy, but **−992 [−4,122, +1,224]** vs raw selection; the positive audit point estimate did not replicate across splits. Larger SNR for log, top-5 or next in discovery did not produce better strict ranking.
- **Original F.1 checks:** four high-rep audit games gave no resolved advantage on either the paired 8/8 or the arm-independent holdback. The original raw nominations scored −1,935 raw points/query [−5,312, +1,266] and −.129 multi-tile utility [−.433, +.138] on selective confirmation in the audit split. This is a readout of the old nominations, not an alternative-action test. The separately analyzed four discovery and four audit expert-origin roots are too few to support a transfer claim.

### Tile milestone support and phase

Entries are counts on the all-arm scoring halves, not independent Bernoulli trials or game frequencies. Each triplet is `≥1 / ≥2 / ≥3` tiles at or above the threshold.

| Tile | F.1 discovery (412 paths) | F.1 audit (424 paths) |
|---|---:|---:|
| 512 | 399 / 346 / 198 | 415 / 349 / 223 |
| 1,024 | 374 / 197 / 30 | 376 / 229 / 48 |
| 2,048 | 250 / 66 / 0 | 290 / 70 / 0 |
| 4,096 | 122 / 0 / 0 | 142 / 0 / 0 |
| 8,192 | 11 / 0 / 0 | 13 / 0 / 0 |
| 16,384 or 32,768 (each) | 0 / 0 / 0 | 0 / 0 / 0 |

In the F.1 audit, next-tile hits shifted from **151/156 early** to **121/140 middle** to **30/128 late**; early saturation produced **zero** reproducible strict pair signs. The fixed 512 and 8,192 maximum indicators were all-one and all-zero, respectively, on 89% of decision roots. Two-or-more 1,024 tiles had more support and 31% strict sign agreement in audit vs 16% in discovery; the corresponding single 1,024 indicator achieved 14% and 10%. This supports measuring multiplicity for calibration, not choosing a winning threshold from the audit.

| F.1 audit selector | Strict pair agreement, early / middle / late | Raw points/query vs greedy, early / middle / late |
|---|---:|---:|
| Raw | 52% / 65% / 65% | +3,827 / −3,610 / −1,261 |
| Log | 45% / 70% / 67% | +2,800 / −3,610 / −1,261 |
| Maximum exponent or max milestone sum | 40% / 50% / 26% | +2,800 / −3,649 / −782 |
| Next-tile | 0% / 28% / 26% | +1,179 / −993 / −782 |
| Multiple-tile sum | 38% / 50% / 52% | +2,800 / −3,184 / +264 |
| Log top-3 | 43% / 65% / 56% | +2,800 / −3,649 / −1,261 |
| Log top-5 | 43% / 70% / 65% | +2,800 / −3,610 / −1,261 |

Phase bins are `<192`, `192–639`, and `≥640` moves; F.1 audit counts are 10/9/9 games. Mean final score, log score, and mean multi-tile count sum were **34.9k / 10.15 / 4.38** early, **34.7k / 10.20 / 4.61** middle, and **53.4k / 10.81 / 6.45** late. Phase strata have different board/path mixes; these are not longitudinal or occupancy-weighted comparisons, and the gain differences do not validate a switching trigger.

## Score-only cross-checks: V.2 and V.4

| Panel and selector | SNR₄ [95% interval] | Strict pair / top agreement | Raw points/query vs greedy [95%] | Log utility/query vs greedy [95%] |
|---|---:|---:|---:|---:|
| V.2 4/4 score split, raw | .55 [.35, .71] | 59% / 42% | +415 [−3,304, +3,992] | −.015 [−.131, +.090] |
| V.2 4/4 score split, log | .54 [.27, .76] | 60% / 40% | +580 [−3,044, +4,066] | −.019 [−.135, +.086] |
| V.4 full/score, raw | .50 [.14, .69] | 57% / 29% | −2,684 [−5,668, +178] | −.099 [−.198, −.005] |
| V.4 full/score, log | .53 [.10, .75] | 57% / 29% | −2,543 [−5,780, +690] | −.101 [−.210, −.0002] |
| V.4 saved 128 + ridge | — | — | −403 [−3,004, +2,003] | −.021 [−.111, +.062] |

- Log changed **5/48** V.2 and **7/48** V.4 selections relative to raw. Its raw-score contrast vs raw was **+164 [−2,103, +2,604]** and **+142 [−1,653, +1,824]**; its log-utility contrast was **−.003 [−.072, +.063]** and **−.002 [−.072, +.062]**. No evidence that the changed risk preference helped even on log utility.
- Early signal was weak in both panels (raw/log SNR₄ V.2 **.00/.06**, V.4 **.00/.00**); late signal was higher (**.83/.94**, **.77/1.00**) without a consistent gain. Raw/log late raw-score gains were **−1,028/+1,376** in V.2 and both **−2,027** in V.4. The separate V.4 fit and dev 2/2 diagnostics had raw/log strict pair agreement of **44%/41%** and **45%/46%**, respectively.
- On V.2's original independent score role, the saved four-draw raw and matched-time ridge choices scored **−606 [−3,327, +2,073]** and **+1,122 [−1,297, +3,543]** raw points/query, with **−.024 [−.107, +.058]** and **+.030 [−.044, +.102]** log utility. Intervals here use the RWD.1 bootstrap; point estimates match the historical V.2/V.4 reports. The V.2 score-split raw/log comparison is not itself matched to the old ridge decision time.

## Compute, source correlations and RWD.2 disposition

- Across separate source banks, Pearson correlations with final raw score were **.90–.94** for log score, **.88–.91** for maximum exponent, **.92–.95** for multi-tile sum, and **.90–.94** for top-3/5 logs (last two use F.1/V.4 only). Across all 768 source games there were **3** reaching 8,192 and none reaching 16,384. Game-level alignment did not translate into better within-root choices.
- For scale only, extrapolating the pooled SNR with `sqrt(draws)` to **1.96** gives about **36 vs 29 draws/arm** for F.1 audit raw vs log or multi-tile, **51 vs 53** for V.2 raw vs log, and **61 vs 56** for V.4. At historical scoring throughput this is roughly **36 vs 29 minutes** for one all-arm F.1 audit-sized panel and **46 vs 42 minutes** for a V.4 audit-sized panel, excluding setup; not end-to-end estimates. These are point projections, not power guarantees for a winner. Near-zero phase estimates do not give a stable budget; next-tile's nominal 18 draws on F.1 audit does not resolve structurally tied or saturated roots.
- **If RWD.2 is separately approved:** retain raw as the benchmark and use final log-score as the continuous control, with the accumulated score supplied. Run at most one small multi-tile ordinal head as an exploratory calibration test (include the maximum distribution via `m=1`, and compare simple baselines on supported thresholds with fit-only support checks). This is the tile family with fewer constant roots and more strict pair discrimination than max/next, not an established gain. Keep frozen greedy and ridge controls, reserve existing audit games, and require a fresh, game-disjoint check of raw-score and desired tile utility before any promotion.
- **Defer** standalone max-exponent regression, next-tile-only reward, unsupported rare thresholds/multiplicities as ranking targets, and top-3/5 as separate training arms. At most use top-5 as a cheap scalar diagnostic: on F.1 audit it chose exactly the same actions as log score. Do not change the active reward or algorithm.

**Verification and reproduction:** Six focused tests passed. A separate read-only calculation checked the input and output seals, recomputed every panel's locked raw/log gains, and verified the F.1 audit maximum-milestone and next-tile counts. From `jax_experiments/attention_pair_active/`, run `python -B rollout_rwd1.py runs/<new-output>` and `python -B -m unittest test_rollout_rwd1`. The complete local aggregate report is `runs/rwd1-offline/result.json`, SHA-256 `e1bb13cfe246d3f5bb39d7f8a35ffee73ded818bf9c043ecf7945b8c90b79762`. Inventory and locked-choice hashes are embedded in the report. Raw trajectories, labels, choices, and weights stay local.
