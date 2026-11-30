# Packet V.4 — action-aware Monte Carlo values

**Disposition:** This root-balanced action-gap loss did not improve independent action scoring over matched return-only training. At equal row count, spreading training across 256 rather than 48 source games slightly lowered return RMSE but not gap error. None of the tested rules established positive gain over unchanged greedy. Keep the frozen actor; no model passed the predeclared gate to paired gameplay.

## Data and collection

- Four fresh 128-game banks under the unchanged 396k TF32 full-D4 greedy actor, lowest legal UDLR action. **256 fit / 128 development / 128 audit games**, with disjoint seed blocks, and 48 / 24 / 48 distinct phase-balanced roots. A root comes from one game; sample eligible games and a multi-legal move without querying the outcome. This is not ordinary-play occupancy weighting.
- Fresh fit and dev roots use four paired complete paths per legal arm. Add fixed eight-draw discovery returns from 21 original F.1 fit games to training, never historical confirm or audit streams. Fresh primary audit roots use a disjoint **eight-pair complete scoring stream**, a four-draw terminal decision control, and a separate bank of **16 128-move paths per arm** shared by all short decision methods.
- A score is a noisy sample, not a label for the best action. Use the mean complete return minus the immediate merge to fit the board-only afterstate value. Compute each target action gap on the clock `Q = merge + U`. Average pair loss within root before averaging across roots, weight every root equally regardless of legal arm or replicate count, and use no significance filter.

| Collection leg | Complete games or paths | Live moves | Dispatched ticks | Seconds |
|---|---:|---:|---:|---:|
| Fresh source banks | 512 | 856,221 | 2,381,824 | 396.9 |
| Fit branches | 704 | 825,790 | 1,148,928 | 198.0 |
| Development branches | 348 | 428,740 | 733,184 | 123.1 |
| Four-draw terminal decision control | 704 | 805,595 | 1,146,880 | 193.6 |
| Independent terminal scoring | 1,408 | 1,706,577 | 2,121,728 | 360.2 |
| 128-move prefix bank (not terminal continuations) | 2,816 | 346,802 | 360,448 | 62.9 |

Total guarded charge **1,414.51 s (23 min 35 s)** including setup, compilation, artifact writes and cleanup. Peak 1,800 MHz graphics/SM and 73 °C. Worker, clock restoration and post-restore telemetry exited successfully. The archived F.1 fit returns have no incremental V.4 GPU charge. Local collection `jax_experiments/attention_pair_active/runs/overnight-20261130-013511/rollout_v4/`; result SHA-256 `fc3c9ae74b5ac389993fb5b69cc5f48f5e9fcfa88168cd0ee1e084e4e2db7d22`.

## Matched fit

Both CPU attention arms start from a trainable copy of the same BC trunk, with the preference head discarded and a new scalar head initialized to the training target mean. A single canonical D4 board supplies features; instantaneous merge points enter only in `Q = r+U`. Both arms use the same **29,783 scalar targets** (29,529 thinned source afterstates, 254 arm means from 69 roots), 80/20 source/branch weight, equal games within source and equal roots within branches. They use identical minibatch sequences, rates, optimizer, and five-epoch budget. The gap arm adds **0.5** times root-averaged gap MSE; scalar and gap errors are divided by train-only scales of 17,219 and 12,557 points, respectively, before squaring.

The common epoch minimizing mean development return RMSE was **3** (699 updates each). Return-only / gap dev RMSE was **15,788 / 15,847** on 27,923 source observations and **14,502 / 15,404** on the 24 separate development roots' action gaps. No audit metric selected a checkpoint. V.1 ridge stayed frozen. CPU fit and primary evaluation took 202.0 s including verification and artifact loading; zero GPU fitting.

## Fresh audit

**Absolute `U` calibration**, 55,453 thinned positions from 128 audit games, weighted equally by game. Bias is prediction minus observed return; entries in thousands of points.

| Model | MAE | RMSE | Bias | Early / middle / late bias | Actual last draw / 1–7 moves left bias |
|---|---:|---:|---:|---:|---:|
| V.1 ridge | 11.62 | 15.11 | +1.51 | −9.04 / −7.12 / +4.58 | +2.29 / +5.44 |
| Attention, return-only | **11.05** | **14.74** | +0.81 | −9.38 / −8.21 / +3.86 | +1.08 / +1.84 |
| Attention, return + gap | 11.16 | 14.78 | +0.73 | −9.43 / −8.77 / +4.17 | +2.61 / +4.34 |

Predictions were zero on all 21 guaranteed-terminal audit positions. All arms had a compressed upper tail; none predicted 50k on the audit. In their 30–50k prediction bins, return-only / gap averaged 31.4k / 31.7k predicted vs 20.7k / 22.9k observed. These are comparisons to realized Monte Carlo returns, not conditional truth after selecting a high observed outcome.

**Action decisions**, 48 fresh roots with eight independently seeded, arm-paired terminal scoring draws. The reference gap SE averaged **8.34k**; pair sign/top agreement refers to measured means, not the unknown best action. Each unchanged decision contributes zero. Gain intervals nest game and paired-reference resampling; gap-error contrast intervals bootstrap games conditional on the measured reference means. Neither set adjusts for multiple comparisons.

| Decision | Gap RMSE (k) | Pair sign / top agreement | Points/query vs unchanged greedy [95% interval] |
|---|---:|---:|---:|
| Unchanged greedy | — | .580 / .375 | **0** |
| Full (four terminal draws) | 15.00 | .556 / .271 | −2,684 [−5,603, +136] |
| Raw 128 | 10.90 | .601 / .354 | −2,160 [−4,866, +288] |
| Direct ridge | 9.33 | .653 / .333 | −746 [−3,170, +1,448] |
| Direct return-only | 9.77 | .635 / .375 | −1,339 [−3,892, +1,306] |
| Direct return + gap | 10.19 | .653 / .354 | −1,206 [−3,897, +1,283] |
| 128 + ridge | 9.53 | **.663 / .417** | −403 [−2,927, +1,987] |
| 128 + return-only | **9.03** | .639 / .271 | −1,153 [−3,770, +1,404] |
| 128 + return + gap | 9.20 | .625 / .292 | −1,449 [−4,056, +1,086] |

- **Incremental gap loss:** direct gap minus return-only RMSE **+415 [−451, +1,300]**, gain **+133 [−2,167, +2,226]**. At 128 moves, the same comparisons were **+171 [−22, +384]** RMSE and **−296 [−2,350, +1,617]** points/query. Neither supports the gap loss as tested. Among 19 nominally resolved pair comparisons, direct ridge agreed on 18, direct return-only on 16 and direct gap on 15.
- **Prefix control:** both learned leaves lowered error versus raw 128; return-only changed gap RMSE by **−1,869 [−2,884, −817]**, without a resolved increase in gain/query. All 198 paths terminal by the horizon used the exact prefix; 2,618 live paths added the greedy next merge and `U`. The same 16 saved draws isolate leaf choice; this panel is not a matched-wall-time comparison against the four-draw terminal control.
- **No gameplay:** advancement required lower gap RMSE than matched return-only and a positive lower gain bound against both matched return-only and unchanged greedy. Neither direct nor 128-move attention passed. The frozen actor and historical final seeds were untouched.

## Fixed-row-count game diversity control

As an auxiliary comparison, fit return-only attention residuals over the same frozen ridge anchor using the V.3 scalar-head recipe. Each used **20,000 distinct source observations** sampled game-first, the same 254 branch means from the 69 fit roots (unchanged in both arms), fresh BC initialization, and 636 updates over four epochs. The 48 games were a seeded subset of the 256; only the allocation of source observations changed. Both arms selected epoch 2 on development returns and used the same fresh audit.

| Number of source fit games | Absolute return MAE / RMSE | Bias | Direct gap RMSE / pair sign |
|---|---:|---:|---:|
| 48 | 10,993 / 14,972 | −498 | 9,216 / .587 |
| 256 | 11,319 / 14,926 | +1,096 | 9,468 / .601 |

More games lowered source RMSE by **46 points** but raised source MAE and action-gap RMSE. The small rank-agreement increase did not establish a diversity benefit. This is one seeded subset and one matched recipe, not a data-scaling curve, and uses the same audit roots rather than a second independent replication.

**Recommendation:** Do not scale either learned leaf or this gap-loss formulation. Keep unchanged greedy for play and ridge as the cheap value comparator. If separately authorized, spend the next measurement budget on higher-precision independent **action-gap** anchors and test whether calibration of gap magnitude or an independently prespecified abstention rule improves terminal-scored points/query. More scalar rows, a larger trunk, or lower RMSE alone would not address the observed decision failure.

**Verification:** Read-only recomputation verified file seals, the original actor hash, split/stream counts, and fresh terminal metrics; 29 focused tests and a real CPU update smoke passed. The diversity design seal and equal updates were checked separately. Local fits under `runs/v4-offline/` and `runs/v4-diversity/`, result SHA-256 `70b99e93f5d435699aac57701d258c0d39efcedd807c668fae0276a2b6e6a6b6` and `4bef8046954129ca5694d78707ddd7985021b9dfeba794dcd966aabb352a3857`. Raw artifacts and weights stay local.
