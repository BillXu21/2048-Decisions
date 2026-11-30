# Packet V.1 — offline afterstate Monte Carlo feasibility

**Disposition:** Do not advance a value-assisted operator or shallow expectimax. At 128 moves a ridge leaf improved action choices over the raw prefix on the archived paired panel; fine-tuning the attention representation did not improve on ridge. No leaf established comparable decision quality to full rollouts within the prespecified 500-point margin. Keep the 128-move ridge leaf as a cheap candidate for a *separately authorized*, fresh, matched-time replication, not as a deployed policy.

## What was recoverable without simulation

| Local bank | Verified coverage | Valid targets and limits |
|---|---:|---|
| F.1 frozen greedy source | 128 games; **203,542** selected afterstates | Score minus cumulative merges **through** the current slide. Reconstructed each slide, checked adjacent spawns and final score/length, and used the sealed terminal run. No alternate-arm labels from the ordinary source trace. |
| F.1 forced first actions | 64 roots; **2,888** terminal jobs; **22,936** retained afterstate observations | One first-root afterstate target per job, plus 20,048 later sparse observations. At retained pre-slide index `t`, use terminal branch points minus saved prior points and the checked merge at `t`. Later boards not in the sparse trace cannot be labeled from aggregates. At 128/512 the saved paths had 2,626/1,939 live leaves across all streams; already terminal paths require no leaf. |
| F recovery fixture | 35 development roots; 97 terminal jobs; 652 sparse afterstate observations | Greedy frozen policy but timing/recovery selection, not science roots. All 16 short F.1 recovery copies reproduced the same terminal rows and add no observations. Not used. |
| Yeth raw 5B source, pinned revision [`6361134`](https://huggingface.co/datasets/yethdev/2048-gameplay-dataset/tree/6361134aa2ee0fb1f9097a45775878734e21fa62) | **8,100 train / 900 validation games; 48,592,790 / 5,418,193** chosen-action targets | Both raw hashes, game IDs, ordered board identities, mapped slides, per-move rewards, adjacent spawns and final totals checked. No final post-spawn board: all endings are terminal-compatible; 6,525 require a specific spawn tile to terminate. Labels assume the publisher's game ended as recorded. The 2M/40k thinned BC cache rows are recoverable from those same games, not additional samples. Exact generator checkpoint/RNG not available. Credit: Yeth. |
| Historical snake search teacher | 200 volume games (**275,390** labels); 24 strong games (**45,277**); two smoke games (**2,950**) | Actual terminal boards, spawn continuity and target clock verified from raw episodes. Keep budgets/depths and smoke provenance separate; derived NPZs duplicate observations. No counterfactual arm returns from teacher actions alone. |
| D2 sampled policy | 32 forced roots; 104 complete dispatches, 52 other paths terminal by 128, 284 censored | Aggregate terminal points on 156 rows, but root/snapshot boards missing, so no branch afterstate regression targets. The 64 calibration trajectories were not retained. Neither 4,096-row handoff capture has a terminal: no complete suffixes. T=1 origin and T=1 Adam-16 are distinct from each other and from the F.1 greedy continuation. |

F.1 retained 2,144 discovery / 624 confirmation / 120 independent-key jobs (16,951 / 5,059 / 926 sparse labels). Discovery and confirmation use paired keys across arms, not across roles; the independent namespace uses distinct arm keys. The 56 on-policy root IDs link to their exact source game and index; all eight expert transfer IDs link through the validation sampling ledger to their raw expert moves. The branches **after** a forced move on an expert board still follow the frozen greedy actor, not the teacher. Expert continuations, sampled D2 and recovery fixtures were excluded from the fit.

## Fit and evaluation

- Fit `Uπ(x)` on the exponent board after the slide and **before** the spawn, in raw expected points. Do not feed current reward to `Uπ`; construct `Qπ=r+Uπ`. Use `Vπ(terminal)=0` and clamp `Uπ` to zero only when **every** possible spawn terminates. In 111/128 source games the actual last spawn terminated but another spawn could survive.
- Partitioned the original discovery half into **48 fit / 16 dev source games**; kept the other **64 games** for audit. Branches inherit their source game's partition; restricted training to the first eight fixed discovery replicates on fit roots. Fit used 5,801 thinned source rows and 5,034 sparse rows from 624 jobs on 21 of the fit games. Source/branch weights were 80/20, equal by game within each side. All confirmation, independent-key, extra high-rep draws and expert games stayed out of fitting and selection. The panel is held out for V.1, not a new blind gameplay panel.
- Compared board-phase means (max-tile buckets), ridge on simple board features, a small nonlinear residual over ridge with frozen 5B attention features, and the same residual with a separately trainable copy of the trunk. Board-only input used one deterministic D4 representative; this did not change the actor's full-D4 scoring. The BC scalar head was discarded. Fit raw MSE with train-only normalization, same six-epoch budget and dev game RMSE choice (frozen epoch 6, trainable epoch 1). The trainable model's dev RMSE deteriorated from 15.6k to 20.1k by epoch six; no architecture or training-seed win established.
- Primary terminal comparison: 28 on-policy audit roots with all legal arms. Cross-fit four paired discovery paths against the other four in both directions, then average within game; reference never includes the paths used to choose. For H=128/512, sum H merges and add the saved greedy move's merge plus `Uπ` at the live boundary; already-terminal estimates equal the exact prefix. A prefix + next-merge-only control was nearly indistinguishable from raw. Full-only uses the same number of input paths. Scores below are independent return of the method's choice minus the incumbent, with zero for no change. Intervals resample root games and are exploratory, not adjusted for the model/horizon screen.

## Results

**Remaining returns**, 25,187 test rows from 64 source games, equal weight per game. Bias is prediction minus observed points; values in thousands.

| Model | MAE | RMSE | Overall bias | Early / middle / late bias | Last draw / next 1–7 moves left bias |
|---|---:|---:|---:|---:|---:|
| Phase mean | 11.64 | 14.57 | +2.72 | −8.61 / −3.55 / +5.71 | +13.78 / +16.16 |
| Ridge | 11.24 | 14.22 | +3.51 | −4.74 / −3.32 / +5.23 | +2.34 / +6.29 |
| Frozen attention | 11.09 | 14.18 | +3.54 | −3.95 / −3.43 / +4.84 | +1.22 / +3.12 |
| Trainable attention | 10.90 | 14.03 | +3.00 | −5.20 / −3.76 / +4.48 | +1.22 / +3.72 |

Guaranteed-terminal afterstates scored exactly zero (10 audit cases); mixed last draws may correctly have positive expectation. Calibration remained poor: the frozen model's 30–50k prediction bin averaged 31.2k predicted vs 19.9k observed. No model predicted 50k on the source audit; 1,920 observed rows from 10 games reached it. This is evidence of a compressed prediction range, not a conditional bias estimate at a known true value. On live 128/512 leaves, the frozen leaf reduced same-path remaining-return RMSE from **34.8k/32.1k to 23.7k/22.3k** but still underpredicted by **6.7k/5.9k**. All 70/223 already-terminal test paths matched exactly.

**Action comparisons**, primary all-arm audit. Gap RMSE compares to independent sampled pair means; sign and top count agreement with those means, not true optimality. Mean reference gap SE was **10.5k points**.

| Method | Gap RMSE (k) | Pair sign | Top arm | Points/query vs incumbent [95% interval] |
|---|---:|---:|---:|---:|
| Direct phase / ridge | 15.55 / 15.13 | .539 / .622 | .268 / .375 | −1,862 [−5,835, +1,925] / −328 [−3,392, +2,589] |
| Direct frozen / trainable | 14.72 / 14.49 | .610 / .628 | .304 / .357 | −776 [−2,504, +800] / +71 [−1,902, +1,953] |
| Raw 128 | 15.45 | .513 | .250 | −1,623 [−4,568, +1,065] |
| 128 + phase / ridge | 14.49 / 14.71 | .567 / .594 | .321 / .304 | −270 [−2,651, +2,051] / +991 [−1,629, +3,849] |
| 128 + frozen / trainable | 14.75 / 14.60 | .585 / .600 | .321 / .304 | −220 [−2,144, +1,786] / +1,030 [−1,644, +3,927] |
| Raw 512 | 14.59 | .591 | .357 | +13 [−2,798, +3,169] |
| 512 + phase / ridge | 14.41 / 14.51 | .576 / .613 | .304 / .411 | −779 [−3,484, +2,455] / +753 [−1,828, +3,730] |
| 512 + frozen / trainable | 14.49 / 14.47 | .631 / .628 | .429 / .429 | +979 [−1,346, +3,906] / +676 [−1,886, +3,702] |
| Full terminal | 18.55 | .625 | .393 | +444 [−2,297, +3,537] |

- **128 helps relative to raw, not resolved against full:** ridge **+2,614 [+1,073, +4,380]** and trainable **+2,653 [+303, +5,257]** points/query vs raw. Trainable minus ridge **+39 [−1,740, +1,574]**. Ridge minus full **+548 [−3,083, +4,343]** fails the **−500** noninferiority floor. Much of the raw-prefix deficit was in nine middle-phase roots. Mean challenger-vs-incumbent gap bias (vs reference) went from +3.30k raw 128 to +1.72k with the trainable leaf.
- **512 is inconclusive:** frozen minus raw **+966 [−238, +2,286]**; frozen minus full **+535 [−2,482, +3,962]**. The phase baseline had lower gap RMSE but worse independently scored choices than the attention leaves. There were only eight nominally resolved pair-fold comparisons (not eight independent roots). Lower gap RMSE than full is compatible with shrinkage against noisy measurements; it does not demonstrate better selection.
- **Separate references did not settle the verdict.** Four held-out all-arm roots had extra paired draws and arm-independent draws (mean gap SE 7.2k/14.0k, respectively). On 16 on-policy roots, the confirmation stream covered only arms selected in F.1 discovery; the compared methods did not yield positive gains there, and no pair resolved at the nominal two-sided threshold. The eight expert transfer roots were kept separate; 128 + frozen showed +566 [−3,892, +4,830], not a transfer win.
- **Work, not time:** 848 same-path on-policy inputs consumed 1,068,818 complete moves versus 103,161 at 128 and 370,435 at 512 (**9.7% / 34.7% of full live transitions** before leaf work). No GPU leaf latency, equal-wall-time scheduling, fresh gameplay, or points/hour measured. Historical F queue utilization does not transport to truncated queues.

**Recommendation:** Keep the frozen actor and use the cheap ridge leaf, not a trainable trunk, as the first comparator *if* a new fixed-policy test is authorized. Lock a fresh game panel, include raw prefix and full-only at matched wall time, retain a random floor of full terminal paths, and score decisions on a separate stream with a prespecified loss/query margin. Until then, do not add expectimax or bootstrap TD; a more useful learning investment is game-diverse own-policy MC data and a score model checked on within-root action differences, not more epochs or pooled expert returns.

**Verification and reproducibility:** Seven focused CPU tests passed, as did the attention feature/logit parity check using the original head only as a test oracle. The fit/evaluation completed in 93.1 s on JAX CPU (0 GPU-seconds), with zero simulated trajectories, actor updates, or historical final seeds. Local code: `jax_experiments/attention_pair_active/rollout_v_{data,history,fit,eval}.py`. Local `runs/v1-offline/` contains design, value-only weights, and complete metrics, with result SHA-256 `90eac5b4967adf972421a9662cad8933188c649d02251bcad0c1d6ee3b2517eb`. This is a one-seed offline fit against revalidated saved artifacts, not an independent replay or retraining.
