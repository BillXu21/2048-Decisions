# PPO.18L — TPU.14 learning dynamics and reward audit

Read-only audit of the [verified TPU.14 production packet](tpu-14.md#2026-12-09--production-complete-and-independently-verified), plus bounded disposable local CPU execution. No cloud request, production training, checkpoint promotion or default change. TPU.16 was not submitted.

## What the archive can establish

The training ledger contains **39,602** full chunks and **633,632** optimizer steps through **162,209,792** decisions. Milestone figures use completed update boundaries (e.g. 10,002,432 rather than exactly 10M) and elapsed production wall time. The loss and gradient bands are **distributions of chunk means** over the preceding milestone window, not distributions of individual minibatches. Gradient *clipping incidence* is recorded; applied norm factors, individual post-update KL, production post-chunk KL, and complete target or value distributions are not. No board trajectory was reconstructed from an aggregate. There were 35 sparse read-only live-rollout summary previews, not 35 stored transition tapes.

| End of window | Actor norm | Critic norm | Critic updates clipped | PPO ratio-clipped rows | Critic .5 MSE | Entropy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 250k | 5.62 | .085 | 0% | .00158% | .00801 | .148 |
| 10M | 4.91 | .379 | 23.56% | .00024% | .02257 | .212 |
| 50M | 4.48 | .803 | 57.78% | .00003% | .01988 | .264 |
| 100M | 4.34 | 1.875 | 81.15% | .00002% | .02400 | .296 |
| 150M | 4.16 | 5.047 | 95.57% | .00002% | .02847 | .321 |
| 162.21M | 4.07 | 9.115 | 98.03% | 0% | .03167 | .332 |

The actor was norm-clipped on virtually every update; this is not ratio clipping. Mean per-chunk pre-update policy KL remained close to `1e-5`, with no training KL-prefix stops. The archive confirms paired gains at the endpoint over KBC.8 (greedy **+38,404**, sampled **+20,816**); it did **not** evaluate intermediate frozen checkpoints. The late critic gradient increased far more than the value RMSE proxy (e.g. 30–50M vs 150–162M, norm **11.3×** vs `sqrt(2·mean(loss))` **1.26×**); within transition ranges, the correlation of chunk-average norm with `sqrt(2·value_loss)` ranged **.555–.664**. This is association, not proof of an objective, denominator, or optimizer cause.

### Actual online learning curve

All 44 sealed production boundaries retain per-rank **cumulative** sums of completed-game score, length, maximum exponent and game count. Subtracting those totals gives window means, not reconstructed episodes. Counts matched the chunk ledger (**44,297** completed games), and aggregate completed plus still-live length accounting matched within **43 moves** per boundary interval (FP32 carry rounding). Tile **attainment rates** are unavailable from these accumulators. These are `.45` sampled games played with changing weights; an episode can span a boundary. They are distinct from frozen-policy tests.

| Window ending at | Completed games | Mean score | Mean moves | Mean maximum exponent |
| --- | ---: | ---: | ---: | ---: |
| 250k | 68 | 56,846 | 2,662 | 11.31 |
| 2.5M | 463 | 71,570 | 3,247 | 11.76 |
| 10M | 1,621 | 67,570 | 3,090 | 11.65 |
| 20M | 3,077 | 71,540 | 3,241 | 11.74 |
| 50M | 5,664 | 79,010 | 3,532 | 11.88 |
| 100M | 13,596 | 82,892 | 3,679 | 11.95 |
| 150M | 12,789 | 88,858 | 3,907 | 12.04 |
| 162.21M | 3,002 | 93,182 | 4,070 | 12.11 |

The online curve rose sharply early, dipped from 2.5M to 10M, then improved unevenly through the last named window. The gain was slower per transition in the 50–100M segment than in 10–50M, but there is **no sustained late plateau or regression** in the aggregate; the last shorter intervals fluctuate. There is insufficient frozen-panel evidence to date or prove a change in the greedy learning rate.

## Why `1e-6` won calibration

Each row below is **post-chunk** forward KL against the original policy on separate seed+256 rollout boards, after all **16** disposable steps from **zero Adam**. The behavior tape itself was not used to fit that trial. Retain all seed checks rather than silently selecting on the three-seed median.

| Actor LR | Seed 31000 | Seed 32000 | Seed 33000 | All ≤ .001? |
| ---: | ---: | ---: | ---: | :---: |
| .4e-6 | .00002682 | .00004727 | .00008462 | yes |
| 1e-6 | .00016708 | .00028706 | .00044943 | yes |
| 2e-6 | .00046832 | .00068419 | **.00127677** | no |
| 4e-6 | .00171161 | .00190507 | .00306780 | no |
| 8e-6 | .00523324 | .00442334 | .00649689 | no |
| 16e-6 | .01438731 | .01000668 | .01700827 | no |

`2e-6` had an in-band median but one seed exceeded the ceiling. Neither remaining rate reached `.0005` median, so the historical rule chose the eligible rate with the greatest median KL. A median-only rule or omitting seed 33000 would have selected `2e-6`; neither is a validation of that rate. The rule is conservative by construction (maximum of three at the cold start; coarse grid; selects smallest in-band LR), but **one origin and no matched higher-LR learning run cannot establish systematic under-selection**. The learner's separate `.02` prefix guard is not the `.001` post-chunk calibration ceiling.

- **Pre-update minibatch:** compare the current actor immediately before its update with stored rollout density on those rows. Later minibatches can reflect earlier updates in the chunk; logged training metrics are minibatch means/prefix, not a next-policy receipt.
- **Post-update minibatch:** rescore those same rows after applying their optimizer step; not archived, measured locally on disposable updates.
- **Post-chunk behavior:** rescore a held-out trajectory batch after that chunk; available on the disposable calibration trials, not on all 39,602 training chunks.
- **Cumulative drift:** compare origin and intermediate actors directly on the same fixed positions and temperature. Never sum KL values across batches, policies, different boards or training time.

On a sealed **256-board fixed imitation panel** (strided selection, highest-precision full-D4 CPU, `T=.45`), origin→current KL was **.159 at 10M, .280 at 50M, .402 at 100M, .410 at 150M and .369 at the final boundary**. Final greedy action flipped on **49/256** boards. The small within-chunk KL did not prevent meaningful long-run policy change; neither cumulative drift nor score is required to increase monotonically. This fixed board distribution is not a measure of on-policy return, and CPU scoring is not a TPU bitwise replay.

## Bounded CPU checks

Frozen games reused four new game seeds across checkpoints. FP32 CPU rollout differences and four-game uncertainty make the regenerated point estimates (including a final .50 mean below the origin here) subordinate to the archived 512-game result. The main audit stopped at its **32-minute CPU cap** with five game-mode cells absent (20M sampled, both modes at 30M/150M). Scores are calculated from completed games only.

| Milestone | CPU greedy mean / 8192 of 4 | CPU sampled `.50` mean / 8192 of 4 |
| --- | ---: | ---: |
| 0 | 121,986 / 3 | 77,346 / 1 |
| 250k | 75,926 / 1 | 65,420 / 0 |
| 1M | 105,097 / 2 | 88,820 / 2 |
| 2.5M | 54,742 / 1 | 65,355 / 1 |
| 5M | 79,983 / 1 | 77,643 / 1 |
| 10M | 89,504 / 1 | 87,414 / 2 |
| 20M | 40,946 / 0 | — |
| 30M | — | — |
| 50M | 80,480 / 1 | 109,839 / 2 |
| 100M | 83,257 / 1 | 74,379 / 1 |
| 150M | — | — |
| 162.21M | 109,146 / 2 | 52,700 / 0 |

### Disposable update mechanics and actual Adam history

At each anchor, a fresh CPU h128 `.45` tape starts from **16 lanes carried in four archived ranks**. It is a regenerated 2,048-row subset with its own population advantage normalization, not a bitwise TPU replay or the original next rollout. A 256-row gradient is accumulated in FP32 from 16-row physical blocks. Each variant changes one setting and starts from the same byte-sealed optimizer moments. All five actor clip thresholds and all five critic clip thresholds (`.5, 1, 2, 5, off`) were tested independently; actor LR `1/2/4/8e-6` was tested separately at clip `.5`. Only the origin has zero Adam.

| Anchor | Adam count | Actor / critic preclip norm | Actor / critic `.5` scale | Actor / critic cosine to separate batches |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0 | 6.82 / .058 | .073 / 1 | .028 / 1.000 |
| 10M | 39,072 | 8.70 / .373 | .057 / 1 | −.057 / .925 |
| 50M | 195,328 | 3.60 / 1.486 | .139 / .336 | −.086 / .998 |
| 100M | 390,640 | 3.76 / .691 | .133 / .723 | .003 / −.513 |
| 162.21M | 633,632 | 3.06 / 30.44 | .163 / .0164 | .009 / .999 |

- **Actor:** removing clipping at the zero-Adam origin barely changed displacement (L2 `.0010107 → .0010109`), consistent with Adam's first update largely canceling a global gradient rescale. At the final nonzero state, clip `.5 / 1 / 2 / 5 / off` gave L2 **`.000243 / .000299 / .000452 / .000624 / .000624`** and independent-probe KL **`1.98e-7 / 3.42e-7 / 8.50e-7 / 1.65e-6 / 1.65e-6`**. Final baseline relative updates were largest in context/position (`7.48e-6 / 7.41e-6`) versus roughly `3e-6` in the blocks. Actor cross-batch cosines near zero argue against treating one gradient norm as a stable direction. Tile-stratified gradients diverged as well; not all stages had enough rows at every checkpoint.
- **LR is not clipping:** at the final `.5` clip, actor-displacement L2 for LR `1/2/4/8e-6` was `.000243/.000487/.000973/.001946`, with probe KL `1.98e-7/7.90e-7/3.16e-6/1.26e-5`. With **seven** regenerated continuation steps on the same final tape, independent held-part probe KL was **`8.26e-6 / 3.31e-5`** for `1e-6 / 2e-6`, starting from Adam 633,632. At step seven on `1e-6`, pre-update vs rollout KL was `4.37e-6`, post-update on those same rows `6.10e-6`. This is a short prefix on disjoint rows of a CPU tape, not a repeat of the 16-step, independently seeded TPU calibration; it does not qualify a higher LR. The four-step final and 10M checks also gave about 4× fixed-probe KL on doubling LR.
- **Critic:** at final, clip `.5 / 1 / 2 / 5 / off` gave applied scales **`.0164/.0329/.0657/.1643/1`**, parameter L2 **`.0716/.0726/.0756/.0878/.1804`**, and fixed-score-input prediction RMS changes **`.0250/.0375/.0628/.1344/.3828`**. Early 0/10M primary-batch critic norms did not hit `.5`; the 50M and 100M tests did. The downloaded actor moment `‖μ‖₂` ranged `.110–.130` at the four trained anchors, with `‖√ν‖₂≈.500`; critic `‖√ν‖₂` rose from **.338 to .498**. These changes, plus the real moment counters, show why continuation is not equivalent to reinitializing Adam. Layerwise displacements and both moment norms are archived locally for each variant.

### Critic accuracy, outliers and ranking

On the **same 999 sampled boards** from the final four-game tape, all critics received the **same final actor score features**, and terminal-clipped realized returns were scaled `/12,800`. The full-return target mean was `2.920`. Own `.50` visits were checked separately with their own actor features; roughly 1,000 strided positions per anchor are not 1,000 independent games. Short targets omit bootstrap intentionally and are not labels for an infinite-horizon critic.

| Critic | Common RMSE: 8 / 32 / 64 / 128 | Common full RMSE / bias / EV | Own full RMSE / EV |
| --- | ---: | ---: | ---: |
| 0 (warm start) | .108 / .076 / .075 / .166 | 3.244 / −2.833 / −.012 | 5.002 / −.001 |
| 10M | 4.217 / 4.179 / 4.127 / 4.021 | 1.610 / +1.219 / .552 | 4.192 / .164 |
| 50M | 5.143 / 5.105 / 5.054 / 4.948 | 2.431 / +2.175 / .523 | 2.454 / .449 |
| 100M | 5.190 / 5.152 / 5.101 / 4.998 | 2.281 / +2.143 / .753 | 2.723 / −.033 |
| 162.21M | 5.252 / 5.214 / 5.162 / 5.058 | 2.402 / +2.247 / .708 | 2.402 / .708 |

At the final anchor, the common 128-step RMSE was **6.25 / 5.64 / 4.47** across `<512`, `512–1024`, `≥2048` pre-move max tile. The **26** strided rows ending within 128 steps had RMSE **2.72**, versus **5.10** on 973 longer rows (a bootstrap-eligible split, not an actual bootstrapped target). The explicit final-eight-moves subset (32 rows) had mean positive bias **1.31** and RMSE **1.59**. On the *actual diagnostic λ target*, own short-tape RMSE at 0/10/50/100/final was **.038/.123/.176/.362/.436**; the final mean target/prediction was **3.798/3.844**. That modest mean residual masks large individual errors. The final tape averaged only **18.0 raw reward points/move** versus **23.4 at 100M**, so the extreme final gradient does not require a larger immediate raw reward in the diagnostic.

The final high- vs low-residual groups (64 rows each drawn from the same 512-row pool) had critic norm **192.94 vs .368**. At 10M their norms were **2.53 vs .004**. In separate 32-row **game-age** slices, final critic norm was **7.88 / 96.88 / 10.95** for `<512`, `512–2047`, `≥2048` moves, with residual RMSE **.065/.862/.101**. Norm divided by RMSE was also much higher late (**108–121** final vs **3.9–11.5** at 10M), consistent with changed value sensitivity or aligned/canceling residual gradients, not residual magnitude alone. The early/late states differ, so this does not isolate Jacobian growth from visitation or sign coherence.

**Scaling controls:** expressing both prediction and target in units twice as large divided MSE gradients by four, with unchanged direction. At the final 64-row probe both still clipped at `.5` and produced the same measured prediction change. Recentering the residual or switching to Huber `.25` was not a general fix: on that final probe Huber nearly reversed the gradient (cosine **−.987**) and raised the norm **3.94→7.66**; at 10M the same Huber setting lowered the norm **.199→.145**. These are per-batch cancellations under existing moments, not a stability or learning test.

**Action ranking:** eight final-tape roots, every legal action forced for diagnostics, four spawn/continuation draws split 2+2 (common keys within each root, separate scoring draws). The final critic's `r+V(s')` forecasts matched **21/45** held-out action-pair signs at 32 steps and **22/45** at 128, versus **25/45** and **22/45** for the 10M critic. Final actor logits were **23/45** and **24/45**. There were three holdout ties at each horizon; ties count as failures. Even the corresponding split-half realized-return ranks matched only **26/45** and **22/45**. These small, noisy, root-clustered short-return checks do **not** establish better action ranking, despite the stronger common-board full-return EV.

**GAE:** final h128, λ=.98 unnormalized advantage RMS was **43.65** in reward `/128` units; the `V(next)−V(now)` trace RMS was **43.95**, with partial cancellation by the reward trace. At λ=.95 RMS was **27.63** (correlation **.933** to reference advantages); h32, λ=.98 gave **31.88** (correlation **.787**); λ=1, h128 gave **81.60**. Terminal masks and final bootstraps were checked against a separate float64 recurrence. `diagnostics.json` retains normalized-advantage quantiles, reward/temporal-difference parts, residuals and tile/terminal slices; these changes shift advantage assignment, not just the overall scale.

## Prior reward evidence and status

[RWD.1](../rollout-review/packet-rwd1.md) and [RWD.5A](../rollout-review/packet-rwd5a.md) found no independently confirmed action advantage for transformed objectives on their old tape banks. **RWD.2 was deferred**, not a negative experiment. [RWD.3](../rollout-review/packet-rwd3.md)'s matched 250k pilot did not resolve a transformed-reward win. [RWD.4](../rollout-review/packet-rwd4-repair.md) separated a FP32 audit-accumulation problem from actual reward arithmetic and retained an unresolved development contrast at 250k. [PPO.14](ppo14.md) confirmed its exact local complete-episode path and better quadratic value prediction, not a fresh gameplay gain over frozen BC or raw PPO. The stronger local tapes here are additional descriptive evidence, not a replacement for matched learning arms.

### Same-trajectory reward audit on stronger actors

Four complete `.50` games per actor: TPU.14 FP32 full D4 (**9,988 moves**) and final KBC.11 FP32 native (**5,571 moves**). Their training and observation distributions differ; compare objectives **within** each tape rather than attributing cross-actor differences to reward. Units: raw `/128`; unsigned maximum-exponent increase; signed change in `∑_{j=9..15} min(3, count(tile≥2^j))`; fixed `(raw+512·Δmulti)/128`; and historical `Δ[.5 log₂(Σtile²)]`. Keep post-spawn terminal moves but not resets. Integer-based telescopes were exact to FP64 readout; log-quadratic discrepancy was at most **`4.80e-14`**.

| Reward | TPU.14 nonzero / effective | TPU.14 median nonzero gap | KBC.11 nonzero / effective | KBC.11 median nonzero gap |
| --- | ---: | ---: | ---: | ---: |
| Raw | 72.43% / 1.46% | 1 | 73.85% / 2.91% | 1 |
| Max exponent | .421% / .421% | 47.5 | .682% / .682% | 31.5 |
| Signed multi-tile | .481% / .481% | 216 | .377% / .377% | 238 |
| Raw + multi | 72.43% / 1.46% | 1 | 73.85% / 2.91% | 1 |
| Log quadratic | 100% / 3.17% | 1 | 100% / 5.31% | 1 |

“Effective” means `|r| > .01 × SD(complete pre-action return)` in the same units and cohort; it is **not** effective learning credit. Final TPU.14 max-exponent density fell from **2.67%** below 512 to **.057%** at ≥2048; signed multi held **.516%** at ≥2048, with negative increments on **.100%** of all rows. Log-quadratic effective density fell from **18.50%** below 512 to **.516%** at ≥2048, despite strict nonzero increments on every move. On TPU.14, complete pre-action return SDs were **152.12 / 1.63 / 2.25 / 159.80 / 1.56** in the five native scales; these cannot be compared as training difficulty without accounting for units and input-dependent errors. The fixed bonus increased the raw-scale SD about 5% without improving density on these sampled games.

Reward-only λ traces (`γ=1`, zero value, real terminals, fixed chunk cuts) separate reward delivery from value fitting. At h128, λ=.98 TPU.14 RMS was **8.002 raw / 8.154 raw+multi / .341 max / .300 multi / .299 quadratic** in their fixed units. For raw, changing h128→32 at `.98` reduced RMS **8.00→5.44**; changing `.98→.95` at h128 reduced it to **4.91**. For signed multi those changes reduced **.300→.230** and **.300→.209**. Sparse rewards do not become dense simply by lowering a value regression loss; neither telescope accuracy nor prediction difficulty tests comparative policy learning.

## Next TPU experiment — recommendation only

Keep the verified raw merge objective, full-D4 FP32 geometry, fresh calibrated recovery gates and the locked evaluator as the control. For a first two-arm run, compare **actor LR only**: `1e-6` versus a predeclared bracket near `1.5e-6`, admitted by additional origin seeds and continued-Adam post-chunk probes. Hold actor and critic clips at `.5`. A single update's KL is not the calibration outcome and does not justify bypassing the `.001` post-chunk constraint. Use **at least 50M new transitions and matched optimizer steps per arm** (about 56 minutes per arm at TPU.14 training-wall rate); 75–100M per arm is preferable given that TPU.14 was still improving after 100M. If a single cap cannot fit both, shorten them equally rather than compare unequal budgets. Use 0/10/20/30/50M development snapshots and a fresh locked paired endpoint. One training seed is a screen; replicate a promising treatment from independent learning seeds before promoting it.

- **Actor gradient clipping:** separate `.5` versus `1` at fixed LR, not “higher LR + higher clip.” Evaluate actual displacement, direction and matched gameplay rather than clipping incidence. Admit by continued-Adam replay.
- **Critic stabilization:** separate mature-checkpoint matched continuation (e.g. both from sealed 100M with identical moments), with one predeclared residual-robust loss or value normalization treatment versus unchanged MSE. Verify reward/target units, prediction mapping and Adam continuity; ask whether clipped updates and outliers fall **without** worsening residual bias, short/full-return error, or paired actor learning. Do not treat smaller gradients from merely dividing loss units as evidence of stabilization.
- **Reward:** retain raw for the next LR/critic experiment. If separately justified, test only raw plus one fixed multi-tile bonus against raw, with separately calibrated critics and the same evaluation on raw score, tile attainment and game length. Do not compare five reward arms at a sub-million budget or assume a denser/cleaner target leads to a better actor.
- **GAE:** a separate fixed-h128 `λ=.95` versus `.98` comparison keeps the row and update schedule matched. Test a different rollout horizon only after separating the effects of more within-game context, number of lanes, and update cadence. Reward telescoping at `γ=1` is not equality of bootstrapped λ-advantages.

No treatment is promoted. No TPU.16 submission or other allocation was made.

## Reproduction and limits

Local output `jax_experiments/tpu_qualification/ppo18l-output-v1/` contains `archive.json`, `milestones.csv`, all-boundary `checkpoint-inventory.csv`, `online-episodes.csv`, `diagnostics.json`, `controls.json`, and SVG plots against transitions, optimizer steps and wall time. `PPO18L.md` gives the CPU-only commands. Six focused tests passed plus runtime assertions for all 44 boundary hashes, continuation Adam history, staged return recurrence, and terminal telescopes. Archive SHA-256 `efae28e4988b9736642cd4503ad82d50c3764c28f312cb6884110837b88f3164`; diagnostics `777c8cc2f06249c9950a7418c60f326160945b8fa9afb4484a6d3cd31011d41d`; controls `7c298d997eece0eb4568889504557d281760fc8d43c43144b03a887c85c45926`. Main diagnostic wall time was **1,900.84 s**; the separate controls completed inside their 10-minute cap. **GPU execution: 0 minutes.** No temporary or production checkpoint was written by the diagnostic optimizer; the frozen gameplay and rollout estimates are not exact TPU continuations.
