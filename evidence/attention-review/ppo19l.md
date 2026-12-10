# PPO.19L — Native PPO learning diagnostics

**Archived finding:** TPU.16 shows the **same early pattern** as TPU.14: critic gradients and clipping increase even when the value-loss scale is flat or falling. At 30–50M the native critic's median chunk norm was **.585** versus TPU.14's **.687**, with **51.0% vs 57.8%** of updates clipped. TPU.16 ended at 50M; it does not establish whether the much larger gradient growth TPU.14 showed after 50M would recur. Neither optimizer nor training defaults changed.

Sources: [verified TPU.16](tpu-16.md), [verified TPU.14](tpu-14.md), and [PPO.18L](ppo18l.md). Local reproducibility: `jax_experiments/tpu_qualification/ppo19l_archive.py`, `ppo19l_cpu.py`, and `ppo19l-output-v1/{archive,cpu}.json`. Archive checks matched both manifest hashes, training-log hashes, checkpoint seals, exact transition and Adam counters, and completed-game count/length accounting. No GPU, cloud allocation, or production training.

## Matched training windows

Both runs land on the same exact boundaries: **253,952 / 1,003,520 / 5,001,216 / 10,002,432 / 20,000,768 / 30,003,200 / 50,003,968** transitions. Windows are nonoverlapping; the requested `1–5M` interval pools the logged rows across the separate 2.5M save. Each chunk has 4,096 transitions and 16 applied updates; all used the full epoch.

**Reading the tables.** Slashes are p05/median/p95 across **chunk means**, unless labeled otherwise. Norms are after the global gradient reduction, **before** Optax clip and Adam. The clip fraction for each gradient is the share of minibatch updates exceeding `.5`, not their scale factor. PPO ratio excursions are the share of sampled-action ratios outside `[.85,1.15]`; that flag includes rows where the clipped surrogate is not the binding branch because of the advantage sign. Learner KL is the forward rollout→current density KL measured **before each minibatch update** and averaged over the chunk. Max prefix KL is the largest within-epoch running mean for that chunk, not the largest single minibatch KL or a post-update measure.

### Norms and gradient clipping

| Run | Window (M) | Chunks | Actor norm | Critic norm | Mean actor clipped | Critic clipped p05/p50/p95; mean |
|---|---:|---:|---:|---:|---:|---:|
| 16 | 0–.25 | 62 | 2.207/2.655/3.243 | .028/.081/.218 | 100.000% | 0/0/0%; .30% |
| 16 | .25–1 | 183 | 2.066/2.582/3.059 | .109/.225/.426 | 100.000% | 0/0/36.9%; 7.31% |
| 16 | 1–5 | 976 | 2.015/2.470/3.055 | .128/.265/.602 | 99.987% | 0/6.2/62.5%; 15.29% |
| 16 | 5–10 | 1,221 | 1.949/2.401/2.940 | .150/.327/.769 | 99.990% | 0/18.8/68.8%; 24.38% |
| 16 | 10–20 | 2,441 | 2.027/2.492/2.997 | .176/.385/.913 | 100.000% | 0/31.2/75.0%; 31.73% |
| 16 | 20–30 | 2,442 | 2.024/2.469/2.945 | .205/.412/.971 | 99.997% | 0/31.2/81.2%; 35.60% |
| 16 | 30–50 | 4,883 | 1.960/2.376/2.814 | .262/.585/1.538 | 99.996% | 6.2/50.0/87.5%; 50.99% |
| 14 | 0–.25 | 62 | 4.057/5.455/7.576 | .029/.071/.166 | 100.000% | 0/0/0%; 0% |
| 14 | .25–1 | 183 | 3.978/5.181/6.799 | .167/.351/.710 | 100.000% | 0/18.8/68.8%; 26.40% |
| 14 | 1–5 | 976 | 4.003/5.172/6.618 | .156/.336/.785 | 100.000% | 0/18.8/75.0%; 24.73% |
| 14 | 5–10 | 1,221 | 3.767/4.871/6.282 | .161/.324/.783 | 100.000% | 0/18.8/75.0%; 23.56% |
| 14 | 10–20 | 2,441 | 3.715/4.761/5.915 | .182/.392/.994 | 100.000% | 0/31.2/81.2%; 32.77% |
| 14 | 20–30 | 2,442 | 3.624/4.588/5.628 | .233/.481/1.209 | 100.000% | 6.2/43.8/87.5%; 42.97% |
| 14 | 30–50 | 4,883 | 3.526/4.479/5.425 | .310/.687/1.673 | 100.000% | 13.1/62.5/93.8%; 57.78% |

Actor clipping p05/p50/p95 was **100/100/100%** in every matched window for both runs. Native critic norm p50 rose in every window and p95 rose from **.218 to 1.538**. From `.25–1M` to `30–50M`, native critic norm p50 grew **2.60×** while the window value RMSE proxy `sqrt(2·mean(value_loss))` fell **.212→.183**. The median per-chunk quotient `critic_gradient/sqrt(2·value_loss)` rose **1.09→3.65** (TPU.14 **1.32→4.06**); this is not an estimate of a Jacobian because the numerator averages gradient norms and the denominator pools minibatch losses. Later TPU.14 critic norm medians were **1.573 / 4.298 / 7.989** in its 50–100M, 100–150M, and 150–162.21M windows, with **81.15 / 95.57 / 98.03%** clipped. No corresponding TPU.16 windows exist.

### Loss, KL, entropy, and ratio excursions

| Run | Window (M) | Actor loss ×10³ | Critic half-MSE ×10³ | Entropy | Learner KL ×10⁶ | Max prefix KL ×10⁶ p05/p50/p95; max | Mean ratio excursions (% rows) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0–.25 | −.16/.03/.14 | .45/4.51/12.87 | .203/.227/.252 | 4.68/6.12/10.49 | 4.68/6.12/10.49; 136.5 | .002363% |
| 16 | .25–1 | −.20/.01/.18 | 6.29/18.92/47.80 | .204/.226/.252 | 4.68/6.49/9.98 | 4.68/6.49/9.98; 13.6 | .001067% |
| 16 | 1–5 | −.16/.01/.20 | 5.43/17.37/52.10 | .215/.241/.266 | 4.26/6.05/9.11 | 4.26/6.05/9.11; 15.4 | .000550% |
| 16 | 5–10 | −.18/.01/.18 | 4.46/13.70/43.02 | .232/.257/.284 | 4.43/6.26/9.40 | 4.43/6.26/9.40; 14.0 | .000400% |
| 16 | 10–20 | −.19/.01/.18 | 4.52/13.54/47.20 | .239/.261/.285 | 4.51/6.60/10.22 | 4.51/6.60/10.22; 19.4 | .000620% |
| 16 | 20–30 | −.20/.01/.18 | 4.50/13.66/48.46 | .249/.271/.297 | 4.53/6.55/10.23 | 4.53/6.55/10.23; 16.7 | .000490% |
| 16 | 30–50 | −.19/.01/.18 | 4.14/12.26/44.60 | .280/.311/.343 | 4.26/6.22/9.81 | 4.26/6.22/9.81; 17.6 | .000380% |
| 14 | 0–.25 | −.11/.02/.12 | .45/4.88/25.35 | .115/.148/.182 | 6.40/10.47/21.87 | 6.40/10.47/21.87; 110.1 | .001575% |
| 14 | .25–1 | −.12/.02/.15 | 10.65/38.22/107.11 | .135/.160/.181 | 5.76/9.16/16.27 | 5.76/9.16/16.27; 24.7 | .000934% |
| 14 | 1–5 | −.13/.00/.12 | 6.15/22.09/75.01 | .146/.173/.199 | 5.84/9.80/17.75 | 5.84/9.80/17.75; 32.9 | .000725% |
| 14 | 5–10 | −.13/.01/.11 | 4.35/15.37/66.31 | .180/.213/.242 | 5.76/9.94/18.31 | 5.76/9.94/18.31; 32.5 | .000240% |
| 14 | 10–20 | −.14/.00/.11 | 4.25/14.58/55.28 | .203/.229/.252 | 5.36/9.17/16.77 | 5.36/9.17/16.77; 32.3 | .000150% |
| 14 | 20–30 | −.12/.00/.12 | 4.06/12.63/50.02 | .227/.250/.272 | 5.21/9.07/16.40 | 5.21/9.07/16.40; 30.1 | .000100% |
| 14 | 30–50 | −.13/.00/.12 | 4.36/13.49/57.90 | .243/.264/.286 | 5.05/8.82/16.61 | 5.05/8.82/16.61; 34.2 | .000030% |

Ratio-excursion p05/p50/p95 were **zero** for both runs in all matched windows. For the seven windows, the counts of chunks with any excursion were TPU.16 **1/7/21/20/61/48/75**, and TPU.14 **1/7/28/11/14/9/6**. Neither ran into the `.02` prefix stop. The two KL columns agree at the displayed quantile precision, but are not interchangeable measurements. Modest actor loss does not imply negligible displacement: advantages are standardized and can cancel in the average.

### Online finished games

| Window (M) | TPU.16: games / mean score / mean moves | TPU.14: games / mean score / mean moves |
|---|---:|---:|
| 0–.25 | 79 / 53,826 / 2,560 | 68 / 56,846 / 2,662 |
| .25–1 | 284 / 55,535 / 2,609 | 258 / 64,668 / 2,960 |
| 1–5 | 1,483 / 57,985 / 2,705 | 1,253 / 69,969 / 3,184 |
| 5–10 | 1,786 / 60,038 / 2,793 | 1,621 / 67,570 / 3,090 |
| 10–20 | 3,524 / 61,251 / 2,838 | 3,077 / 71,540 / 3,241 |
| 20–30 | 3,375 / 64,495 / 2,963 | 2,969 / 74,685 / 3,370 |
| 30–50 | 6,631 / 65,854 / 3,016 | 5,664 / 79,010 / 3,532 |

These are differences of sealed cumulative counters; games can span boundaries. Completed plus still-live length matched exactly in every native window; TPU.14's FP32 accumulators differed by at most 30 moves per audited window. **Individual scores/lengths, quantiles, correlations, and game-level CIs cannot be recovered from totals.** TPU.16 gets more completions as its games are shorter. Its `.50` sampled native actor and TPU.14's `.45` sampled full-D4 actor are not comparable treatment arms. Neither archive has full per-minibatch norm/loss traces, post-update KL, or a longitudinal post-chunk KL series; TPU.16 has one detailed observer snapshot and the runs have separate calibration receipts.

## Disposable optimizer probes

Restored the native origin / **10,002,432** / **50,003,968** states at actor and critic Adam counts **0 / 39,072 / 195,328**, including both moment arrays, sampler key and all 32 saved environment lanes. The CPU generated a new h128, 4,096-row rollout at each anchor and used the archived shuffle key, global-256 minibatches built from 32-row blocks, and the same FP32 native actor / eight-view critic. It did not claim a bitwise next-TPU tape; target checks used an independent FP64 GAE recurrence. Every one-step branch restarted from the same untouched weights and moments. Measured gradients matched the separate actor objective, the baseline optimizer agreed with the real Optax chain, clipped norm matched `min(raw,cap)` without rotating the gradient, and each branch advanced Adam exactly once. Critic `.5` closed over the normal critic LR `3e-4`, not the actor LR.

**Actor LR**, at fixed `.5` clip. Displacement is actual L2 of the changed FP32 parameters; KL is old→new on 128 fixed held-out imitation boards, not the learning minibatch. Each list follows LR **4/6/8/12 × 10⁻⁶**:

| Anchor | One-step displacement ×10³ | One-step held-out KL ×10⁶ | In-minibatch post-update KL ×10⁶ |
|---|---:|---:|---:|
| Origin | 4.011/6.018/8.024/12.035 | 1.608/3.624/6.439/14.492 | 89.56/200.55/354.58/789.22 |
| 10M | .917/1.375/1.834/2.751 | .132/.296/.527/1.185 | .789/1.776/3.158/7.111 |
| 50M | .928/1.392/1.856/2.783 | .112/.250/.446/1.005 | .746/1.682/2.996/6.767 |

Displacement scaled nearly linearly with LR; held-out one-step KL scaled roughly quadratically over this range. At 50M, baseline relative actor displacement was **`8.43e-6`**. Held-out probability RMS change was **`.000128`** at `4e-6`, rising to **`.000382`** at `12e-6`; the fixed critic changed only **`2.87e-6`→`8.58e-6` RMS** through the new actor score features. The origin had zero pre-update ratio excursions and **.39/.39/1.17/2.34%** in the same batch *after* the step; at the later anchors, no rows crossed the ratio bounds in these branches despite the actor gradient being norm-clipped in every LR cell. A within-minibatch post-update KL and a held-out KL answer different questions.

**Post-chunk:** all **12** actor LR branches completed all **16** updates with `.5` clip and their real starting Adam states. Targets, advantages, and old probabilities were fixed per tape; the critic need not be updated to reproduce the actor-only computation on that fixed tape. Forward KL is pre-chunk→post-chunk on the same 128 held-out imitation boards, distinct from learner KL against rollout probabilities on fitting rows. Values follow **4/6/8/12 × 10⁻⁶**:

| Anchor | Held-out post-chunk KL ×10⁶ | Max learner prefix KL ×10⁶ | PPO ratio excursions (% rows) | Actual displacement L2 |
|---|---:|---:|---:|---:|
| Origin | 41.18/92.09/153.97/282.12 | 136.56/294.37/503.99/958.45 | .146/.317/.635/1.245 | .01872/.02804/.03719/.05496 |
| 10M | 23.51/52.85/93.88/206.23 | 9.70/21.80/38.70/86.13 | 0/0/.024/.146 | .01172/.01758/.02343/.03496 |
| 50M | 20.03/45.04/80.03/179.85 | 7.02/15.79/28.08/63.24 | 0/0/0/0 | .01145/.01718/.02291/.03438 |

At 50M tripling LR produced almost **3×** the displacement and **9×** the held-out KL. The origin showed larger ratio excursions than trained anchors. No branch hit the `.02` stop. These are single regenerated tapes per anchor and a fixed board sample, not the independently seeded post-chunk TPU calibration, gameplay, or evidence to raise LR. Clip curves are **one-step only**; no multistep clip outcome is inferred. All disposable CPU model work finished in **593.1 s (9m 53s)** including imports and compilation on one CPU device, JAX `0.11.1`; the artifact-only analysis and validation were also local.

**Actor norm clip**, at fixed actor LR `4e-6`; caps **.5/1/2/5/off**. `off` is no norm adjustment, not removal of PPO ratio clipping.

| Anchor | Raw norm | Applied gradient scales | Displacement ×10³ | One-step held-out KL ×10⁶ |
|---|---:|---:|---:|---:|
| Origin | 3.165 | .158/.316/.632/1/1 | 4.011/4.013/4.014/4.015/4.015 | 1.608/1.609/1.610/1.609/1.609 |
| 10M | 2.051 | .244/.488/.975/1/1 | .917/1.144/1.762/1.796/1.796 | .132/.163/.338/.350/.350 |
| 50M | 1.811 | .276/.552/1/1/1 | .928/1.163/1.660/1.660/1.660 | .112/.143/.235/.235/.235 |

A global rescale largely canceled in Adam's first update. At 50M, the identical gradient direction after clipping did **not** mean identical parameter motion under the retained moments. Relaxing `.5→1` increased displacement **25%**, while raising LR `4→6e-6` with the clip unchanged increased it **50%** on the same branch start and did not alter the incoming gradient scale. These are not interchangeable treatments.

**Critic norm clip**, at fixed critic LR `3e-4`; caps **.5/1/2/5/off**. Prediction shifts hold actor features constant on the same 128 probe boards, and policy KL is zero by construction. Values and residuals here are in network-output units.

| Anchor | Raw norm / batch residual RMS | Applied gradient scales | Parameter L2 | Prediction-change RMS |
|---|---:|---:|---:|---:|
| Origin | .061 / .040 | 1/1/1/1/1 | .2643/.2643/.2643/.2643/.2643 | .0491/.0491/.0491/.0491/.0491 |
| 10M | .455 / .130 | 1/1/1/1/1 | .1347/.1347/.1347/.1347/.1347 | .0423/.0423/.0423/.0423/.0423 |
| 50M | 1.268 / .137 | .394/.789/1/1/1 | .0553/.0623/.0666/.0666/.0666 | .0296/.0403/.0464/.0464/.0464 |

The 10M batch did not bind `.5`, though many archived minibatches did. At 50M, removing the clip increased one-step prediction RMS **57%** relative to `.5` without saying whether prediction error or learning improved. Single-step rebranches do not establish the effect of changing the clip throughout an optimizer history.

## Critic sensitivity and GAE

To separate residual size and board visitation from **parameter** sensitivity, all seven critics below used the **same 32 boards and native 50M actor's score features**. `r` is one fixed vector of prediction-minus-target residuals from the native 50M tape (RMS **.1317**) and `J` is each critic's exact per-board output gradient with respect to all critic parameters. `‖Jᵀr/n‖/RMS(r)` is a fixed-residual sensitivity probe; it is **not** any critic's actual loss gradient except for the critic supplying those residuals. Coherence is `‖Σ rᵢJᵢ‖/Σ |rᵢ|‖Jᵢ‖` (lower means more cancellation). L2 weight groups include biases.

| State | Weight L2: stem / block0 / block1 / fc1 / fc2 / head | Act. RMS: stem / block0 / block1 / fc1 / fc2 / head | Per-row Jacobian L2 p50/p95 | Fixed-residual norm / RMS | Coherence |
|---|---|---|---:|---:|---:|
| 16 origin | 8.9/13.0/12.2/25.6/16.3/.88 | .11/.09/.07/.07/.07/.09 | 1.54/1.62 | .78 | .734 |
| 16 10M | 14.7/28.9/25.6/66.1/34.7/.91 | .14/.63/.61/1.34/1.49/4.36 | 19.34/24.89 | 9.66 | .750 |
| 16 50M | 27.1/58.7/59.1/151.8/71.9/1.40 | .19/.77/.67/3.52/4.45/4.74 | 44.45/69.96 | 25.77 | .829 |
| 14 origin | 8.8/12.9/12.2/25.4/16.2/.87 | .10/.08/.06/.07/.07/.12 | 1.59/1.71 | .82 | .748 |
| 14 10M | 14.2/28.9/24.8/64.4/33.6/.88 | .14/.48/.42/1.22/1.34/3.77 | 15.94/19.75 | 7.42 | .734 |
| 14 50M | 26.5/58.3/56.4/144.7/70.5/1.62 | .19/.85/.61/3.37/5.08/6.14 | 56.51/69.78 | 24.44 | .763 |
| 14 162.21M | 43.0/96.8/96.7/244.0/98.4/2.65 | .26/1.43/5.93/55.22/45.21/6.82 | 350.92/554.88 | 171.19 | .803 |

On standardized inputs, native `fc1/fc2` weights and activations grew, as did Jacobian sensitivity even at fixed residual magnitude. At matched 50M the fixed-residual quotients were close (**25.77 native vs 24.44 full D4**) despite different median Jacobians. TPU.14's late Jacobian and internal activation growth was much larger. On **separate 32-row samples from each native anchor's own tape**, actual residual RMS was **.039/.148/.115**, its gradient-to-residual RMS quotient **1.50/3.60/22.70**, and the upper-residual-quartile gradient norms **.081/2.282/7.924** versus **.026/.017/.375** for the lower quartile. Upper quartile cosine to the all-row gradient was **.999/.996/.999** (the all-row sum includes that quartile; descriptive, not an independent replication). Residual sign coherence, visitation and Jacobian sensitivity all matter; residual magnitude alone is insufficient.

**GAE, all 4,096 regenerated rows per native anchor:** separate terminal-masked h128 traces at γ=1, λ=.98 with the archived critic's end bootstrap. In reward `/128` units, reward / value-difference / summed advantage RMS was **3.08/1.15/4.03** at origin, **9.11/16.77/16.11** at 10M, and **6.57/19.09/17.96** at 50M. The bigger value term partly canceled the reward trace; only **0/1/0** actual terminals occurred, so this is not a terminal-specific diagnosis. By comparison, PPO.18L's TPU.14 *late* tape had advantage RMS **43.65** and value-term RMS **43.95** under the same GAE settings, but on different games. The archive and fixed-board CPU evidence support **emerging sensitivity and gradient concentration**, not a demonstrated late native instability, cause, or stabilizing treatment.

## Why the TPU.16 observer ran once

The first probe was eligible at **210.04 s** (13,094,912 transitions): the initial `diag_s == 0` exemption bypassed the 4% budget. It charged **42.62 s**, or **5.0%** of the **849.46 s** learner wall time. The next pass required `42.62 < .04 * elapsed`, i.e. **more than 1,065.45 s**, even ignoring other guards. The run reached 50M before that; no observer failed. The archived observer reran rollout/tape, learner updates and terminal rollout, compiled separate programs on first use, and transferred weights/state for comparison and layer math. The receipt does not separate first-use compile from execution. The disposable state was close but not bitwise exact (`5.93e-7` max difference).

**Recommendation only; no implementation or overhead claim:**

1. **Inside the learner:** reuse global preclip norms, their clip scales, actor/critic losses, KL and entropy already computed by the update. In fixed-size scan accumulators record counts, sums, max and a few fixed histogram bins for norms, scales and ratio excursions; emit at chunk/milestone boundaries, without retaining all minibatch rows. Reuse rollout targets and values for residual sums/squares, a small residual tail histogram and reward/value GAE summaries (one extra scalar trace only if its budget is measured). Keep fixed quantile bins stable across runs. Log game score/length histograms directly from completed-game events on device if distributions matter; do not infer them from means.
2. **Small sparse probe:** keep a sealed fixed-board sample and, on predeclared milestones or a coarse transition cadence, score only the actual before/after actors. Measure both held-out *post-chunk* KL and separately origin-relative KL, plus greedy flips. For selected chunks, sample a few update/weight norms and critic activations on actual states. No full rollout or optimizer replay; do not feed probe results back into the learner.
3. **Offline only:** reserve full same-carry replay, critic Jacobians and layer/trajectory analyses for sealed snapshots. For future instrumentation, measure first-call compile separately from steady-state overhead; use a projected **per-probe** cost allowance and transition-based scheduling, not an unconditional first probe followed by an unreachable cumulative guard. At the recorded training rate a 5M stride is roughly 85 s, so spending 1% would allow about **0.85 s per probe**; this is a budget, not a measurement. Compare synchronized and inclusive timings at unchanged geometry before enabling any extra reductions.
