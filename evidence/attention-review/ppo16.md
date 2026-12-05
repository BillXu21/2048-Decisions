# PPO.16 — Higher-temperature complete-episode PPO

**Completed 21 refreshes: 1,390,471 transitions and 93 Adam steps per optimizer.** The time reserve stopped further training to finish all six independent endpoint cells. The final actor did not establish a gain over frozen KBC.4 under greedy play, T=.375, or the T=.75 training temperature. No extension, deployment, or temperature-default change.

## Fresh 128-game endpoint

Panel root `9164000`, game ordinals `0–127`, locked before elevation. Pointwise paired 95% intervals use 10,000 game-ID resamples; one training seed.

| Mode | Frozen BC mean | Refresh-21 mean | Final − BC [95% CI] | Non-greedy moves BC / final | Mean length BC / final |
|---|---:|---:|---:|---:|---:|
| Greedy | 55,751 | **59,739** | +3,987 [−3,675, +12,195] | 0 / 0 | 2,618 / 2,779 |
| T=.375 | **55,801** | 55,160 | −641 [−8,440, +7,112] | 6.78% / 6.74% | 2,621 / 2,602 |
| T=.75 | **44,420** | 40,500 | −3,920 [−10,356, +2,693] | 12.90% / 12.90% | 2,149 / 1,996 |

The greedy point estimate rose 7.15%; the T=.75 point estimate fell 8.82%. Neither is resolved. Both frozen and trained policies scored lower at T=.75 than at T=.375 by point estimate. Counts reaching ≥4096 / ≥8192 were **67/12 → 74/15** greedy, **64/15 → 67/10** at T=.375, and **53/3 → 40/3** at T=.75. The result does not establish a benefit from higher-temperature training.

## Protocol, warmup and LR calibration

- Sealed KBC.4 21,999,872-decision actor (`f8529d028c87a35c7b783ee520754e37a3b1dee88ddb3c7b2ad7ae9d4c1de9c5`); no prior PPO state. Same [PPO.14](ppo14.md)/[PPO.15](ppo15.md) raw learner: 32 complete games, physical 256/effective 16,384 plus actual tails, one epoch, raw complete returns `/12,800`, γ=λ=1, full D4 TF32 scorer/highest critic precision, full-rollout advantage normalization, FP32 summed gradients and clipped Adam. Critic LR `3e−4`; PPO ratio clip `.85–1.15`; global gradient norm clip `.5`; row-weighted KL cap `.02`.
- Warmed from scratch on 32 complete T=.75 games, game-disjoint 24/8 fit/validation (55,003 / 8,750 rows). Epoch 2 minimized validation RMSE **among the two fitted epochs**; in scaled raw-score units, **1.096 unfit → 1.998 epoch 1 → 1.831 epoch 2**. EV rose from **−.001 to .105**, but the fitted critic overpredicted by **+1.726** scaled units on those eight validation games. It did not improve warm validation RMSE over the unfit checkpoint. Fresh Adam moments were used for PPO.
- A separate disposable 32-game update tape used the PPO.14 full-epoch calibration and an independent 1,024-row probe from the warm validation games. The capped target was `.0005` behavioral KL (`≤.002`). Trials `0.5e−6 / 1.5e−6 / 4.5e−6` yielded T=.75 KL **.0000040 / .0000333 / .0002678**, and common T=.375 KL **.0000078 / .0000641 / .0005198**. Selected **`4.5e−6`**, the closest tested to the target; the predeclared `.00025` condition was met, so the higher supplemental trial was not needed. PPO.14 at that LR saw **.0004771** at its T=.375 behavior temperature. These are different trajectories and not a common-tape comparison. Disposable updates were discarded.

## Development curve and archived references

Development panel root `9141000`, 32 games. No checkpoint selection or stopping on scores. Cumulative forward KL is against BC at behavior/common temperatures on 1,741 fixed boards; imitation CE uses untempered logits on 10,000 held-out labels. Critic calibration is on each checkpoint's own T=.75 sampled tape, every 32nd row; bias and RMSE are remaining raw points.

| Refresh | Transitions / steps | Mean greedy / T=.75 | KL T=.75 / T=.375 | Greedy flips | Imitation accuracy / CE | Critic EV / bias / RMSE |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 / 0 | 57,795 / 37,524 | 0 / 0 | 0 | 84.11% / .37695 | .019 / −1,860 / 30,125 |
| 4 | 290,270 / 19 | 51,452 / 42,377 | .00048 / .00104 | 21 | 84.17% / .37620 | .243 / +10,828 / 22,027 |
| 8 | 561,379 / 38 | 69,060 / 35,504 | .00136 / .00287 | 55 | 84.25% / .37731 | .247 / +1,941 / 15,271 |
| 12 | 818,252 / 55 | 51,618 / 35,508 | .00231 / .00485 | 39 | 84.15% / .37917 | .153 / +634 / 19,585 |
| 16 | 1,084,911 / 73 | 59,634 / 49,415 | .00302 / .00645 | 59 | 84.10% / .37928 | .205 / +5,290 / 24,984 |
| 20 | 1,329,984 / 89 | 63,941 / 53,012 | .00352 / .00742 | 71 | 84.11% / .37942 | .279 / −2,618 / 20,349 |
| 21 (endpoint) | 1,390,471 / 93 | Not rerun on dev | .00353 / .00740 | 53 | 84.12% / .37941 | Not measured separately |

At refresh 16 (same 512 training games), PPO.14 raw had **1,324,572** transitions and a **64,744** development greedy mean versus PPO.16's **1,084,911** and **59,634**. At the closest evaluated exposure, PPO.16 refresh 20 had **1,329,984** transitions and **63,941** greedy versus PPO.14 refresh 16's **1,324,572** and **64,744**. PPO.14 sampled development play at T=.375; its sampled means are not a same-temperature training comparison. Both references are descriptive, not a controlled temperature comparison. At refresh 20, critic early/middle/late EV was **−.002/.009/.272**; aggregate EV should not be read as action-ranking improvement.

## Optimization, recovery and safety

- **672** complete training games, mean **2,069 moves**, longest **6,041**. **12.88%** of sampled moves differed from greedy (PPO.14 raw archive: **6.64%**, mean length **2,587**). Weighted collection occupancy **45.20%**, **1,687 live moves/s**; optimizer **647 rows/s** and whole-refresh throughput **438 decisions/s** excluding diagnostics outside the refresh and endpoint evaluation. Effective tails **1,822–16,370** live rows.
- Median/max post-refresh behavioral KL **.000056/.000202** at T=.75 and **.000112/.000427** at T=.375; these compare each policy to its collecting policy. Mean PPO ratio clipping **0.0018%**; norm clips **93/93 actor** and **87/93 critic** updates. No KL stop. Median game-group gradient-mean trace variance **35.3** (18.7–48.1), four disjoint eight-game groups, 16 spread-out decisions/game. It does not measure per-decision variance or imply better learning.
- CPU preflight and nine focused tests passed. CUDA recovery from nonzero Adam replayed all **63,816** decisions of refresh 2 and the exact next state from a fresh process. CPU readback verified zero optimizer steps at start, both final Adam counts at **93**, and next seed `9161021`. Resumable states stay local.
- `overnight-20261205-033804`: **5,033.45 s (83 min 53 s)** all-in, **5,803** telemetry samples, peaks **1,800 MHz / 70°C / 4,277 MiB**, no aborts; restoration and post-restore query exited zero. Largest compact host tape **5.03 MiB**, bounded working arrays **44.09 MiB** (not RSS). No retry, extension, or historical final seeds.
- Local `jax_experiments/attention_pair_active/runs/overnight-20261205-033804/ppo16/`: result SHA-256 `d17b9c3c1d1c8a01f4afd8ad9eedbe7afa6ac97f17696a06e8a9f1567ac4a7c1`, refresh-21 boundary `23e3b9b03915d4be8408d6ed6e4f3f25abe18d5ee2c4372bf43569ee261d813e`, recovery `883b6c1188df43d1dbf777091ba6714fbcd80808abf2de300cf94a6878c934ad`. Recomputed offline with `python -B summarize_ppo16.py overnight-20261205-033804`.
