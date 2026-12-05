# TPU.3 — 50M single-epoch resident PPO

**Result (2026-12-05):** The Kaggle v5e-8 run passed the engineering gates, reached **50,003,968 transitions**, and improved the sealed KBC.4 attention actor on all three modes of a locked, fresh 512-game panel. This is one training seed against its own frozen origin, not an isolated epoch-count or TPU-versus-CUDA comparison.

## Training contract and qualification

- Eight v5e chips, 32 total rollout lanes × 128, global minibatch 256 (32 per chip), **one epoch** with 16 Adam steps per full chunk, full D4, BF16 actor computation and FP32 master weights/optimizer states. Raw merge score divided by 128, γ=1, λ=.98 GAE, global advantage normalization, global gradient reduction before `.5` norm clipping, PPO ratio interval `[.85, 1.15]`, and `.02` epoch-prefix KL safeguard. Critic LR `3e−4`.
- The disposable TPU.2 reproduction ran the original **three** epochs, 48 updates per optimizer per chunk, at **11,506 warm transitions/s** (prior TPU.2: 11,511). Historical T=1 critic warmup completed 64 games and fitted 50-step targets on a 56/8 game split (96,615 fit rows, 13,145 held-out); epoch 3 of 8 had the best held-out MSE, `.001594`. The resulting critic was used for TPU.3 initialization; the 50-step metric is not directly comparable with complete-return RMSE.
- The one-epoch audit passed same-row numerical comparison and exact replica agreement. The first actor gradient differed by **0.53% relative L2** from the single-chip reference; the forced-KL fixture stopped after one update. A fresh worker reproduced all **197 state leaves byte for byte** from the nonzero-Adam preflight checkpoint. This is same-runtime, same-configuration recovery, not equivalence to single-chip execution or a separate replay of the final checkpoint.
- The 100 consecutive synchronized chunks sustained **26,759 transitions/s** (15.31 s total; median 153.10 ms, p95 153.62 ms). The learner ran **26,728/s** across 12,208 timed training chunks and **24,237/s** including development evaluations and checkpoint writes in the training window. The campaign took **56m 44s** including qualification, compilation, training and fresh evaluation, below the two-hour cap; Kaggle recorded 0.95 hours of TPU usage after the quota reset. Cold monolith compile/load took 156 s, excluding lowering, with about 0.20 GiB estimated scratch.

## Frozen exploration and learning rate

Development panel: 64 common ordinary-start games. Selection preceded training; the fresh panel was not used to tune either parameter.

| Temperature | Mean score | Greedy retention | Non-greedy moves |
|---:|---:|---:|---:|
| 0 | 62,030 | 100% | 0% |
| .1 | 59,898 | 96.56% | 1.92% |
| .25 | 62,113 | 100.13% | 4.44% |
| **.5** | **58,271** | **93.94%** | **8.72%** |
| 1 | 29,625 | 47.76% | 16.99% |

At T=.5, disposable one-epoch trials selected **actor LR `2e−6`**, with median post-chunk held-out behavioral KL `.000633` and all three seeds below `.001`. The 85% retention threshold was met on development, not guaranteed on fresh seeds: fresh BC retained 81.07% at T=.5. The new policy was not retuned on that panel.

## Development curve

Mean score on the same development panel at each milestone (rounded; checkpoints at the first full chunk crossing the target).

| Transitions | Greedy | Sampled T=.5 | Sampled T=1 |
|---:|---:|---:|---:|
| Frozen BC | 62,030 | 58,271 | 29,625 |
| 250k | 58,762 | 53,494 | 29,429 |
| 1M | 62,445 | 54,848 | 36,953 |
| 2.5M | 60,178 | 53,106 | 30,709 |
| 5M | 67,421 | 53,483 | 31,646 |
| 10M | 67,113 | 63,175 | 28,861 |
| 20M | 73,499 | 66,550 | 36,418 |
| 30M | 79,262 | 68,482 | 42,011 |
| 50M | 84,870 | 73,882 | 39,475 |

The development-selected checkpoint (highest greedy mean) was the 50M endpoint itself. The fresh experiment evaluated that checkpoint once per mode, rather than duplicating the same policy under a second label.

## Locked fresh panel

512 paired ordinary-start games per mode. Intervals are pointwise 95% percentile intervals from 20,000 resamples of the paired game-seed differences. They characterize game-panel uncertainty conditional on this trained policy, not variability across independent training runs.

| Mode | Frozen BC mean | Final mean | Paired gain [95% CI] | Median moves, BC → final | 8192+ games, BC → final |
|---|---:|---:|---:|---:|---:|
| Greedy | 61,623 | 89,366 | **+27,743 (+45.0%) [22,729, 32,664]** | 2,798 → 3,728.5 | 76 → 173 |
| T=.5 | 49,956 | 74,148 | **+24,192 (+48.4%) [20,126, 28,259]** | 2,135 → 3,327.5 | 33 → 110 |
| T=1 | 30,264 | 45,645 | **+15,381 (+50.8%) [12,422, 18,396]** | 1,324 → 1,912 | 1 → 21 |

- Across all training chunks, all **195,328** actor and critic Adam updates ran; no KL-prefix stop fired. Mean PPO ratio-clip fraction was **0.0298% of rows**. Global gradient norm clipping fired on **100% of actor** and **41.45% of critic** steps. Mean pre-clip norms were 4.21 and .568, respectively. The mean instantaneous PPO minibatch KL was `.000099`; it is not the held-out post-chunk or cumulative KL.
- On a fixed 4,096-row labeled imitation holdout, expert top-1 accuracy fell from **83.86% to 77.73%** and cross-entropy rose `.387 → .505`; final agreement with frozen BC was **83.72%**. BC-to-final KL at T=.5 was `.2605` nats. T=.5 gameplay entropy rose `.211 → .290` nats; non-greedy actions rose `8.83% → 12.31%`.
- On fresh T=.5 games, complete-return critic RMSE went `3.412 → 2.570`, bias `−2.590 → −.456`, and explained variance `−.004 → .236` in scaled remaining-score units, **on each policy’s own visited states**. The final critic still underpredicts on average; this is not a matched-state critic comparison.

## Disposition and provenance

Keep the final checkpoint as a demonstrated stronger policy than its own KBC.4 origin under this evaluation. Do not replace the historical CNN benchmark or attribute the gains to one epoch, temperature, device count, or critic warmup in isolation. No matched long-run comparator, additional training seed, or cross-backend checkpoint equality was tested.

Private Kaggle run TPU.3 v1; JAX/JAXlib `0.11.0`, libtpu `0.0.17`, Optax `0.2.9`, NumPy `2.5.5`. Verified all **188** manifested files (**1.59 GB**), including **58** portable actor/full-state checkpoint pairs, historically reproduced and replay boundaries included. No logs, expert examples, checkpoints or cache binaries are published here. Manifest SHA-256 `0b3213ff23fa3fdde234d152b67eeaac16071d20f22701de7d1245e2f17d9e8`; final full state `22c957504332d4a6fc89c2cb0047b21e96cfee6c06cdd77a97cd057669157cd5`; final actor `a6bb842395c9e7f4e530d88a3739320b2a6fe08a401be9f428223101fee88dfc`.
