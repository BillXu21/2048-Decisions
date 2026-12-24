# Critic36 — expected spawn TD and return noise

## Matched TD comparison

Local `tpu25-local/roll36.py` enumerated 2,519,860 next boards for 719,841 of the 4,743,812 training afterstates in [Critic35](critic35.md): 179,752 with one vacancy and 540,089 with two. Frozen TPU.25 native FP32 greedy. The recorded successor or terminal outcome matched an enumerated branch for every row; independent slide checks covered every child of 2,048 sampled parents.

`train36.py` replaced the one-step TD residual at those afterstates with the uniform-cell, 90:10 tile expectation of next reward plus frozen afterstate value minus current value. A terminal spawn contributes zero future return; other spawn outcomes still count. Later residuals follow the recorded trajectory with λ decay, ending at actual termination. This integrates one spawn at constrained positions, not the entire multi-turn tree. Other positions retain sampled residuals.

Identical MC warm start, optimizer, 83 snapshots per pass and verified Critic35 order hashes. CPU tests checked λ equivalence without replacement, mixed terminal/live siblings and spawn probabilities. Recovered all four checkpoints at steps 18,612 or 27,923 and reproduced both prediction panels within 0.2 points.

| Variant | Pass | EV | Within-stage EV | Bias | Pair accuracy | Realized regret |
|---|---:|---:|---:|---:|---:|---:|
| PPO reference | — | .170 | .032 | +7722 | 56.7% | 13192 |
| Sampled .995 | 3 | .158 | .023 | +25346 | 46.5% | 15902 |
| Expected .995 | 2 | .171 | .028 | +11683 | 49.2% | 14177 |
| Expected .995 | 3 | .154 | .024 | +23960 | 52.6% | 14022 |
| Sampled .999 | 3 | .083 | .023 | +51504 | 48.9% | 12150 |
| Expected .999 | 2 | .098 | .009 | +25114 | 49.8% | 14014 |
| Expected .999 | 3 | .059 | .022 | +39003 | 48.6% | 14030 |

Final expected minus sampled isolated score gain on the 1,000 Search33 decisions: .995 +1,880 [−818,+4,692]; .999 −1,880 [−4,537,+707]. Versus PPO: −831 [−4,424,+2,816] and −838 [−4,665,+3,095]. Paired 95% percentile intervals resample 374 source games, 10,000 draws, seed 36039. No demonstrated improvement; retain greedy. These are retrospective diagnostics, one training initialization and one paired future per decision.

## Repeated terminal returns

Local RTX 4070, frozen greedy TPU.25, 32 fresh continuations per held-out position, including the first merge. All 32,768 games passed independent mechanics replay through termination (238,921,377 moves). The telemetry guard stopped after 25 saved repetitions at a recorded peak of 78°C; the remaining seven peaked at 73°C after restart. `check36.py` matched CUDA first actions, rewards and reconstructed afterstates for all 1,024 rows (1,023 distinct boards). The checker initially encoded empty afterstate cells as −1; correcting that conversion required no rollout changes.

Panel RNG 36001 sampled without replacement across 12 pre-action maximum-tile × vacancy strata (0, 1, 2+ vacancies). Weight each row by population/sample count within its stratum to represent the 16,384 held-out rows from 128 games. Zero-based seed = 36000000 + 1024 × repetition + panel index. Concatenated `rep-00.npz` through `rep-31.npz` SHA-256: `5c1d1663c20fc7fcd923e6d18beead65b472cd71991bfb367bad16c7673fb0aa`.

`report36.py` estimates signal S by subtracting Σ wᵢ(1−wᵢ)sᵢ²/32 from the weighted variance of board means, with normalized weights and within-board sample variances. Apply the same correction to centered error variance E. Predictable fraction captured = 1−E/S. Ceiling for k draws = S/(S+Σ wᵢsᵢ²/k). Intervals are percentile estimates from 2,000 source-game cluster resamples (seed 36037), conditional on this policy and panel design.

| Max tile | Rows | Single-draw EV ceiling (95%) | PPO share of signal (95%) |
|---|---:|---:|---:|
| All | 1024 | .309 [.284,.333] | .968 [.956,.980] |
| ≤4096 | 316 | .031 [.020,.044] | .814 [.598,1.040] |
| 8192 | 280 | .045 [.021,.072] | .868 [.617,1.016] |
| 16384 | 300 | .100 [.072,.133] | .919 [.843,.977] |
| ≥32768 | 128 | .314 [.253,.356] | .959 [.922,.997] |

Unclipped estimates can exceed one under weak signal. At 1/4/16/32 draws the estimated ceilings were .309/.641/.877/.935; observed PPO EV against the first k draws was .307/.627/.848/.905. Its model-based single-draw estimate using all repetitions was .299.

| Critic | Pass | Recorded EV on panel | 32-draw EV | Signal captured | Bias vs mean | MAE vs mean |
|---|---:|---:|---:|---:|---:|---:|
| PPO | — | .202 | .905 | .968 | −29120 | 32121 |
| MC | 3 | .181 | .832 | .890 | −41617 | 45636 |
| Sampled .995 | 2 | .195 | .877 | .938 | −31960 | 36508 |
| Expected .995 | 2 | .201 | .875 | .936 | −25054 | 32053 |
| Sampled .995 | 3 | .197 | .870 | .931 | −12557 | 26945 |
| Expected .995 | 3 | .194 | .879 | .940 | −13974 | 26726 |
| Sampled .999 | 2 | .193 | .876 | .938 | −33914 | 38257 |
| Expected .999 | 2 | .139 | .849 | .909 | −11254 | 27462 |
| Sampled .999 | 3 | .127 | .818 | .875 | +13235 | 32068 |
| Expected .999 | 3 | .107 | .803 | .859 | +1038 | 31260 |
| Mixed .999 | 3 | .180 | .859 | .919 | −23826 | 32086 |

PPO led centered EV. Final expected .995 trailed by 2.8 percentage points of signal (paired 95% interval 1.1–4.8), while reducing observed MAE by 5,394 points. EV removes constant bias. The 32-draw means retain sampling noise.

Fresh means exceeded recorded suffixes by 34,668 points; weighting additionally by source game length changed this to −7,513. Sampling 128 rows per completed game gives short games more weight per move, and game length depends on the realized future. This sensitivity helps explain the bias reversal without establishing its sole cause. The original .170 EV on all recorded rows and the fresh single-draw ceiling target different distributions.

Keep greedy deployment and PPO as critic reference. These repeated games evaluate the greedy action only. To assess close decisions directly, compare paired repeated continuations of competing actions on fresh roots before investing in more global value fitting.
