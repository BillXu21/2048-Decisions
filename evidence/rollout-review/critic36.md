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
