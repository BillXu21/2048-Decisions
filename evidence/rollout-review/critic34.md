# Critic34 — frozen TPU.25 local pilot

`tpu25-local/critic34.py` verified the [TPU.25 final](../attention-review/tpu-25-v1.md) state SHA-256 and matched its 45 actor leaves to the pinned actor export at 2,963,533,824 transitions. Restored 33 critic leaves using the native attention template, FP32 CPU, raw score scale 12,800. The PPO critic learned under a changing sampled policy; diagnostics target frozen greedy play.

## Reference measurements

Verified the original CUDA panel digest and independently reconstructed the selected games through termination. Held-out seeds 25094384–25094511, 128 random positions per game, 16,384 total. Remaining score includes the current move. Bias is prediction minus outcome. Explained variance (EV) is 1 − residual variance / target variance. Pooling within-stage centered residuals and targets gives EV .0322.

| Maximum tile | Rows | Bias | MAE | EV |
|---|---:|---:|---:|---:|
| All | 16384 | +7722 | 91035 | .170 |
| ≤4096 | 5622 | +20377 | 118538 | −.007 |
| 8192 | 4708 | +17002 | 94397 | .021 |
| 16384 | 5242 | −8183 | 64736 | .099 |
| ≥32768 | 812 | −31028 | 50890 | .298 |

EV by empty cells: zero .136 (607 rows), one .187 (1731), two or more .162 (14046). One realized future per state includes spawn noise.

On the [Search33](search33.md) 1,000 selected decisions, verified root and branch digests. Compare immediate reward plus exact uniform-cell, 90:10 spawn expectation of the frozen critic, zero at death. The outcome is one paired greedy continuation per action. Among 665 non-ties the critic agreed with 377 (56.7%, game-cluster 95% interval 53.1–60.3%). Always picking the actor's second choice agreed with 406 (61.1%) on these search-selected cases but had higher realized regret (15,398 vs critic 13,192 and greedy 14,516). Regret uses the better realized outcome on the tape, not the unknown optimal expected return.

Predicted vs observed score differences correlated .162. Critic chose 458 overrides including 27 of 55 ≥100k gains and 21 of 55 ≥100k losses. Mean isolated gain vs greedy +1,324 [−1,793, +4,355] points per position (10,000 resamples of 374 source games, seed 34034). No full-game benefit established.

## Offline afterstate pilot

`tpu25-local/train34.py`: one shared initialization and epoch permutations, 288 one-hot inputs → 128 → 64 → 1 GELU MLP, Adam 3e−4, MSE on remaining points / 200,000, global gradient clip .5, B512 including a short last batch. Train on 845,606 greedy moves from seeds 25094000–25094063; training NPZ SHA-256 `b79a5761c0ccb4a901de400b971eb56f82b1e37e908cdcb4d5bc10cd6e48114d`. Four passes, 6,608 updates per arm. Targets frozen for each pass: terminal afterstate zero, otherwise next reward plus (1−λ) times next frozen value plus λ times next target, γ=1. MC uses realized suffix sums. Add immediate reward at evaluation. The PPO comparator is a larger state critic with different training; only the five new arms isolate target choices.

| Final pass | Bias | MAE | EV | Within-stage EV | Pair agreement |
|---|---:|---:|---:|---:|---:|
| MC | +51974 | 104563 | .125 | .015 | 45.7% |
| TD(0) | −169811 | 172284 | −.038 | −.037 | 51.6% |
| TD(.98) | −165201 | 167782 | −.027 | −.018 | 48.4% |
| TD(.995) | −149084 | 153424 | −.003 | −.002 | 49.2% |
| Half MC / half TD(.98) | +32976 | 97337 | .145 | .023 | 46.3% |

The mixture reached .171 EV at pass two but only 45.6% pair agreement. Pure TD from scratch had only four target refreshes on games averaging 13,213 moves; the underprediction cannot settle long-run TD quality. No candidate advanced to gameplay. Single training seed, limited game diversity, repeated validation and noisy single-tape outcomes.

Next-reward, terminal masking, MC suffix and seed-separation checks passed. Restoring to JAX device arrays resolved a fixture replay rounding discrepancy. An initial filename collision replaced pilot checkpoints with predictions; reran with separate state names. Verified all 20 model/Adam restores and counters, reproduced both prediction panels within 0.2 points. Exact next-update replay passed on the fixture; independent training runs differed slightly in floating-point metrics.
