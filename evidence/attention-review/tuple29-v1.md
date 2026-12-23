# Tuple29 V1 — continued native imitation

Both [uniform](https://www.kaggle.com/code/billll/2048-tuple29-uniform/versions/1) and [late](https://www.kaggle.com/code/billll/2048-tuple29-late/versions/1) notebooks completed. All four T4 workers exited zero at Adam step 1,214,876. Wall times to receipt ~7h19m and ~7h30m. Log-pinned receipt SHA-256:

- Uniform `86cba3be25377330a0afc192ee6fa594732e9ba1f57205e49d56c7338be3f6c6`
- Late `0498820df57e19ca5edbee762b2705fdda705e742132c10ab7a36e46644cec1e`

Each architecture resumed its own [Tuple28 endpoint](tuple28-v1.md), with identical origin measurements between notebooks. Each added 287,084,400 decisions (622,016,200 lifetime) and 560,712 updates, B512, LR 3e−5 to 8e−5 over 3000 steps then cosine to 1e−5. Uniform used six full shuffles; late drew 12/22/62/4% from max tile below 4096 / 4096 / 8192 / 16384. One training seed. Report matched endpoints, not per-stage maxima.

## Recovery

Local `tuple29/audit.py` verified both log-pinned receipts, all 108 listed file hashes, corpus checksums, all twelve reconstructed training streams and all 96 full-state checkpoints (identity, strict model load, finite tensors, Adam counts and moment shapes, LR and exposure counters). Intermediate downloads were released after verification. Local SHA-256 inventories: `uniform-verified.json` `d9f55488a88b0f26ec93a64de0de9e4d5d507d59ef2d34a906a5d389311f456d`; `late-verified.json` `6fdda0783086f830b35cc192063edc62e137fd7799be4469bc93b1d3faa846cf`.

## Logged validation

Accuracy on the historical 40,000 rows, except the last column uses 10,859 decisions from five games in the monitored split.

| Model | Overall CE | Overall | <4096 | 4096 | 8192 | Extended 16384 |
|---|---:|---:|---:|---:|---:|---:|
| Lines parent | .20807 | 91.67% | 92.88% | 94.01% | 88.35% | 82.51% |
| Lines uniform | .19510 | 92.23% | 93.34% | 94.68% | 88.91% | 82.45% |
| Lines late | .20340 | 91.91% | 92.46% | 94.16% | 89.39% | 83.76% |
| Squares parent | .21733 | 91.09% | 92.36% | 93.27% | 87.84% | 82.13% |
| Squares uniform | .20609 | 91.66% | 92.96% | 93.92% | 88.34% | 81.98% |
| Squares late | .21488 | 91.32% | 91.87% | 93.45% | 88.99% | 82.95% |

Uniform lines and squares both achieved their best overall CE and accuracy at the endpoint. Late lines peaked on overall CE at step 1,191,513 (.20194, 91.95%); late squares had its best overall CE at the endpoint. Uniform lines CE at the six pass boundaries: .21197, .20759, .20255, .19916, .19651, .19510. Late lines: .21635, .21395, .21122, .20595, .20331, .20340. Initial rewarming coincided with worse overall agreement, followed by recovery and diminishing improvements. Metrics alone do not establish autonomous performance.

## Additional expert games

`tuple29/evaluate29.py` matched all four logged overall correct counts on CPU FP32 (CE discrepancy below 3e−7). Reused Tuple28's sample of 256 decisions per game on 116 games outside the training monitors (29,696 rows), plus all 16,286 max-16384 decisions from the six qualifying games among those 116. Equal weight per game in both panels. These panels overlap; neither measures autonomous gameplay.

| Model | Overall accuracy | Overall CE | 16384 accuracy | 16384 CE |
|---|---:|---:|---:|---:|
| Uniform lines | 92.295% | .19334 | 79.390% | .46630 |
| Late lines | 92.097% | .19797 | 80.134% | .45642 |
| Uniform squares | 92.117% | .19997 | 78.802% | .47883 |
| Late squares | 91.679% | .20784 | 79.093% | .47832 |

Late minus uniform accuracy in percentage points, paired game bootstrap (seed 29030, 20,000 resamples, 95% percentile): lines −.199 [−.370, −.030] overall and +.744 [+.407, +1.131] at 16384; squares −.438 [−.620, −.263] and +.291 [+.089, +.493]. Late lines won all six stage comparisons; late squares won four, tied one, lost one. Stage intervals are exploratory with only six games. Compared with the corresponding Tuple28 parents, overall accuracy rose by .478/.279 points (uniform/late lines) and .640/.202 (uniform/late squares). `heldout.npz` SHA-256 `35dd8e6911f7279ab8ab38d9b752ac0de8211e01ab1a20641ca14b8cf3c46e78`.

## Matched complete games

`tuple29/games29.py`: CPU PyTorch FP32 native greedy, no search, two initial tiles, identical turn-indexed spawn draws on [Tuple28's 32 seeds](tuple28-v1.md#fresh-greedy-games) (28073000–28073031). The four new endpoints completed 128 games and 592,657 moves. Independent tile-value replay verified moves, rewards and terminal boards, including replay of both archived parent panels. Reused seeds; exploratory paired percentile intervals (20,000 resamples, seed 29031), no multiplicity adjustment or retraining uncertainty.

| Model | Mean | Median | ≥8192 | ≥16384 | Change vs parent [95%] |
|---|---:|---:|---:|---:|---:|
| Uniform lines | 95,941 | 80,094 | 13/32 | 1/32 | −24,988 [−51,984, +747] |
| Late lines | 127,298 | 134,416 | 20/32 | 1/32 | +6,369 [−19,973, +31,158] |
| Uniform squares | 103,528 | 82,854 | 13/32 | 0/32 | +3,974 [−19,775, +27,763] |
| Late squares | 102,245 | 81,010 | 13/32 | 0/32 | +2,691 [−23,238, +29,400] |

Late minus uniform: lines +31,358 [+5,924, +58,209], 23 wins / 9 losses; squares −1,283 [−18,331, +16,118], 16/16. Late lines minus late squares +25,053 [+2,888, +47,096], 19/13. Overall imitation leader uniform lines had the lowest mean score. Late lines led this panel but did not establish improvement over the Tuple28 lines parent (15 wins, one tie, 16 losses). Attainment is too sparse to infer a 16384 benefit.

Local `tuple29/games/` trace SHA-256:

- `late/games-lines.npz` `4bfbea323899b45940057cc717d5bb5d188522303bf2f16cbedb5cdb0a2efef1`
- `late/games-squares.npz` `36c9e955d24889d41df9f6bff8d12f571118a7ab675d9f6117e671fb8b6a1340`
- `uniform/games-lines.npz` `3bc85a79ba4a689812455165ff5d4439467c58ab3a2c9f3d9501ea65fb452a35`
- `uniform/games-squares.npz` `b86efa62c31af006198dd87c5ae64753cf2c4fcd17aede60db72cea00bca9ca7`
