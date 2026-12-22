# Tuple28 V1 — native line vs line + square imitation

[Private run 154014245](https://www.kaggle.com/code/billll/2048-tuple28-overnight/versions/1), 2026-12-22. Both T4 workers completed in about 9h05m wall time. Submitted notebook SHA-256 `11363db6a315b2f7efd47f6fc8b46e40254d24ca63a9fd05c39a62b1150d31ea`; output receipt `d76a4c6e495aa7447f67a9b30a82cf3919fb67730d81cd5659232ef45490159c`.

Fresh native PPO actor ports, shared initialization and row order (seed 260026). Lines: shared base-18 four-cell row/column lookup (8 channels), 1,881,217 parameters. Squares: same plus nine overlapping native 2×2 lookups projected into their corners, 2,726,145 parameters. Seven shuffled passes of 47,847,400 eligible Yeth decisions each, B512 Adam, mixed FP16 with FP32 weights, warmup then cosine decay, 334,931,800 exposures and 654,164 updates per arm. One training seed; [Tuple26](tuple26-v1.md) supplies no long-run plain control.

## Expert agreement

Logged metrics on 40,000 validation rows (64 games):

| Exposure | Lines CE | Squares CE | Lines accuracy | Squares accuracy |
|---|---:|---:|---:|---:|
| ~1M | .62765 | .61006 | 71.56% | 72.24% |
| ~4M | .53369 | .52015 | 76.03% | 76.93% |
| 8M | .45999 | .46541 | 79.83% | 79.52% |
| Epoch 1 | .31225 | .32024 | 86.85% | 86.34% |
| Epoch 2 | .27339 | .28043 | 88.54% | 88.29% |
| Epoch 3 | .25137 | .25753 | 89.55% | 89.24% |
| Epoch 4 | .23462 | .24268 | 90.37% | 89.94% |
| Epoch 5 | .21927 | .22799 | 91.04% | 90.64% |
| Epoch 6 | .21225 | .21954 | 91.43% | 90.97% |
| Epoch 7 | .20807 | .21733 | 91.67% | 91.09% |

Squares led initially; lines had lower CE at every measurement from 8M onward. Lines peaked at step 630801 (.207765, 91.6775%), four more correct than the endpoint; squares peaked at the endpoint. No sustained reversal indicating overfitting. At the 16384 stage each endpoint got 529/642 correct, too few games to infer late-game equivalence.

Removing all lookups at inference raised endpoint CE to .68639 / .81085 and changed 11,963 / 14,669 choices. Removing just squares raised squares CE to .51313: the model uses them, but training with them did not improve final imitation.

SHA-256: lines best `519d8e61937f8ddbd9d76f12b47a7aa0319cce24c3ef1e895abaec6c218384cc`, lines final `c661ef2137f99268d7349449f9a74a98bb23378010ea033008b6db428a79250c`, squares best/final `62fd9eb151f9b26e3714d72c06cde8674e5f1e96d590fb0bfe99231b347fbd96`.

## Recovery and additional validation

Local `tuple28/recover.py --compact-download` verified 68 receipt hashes, both worker exits, all 62 checkpoint identities, finite model and Adam tensors, optimizer counts, best records and seven reconstructed shuffle hashes. After a disk-full interruption, checked intermediate downloads were released; best and final states retained locally, complete archive on Kaggle. Effective training rates 11,086 vs 10,404 decisions/s. FP32 CPU replay matched both endpoint CEs within 1e−7; lines had one fewer correct prediction, squares one extra ablation flip compared with GPU.

On all 116 other non-reserved validation games, sample 256 expert decisions per game without replacement (NumPy seed 280028). Matched endpoints: lines .203910 CE / 91.817% correct vs squares .210686 / 91.477%. Lines minus squares: −.006776 CE [−.012429, −.001180], +.340 percentage points [+.064, +.626]. Percentile 95% intervals from 20,000 paired game resamples (seed 280029); these quantify game sampling, not retraining variability. `other116.npz` SHA-256 `e17ec38b42bfd2f946840032789af69528a5636feeb936c3559fd6067acf3fb1`. These are expert decisions, not autonomous scores.

## Fresh greedy games

`tuple28/gameplay.py`: matched final checkpoints, CPU FP32, no search, two initial spawns, NumPy seeds 28073000–28073031, paired uniform empty-cell and 90:10 tile draws by turn. Independent tile-value replay checked every move, reward, final board and terminal status for all 64 games.

| Arm | Mean | Median | >=8192 | >=16384 |
|---|---:|---:|---:|---:|
| Lines | 120,928.75 | 118,024 | 19/32 | 1/32 |
| Lines + squares | 99,554.50 | 82,934 | 15/32 | 1/32 |

Lines won 21/32 pairs with no ties. Mean difference +21,374.25, paired percentile 95% interval [−1,040, +44,066] (20,000 bootstrap samples, seed 28073). Promising direction, unresolved mean advantage. Neither PPO nor the expert played these seeds.

Trace SHA-256: `games-lines.npz` `d10f239c98fc873c824cf451ca9c165fba50b584bd74194368d6449fe00d50cf`; `games-squares.npz` `d2f5fa5ee7c9c2d3a00f327ea1b77448f1279ff3b7f1800d60d57009db55a55d`.
