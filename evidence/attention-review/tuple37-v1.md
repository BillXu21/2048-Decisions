# Tuple37 V1 — late sampling continuations

Both private Kaggle notebooks completed. [Late](https://www.kaggle.com/code/billll/2048-tuple37-late/versions/1) finished in approximately 31,828 s; [Variants](https://www.kaggle.com/code/billll/2048-tuple37-variants/versions/1) in 28,886 s. Three Lines workers completed seven passes. Squares saved a partial checkpoint at the configured training deadline and exited with status 1 (`time-limited: partial checkpoints only`). No reruns. Local outputs under `tuple37/output/{notebook}/tuple37/{notebook}/`.

## Last saved validation

Reference: 40,000 monitored decisions. Extended 16384: 10,859 decisions from just five games. Accuracy is agreement with expert actions. Neither table identifies the best gameplay policy. Rows use last saves, not validation-selected minima.

| Worker | Lifetime Adam step | Correct | Cross-entropy | Extended correct | Extended CE |
|---|---:|---:|---:|---:|---:|
| Tuple29 Late Lines parent | 1214876 | 36765 | .203404 | 9096 | .377081 |
| Late Lines | 1869040 | 36858 | .200333 | 9143 | .379324 |
| Constrained Lines | 1869040 | 36831 | .200514 | 9153 | .381236 |
| Aggressive Lines | 1869040 | 36691 | .211460 | 9162 | .396421 |
| Tuple29 Late Squares parent | 1214876 | 36529 | .214882 | 9008 | .408213 |
| Late Squares (partial) | 1858990 | 36609 | .210956 | 8992 | .413032 |

Late Lines led final reference accuracy by 27 decisions over Constrained. Aggressive gained 19 extended hits over Late Lines but lost 167 reference hits. Every Lines arm's extended CE worsened from initialization. The lowest monitored reference CE was .199672 at Late Lines step 1,775,588, an intermediate candidate subject to selection bias.

Each full worker added 334,931,800 decisions for 956,948,000 lifetime. Squares added 329,786,224, stopping 10,050 updates (5,145,576 examples) short. Its last shared quarter-pass checkpoint with the other arms is 1,845,677. For an exact restart the next index in zero-based epoch 6 is 42,701,824.

## Recovery

`tuple37/audit37.py` passed. All 124 receipt-listed files matched their SHA-256 hashes. All 112 saved models and Adam states loaded with finite tensors, matching identities, shapes, step counts and learning rates. All 21 distinct epoch order hashes matched regeneration, including the intended order for Squares' partial final pass. CPU validation of each last save reproduced all eight correct counts exactly and cross-entropies within 0.000001. Squares remains short of the training target; no gameplay comparison was run in this audit.

Both receipts matched Kaggle stdout. SHA-256: Late `3add4eaf4e2c43b6b13db5b2559f547d360e91197a6417acfe28df222f033a94`, Variants `4be45cbbc18766cd54771ef225246aca1717d682cbebabcf38eea0e8b070a652`. All four last-save digests matched their receipts and metrics:

| Worker | SHA-256 |
|---|---|
| Lines | `f50206f111b4a6003bd9293b994b858181548d696ecbbfc7b385e06e49d86393` |
| Squares | `6d311fd100b8e314bcb3757c8a32cff470198e7f9737abd9910e0e057274fc4a` |
| Aggressive | `1a606648e48288e03a12b59ad2f386ed85f93423293d7fbba5827a58d10503b5` |
| Constrained | `8b18cad0e60757d0fb8f391add52291a9905ba64a7180dcfbe5e256c534bafa8` |

## Matched greedy gameplay

Local `tuple37/play37.py`: native FP32 JAX CUDA greedy from two tiles, common turn-indexed NumPy draws, no search or death check. On 512 expert boards per model, PyTorch and JAX agreed on every candidate afterstate, merge reward, legal mask and greedy action (max logit error .00181 or less). Every game passed independent tile-value replay to game over. Peak GPU 79°C. Squares uses its last partial save. Best CE is Late Lines step 1,775,588 (`60ae565ad54514464c1a49fe0765bde61af5de11258b31764dbef0fa38b4cad3`).

Screen seeds 37045000–37045255. The top three Tuple37 means advanced with the Tuple29 parent to fresh seeds 37046000–37046511. Milestones count games reaching at least that tile. No 32768 games.

| Screen (256 each) | Mean | Median | 8192 | 16384 |
|---|---:|---:|---:|---:|
| Tuple29 Late Lines | 110669 | 115266 | 137 | 3 |
| Late Lines best CE | 112894 | 122996 | 138 | 3 |
| Late Lines final | 116788 | 124172 | 140 | 6 |
| Aggressive Lines | 110723 | 115090 | 134 | 4 |
| Constrained Lines | 118659 | 132664 | 155 | 3 |
| Late Squares | 116573 | 130212 | 146 | 3 |

| Fresh (512 each) | Mean | Median | Peak | 8192 | 16384 |
|---|---:|---:|---:|---:|---:|
| Tuple29 Late Lines | 112192 | 114182 | 319260 | 271 | 8 |
| Late Lines final | 116200 | 128964 | 294104 | 294 | 5 |
| Constrained Lines | 111035 | 114276 | 322896 | 269 | 9 |
| Late Squares | 111648 | 120222 | 290252 | 283 | 5 |

Late Lines final minus parent +4,008 [−2,368,+10,492], vs Constrained +5,165 [−1,179,+11,537], vs Squares +4,552 [−1,573,+10,597]. Pointwise paired percentile intervals, 20,000 resamples, seed 370045. Prefer Late Lines final for a hybrid initialization screen on mean, median and 8192 frequency; no resolved score advantage. The [original continued BC initialization](tpu-16.md#frozen-endpoint-evaluation) scored 68,706 on different seeds.

Trace SHA-256 in table order then ascending seed: screen `11bfd5b754990b8e323c871f924a6f9f1cfd5217dd2423220de69d60a3e8b907` (7,518,833 moves); fresh `d91f3f9cdfb2f99c9654c9958f81192960490d34b98379c649564755cf09d515` (9,893,647 moves).
