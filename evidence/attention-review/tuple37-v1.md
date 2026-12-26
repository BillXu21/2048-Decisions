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
