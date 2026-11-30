# Packet V.3 — expert Monte Carlo afterstate values

**Disposition:** Do not use an expert MC value as the greedy policy or the default initialization for own-policy learning. The trainable readout modestly improved expert-return prediction, but all four value-greedy policies lost heavily to the unchanged 396k BC actor. Expert value pretraining did not improve the matched own-policy fit in a practically meaningful way.

## Data and controls

- From the [audited Yeth corpus](packet-v1.md), sample **512 fit / 80 dev / 160 audit games** before fitting. Fit uses publisher train; dev and audit use disjoint publisher-validation games outside the original 5B validation ledger, including exclusion of all eight F.1 expert transfer games. Counts: **40,870 / 6,385 / 12,769** afterstates. Use one randomized decision per each of 64 game-progress bins plus the last 16 moves, deduplicated; aggregate equal by game. This intentionally overrepresents near-terminal decisions and is not occupancy weighting.
- Stage checked moves, adjacent spawns, terminal compatibility and both pinned raw file hashes. Labels are final score minus cumulative reward **including** the current merge. The generator checkpoint and final post-spawn boards are not retained. Raw receipts stay local. Dataset credit: Yeth, [pinned revision](https://huggingface.co/datasets/yethdev/2048-gameplay-dataset/tree/6361134aa2ee0fb1f9097a45775878734e21fa62).
- Compare max-tile phase means, handcrafted board-feature ridge, ridge plus a new scalar head on frozen attention features, and the same scalar model with an independent trainable copy of the trunk. Use a deterministic D4 canonical board, no instantaneous reward in `U`, and no BC logits as values. The model is constrained to zero when every spawn terminates; a realized last move with a possible surviving spawn is not hard-zeroed.
- This is a bounded data-diversity screen, not a full-corpus fit. Warmed CPU features ran at **10,331 rows/s**; the trainable expert arm took 11–16 s/epoch at this sample size. Both attention arms used four epochs, 1,280 updates and dev RMSE selection (frozen epoch 4, trainable epoch 3). The sealed CPU fit took 160.2 s including the archived-root and initialization comparisons. The first native-WSL file-scan attempt timed out without producing fit data; staging on Windows recovered the same plan without GPU use or a data-budget change.

## Expert return calibration

Points in thousands; bias is prediction minus observed return. Phase here means elapsed thirds of the **expert** game, not the V.2 fixed move-index bins. Progress is an analysis label, not a model input.

| Expert model | MAE | RMSE | Overall bias | Early / middle / late bias | Last draw / 1–7 moves left bias |
|---|---:|---:|---:|---:|---:|
| Phase mean | 35.68 | 43.04 | −0.48 | −18.27 / −28.92 / +26.05 | +29.85 / +39.44 |
| Ridge | 26.12 | 35.38 | +0.24 | −13.48 / −9.28 / +13.58 | +6.67 / +10.81 |
| Frozen attention | 25.73 | 35.65 | −5.81 | −19.85 / −15.38 / +7.74 | +3.53 / +5.99 |
| Trainable attention | **24.51** | **34.61** | −0.32 | −12.61 / −6.47 / +10.26 | +3.17 / +5.49 |

All models scored exactly zero on **39** guaranteed-terminal audit afterstates. Of the 160 actual last draws, 121 could have survived another spawn; for those, trainable attention predicted +4.19k on average versus the realized zero. Its predictions maxed out at **152.0k** against observed **287.7k**; predicted/observed p99 was **136.9k/198.3k**. The 90–140k prediction bin averaged **116.0k predicted vs 128.1k observed**. Overall mean calibration hides large phase bias and a compressed tail.

## Counterfactual transfer and gameplay

Archived F.1 fixed eight-pair terminal draws were independent of V.3 fitting. They measure the **frozen greedy actor's** continuation, even on expert source boards; they are not expert counterfactual truth. Mean reference gap SE was 8.0k on the 28 greedy-game roots and 3.8k on the eight expert transfer roots.

| Value estimate | Greedy roots: gap RMSE / sign / top | Expert roots: gap RMSE / sign / top |
|---|---:|---:|
| Expert phase mean | 12.48k / .565 / .250 | 9.09k / .521 / .500 |
| Expert ridge | 11.21k / .649 / .429 | 7.82k / .771 / .500 |
| Expert frozen attention | 11.42k / .592 / .393 | 9.41k / .729 / .375 |
| Expert trainable attention | 15.62k / .622 / .321 | 15.11k / .708 / .500 |

Trainable expert attention had the lowest expert-return RMSE but the largest gap RMSE on both mismatched panels. That does not prove bad action rankings under the unobserved expert continuation. Direct gameplay, however, tested `argmax(r+U)` on **128 paired development seeds** without selection on those seeds. The CPU value policies used the same simulator and seed scheme as the archived V.2 TF32 BC baseline; CPU replay reproduced 512 archived CUDA spawn transitions and rewards. This is a score comparison, not a timing or cross-backend actor-parity claim.

| Greedy decision rule | Mean score | Paired gain vs BC [95% game bootstrap] | Reached 1024 |
|---|---:|---:|---:|
| Unchanged BC actor | **31,776** | 0 | 85.9% |
| Expert phase mean | 2,939 | −28,837 [−32,803, −25,080] | 0% |
| Expert ridge | 4,258 | −27,518 [−31,483, −23,733] | 3.1% |
| Expert frozen attention | 2,705 | −29,071 [−33,042, −25,306] | 0% |
| Expert trainable attention | 2,038 | −29,738 [−33,708, −25,998] | 0% |

## Controlled expert initialization test

Train two separate own-policy value models on the same **10,835 F.1 afterstate observations** (48 fit games; branches from 21 of them), with identical own-policy ridge anchors, fresh zero scalar heads, shared sample order, four epochs and fresh optimizer state. The only initialization difference is the copied trunk: original BC versus expert value-trained. Keep the 16-game dev and 64-game source audit separate. Both picked epoch 1. No pooled expert/greedy targets and no actor changes.

| Own-policy trunk initialization | Dev return RMSE | Source audit RMSE | Greedy-root gap RMSE / sign / top | One-intervention gain vs incumbent |
|---|---:|---:|---:|---:|
| BC | 15,722 | 13,981 | 11.08k / .658 / .464 | +1,743 [+139, +3,524] |
| Expert value | 15,738 | 13,976 | 11.58k / .646 / .464 | +580 [−1,141, +2,355] |

The near-identical return RMSE and worse expert-init action-gap point estimates do not support a transfer advantage. These are one-seed exploratory fits on a reused archived panel; the gain intervals resample games and are conditional on the terminal draws. No paired superiority claim between the two initializations, fresh gameplay test of the own-policy fits, or multiple-comparison claim follows.

**Recommendation:** Retain the original BC representation as the default initializer for future value fitting. If a follow-up is authorized, collect more independent games under the exact target continuation and test separate state-return and within-root gap supervision against the cheap ridge control. Keep terminal scoring independent and test recurring decisions in fresh paired games before any deployment. Do not scale this expert target, make it the greedy scorer, or proceed to bootstrapped TD, PPO, or tree search.

**Verification:** CPU-only expert fit and gameplay; **zero guarded GPU-seconds for V.3**, no policy checkpoint writes, no historical final seeds. The actor hash remained `10223ac64d280b766cc7b86eb8aedd12eb1af63669c8f9302cb3d6956cf8d14b`. `audit_rollout_v3.py` checked game splits, provenance, finite value-only weights and independently recomputed paired means and intervals from the sealed local rows. Local artifacts: `jax_experiments/attention_pair_active/runs/v3-expert-{staged,offline}/` and `runs/v3-cpu-paired/`. Fit result SHA-256 `e7b4b5bc70ca22ddf3f87a6dc3c6b3ea09cb31393b84b6cb446cd1e80d43a9dd`; paired result SHA-256 `3c9fbadb55fa79d8a0932ddca0d157324e1cf06ca4166430351128639629106b`.
