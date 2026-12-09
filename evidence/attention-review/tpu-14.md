# TPU.14 — Full-D4 FP32 production PPO

**Submission status (2026-12-08 21:52 UTC): accepted, queued.** One private v5e-8 notebook (`billll/2048-tpu14-full-d4-ppo/1`) was submitted with a 14,400-second server limit. The pre-push meter showed **18.57 TPU hours remaining**; this is not TPU.14 consumption. No second submission is authorized.

- Inherited the **TPU.13 engineering-qualified**, full-D4 highest-precision FP32 execution on the final original KBC.8 actor (52,677,632 exposures, 47,847,400 unique examples, historical CE 0.31362). The pinned geometry is eight chips, 4 lanes/chip, h128, 32 physical/effective rows/chip, 4,096 rollout rows, global effective batch 256, and up to 16 optimizer steps per one-epoch chunk. No native, BF16, architecture, geometry, or search experiments.
- Run `.30/.35/.40/.45` on the same 64 complete development games as TPU.13; choose the highest candidate meeting both prior retention/exploration heuristics, or `.25` if none qualifies. The latter is an admitted **selection**, not an abort or a waiver of numerical checks.
- Warm the unchanged full-D4 critic from 64 complete selected-policy trajectories and check it on separate full-return games. Use three disposable LR seeds starting at `2e-6`. Require calibrated distributed consistency and a fresh-process exact replay from nonzero Adam before training, then load the frozen actor with fresh PPO Adam. The TPU.3 learning recipe and production reference are unchanged.
- Target three hours of training, with TPU.13's milestones and periodic sealed recovery. Reserve a locked 512-game greedy/`.5` sampled panel, plus paired development comparisons against KBC.8 and TPU.3. Both frozen actors are evaluated full D4 with the same FP32 path; no alternate training arm is run. Export checkpoints, counters and paired results; leave incomplete evidence explicitly marked.

Local admission reverified all **34 TPU.13 files** and its hardware replay, tested the preferred-temperature and `.25` fallback decisions, verified the notebook structure and exact bundled runtime imports, and confirmed sealed partial-output tampering is rejected. The TPU.14 source ZIP SHA-256 is `b522a2998a3b2ca5c56762c0e63e007e90cd2513be04e25ab262aa861682f5ba` (79 members excluding manifest); notebook SHA-256 `55e766babbb99193952a8874e18c1d8034991ff703cc6813d9aa30eeaab63418`.

**Pending:** TPU.14 allocation, selected temperature/critic/LR, calibrated exact recovery, production transitions, evaluation, artifact verification, and observed TPU consumption. No TPU.14 result is inferred from TPU.13.

## 2026-12-09 — production complete and independently verified

The sole Kaggle v5e-8 version finished. The local verifier checked **169 exported files**, including the exact submitted manifest, the KBC.8 origin, the calibrated replay, all reached milestone/recovery seals, the endpoint lock, and paired score intervals. Notebook wall time was **11,699 s (3 h 15 min)** against the four-hour cap. Kaggle's account meter advanced **3.25 TPU h** (1.43 to 4.68 h used; 15.32 h remaining). No resubmission or alternate arm ran.

### Calibration, recovery, and training

| Development temperature | Greedy score retained | Non-greedy moves | Both heuristics |
| ---: | ---: | ---: | :---: |
| .30 | 94.28% | 4.14% | No |
| .35 | 101.84% | 4.80% | No |
| .40 | 92.86% | 5.62% | Yes |
| **.45** | **89.46%** | **6.16%** | **Yes; selected** |

- The critic warmfit used 64 complete selected-policy games (190,189 transitions), chose epoch 5 of 8, and improved independent full-return RMSE **4.744 → 4.681**. Explained variance remained near zero: the warmup gate passed, but this is not evidence of a well-calibrated full-return critic.
- The selected actor LR was **1e-6**, the best safe candidate below the desired calibration band (median KL `2.87e-4`). The eight-chip audit passed replica agreement, distributed reduction and clipping, forced one-step KL stopping, and rollout/learner consistency (measured KL and maximum probability error both zero at the anchor). Fresh-process recovery matched **197/197 leaves byte-for-byte**, starting from nonzero Adam count **16**.
- Starting from final KBC.8 weights with fresh PPO Adam, production ran the full **3 hours**, recording **162,209,792 transitions**, **39,602 chunks**, and **633,632 optimizer steps**. Throughput was **15,749 synchronized / 15,019 training-wall transitions/s**. All chunks completed the full epoch; none hit the KL stop. Mean learner KL was `9.85e-6`; mean actor/critic gradient clipping fractions were **99.9998% / 75.10%**, distinct from the PPO ratio clip fraction of `6.35e-7`. Late critic clipping rose to **98.22%** in the final 256 chunks. No claim is made that this critic or the learning rate is optimal.
- Verified **44** sealed production boundaries and **every reached milestone through 150M**, plus periodic recovery and the locked endpoint at 162.21M. The 200M milestone was not reached within the training window. Final checkpoint `chunk-0039602`, actor SHA-256 `bdf43dee88bc401f4202528e32b82853afff0f2e3275e12764db1b97faad6213`.

### Locked endpoint evaluation

Both panels completed: 64 paired development games and **512 fresh paired games per actor/mode**, using full D4 FP32 for all actors, including the frozen historical TPU.3 weights. The fresh panel contains **11,478,373 game moves** and took **402 s** including worker overhead. Sampled evaluation used the prespecified `.50`, distinct from training `.45`.

| Fresh mean score | TPU.14 final | Frozen KBC.8 | Frozen TPU.3 |
| --- | ---: | ---: | ---: |
| Greedy | **114,624** | 76,219 | 87,304 |
| Sampled, .50 | **87,976** | 67,160 | 71,802 |

| TPU.14 minus reference, fresh paired score | Greedy (95% CI) | Sampled .50 (95% CI) |
| --- | ---: | ---: |
| KBC.8 | **+38,404** [+32,777, +43,993] | **+20,816** [+15,806, +25,846] |
| TPU.3 | **+27,320** [+21,581, +33,034] | **+16,174** [+11,071, +21,324] |

On the fresh greedy panel, the final policy reached **8192 in 286/512** games (KBC.8 120, TPU.3 166) and **16384 in 9/512** (both references 1). Median greedy game lengths were **5,126 / 3,385 / 3,737** moves, respectively. Mean per-game modal corner share for TPU.14 was **3.42 percentage points lower than KBC.8** in greedy play (95% CI −5.91 to −0.87); the sampled difference was unresolved. Length, corner and tile contrasts are descriptive, not causal explanations.

On development seeds, TPU.14 averaged **114,672 greedy / 91,917 sampled** versus KBC.8 **79,594 / 62,945** and TPU.3 **101,838 / 74,558**. Only the greedy development contrast versus TPU.3 had a paired interval spanning zero; all four fresh primary contrasts were positive. The TPU.3 comparison is against its frozen checkpoint, **not** a matched learning control: the origin, training budget, and execution precision differed. The historical TPU.3 production reference remains unchanged.
