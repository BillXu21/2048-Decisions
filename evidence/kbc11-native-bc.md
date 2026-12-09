# KBC.11 — native-view behavioral cloning from KBC.8

[Private dual-T4 Kaggle v1](https://www.kaggle.com/code/billll/2048-kbc11-native-orientation-bc/versions/1)
completed **47,847,400 unique eligible decisions in 47,847,400 exposures**
(186,904 updates, last update padded with 232 actual examples).
The sealed original KBC.8 actor initialized fresh Adam; its weights and
checkpoints were preserved. These examples were not novel to the parent.
Only native view 0, fixed U/D/L/R legal slots, and hard expert action CE
entered the gradient. No augmentation, D4 training average, teacher
inference, distillation, or PPO ran.

## Qualification, schedule, and throughput

- The native scorer matched the same-shape identity oracle bitwise.
  Comparing the identity slice of a separately batched eight-view oracle
  gave a max difference of `1.81e-5`. The shared scalar head bias's
  analytical-null derivative was zeroed as in KBC.9L. Across the
  five-update T4 fixture the largest direct-vs-distributed parameter
  gap was `3.05e-6`; exact fresh-process recovery passed.
- Native FP32, physical batch 128 per GPU, effective global batch 256
  with no accumulation: same-session strong scaling was **3,739 →
  6,431 decisions/s (1.72×)** versus one T4 at global 256; weak scaling was
  **3,530 → 6,431 (1.82×)** at local 128. All 12 timed numerical controls
  passed. Local 256 per GPU was faster at **6,828/s** (global 512), but was
  not selected: it changes the step cadence and did not get its own
  fresh-process replay.
- Calibration used 64 disposable updates per candidate. Native calibration
  CE was **1.04836 / 0.80487 / 0.72304 / 0.72607** at LR
  `1e-5 / 3e-5 / 1e-4 / 3e-4`. The run selected `1e-4` and had no plateau
  reduction. No disposable optimizer state was carried forward.
- Median training-only throughput was **5,997 decisions/s**. Training
  blocks took **2.21 h** in a **6.77 h** production interval including
  milestone evaluation and checkpoints. The notebook reached export
  conversion at about **8.45 h**. Reported cumulative allocator
  high-water marks through training were **1.34/0.70 GB** for GPU 0/1,
  including earlier probes, not isolated model memory measurements.

## Validation and gameplay

On the fixed 40k historical validation set, native CE fell **2.49273 →
0.45040** and native action accuracy rose **58.90% → 80.43%**. Full-D4 CE
rose **0.31362 → 0.39408** and accuracy fell **86.98% → 83.55%**. Agreement
between the two argmax policies increased **60.60% → 89.00%**. The
14,848-row broader holdout had the same tradeoff: native CE
**2.47213 → 0.45441**, and full-D4 CE **0.31140 → 0.39722**.

| Cumulative exposure | Historical native CE | Historical full-D4 CE | Native dev greedy | Full-D4 dev greedy |
|---:|---:|---:|---:|---:|
| 0 | 2.49273 | 0.31362 | 2,776 | 78,389 |
| 249,856 | 0.64107 | 0.55635 | 13,963 | 30,599 |
| 499,968 | 0.62160 | 0.53462 | 16,781 | 30,919 |
| 999,936 | 0.60020 | 0.53101 | 17,105 | 27,668 |
| 1,999,872 | 0.57743 | 0.51465 | 20,929 | 33,363 |
| 4,000,000 | 0.55164 | 0.48448 | 27,209 | 44,042 |
| 8,000,000 | 0.52344 | 0.46223 | 30,213 | 52,305 |
| 12,000,000 | 0.50617 | 0.44836 | 32,123 | 48,247 |
| 16,000,000 | 0.49548 | 0.43544 | 41,534 | 55,672 |
| 20,000,000 | 0.48702 | 0.43305 | 38,732 | 56,406 |
| 24,000,000 | 0.47925 | 0.42300 | 41,002 | 59,300 |
| 28,000,000 | 0.47188 | 0.41384 | 46,720 | 66,285 |
| 32,000,000 | 0.46750 | 0.41279 | 46,200 | 60,026 |
| 36,000,000 | 0.46020 | 0.40703 | 46,030 | 62,728 |
| 40,000,000 | 0.46021 | 0.40400 | 47,231 | 67,353 |
| 44,000,000 | 0.45284 | 0.39628 | 51,767 | 64,487 |
| 47,847,400 | 0.45040 | 0.39408 | 50,962 | 68,459 |

The frozen full-D4 origin replayed every recorded KBC.8 development
score, length, and max tile exactly on seeds `6110000–6110127`.
The independent fresh endpoint panel `1862411000–1862411255` was locked
before training and was not used to pick hyperparameters or checkpoints:

| Inference policy | Frozen origin | Adapted final | Paired change (95% interval) |
|---|---:|---:|---:|
| Native | 2,874 | 49,667 | **+46,793** [+43,152, +50,602] |
| Full D4 | 80,651 | 69,360 | **−11,290** [−18,616, −4,065] |

Native still trailed adapted full D4 by **19,693** points on those same
seeds (paired interval **−25,753 to −13,870**). Intervals are pointwise
percentile bootstraps of 10,000 paired game-seed draws, not replication
over training seeds. On the fresh native panel, games reaching 4,096
increased **0 → 114/256** and games with a terminal maximum in any
corner increased **9.0% → 27.3%**. Final native fractional shares
for TL/TR/BL/BR were **5.1% / 10.2% / 7.2% / 4.7%** of terminal
games' maximum-tile mass. This geometry is descriptive and confounded
by different game lengths and tile distributions; it is not evidence of
a stable strategic corner preference by itself.

## Verification and disposition

Local verification covered all **19** production checkpoint files
(17 actors and two recovery states), six disposable qualification files,
and **38** complete gameplay panels. Fresh-process final actor/state
tensors were bitwise equal, and the local KBC.8 parent still matched its
sealed digest. The private `kbc11/` folder is about **147 MB**. Kaggle
reported **1.17 GPU hours** remaining after the run.

Keep the adapted native actor as a separately labeled candidate. This
campaign demonstrated substantial native adaptation from a weak
native initialization, not an improvement to the full-D4 reference or
a deployment decision. No automatic resubmission.
