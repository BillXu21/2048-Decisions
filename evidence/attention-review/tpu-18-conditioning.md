# TPU.18 V1 — critic conditioning and long-training readiness

2026-12-16 · Read-only analysis of the [verified run and gameplay results](tpu-18-v1.md).
**Start with attention Adam as the long-run reference. Keep MuonW as
the challenger.** Neither a billion transitions nor scaled learning is
qualified. Adam has its own serious risk: very large residuals and nearly
discrete attention. MuonW trades those for concentrated features and
growing backbone sensitivity. Do not pick by final score or weight norm alone.

## Evidence and units

Reverified the 144-file primary inventory against the independent log pin
`ef0c34f492780f4e25c510d8479c7817dc49104c62104479c96d3a65c82b678d`.
Read 42 receipts and all 109,867 chunk summaries. Used CPU JAX, FP32
highest precision, restored states and the archived TPU.17 holdout for
additional forward/derivative probes. No optimizer steps. Checked all 40
attention snapshots against recorded BC RMSE (within 100 score points)
and top-four share (within .002 absolute). G at 50M is the original
matched50-G state, probed on the same rows; 75/100M are V1 receipts.
The optional screen is a separate sibling output outside the primary seal.

Milestones in millions, rounded up to whole chunks. One training seed;
comparisons are descriptive. Fixed panel = 1,024 archived BC boards, action
features and complete returns, first 128 for parameter Jacobians. Critic
units are 12,800 score points. Jacobian = RMS across boards of the L2
norm of the scalar prediction gradient over parameters. Backbone here
means **everything except scalar head**, including hidden and normalization.

## What normalization did and did not solve

For the linear head `w·h + b`, head gradient energy is `||h||² + 1`.
The 192-dimensional non-affine RMS readout held feature RMS within
0.000002 of one, hence head Jacobian ≈√193 = 13.89 throughout. This
**directly prevents the CNN's head-scale amplification**, not growth in
weights or intermediate values. No matched unnormalized attention arm
exists to identify a causal gameplay or backbone effect.

| 50 → 75 → 100M | Total J | Non-head J | Head energy % | J p95 | Parameter-weighted J |
|---|---|---|---|---|---|
|Adam|17.2/14.9/14.6|10.2/5.45/4.61|65/86.6/90.1|22.1/17.2/16.3|2.80/2.00/1.91|
|AdamW|16.8/17.5/16.0|9.49/10.6/8.03|68.2/63.1/74.9|24.3/21.0/20.5|2.46/2.60/2.57|
|Muon|15.2/15.4/16.9|6.29/6.65/9.64|83/81.4/67.5|18.5/19.1/24.3|3.43/4.10/6.35|
|MuonW|15.5/15.8/16.8|6.86/7.54/9.41|80.4/77.2/68.6|20.3/19.8/23.7|3.31/4.28/6.33|
|CNN G|30.1/65.3/146|8.80/9.18/8.93|91.4/98/99.6|–/100/215|–/3.68/4.37|

Parameter-weighted J is RMS `||θ ⊙ ∂V/∂θ||`, not a realized update.
G's head J rose from ~29 to 146 with almost flat non-head sensitivity.
The [TPU.17 comparison](tpu-17-results/critics.md) puts CNN I (actor
Muon, critic Muon at the historical rate) at J 1,368 → 1,868 from 50 to
100M. CNN J (critic AdamW) was 26.4 → 35 but used actor Adam. No
actor-matched CNN W control. Different warm fits, representations and
Muon rates preclude an architecture-only conclusion.

**No comparable explosion relocated to the backbone through 100M.**
There is a smaller optimizer-dependent shift. Non-head J fell 55%/15%
for Adam/AdamW, rose 53%/37% for Muon/MuonW. Both Muon variants nearly
doubled weighted sensitivity. The following decomposition localizes it.

| 50 → 100M J | Both attention blocks | Stem | Positions | Final norm | Hidden |
|---|---:|---:|---:|---:|---:|
|Adam|4.25→2.21|7.63→3.23|5.21→2.30|.69→.71|.36→.32|
|AdamW|4.19→3.03|6.65→5.77|5.25→4.63|.67→.59|.49→.48|
|Muon|4.99→8.33|2.97→3.77|1.87→2.18|.59→1.88|1.39→1.04|
|MuonW|4.88→7.44|3.89→4.68|2.13→2.54|.82→1.16|1.72→1.85|

## Parameter and activation trajectories

Ordered series throughout the next tables: **0, .25, 1, 5, 10, 20, 30,
50, 75, 100M**. A/W/M/MW = Adam/AdamW/Muon/MuonW, not TPU.17 arm IDs.
Grouped L2 includes biases. Blocks numbered from zero.

| Group | A | W | M | MW |
|---|---|---|---|---|
|Total|57.6 58 59 70 90 122 151 193 237 278|57.6 58 59 68 81 104 118 138 147 153|57.6 59 61 76 92 121 148 202 267 325|57.6 58 61 74 88 111 130 156 179 190|
|Stem|11.5 11.8 12 16 20 26 32 41 49 56|11.5 11.8 12 15 19 23 27 32 35 37|11.5 11.7 12 17 22 32 40 57 81 103|11.5 11.7 12 16 20 28 34 45 60 72|
|Positions|1 1.2 1.5 3.1 4.8 6.6 7.9 9.7 12 14|1 1.3 1.6 3.2 4.6 6.4 7.6 9.5 11 12|1 1.3 1.6 3.3 5.2 8.7 12 18 26 33|1 1.3 1.6 3.4 5.2 8.4 11 16 22 27|
|Block 0|38 38 39 45 55 71 85 106 130 151|38 38 39 43 51 63 70 81 87 93|38 38 39 49 60 80 98 136 182 222|38 38 39 47 56 72 85 105 123 132|
|Block 1|38 38 38 41 50 67 83 109 138 163|38 38 38 40 46 58 67 79 87 92|38 38 39 46 54 69 84 110 139 166|38 38 39 45 51 65 76 87 92 93|
|Final norm|11.3 11.3 11.3 10.9 10.5 10 10 9.8 9.6 9.5|11.3 11.3 11.3 11 10.7 10.3 10 9.8 9.7 9.8|11.3 11.3 11.3 11.1 11 11 11 11.8 13.3 14.4|11.3 11.3 11.3 11.2 11.1 11.2 11.2 12.3 14.1 14.6|
|Hidden|14 15 17 29 46 67 86 111 134 158|14 15 18 28 39 53 61 70 73 68|14 16 20 30 37 48 56 80 107 130|14 17 20 30 36 44 51 59 65 62|
|Head|.98 .92 .89 .87 .87 1.03 1.34 1.57 1.69 1.83|.98 .94 .92 .98 1.01 1 .95 1.21 1.32 1.48|.98 .97 .96 1.26 1.77 3 4.12 5.87 7.74 8.58|.98 .96 .93 1.17 1.92 3.24 4.16 6.41 6.15 5.36|

| RMS | A | W | M | MW |
|---|---|---|---|---|
|Stem|.11 .11 .12 .16 .20 .27 .33 .41 .49 .57|.11 .11 .12 .16 .19 .24 .27 .31 .34 .39|.11 .11 .12 .19 .28 .43 .52 .74 .99 1.23|.11 .11 .12 .18 .25 .38 .46 .57 .69 .83|
|Residual 0|.93 3.3 5.5 20 54 131 173 272 428 529|.93 4.1 5.8 27 49 112 131 176 158 179|.93 1.6 3.1 8.7 14 23 30 46 53 60|.93 1.6 2.8 7.3 12 20 23 31 34 31|
|Residual 1|1.43 5.2 8.2 27 62 151 209 342 605 820|1.43 5.5 7.6 30 55 128 152 202 186 242|1.43 3 5.2 13 19 29 37 53 71 73|1.43 3.1 5.1 11 16 26 28 30 44 62|
|Hidden before RMS|2 7 12 33 48 66 75 100 105 116|2 5.5 12 23 46 63 67 53 50 48|2 3.5 5.5 10 16 26 30 40 46 30|2 3.5 6.4 11 17 26 29 26 20 14|
|Scaled QK 0|1.35 1.4 1.9 6.8 12 21 24 34 51 67|1.35 1.7 2.2 7.3 13 21 24 30 31 32|1.35 1.1 1.3 2 3.1 5.1 6.7 7.9 12 17|1.35 1.1 1.4 2.1 3.1 4.5 5 6.3 8 11|
|Scaled QK 1|1.36 2.6 9.2 39 73 110 129 227 312 220|1.36 5.2 11 26 75 79 104 173 207 185|1.36 1.3 2.5 7.4 7.2 11 14 30 31 50|1.36 1.4 2.1 4.3 6 12 12 12 22 19|

Recomputed `QKᵀ/√32` before softmax. At 100M, subtracting each query's
mean across keys gives RMS pairs **61.6/189, 28.9/84.5, 13.0/15.0,
7.1/12.7**. Mean maximum softmax probabilities are .98/.95, .96/.77,
.92/.83, .85/.78. Large Adam logits are not just a common offset.
Concentration can reflect useful routing; no causal evidence of impairment.

50→100M total norm growth **+44%, +11%, +61%, +22%**. Matched decay
`3e−6 × old kernel` per update reduced endpoint norms by 45% vs Adam
and 42% vs Muon. Growth per 25M slowed from +9.7 to +5.1 for AdamW
and +22.7 to +11.0 for MuonW. But final residual RMS still rose **140%,
20%, 37%, 108%** respectively. MuonW nearly held block 0 flat while
block 1 more than doubled. Positions are exempt from decay; MW positions
grew 16→27 and stem 45→72. W contains scale, not all activation paths.

## Sensitivity and spectral concentration

| Metric | A | W | M | MW |
|---|---|---|---|---|
|Total J|41.6 16.4 16.4 14.6 14.4 14.6 15 17.2 14.9 14.6|41.6 18.4 16.5 14.8 14.6 14.7 15.8 16.8 17.5 16|41.6 22.9 16.5 15 15.5 14.9 15.1 15.2 15.4 16.9|41.6 20.2 16.2 15.4 16 14.6 14.8 15.5 15.8 16.8|
|Head energy %|11 72 72 90 94 91 86 65 87 90|11 57 71 88 91 89 77 68 63 75|11 37 71 86 81 87 85 83 81 68|11 47 74 82 76 91 88 80 77 69|
|Top four features %|19 23 19 21 18 16 18 20 28 39|19 21 23 22 17 19 21 41 50 62|19 17 19 29 36 50 53 53 60 51|19 19 19 25 46 62 63 79 68 93|
|Hidden kernel top %|2 5 13 29 38 37 39 38 38 34|2 5 12 31 37 39 39 34 27 26|2 2 3 4 6 8 9 13 16 18|2 2 3 4 6 9 13 20 30 25|
|Worst block kernel top %|3 4 6 21 29 33 34 39 40 36|3 4 6 20 27 34 38 41 43 41|3 3 3 4 5 6 7 8 11 11|3 3 3 4 4 6 7 8 9 12|

Kernel top = `σ₁²/Σσ²`; maximum over eight block matrices excludes
positions and scalar head. At 100M it is the first block output projection
except for MW (second block output). AdamW did not reduce that maximum.
Kernel spectrum and functional concentration are different quantities.

Top-four uses squared head-weight gradients by coordinate on 128 boards,
excluding bias. At 100M the largest feature alone carried 20.7%, 21.3%,
15.8%, **61.6%**. On all 1,024 boards MW's top four carried 92.3%;
after feature-wise mean subtraction they still carried **85.4%** of
variation (A 30.9%, W 48.5%, M 56.7%). MW centered share went
62.6→42.2→85.4% at 50/75/100M. This is not just a constant feature.
Conversely, differentiating through RMS, the top four coordinates of
`∂V/∂h_pre` carry only 11.3% of MW energy at 100M (A 21.9%, W 12.9%,
M 13.4%). Computed as `(w − h(h·w)/192)/RMSε(h_pre)` with normalized
`h`. Thus concentrated readout does not imply four coordinates dominate
the entire backward pass. No feature ablation or on-policy feature panel.

## Gradients, realized movement and regression

Series here **omit zero**. Each interval ends at .25, 1, 5, 10, 20,
30, 50, 75, 100M. Gradient = median of chunk means of 16 pre-clip
global norms. Multiplier = mean of actual `min(1,.5/norm)` over updates,
not a transform of the median. Train RMSE = `12800√(2 mean value_loss)`
against bootstrapped λ=.98 targets, in thousands of score points below.
Movement and prediction change instead sample the **last chunk** at each
milestone: `100||θ_after−θ_before||/||θ_before||` and fixed-panel RMS
prediction delta in points. Neither is a path length or an interval average.

| Measure | A | W | M | MW |
|---|---|---|---|---|
|Grad|.692 .590 .327 .273 .271 .288 .282 .281 .282|.788 .572 .355 .295 .284 .289 .295 .300 .297|.724 .474 .379 .306 .303 .299 .297 .288 .298|.646 .457 .346 .330 .290 .287 .286 .298 .301|
|Multiplier|.742 .795 .934 .962 .960 .953 .952 .947 .946|.698 .792 .921 .952 .957 .953 .948 .939 .938|.715 .862 .916 .955 .952 .952 .949 .957 .947|.748 .873 .940 .941 .960 .959 .959 .947 .948|
|Clipped %|60 52 23 15 16 17 17 18 18|67 52 26 19 17 18 19 20 20|67 40 29 18 18 18 19 17 19|64 38 23 22 16 16 16 19 19|
|Train RMSE k|3.83 3.51 2.65 2.54 2.78 2.99 3.17 3.43 3.58|4.03 3.77 2.83 2.68 2.77 2.98 3.19 3.42 3.58|4.02 3.11 3.14 3.01 3.28 3.31 3.41 3.24 3.42|3.80 3.12 2.93 3.19 3.09 3.13 3.20 3.38 3.36|
|Move %|1.30 .706 1.48 .867 1.16 1.14 .506 .491 .542|1.23 1.34 1.48 1.01 .559 1.22 1.20 .611 .911|1.76 1.66 1.24 .908 .754 .567 .369 .275 .187|1.77 1.62 1.26 1.11 .774 .668 .466 .362 .301|
|ΔV RMS|1887 923 1397 669 872 1479 735 539 1165|2508 2699 1212 1192 775 1412 3872 1411 1090|2670 787 1364 2705 1844 1773 612 1157 613|2463 1101 2131 1975 743 2079 2991 552 965|

From 50→100M absolute last-chunk L2 moves were .976→1.508, 1.654→1.390,
.744→.610 and .729→.573. The Muon slowdown is partly denominator growth
but also absolute. W does not guarantee smaller relative updates. No
per-update parameter deltas or unaveraged norm tails were archived.
G's 50–75 / 75–100M grad .828/1.880, multiplier .671/.425, clip
64.6/85.5%, training RMSE 2.48/2.74k and endpoint moves .488/.391%.
Lower G training error coexists with much stronger clipping and worse
gameplay. The attention arms' modest late clipping is a substantive
difference from G and historical I (~99.5% at the 50M comparison).

## Value calibration: three distinct targets

1. The training loss above measures short-horizon regression. The separate
   4,096-row diagnostic rollout at 100M had target-minus-value RMS
   196/274/428/417 points (G 748). This fresh-start tape is not a
   representative full-game return sample.
2. The frozen BC target mean is 37,395 points. Both labels and actor
   features are stale by design. Bias below is prediction minus target.
3. The archived complete-game summaries use the checkpoint actor and
   critic, summing remaining raw score over **moves**, not weighting
   games equally. T=.5 is the current sampling policy; greedy is a
   different policy and tests transfer. Neither uses frozen BC labels.

Series again include zero and use thousands of points. Sampled dev
panels have 64 games/milestone; use the larger locked panels below for
endpoint comparisons.

| Measure | A | W | M | MW |
|---|---|---|---|---|
|BC RMSE|31.5 36.4 30.7 28.2 29.8 32.4 38.4 44 42.7 42.8|31.5 44.3 30.2 31.4 32.9 31.4 34.6 38 39.2 42.7|31.5 32.6 29.6 30.3 34.9 34.1 37.7 39 37.9 40.4|31.5 30.5 30.6 34.3 35.3 36 43.2 39 40.2 42.4|
|BC bias|2.1 21.6 6.9 −2.1 −2.4 .6 −5.4 −10.3 −1.6 1.6|2.1 32.9 8.9 5 −2.5 −.3 3.4 4.3 −4.4 −4.9|2.1 12.2 −1.6 7.3 −4.7 −5 6.7 −2.2 −5.7 5.9|2.1 11.5 1.7 1.4 −4.9 −7.3 −7.8 −3 7 1.1|
|Sampled RMSE|31.7 34.3 31.3 30.7 31.7 30.7 33.4 36.1 42.2 42.9|31.7 42.3 32.2 34.9 22.9 31.1 34.4 40.8 38.3 38.5|31.7 30.4 26.4 25.5 30.9 27.5 39 44.2 37.4 50.8|31.7 35.7 29.2 31.7 27.5 34.7 35.9 36.3 35.3 41.1|
|Sampled bias|−4.3 21.2 11.2 −5 −9.1 −3.4 7.9 1.4 −2.7 −3.2|−4.3 31.8 3.8 −.1 9.1 −2.8 5.3 −1.1 −3.6 4.4|−4.3 10.9 3 7.6 3.6 6.3 15.1 −8.9 −7 5.4|−4.3 2.7 −.6 16 6.8 1.6 −.2 −3.6 −.9 2.4|

**Locked 512 games/mode.** Sampled columns 50→100M; G is V1 100M only.
EV = 1 − variance(error)/variance(target). Last column greedy 100M.

| Critic | Sampled prediction/target mean k | Sampled RMSE k | Sampled bias k | Sampled EV | Greedy RMSE/bias k |
|---|---|---|---|---|---|
|Adam|58.1/57.3→64.0/63.9|34.8→42.6|+.85→+.11|.334→.251|62.0/−27.7|
|AdamW|55.3/54.7→60.8/61.7|37.8→42.7|+.59→−.91|.204→.217|60.5/−29.2|
|Muon|52.7/56.9→64.0/60.7|38.2→41.3|−4.14→+3.30|.249→.236|58.6/−23.9|
|MuonW|54.1/55.2→67.5/66.7|36.5→45.9|−1.01→+.80|.258→.222|59.7/−25.1|
|CNN G|57.0/53.4|34.7|+3.57|.262|40.9/−11.9|

At 100M fixed BC EV was −.91/−.88/−.67/−.87 vs G +.14. This is not
just a mean shift. Sampled EV remained positive, but small mean bias
does **not** imply accurate per-state values. Growing return scale and
different visited states confound raw error comparisons. The archive
has aggregate moments and game scores, not full current-policy board,
prediction and return triples. No reliable stage bins, calibration slopes,
per-game error intervals, current-policy Jacobians or decomposition of
BC drift into feature drift vs changed future policy from these summaries.
The 64-game Muon endpoint EV .07 vs locked .236 illustrates panel noise.

## Actor check

Same native actor Muon throughout. On 128 fixed boards, legal afterstates
only, checked reconstructed scores against native logits (<1e−4 max error).
On the first 32 boards measured RMS Frobenius norm of the T=.5 action
probability Jacobian w.r.t. actor parameters. Common origin: norm 110.05,
last block RMS 10.61, context 14.66, last scaled-logit RMS 2.07, J 31.39.

| Arm | Context 50/75/100 | Last block 100 | Last logits 100 | Policy J 50/75/100 | Grad / multiplier / clipped %, 75–100 |
|---|---|---:|---:|---|---|
|Adam|15.37/15.90/16.41|12.25|1.91|25.2/24.4/24.9|1.91/.326/99.2|
|AdamW|15.82/16.30/16.67|12.58|1.90|27.6/21.4/19.5|1.88/.328/99.2|
|Muon|15.77/15.83/16.58|12.74|1.96|22.0/22.9/21.6|1.82/.343/98.8|
|MuonW|15.88/15.39/15.76|12.55|1.89|22.2/20.1/23.1|1.79/.346/98.8|

Late norms 110.03–110.05. All 36 nonzero milestone last-chunk moves
163–169 ppm. Actor clipping is persistent, not evidence of runaway
movement. No corresponding actor scale explosion on this small panel;
do not infer optimal clipping or unchanged exploration from these probes.

## Decision support for a billion transitions

| Critic | Locked 50M greedy/sampled k | Locked 100M k | Dev score area / 100M k | Audited rows/s |
|---|---|---|---|---:|
|Adam|112.6/91.8|140.2/99.9|107.0/89.0|60,953|
|AdamW|105.8/84.3|137.2/94.0|104.5/80.6|60,851|
|Muon|116.2/87.7|133.0/93.1|108.6/79.4|58,182|
|MuonW|112.6/86.1|140.4/102.1|113.5/86.7|57,533|

Area = trapezoidal mean of 64-game development scores vs actual
transitions, not independent replications. MW has the best greedy area
and point endpoints, Adam the best sampled area. MW minus Adam paired
endpoint intervals include zero in both modes. Adam is ~6% faster,
has less concentrated features, falling non-head J, steadier relative
movement late and better sampled EV at both locked marks. Prefer **Adam**
for a single continuation, monitor saturation and residual growth. Keep
**MuonW** as first independent-seed challenger if scale control or greedy
area is prioritized. AdamW is a useful growth-control fallback but more
concentrated than Adam with larger late relative motion; plain Muon has
the fastest norm growth and smallest late movement. Do not extrapolate
any trend line to 1B or switch optimizers inside an existing checkpoint.

## Efficient validation inside the next allocation (proposal only)

The V1 combined test reused a disposable 100M Adam state, fresh envs,
one warm-up and three timed repetitions from the same inputs. It is
not a learning curve. Inclusive 60,434→118,047 rows/s (1.95×), sync
72,116→119,308; measured peak fractions 1.56→2.47%. **Refresh rows
4,096→131,072 = 32×**, 128 steps unchanged. Updates/refresh 16→128
(8×), updates/transition quartered. Wall interval .068→1.110 s (~16.4×).
Both role rates doubled. Actor/critic relative moves per refresh were
.0168/.380% → .142/.938%; fixed KL .0000146→.000438, ratio range
.912–1.041→.708–1.307, excursion mass 0→.49%. These compare unequal
row counts. Prefix KL .0000124→.000667 warrants tracking staleness.

1. Verify the common 100M Adam checkpoint and optimizer counters. Use
   independent disposable branches, reproducible fresh env streams for
   both, identical reward, horizon, clipping and evaluation panels.
   Qualify changed geometry, counters, numerical correctness, memory
   and exact recovery before promotion. Keep original recovery separately.
2. A: B256/L4, original rates. B: B1024/L128, 2× both rates. Compare
   the full configurations. Run **80 scaled refreshes = 10,485,760
   transitions** vs 2,560 control refreshes; intermediate paired evaluation
   at 40 vs 1,280. Budget ~174 + 89 s of steady training at V1 rates,
   plus compilation, evaluation, I/O and replay. Continue B to the nearest
   whole refresh at A's measured accelerator time (~156 total B refreshes).
   Roughly six minutes total training, not six minutes end to end.
3. Use fresh shared seeds, 128 games/mode for triage, 512 at the
   decision point. Predeclare a gameplay noninferiority margin (suggest
   5% in each mode), compare paired game intervals at equal rows and
   equal time. Require sustained inclusive advantage, healthy sample
   efficiency, no material deterioration in current-policy EV/bias,
   KL stops, ratio tails or displacement per matched row window.
   If inconclusive, extend once to 20.97M matched rows if budget permits;
   otherwise retain A. A shorter-refresh B1024/L32 test can isolate
   rollout staleness if B regresses. No throughput-only promotion.
4. Continue the selected verified branch with milestone recovery and
   fresh checks at 150/200/300M before longer stretches. Compare
   centered logits, top-feature shares, weighted and backbone J,
   current-policy calibration and paired scores together. Preserve
   shutdown reserve. Treat changes in these diagnostics as investigation
   triggers, not automatic stops for finite healthy training.
