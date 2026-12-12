# TPU.17 — matched gameplay and learning curves

[Review](README.md) · [Integrity and time](integrity.md) · [Critics](critics.md)

## Measurement

Native actor only. Same 512 consecutive game keys beginning 17909351, separately evaluated greedy and sampled at T=.5. Paired by initial key/index, not by identical board trajectories after policies diverge. No evaluation score feeds training decisions. 28/28 locked cells, 14,336 complete games, 49,785,036 moves. Recomputed means, medians, move totals, per-game corner-accounting totals and tile counts from exported arrays. Development: independent range starting 17172100, 64 games per cell, 176 cells. No locked origin or 75M panel. The two evaluation modes reuse keys; do not pool them as independent samples.

Contrast intervals: compute the per-index difference or linear combination first, then the mean of each of 10,000 paired resamples of 512 indices with replacement (`numpy.random.default_rng(171717)`, common index matrix), percentile 2.5/97.5%. Intervals pointwise, not familywise. One shared training seed and one fit sample: **not uncertainty across training**. Conditional evidence near zero can change with resampling, adjustment or another training seed. Never add individual-cell interval endpoints to estimate an interaction.

## Locked distributions

Each entry is **greedy / sampled**. Tiles are number reaching at least the indicated tile out of 512. No 32768. Rare-event zeros are not proof of zero probability.

| M | Arm | Mean score | Median score | Mean moves | 4096 | 8192 | 16384 |
|---:|---|---:|---:|---:|---:|---:|---:|
|50|A raw .98 Adam|86,006 / 74,884|80,058 / 73,814|3816 / 3373|382 / 362|162 / 120|2 / 0|
|50|B raw 1|77,709 / 60,067|76,166 / 60,654|3504 / 2799|369 / 299|119 / 56|0 / 0|
|50|C signed multi .98|78,433 / 66,600|75,660 / 64,988|3516 / 3042|365 / 330|134 / 86|1 / 1|
|50|D signed multi 1|71,204 / 56,159|73,044 / 54,364|3257 / 2637|348 / 278|85 / 42|0 / 0|
|50|E bounded multi 1|77,869 / 53,808|75,576 / 46,098|3510 / 2540|371 / 251|121 / 42|0 / 0|
|50|F actor 8e−6|80,116 / 69,799|76,760 / 70,810|3592 / 3177|388 / 342|130 / 95|0 / 0|
|50|G actor Muon|90,732 / 68,981|80,654 / 67,262|4001 / 3138|414 / 334|179 / 98|2 / 1|
|50|H critic Muon|85,109 / 67,816|79,720 / 70,436|3775 / 3102|398 / 337|162 / 88|0 / 0|
|50|I dual Muon|86,296 / 70,854|79,570 / 70,650|3818 / 3220|385 / 343|169 / 100|3 / 0|
|50|J critic AdamW|82,952 / 70,268|78,590 / 67,558|3692 / 3194|382 / 341|158 / 101|1 / 0|
|100|A|95,702 / 76,045|81,934 / 74,586|4192 / 3417|418 / 351|205 / 128|2 / 0|
|100|H|89,691 / 70,963|80,470 / 69,936|3945 / 3216|384 / 336|191 / 103|1 / 0|
|100|I|107,603 / 83,957|105,416 / 79,432|4641 / 3731|450 / 382|255 / 153|7 / 1|
|100|J|92,000 / 74,263|80,344 / 72,370|4047 / 3344|409 / 353|183 / 121|3 / 0|

## 50M score contrasts and interpretation

| Difference | Greedy [95%] | Sampled [95%] |
|---|---:|---:|
|C−A: multi at .98|−7,573 [−12,759, −2,223]|−8,284 [−12,909, −3,665]|
|D−B: multi at 1|−6,506 [−11,312, −1,699]|−3,908 [−7,912, −27]|
|B−A: λ=1 raw|−8,297 [−13,596, −2,994]|−14,817 [−19,391, −10,309]|
|D−C: λ=1 multi|−7,230 [−11,938, −2,323]|−10,441 [−14,633, −6,399]|
|Multi main effect|−7,039 [−10,621, −3,414]|−6,096 [−9,241, −3,042]|
|λ=1 main effect|−7,763 [−11,378, −4,101]|−12,629 [−15,857, −9,443]|
|D−C−B+A|+1,067 [−6,042, 8,101]|+4,375 [−1,580, 10,398]|
|E−D: bounded|+6,666 [1,876, 11,447]|−2,350 [−6,371, 1,630]|
|F−A: double actor LR|−5,890 [−11,317, −568]|−5,085 [−10,067, −150]|
|G−A: actor only|+4,726 [−603, 10,234]|−5,902 [−10,731, −1,096]|
|H−A: critic only|−897 [−6,276, 4,389]|−7,068 [−11,761, −2,415]|
|I−H: actor given critic Muon|+1,187 [−4,504, 6,608]|+3,039 [−1,484, 7,598]|
|I−G: critic given actor Muon|−4,436 [−10,183, 1,078]|+1,873 [−2,884, 6,714]|
|I−A: both|+290 [−5,576, 6,130]|−4,029 [−9,057, 903]|
|J−A: AdamW|−3,054 [−8,654, 2,539]|−4,615 [−9,429, 210]|

- **Reward:** signed change in capped counts at exponents 9–15, three per threshold, summed utility range 0–21. This favors a different objective from raw merges. Multi's average 8192 effect was −6.1 [−9.6, −2.6] percentage points greedy, −4.7 [−7.7, −1.7] sampled. No clear reward × λ interaction. Differences combine reward, scale, fitted critic and induced trajectory distribution, not an isolated mathematical preference for dense rewards.
- **GAE:** λ=1 reduced average 8192 reach by 9.0 [5.2, 12.8] / 10.5 [7.4, 13.7] points. Longer traces carry more noisy returns and bootstrap error; larger target residuals are consistent with that, not a causal variance decomposition. Same optimizer settings may not suit both λ values.
- **Bounded critic:** E−D greedy 8192 +7.0 [2.3, 11.9] points, sampled 0 [−3.3, 3.3]. E's sampled non-greedy share was 18.5% vs D 16.0%, A 12.5%. A different logit scale or policy entropy could alter sampled performance at fixed T even with better greedy decisions. No claim that the bound alone improved the critic.
- **Calibration:** all A–E passed 4e−6 on three seeds; 8e−6 passed 3/3, 3/3, 2/3, 1/3, 1/3 respectively. F used 8e−6 on raw .98. Maximum calibration KL A .000189, F .000697, both below .001. Late 30–50M mean chunk KL rose from ~7.46e−6 to 34.22e−6; neither stopped. F's result cautions against treating that safety gate as an optimum.

### Optimizer factorial, 50M only

Balanced contrasts of the four raw .98 cells. Actor effect `((G−A)+(I−H))/2`; critic `((H−A)+(I−G))/2`; interaction `I−G−H+A`, **not half** that difference.

| Effect | Greedy score | Sampled score | Greedy ≥8192 pp | Sampled ≥8192 pp |
|---|---:|---:|---:|---:|
|Actor Muon|+2,957 [−985, 6,821]|−1,432 [−4,804, 1,957]|+2.3 [−1.9, 6.4]|−1.0 [−4.4, 2.4]|
|Critic Muon|−2,667 [−6,608, 1,251]|−2,598 [−6,072, 847]|−1.0 [−5.0, 3.1]|−2.9 [−6.4, .7]|
|Interaction|−3,539 [−11,365, 4,096]|+8,941 [2,435, 15,696]|−2.0 [−10.0, 6.1]|+6.6 [−.2, 13.5]|

The single sampled changes sum to −12,970; the observed double change is −4,029. Thus the positive interaction is **less loss than additive**, not evidence of beating Adam. Greedy and sampled main effects are unresolved. G's greedy point lead over A is compatible with ordinary game variation. At 100M, I−H identifies adding actor Muon **conditional on critic Muon**, not an unconditional actor effect.

Muon is mixed: 12 actor matrices and seven critic kernels/matrices, five FP32 Newton–Schulz iterations, β=.95, other leaves Adam. Calibrated Muon rates 7.672317e−6 actor, .001072622 critic; I reused both. Critic Adam rate .0003, J decoupled .01 on kernels only. Early median actor displacement G .01670 vs A .01896; H critic .9725 vs A .8327. Calibration matched approximately, not exactly. Median relative actor movement across 10/20/30/50M milestone probes (×10⁻⁶): A 106, F 205, G 168, H 105, I 169, J 107. Optimizer direction, effective step size and long-run drift are entangled. Matching once did not hold movement fixed.

## Extensions and selection uncertainty

| Score contrast | Greedy [95%] | Sampled [95%] |
|---|---:|---:|
|100M H−A|−6,011 [−11,918, −1]|−5,082 [−10,423, 277]|
|100M I−A|+11,901 [6,011, 17,694]|+7,912 [2,557, 13,348]|
|100M J−A|−3,702 [−9,501, 2,042]|−1,783 [−6,951, 3,174]|
|100M I−H|+17,912 [11,770, 23,992]|+12,994 [7,868, 18,124]|
|100M I−J|+15,603 [9,540, 21,426]|+9,695 [4,555, 15,083]|
|A 100−50M|+9,696 [3,951, 15,307]|+1,162 [−3,937, 6,364]|
|H 100−50M|+4,581 [−1,017, 10,301]|+3,148 [−1,438, 7,821]|
|I 100−50M|+21,307 [15,248, 27,378]|+13,103 [7,703, 18,595]|
|J 100−50M|+9,049 [3,448, 14,822]|+3,994 [−1,050, 8,874]|

H−A greedy's upper endpoint at −1 is too fragile for a sharp claim. I−A mean moves +450 [223, 672] / +314 [105, 526]; 8192 +9.8 [3.5, 15.8] / +4.9 [−.6, 10.5] points. Greedy 16384 +1.0 [−.2, 2.1] points: only seven vs two successes. I beat A on 56.25% / 57.42% of paired scores. Removing each cell's lowest and highest 51 results yields means 107,417 vs 95,187 / 81,508 vs 73,138. A 20,000-resample sensitivity check at 97.5% per contrast (Bonferroni for the **two I−A modes only**) gives [5,200, 18,643] / [1,684, 14,090]. This does not correct the whole exploratory search. The same 20,000 paired draws gave the [late difference-in-differences](README.md).

## Learning curves

Development means in thousands, greedy / sampled. Same 64 keys; noisy repeated measures, not selection or additional independent seeds. Common origin **69.0 / 61.0**; first .25M and 1M checks also completed. Online columns are means of games finishing in each interval, from differencing checkpoint environment accumulators and verifying counts against chunks. Approximate due to FP32 sums, changing policy and games spanning boundaries.

| Arm | 5M | 10M | 20M | 30M | 50M | 75M | 100M | Online 0–50M | Online 50–100M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A|77.6/51.6|71.0/64.6|74.7/67.9|76.2/71.0|84.8/76.0|97.5/77.0|94.2/67.0|64,239|72,401|
|B|66.6/52.6|70.3/61.7|70.9/57.1|73.4/58.1|73.1/59.5|—|—|55,571|—|
|C|63.9/60.5|72.3/60.3|82.1/64.4|76.0/66.9|74.1/74.8|—|—|61,975|—|
|D|72.5/59.3|65.5/55.8|66.4/52.2|74.0/44.5|63.7/52.9|—|—|55,087|—|
|E|62.5/48.4|68.6/51.9|73.8/58.1|72.3/47.8|66.5/57.2|—|—|51,572|—|
|F|65.0/54.8|74.2/57.7|67.4/64.4|79.8/69.8|75.3/61.4|—|—|61,506|—|
|G|68.0/52.7|63.1/65.0|80.7/70.8|80.4/66.0|96.5/70.0|—|—|63,759|—|
|H|73.0/52.5|83.1/54.4|76.1/67.2|81.1/66.6|72.3/79.6|79.6/59.0|82.9/76.7|62,637|71,922|
|I|64.0/59.4|74.7/60.4|72.6/59.3|83.5/60.4|82.9/74.8|101.0/81.7|93.8/85.1|64,316|79,272|
|J|68.9/57.2|63.2/63.2|70.9/68.3|71.0/66.6|81.4/63.9|86.6/73.6|86.0/69.4|63,640|71,274|

I and A were nearly tied online through 50M. Later I's 14,127 completions averaged 3,539 moves vs A's 15,273 at 3,274 moves. Longer games explain fewer completions per fixed transition count. Development 75M suggests an emerging difference but does not establish the crossing time. [TPU.16](../tpu-16.md) native PPO scored 86,404 / 68,736 at 50M on different keys and a different critic setup; it is context, not a paired control. No full-D4 comparison to TPU.14 or claim of a new general deployment record.
