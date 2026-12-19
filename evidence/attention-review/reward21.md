# Reward.21 — offline ranked-tile and credit assignment screen, 2026-12-19

**No PPO run or adoption.** Raw led short raw-score ranking. Signed milestones
retained within-stage predictive signal. Superlinear tile growth removed
immediate merge penalties, but did not establish better action selection.

## Design

Local CPU, native FP32 sampled T=.5, 16 complete games per checkpoint,
same starting seed 21130000. TPU.16 BC, TPU.18 Adam 100M, [combined
V1](combined-v1.md) Adam, MuonW and C endpoints yielded 27,684 / 79,784 /
149,306 / 130,356 / 136,058 moves. First three cohorts Windows, remaining
two Ubuntu WSL. No allocation. All 523,188 transitions include the last
spawn and exclude resets. Checked complete telescopes, signed top-three
identity, spawn mass and merge score from change in sum(v log2 v).
For pre-spawn potentials subtract one tile of the inserted value from
the multiset. Results are move-weighted, not equal actor weights.

Sorted descending exponents e, empty contributions zero. Multi sums
clip(e−8,0,7) on top three. Extended starts at 32 instead of 512.
Weighted adds thresholds 16…256 at .0625/.125/.25/.5/.75.
Soft scores .2 clip(e−3,0,5)+max(e−8,0) on top eight. Default weights
w=(1,1,1,.5,.25,.125,.0625,.03125); ratio weights 2.1^(1−rank).
Power P=sum w 2.1^e. Rank mass R uses actual tile values with ratio weights.
Mix is the indicated raw fraction in [TPU.20](tpu-20-preflight.md) model
units. Shape adds a bounded potential on ranks 4…8, sum w clip(e−2,0,6)/6,
zero at terminal, preserving net milestones. Log score uses natural log1p;
quadratic uses half log2 sum v². Other logs base 2. Square root and .75
were added after inspecting Adam's late log compression; exploratory.

## Results

Density = % nonzero moves (>1e−9 absolute); penalty = % negative pre-spawn
changes among 4,037 moves scoring ≥512 (possibly multiple merges).
Late = % absolute reward mass at max tile ≥8192 (51.19% of rows).
EV and within-actor/max-exponent centered EV predict own remaining returns.
Rank and split = % agreement with 32-move raw-score ordering, see below.

| Objective | Density | Penalty | Late | EV | Within | Rank | Split |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw |72.18|0|52.01|.020|−.042|60.07|58.53|
| Multi |.43|13.38|42.18|.649|.428|57.45|56.37|
| Extended |1.81|31.36|29.38|.742|.569|57.68|55.62|
| Weighted |2.13|31.36|34.79|.686|.490|58.21|56.69|
| Soft |22.45|28.64|38.94|.625|.412|58.01|56.19|
| Soft ratio |23.91|19.77|34.68|.746|.310|59.25|57.12|
| P |38.86|0|50.48|.055|−.034|59.48|58.07|
| log P |38.86|0|5.86|.858|.065|59.29|58.30|
| Mix 10 |72.18|13.38|42.58|.561|.333|57.48|56.19|
| Mix 25 |72.18|13.38|43.31|.412|.196|57.98|56.92|
| Mix 50 |72.18|13.38|45.07|.211|.048|58.96|57.45|
| Shape |33.43|57.20|40.54|.671|.466|57.65|56.35|
| Log score |72.18|0|4.27|.873|.055|58.53|57.82|
| Quadratic |100|0|3.49|.846|−.090|58.96|58.07|
| R |38.86|0|39.32|.150|−.043|59.38|58.17|
| log R |38.86|0|4.33|.848|−.075|59.02|58.38|
| √P |38.86|0|26.48|.484|−.013|59.52|58.10|
| P^.75 |38.86|0|38.96|.258|−.026|59.12|58.15|

Multi had 56.88% blank sliding 128-step windows and a 468-step p95 gap.
P variants had zero blank windows and p95 gap 8. Largest 1% of moves
carried 42.7% of raw absolute reward, 92.17% for Mix 25, 54.76% √P,
58.64% P^.75, 62.84% P. Correlation of terminal P with raw score .9997,
√P .9814, P^.75 .9952 (pooled, can reflect differences between actors).
Separate virtual equal-pair tests ignore adjacency; among 77,448 board/value
pairs in 64–512, soft ratio penalized 35.55%, P and R zero. A top-eight
cutoff can ignore a merge that remains outside the ranked set. A negative
immediate increment is not proof of hoarding under a terminal utility.

## Probe limits

`native-lab/tpu_qualification/reward21{_collect,_branch,_merges,_probe}.py`
and `reward21.py`. 60 fit games/400,685 rows, every fourth seed held out
across actors (20 games/122,503 rows). Separate small CPU PyTorch attention
proxies (width 32, four heads, one block, 64 RMS hidden; board, masked actor
scores, legal mask, actor ID, accumulated score feature for log score only).
Matched initialization, 768 Adam steps of 128, clip .5, fit-return RMS units.
Not the production critic. Center both residuals and targets within each
actor × maximum exponent group. Proxy GAE SD / absolute p99 (128, λ=.98)
raw .098/.303, multi .083/.265, √P .095/.322, P^.75 .098/.320.
Mean last-128 gradient norm / 32-row RMS parameter Jacobian respectively
.411/9.46, .343/9.40, .379/9.58, .401/9.54.

128 held boards/actor with multiple legal actions. Eight paired random
continuations per action, 32 moves including first, terminal truncated.
Compare mean immediate scaled reward plus nonterminal predicted value to
mean raw rollout score, 3,053 legal non-tied pairs, half credit for predicted
ties. Split uses opposite halves for prediction and target to avoid shared
spawn noise. Immediate raw alone 50.70%, actor scores 62.04%, half-rollout
agreement 61.58%. Omitting each of four shared holdout seeds in turn,
√P trails raw by .21–1.15 percentage points. Few independent games,
one fit seed, noisy short target favoring raw; no resolved gameplay ranking.
CPU arithmetic does not resolve TPU log admission failures.
