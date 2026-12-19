# Combined V1 — recovered 2026-12-19

[Submission and schedule](combined-native.md) · [Kaggle V1](https://www.kaggle.com/code/billll/2048-native-combined-training/versions/1)

Both continuations completed. Two of four rewards qualified. No clear
raw-score advantage within either pair. Keep raw as reference; the
log objectives have **no training result**. No retry.

## Recovery

Kaggle COMPLETE, supervisor exit 0, internal elapsed 29,316 s (8h09).
All four sequential workers returned successfully. CLI download and
`combined_owner.py recover` passed against the independently logged
combined SHA-256 `0289a7a7eccb815082cbfdb3b04334806d34b480290f2858d347ba5e95c62d35`.
Phase inventories, ledgers, exports and locked endpoints verified:

* Continuations: 443 files, 136 actor/state pairs, complete true,
  `4bec41702bac799bfd8a8e0c54bf8ab50366a385c41f2313180e0dffbc4b1c86`.
* Rewards: 115 files, 26 pairs, complete false,
  `b84159a71ea6146e46fd73cd68570f721d4610f7077e0f0aa6420d7eb0793eaa`.

No prefix stops across 45,617 training chunks. Fresh physical owner
next-chunk replay matched 257/249/263/263 leaves in table order.
Screen inclusive Adam/MuonW rows/s: 101406/98618 at 1024/16,
109472/107063 at 1024/32 and 109065/108088 at selected **2048/64**.

| Arm | New rows | Lifetime rows | Sync seconds | Inclusive rows/s |
|---|---:|---:|---:|---:|
| Adam | 946,077,696 | 1,046,081,536 | 8541.08 | 109011 |
| MuonW | 936,574,976 | 1,036,578,816 | 8541.39 | 107929 |
| A raw | 553,385,984 | 553,385,984 | 5004.71 | 108955 |
| C signed | 553,517,056 | 553,517,056 | 5004.30 | 109054 |

## Endpoint gameplay

512 games per mode, sampled T=.5. Score percentiles rounded. Tile columns
are exact maximum counts. Seeds 19195000 for continuations (also used
at +500M), independent 20597000 for rewards. Compare within phase only.

| Arm | Mode | Mean | p10 / median / p90 | <8192 / 8192 / 16384 / 32768 |
|---|---|---:|---|---|
| Adam | greedy | 278144 | 134066 / 290542 / 386422 | 28 / 149 / 327 / 8 |
| MuonW | greedy | 270651 | 131992 / 290570 / 383460 | 38 / 142 / 328 / 4 |
| Adam | sampled | 244460 | 117228 / 246320 / 385062 | 49 / 195 / 264 / 4 |
| MuonW | sampled | 235640 | 80469 / 245546 / 367183 | 69 / 172 / 270 / 1 |
| A | greedy | 217138 | 80414 / 177666 / 361625 | 73 / 215 / 222 / 2 |
| C | greedy | 219262 | 93208 / 177694 / 343691 | 56 / 237 / 219 / 0 |
| A | sampled | 182325 | 58117 / 175056 / 338623 | 128 / 217 / 167 / 0 |
| C | sampled | 185289 | 70875 / 176538 / 321065 | 103 / 244 / 165 / 0 |

Paired game-index percentile bootstrap, 20,000 resamples, NumPy seed 19:
MuonW minus Adam greedy −7493 [−20570, 5506], sampled −8821
[−22062, 4282]; C minus A greedy +2124 [−9738, 13645], sampled
+2964 [−8863, 14411]. These 95% intervals describe evaluation noise,
not variability across training runs.

At 600,043,520 lifetime rows the 512-game greedy/sampled means were
246769/222916 Adam and 236385/206861 MuonW. At 1,000,009,728 the
64-game development panel gave 285866/249222 and 259681/217388.
Both endpoints substantially exceed [TPU.18](tpu-18-v1.md) means.

### Matched reward development panels

64 games/mode. Clock and sample comparisons both change order. The
large apparent C lead at 500M did not persist at the locked endpoint.

| Budget | A greedy/sampled | C greedy/sampled |
|---|---|---|
| 100M | 110678/108552 | 121954/115251 |
| 200M | 157313/138955 | 142078/124558 |
| 300M | 174254/159456 | 190676/146442 |
| 400M | 218085/167593 | 186985/158377 |
| 500M | 191979/170376 | 225322/212082 |
| 900 s | 118971/108185 | 114026/112626 |
| 1800 s | 148943/131539 | 146849/130151 |
| 2700 s | 152998/168288 | 179640/138424 |
| 3600 s | 178219/184220 | 195600/157204 |
| 4500 s | 184579/171593 | 212504/183877 |

Mean terminal utilities beyond raw (natural log1p / signed potential /
log-quadratic): greedy A 12.135/11.637/13.388, C 12.190/11.865/13.452;
sampled A 11.911/10.660/13.117, C 11.978/10.939/13.205.

## Conditioning and failure isolation

| Endpoint | Critic norm | Block 2 RMS | Jacobian RMS | Top 4 / centered % | Actor relative move | Panel KL | Complete-return EV greedy/sampled |
|---|---:|---:|---:|---|---:|---:|---|
| Adam | 688.5 | 1844.5 | 27.63 | 37.8/31.2 | .000586 | .000135 | .446/.342 |
| MuonW | 143.9 | 14.1 | 30.06 | 29.1/22.4 | .000592 | .000279 | .438/.352 |
| A | 414.9 | 584.5 | 24.71 | 39.9/30.7 | .000599 | .000197 | .317/.240 |
| C | 334.9 | 220.9 | 15.51 | 64.0/44.8 | .000579 | .000108 | .798/.743 |

Movement and panel KL are final-chunk snapshots. Adam/MuonW second
block centered logit RMS 269.7/15.2 despite unit readout RMS; smaller
MuonW activations did not imply smaller parameter sensitivity. A/C
mean attention peaks by block .846/.965 and .924/.866, actor Jacobian
RMS 34.81/25.69. Mean chunk nonzero density 72.53%/.462%, mean
effective reward RMS 1.354/7.046 and mean GAE SD 35.75/12.28.
Endpoint probe GAE p05/median/p95: A −3.99/1.69/5.87, C −1.11/−.18/.72.
EV measures different targets and does not rank objectives.

[B and D](tpu-20-preflight.md) failed `tpu20_cell.audit` before PPO
on both shapes: scaled TPU increments vs float64 potential differences,
atol .0004, rtol .00002. At 2048/64 B missed 7665/65536 (max absolute
.015427), D 7387/65536 (.009237); at 1024/32 B missed 3844/32768,
D 3657/32768. Both paths use log1p, but the responsible arithmetic
operation has not been isolated. Reproduce using physical operands
before considering any tolerance change. The two healthy arms shared
the remaining time. Phase A independently reverified after Phase B.
