# KBC.8 — full-pass continuation and matched independent attention

[KBC.8 v1](https://www.kaggle.com/code/billll/2048-kbc8-attention-continuation/versions/1)
completed both independent T4 arms in FP16 at physical batch 256 with
FP32 master parameters and Adam. No PPO or architecture promotion ran.

| Arm | Final exposure | Unique decisions | Historical CE / accuracy | Broader CE / accuracy | Median train-only decisions/s | Peak active JAX memory |
|---|---:|---:|---:|---:|---:|---:|
| Original 1M continuation | 52,677,632 | 47,847,400 | 0.31362 / 86.97% | 0.31140 / 87.26% | 435.4 | 2.54 GB |
| Matched independent 1.08M scratch | 14,924,032 | 14,924,032 | 0.42403 / 81.78% | 0.42193 / 81.88% | 414.7 | 2.20 GB |

The original restored Adam, sampler and plateau state at 36,998,656.
It processed 10,848,744 new examples to finish the first eligible pass
and 4,830,232 exposures in the deterministically reshuffled second pass.
The sealed boundary update was at 47,847,424 exposures (232 last-pass
rows plus 24 second-pass rows). Plateau checks reduced LR to `1.5e-5`
at 44,498,432 and `7.5e-6` at 50,998,016; no reset at the pass boundary.
The scratch arm had no plateau reduction after its original cosine
schedule. For scratch, the preflight timed 466/s at batch 256 vs 471/s
at 128, within the 5% rule for retaining 256. Both spent about 10.00 h
on training updates and 10.37 h in the production training interval.

## Matched exposure and training time

| Exposure | Historical original | KBC.7 joint D4 | KBC.8 matched independent |
|---|---:|---:|---:|
| 1M | 0.54406 | 0.57808 | 0.56702 |
| 2M | 0.51953 | 0.55373 | 0.54316 |
| 4M | 0.48554 | 0.51814 | 0.50985 |
| 6M | 0.46471 | 0.49926 | 0.48757 |
| 8M | 0.44771 | 0.48004 | 0.46669 |
| 12M | 0.42192 | 0.45294 | 0.44092 |

At matched exposure the independent candidate's historical CE was between
the two references at every listed checkpoint. The original 12M result
is the KBC.4 continuation, not a new scratch control. Training-only time
comparisons use the latest actual validation at or before each cutoff,
with no interpolation. Historical seconds are reconstructed from update
intervals, not full wall-clock time; the observations are not simultaneous.

| Cutoff | Original scratch (hours / CE) | Joint (hours / CE) | Independent (hours / CE) |
|---|---:|---:|---:|
| 2 h | 1.54 / 0.51953 | 1.85 / 0.53455 | 1.67 / 0.53659 |
| 4 h | 3.09 / 0.48554 | 4.00 / 0.49257 | 3.68 / 0.48966 |
| 6 h | 4.64 / 0.46471 | 5.84 / 0.46937 | 5.69 / 0.46011 |

## Common-seed gameplay and recovery

The frozen 8M T4 control exactly reproduced all per-seed scores, lengths,
and max tiles from the [qualified follow-up](kbc67-completed-gameplay.md).
On the locked 128-game development panel, the original continuation's
final score of **78,389** was **−400** versus its KBC.6 parent on the same
seeds (95% paired bootstrap interval **−10,554 to +10,069**). Better
validation CE did not establish a gameplay gain.

| Independent checkpoint | Greedy mean | Paired delta vs historical original | Paired delta vs joint D4 |
|---|---:|---:|---:|
| 4M | 31,167 | −3,089 [−7,369, +1,274] | +239 [−4,646, +5,092] |
| 8M | 43,204 | −3,138 [−9,034, +2,651] | +5,183 [−611, +11,150] |
| 12M | 44,739 | −4,683 [−11,827, +2,375] | +1,369 [−4,657, +7,416] |
| 14.92M final | 49,349 | No matched endpoint | No matched endpoint |

The game-seed intervals are pointwise; none of these comparisons
establishes a gameplay winner or represents replication over training
seeds. The local CPU audit verified all **19** checkpoint files, loaded
the portable actors and four recovery states, and checked Adam counts,
replayed scheduler state, stream identities, and actor/state equality.
The runtime also checked exact next-update recovery on each T4. The
private notebook output occupies about **115 MB**; no weights are
published here.
