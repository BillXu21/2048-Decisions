# Packet RC.2 — Extended expert-start complete-episode PPO

**Disposition:** Selected-band greedy play was flat from RC.1 to the RC.2 endpoint; RC.1's positive greedy estimate did not replicate on the fresh panel. Selected-band sampled play improved during RC.2, as did ordinary sampled play versus frozen BC, but ordinary greedy play regressed versus frozen BC. Keep frozen BC for greedy play. Do not adopt, advance the curriculum, or scale from this single trajectory.

## Locked design and actual exposure

- Resumed the exact RC.1 round-10 expert checkpoint at **252,173 transitions**, **1,107 episodes**, and **2,733 Adam updates**, including actor, critic, both optimizers, RNG, counters, and physical checkpoint ancestry. Same 80 training starts in the **256–512 expert-move** band, frozen policy during each complete-batch collection, raw additional merge points, `gamma=lambda=1`, 64 lanes, T=1, TF32 full D4, three Adam epochs and 256-row minibatches. No reset of the critic, ordinary PPO, reward change, or earlier-band training.
- Kept the RC.1 episode-count rule and running length estimate, recovered from the ten original rounds. Without a live ordinary arm, reused its sealed round lengths in order as the per-epoch caps. Use the smaller of complete expert rows and the recorded cap, rounded down to a minibatch; keep ordinary full-chunk advantage normalization over collected rows. This is a fixed exposure proxy, not a contemporaneous matched ordinary control; actual exposures are reported.
- Locked **128 new Yeth game IDs, trajectory hashes, and D4-canonical boards** before GPU evaluation, sampled from the pinned upstream corpus outside the 5B sample and V.3 sample. No overlap with any RC.1 train, band-selection, or evaluation game. Preserve the same 24 adjacent longer-band games and 128 ordinary development seeds from RC.1. Each expert start has two disjoint continuation draws, paired across checkpoints and modes. Greedy and sampled results are kept separate; historical final seeds were untouched.
- Bootstrapped paired differences by source game using 6,000 resamples; each expert game contributes its two-draw average. These are exploratory 95% intervals for game variation, not multiple-comparison-adjusted or training-seed intervals. The fresh panel replicates the *evaluation*, not the training trajectory; its BC mean differs from the smaller RC.1 panel.

| Checkpoint | Collected transitions, cumulative | Complete episodes, cumulative | Adam updates, cumulative |
|---|---:|---:|---:|
| RC.1, round 10 | 252,173 | 1,107 | 2,733 |
| RC.2, round 14 | 377,683 | 1,622 | 3,699 |
| RC.2, round 19 | 510,907 | 2,136 | 4,932 |

Nine refreshes collected **258,734** additional transitions in **1,029** complete episodes, with **2,199** optimizer minibatches and **562,944** row exposures. Both evaluation thresholds were crossed at complete-batch boundaries; no interim significance gate or KL stop fired.

## Gameplay: replication versus continuation

Mean **additional** score (source game's prior score excluded):

| Starts and mode | Frozen BC | RC.1, 252k | RC.2, 378k | RC.2, 511k |
|---|---:|---:|---:|---:|
| Fresh selected, greedy | 9,263 | 8,693 | 8,273 | 8,695 |
| Fresh selected, sampled | 4,240 | 5,029 | 4,803 | 6,069 |
| Adjacent longer, greedy | 16,714 | 14,055 | 15,275 | 14,357 |
| Adjacent longer, sampled | 8,244 | 10,729 | 11,914 | 10,280 |
| Ordinary, greedy | 36,836 | 33,351 | 29,303 | 30,486 |
| Ordinary, sampled | 16,944 | 19,493 | 22,598 | 20,706 |

| Starts and mode | RC.1 vs BC | RC.2 endpoint vs RC.1 | RC.2 endpoint vs BC |
|---|---:|---:|---:|
| Fresh selected, greedy | −570 [−2,362, +1,247] | +2 [−1,937, +1,984] | −568 [−2,399, +1,304] |
| Fresh selected, sampled | +788 [−64, +1,568] | +1,040 [+88, +2,039] | +1,829 [+691, +2,984] |
| Adjacent longer, greedy | −2,659 [−6,900, +1,255] | +302 [−2,756, +3,416] | −2,357 [−6,869, +1,976] |
| Adjacent longer, sampled | +2,484 [−564, +5,926] | −449 [−4,387, +2,907] | +2,035 [−136, +4,296] |
| Ordinary, greedy | −3,485 [−9,109, +2,105] | −2,865 [−7,760, +2,035] | −6,350 [−11,829, −939] |
| Ordinary, sampled | +2,549 [−716, +5,970] | +1,213 [−2,227, +4,460] | +3,763 [+1,158, +6,372] |

- **RC.1 replication:** The original 24-game selected-band greedy estimate was +1,991 points vs BC; on 128 fresh games it was **−570**, with no resolved gain. This is failure to replicate an advantage, not proof the original estimate was wrong.
- **RC.2 continuation:** Selected-band greedy dipped at 378k and finished near RC.1. From 378k to the endpoint it changed by **+422 [−1,222, +2,109]**. Call this a flat endpoint estimate, not proof of equivalence. Selected-band sampled improved late by **+1,266 [+395, +2,239]** versus 378k. There is no parallel greedy benefit.
- **Transfer:** Ordinary sampled point gains over BC were positive at both RC.2 checkpoints, with unadjusted intervals excluding zero, but additional gain over RC.1 was unresolved. Ordinary greedy ended at **82.8%** of frozen mean. Neither mode on the longer band established an endpoint gain versus the RC.1 checkpoint.

### Survival and actual tile progression

Mean remaining moves and share of paths that exceeded their **starting** maximum exponent. Cells are frozen BC / RC.1 / RC.2 intermediate / RC.2 endpoint.

| Starts and mode | Mean moves | Actual max-exponent progression |
|---|---|---|
| Selected, greedy | 447 / 422 / 420 / 423 | 5.9 / 4.7 / 3.5 / 4.7% |
| Selected, sampled | 225 / 268 / 270 / 308 | 1.2 / 1.2 / 0 / 3.1% |
| Longer, greedy | 785 / 688 / 749 / 686 | 8.3 / 4.2 / 2.1 / 8.3% |
| Longer, sampled | 425 / 524 / 569 / 516 | 2.1 / 4.2 / 6.3 / 0% |
| Ordinary, greedy | 1,840 / 1,710 / 1,539 / 1,582 | All 100% |
| Ordinary, sampled | 972 / 1,081 / 1,224 / 1,153 | All 100% |

On the selected sampled panel the endpoint lasted **+41 [4, 78] moves** longer than RC.1 and recorded **8/256 vs 3/256** max increases. The tile difference is sparse. On ordinary games the useful comparison is higher thresholds: greedy ≥4,096 counts were **34/28/16/21**, ≥8,192 **4/0/1/2**; sampled counts were **4/6/12/5**, and **0/1/0/0**. High starting tiles are not credited as gameplay improvements.

### Returns, critic and policy diagnostics

- Across the nine new complete training batches, median pre-update target SD was **4,979** points (variance about **24.8 million points²**) and median pre-update critic RMSE **5,132** points. Selected-band held-out per-episode return SD changed from **11,416 → 13,109** for greedy and **5,776 → 8,823** for sampled, RC.1 to RC.2 endpoint. Longer survival under sampling coincided with higher return variation.
- The following critic error uses stride-32 rows plus the last row of sampled complete evaluation trajectories; bias is prediction minus realized remaining points. BC uses the archived RC.1 expert warm critic for diagnostics only. Different checkpoints visit different states, so these are calibration readouts, not a matched-state test.

| Checkpoint | Selected RMSE / bias (k) | Longer RMSE / bias (k) | Ordinary RMSE / bias (k) |
|---|---|---|---|
| Frozen BC | 5.30 / −0.50 | 6.32 / −2.47 | 12.77 / −7.73 |
| RC.1 | 5.63 / −0.18 | 9.86 / −1.23 | 18.42 / +2.02 |
| RC.2 intermediate | 5.10 / +0.95 | 10.04 / −2.52 | 17.79 / −3.71 |
| RC.2 endpoint | 9.35 / −0.17 | 9.21 / −1.13 | 13.08 / +0.71 |

Selected explained variance at the endpoint was **.11** (vs −.03 at RC.1); its higher RMSE accompanied a rise in target SD, not a simple across-policy degradation claim. Longer and ordinary endpoint explained variance was negative (−.66/−.14). Mean per-batch training entropy **.449**, minibatch KL **.00148**, clip fraction **3.14%**. On the same 128 selected probe boards, BC / RC.1 / intermediate / endpoint entropy was **.492/.413/.398/.378**; origin-relative KL **0/.0305/.0420/.0679** and greedy action changes **0/8/10/10**. Sampled gains do not establish that this drift helped the greedy deployment rule.

## Compute, verification and stop

- Guarded run `overnight-20261201-234459`: **2,243.56 s (37 min 24 s)** all-in including compilation, exact replay and cleanup. Counted collection **115.29 s**, optimization **590.48 s**, evaluation **1,346.40 s**. Collection ran at **536 complete episodes per measured GPU-minute**, with 258,734 live / 774,144 dispatched ticks. No rollout-policy mixing or truncated survivor was used.
- Production CUDA replay reproduced the full first post-resume tape and next state bit-for-bit before commit. All nine new checkpoint boundaries, parent/panel/release seals, and source-clustered evaluation arithmetic were rechecked offline. **23 focused tests** and a real CPU restore passed. Loaded graphics/SM cap **1,800 MHz**, peak **73 °C**, **2,627** telemetry samples, no watchdog abort, verified clock restoration.
- No advancement or further work is authorized by this result. If discussing future work, treat sampled and greedy performance as different targets rather than promoting this checkpoint for greedy play.

Local result: `jax_experiments/attention_pair_active/runs/overnight-20261201-234459/rc2_expert/result.json`, SHA-256 `704da5ba5302c27c3980da5fd22179f1110b8577b807d026d1df238344394482`. Recompute from the active experiment folder with `python -B summarize_rc2.py overnight-20261201-234459`. Raw banks, game rows, and weights remain local.
