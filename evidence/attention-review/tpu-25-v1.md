# TPU.25 V1 — mixed-start MuonW

[Private Kaggle V1](https://www.kaggle.com/code/billll/2048-tpu25-muonw-training/versions/1), notebook 153984388. Eight v5e devices, supervisor exit 0, sealed at ~18,261 s. Notebook SHA-256 `5d1f3aac21f34075752ed9bd02f039881f09283cd453b2bde3f97b6cc9f24768`; logged manifest `3090ab28a9a76fd5e12e90974675608587133ebb0645b6abc7f7c76ef5d314aa`. The worker inherited the TPU24 log prefix; submitted source and curriculum injection matched the TPU25 notebook.

## Training

Continued the [TPU.19 MuonW](combined-v1.md) raw-score actor, critic and optimizers from state `33e82f6deb0a471a4fa4e18a7335b9c39fe10a87018f1f780cb1930544a3ee93`. Per lane, after an original game, restart once from the first available pre-action 8192 board, twice from the corresponding 16384 board, then reset. Use fresh randomness, no recursive captures. Inherited lanes started mid-game. TPU time was dedicated to training and qualification.

| Metric | Start | End | Added |
|---|---:|---:|---:|
| Lifetime transitions | 1,036,578,816 | 2,963,533,824 | 1,926,955,008 |
| Chunks | 38,706 | 68,109 | 29,403 |
| Updates per optimizer | 847,952 | 1,788,848 | 940,896 |

All chunks valid, 65,536 rows and 32 B2048 updates each, no stops, maximum prefix KL .00047647. Synchronized learner time 17,823.73 s (108,112 rows/s). Fresh-owner admission matched 257 leaves. The endpoint transition count is uint32. SHA-256 of endpoint state `374dec5490460ec265e01c3b19016d942336fd717d1e9074edcd25548a0dc478`, actor `5a995978eb32d67207bb8dc105f7210296dd5fc8225f23085f91a6e0fc7b24d9`.

Pre-action max tile exactly 8192: 500,831,852 rows (25.99%); 16384 or higher: 1,136,060,264 (58.96%). Of 246,707 episode boundaries, 78,989 started fresh, 71,446 started an 8192 branch and 96,272 started a 16384 branch. Mixed episode scores are not standard full-game scores.

Local `audit25.py` verified the pinned manifest, 94 files, 29 actor/state pairs, finite tensors, exposure totals and optimizer counters. `trend25.py` reconstructed 79,301 completed original trajectories, 71,446 with an 8192 capture and 48,285 with a 16384 capture, accounting for outstanding branches. These reflect the evolving sampled policy.

## Local GPU evaluation

`tpu25-local/eval25.py --cuda`, Ubuntu WSL JAX 0.11.1, RTX 4070 Laptop, FP32 highest precision, native greedy, no search. Two initial tiles, matched turn-indexed NumPy draws on seeds 25093000–25093031. The inference-only scorer matched the learner's logits and masks exactly on 256 CPU boards per checkpoint. Cross-device trajectories need not be identical.

| Checkpoint | Mean | Median | Peak | ≥8192 | ≥16384 | ≥32768 |
|---|---:|---:|---:|---:|---:|---:|
| TPU.19 | 277,640 | 303,988 | 386,912 | 30 | 23 | 0 |
| TPU.25 | 343,802 | 366,760 | 609,864 | 32 | 28 | 3 |

Paired difference +66,162 (+23.8%), 20 wins / 1 tie / 11 losses, 95% percentile interval [+18,881, +113,385] (20,000 paired resamples, seed 25093). Small panel, especially for 32768; additional training and curriculum effects are confounded.

All 760,025 moves passed independent tile-value replay through terminal boards. Timed loop 59.86 s including compilation, replay and writes, excluding startup and checkpoint loading (~12,698 actual moves/s). Warm 32-lane scan rates ~50k lane-steps/s include padded work. Concatenated trace SHA-256 (endpoint then parent, ascending seeds): `5de5903ca15ee1449d5f7e9adbb6ac2a6d2cc7d5192b7179b97fba6896a35a13`.

### CPU cross-check of the pilot

The original 8-lane CPU loop took 4,322.73 s vs 59.86 s for 32-lane CUDA (72.2× wall-time ratio under different batching and concurrent workloads). All 64 paired CPU/GPU runs matched individually on score, length and terminal board. Of these, 63 matched every action and reward; one TPU.25 trajectory differed at 349 action positions out of 9,268, first at zero-based index 8,037. This checks the pilot only, not the separate 512-pair panel.

## Fresh 512-pair confirmation

`eval25.py --cuda --panel512`, same protocol, seeds 25094000–25094511 excluding the pilot. All 1,024 complete games passed independent replay (11,794,335 moves; 733.43 s loop). `panel25.py` checked the saved traces and reproduced the paired result. SHA-256 in the same order as above: `f31ead40f87868f5ab7223c4348665cdb16e70d86351f22da0aa54584e08e448`.

| Checkpoint | Mean | P10 / median / P90 | Peak | ≥8192 | ≥16384 | ≥32768 |
|---|---:|---:|---:|---:|---:|---:|
| TPU.19 | 270,419 | 132,702 / 290,400 / 384,637 | 518,104 | 470 | 335 | 5 |
| TPU.25 | 330,898 | 158,109 / 343,300 / 585,442 | 816,468 | 485 | 379 | 64 |

TPU.25 won 319 pairs, tied 2 and lost 191. Mean gain +60,479 (+22.4%), paired 95% interval [+45,049, +76,198]. Attainment gains in percentage points: 8192 +2.93 [−0.20, +6.25], 16384 +8.59 [+3.13, +14.06], 32768 +11.52 [+8.59, +14.45]. Pointwise percentile intervals over 20,000 paired seed resamples (25093). Of the 32768 outcomes, 63 seeds reached it only with TPU.25, four only with TPU.19 and one with both. Results compare frozen checkpoints; they do not isolate the curriculum from additional training.
