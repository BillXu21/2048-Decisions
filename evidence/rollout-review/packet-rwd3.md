# Packet RWD.3 — Alternative rewards in matched Adam PPO

**Disposition:** Retain raw score as the training and gameplay benchmark; keep frozen BC for attention gameplay. No transformed reward established an endpoint gain over either frozen BC or matched raw PPO in its own utility or in raw score. Multi-tile finished highest among trained greedy policies, but the paired gain over raw PPO was unresolved. Stop at the pilot; do not tune or scale any arm. RWD.2 was skipped.

## Protocol

- Four new Adam actor/critic trajectories from the same byte-identical 396,081-parameter frozen BC actor. All used TF32 full D4, T=1 sampling, pre-action scalar critics with detached actor features, actor/critic LR `1e-5`/`3e-4`, 32 × 128 rollouts, three epochs of 256-row minibatches, `gamma=1`, `lambda=.98`, ordinary standardized GAE, the same clip and epoch-prefix KL safeguards, and the same starting game and minibatch RNG plans. Different learned policies subsequently visit different boards. The critic was not used to select gameplay actions.
- Raw uses `merge / 128`. Log uses differences of natural `log1p` cumulative score and sees pre-action accumulated score (`log1p(score)/10` as an extra zero-initialized critic feature, including for bootstraps). Max uses post-spawn minus pre-action maximum exponent. Multi uses the signed difference in `sum_j min(3, #tiles at or above 2^j)` for `j=9…15`. Include the terminal transition before reset; do not emit reset rewards.
- The four separate critics saw the same 64 complete T=1 games, 56 fit / 8 warm-validation, **62,612 / 6,253** rows. Keep the reference 50-step return target, eight epochs, and select lowest warm-validation MSE separately. Fixed transformed divisors match raw's fit-only scaled warm-target RMS (.09116 in critic output units); no online or per-phase rescaling. Standard GAE and subsequent critic targets are unchanged apart from reward and the log input.
- Each arm completed **61 chunks, 249,856 transitions, 2,928 optimizer minibatches**. Greedy and sampled T=1 evaluations paired the same 128 development seeds `6120000…6120127` at chunks 0, 16, 32 and 61. Chunk 0 is shared. No early gameplay gate, training-seed replication, or historical final-seed use. Intervals below are 95% paired game-seed bootstraps (8,000 replicates), not training-seed uncertainty or simultaneous confidence intervals.

## Gameplay curves

Mean / median raw points, each cell over the same 128 games. Frozen BC was **36,836 / 29,576 greedy** and **16,944 / 16,088 sampled** at chunk 0.

| Mode | Training objective | Chunk 16 | Chunk 32 | Chunk 61 |
|---|---|---:|---:|---:|
| Greedy | Raw | 30,258 / 23,136 | 33,212 / 27,088 | 29,277 / 23,782 |
| Greedy | Log | 32,507 / 29,770 | 31,176 / 22,460 | 29,562 / 26,814 |
| Greedy | Max | 32,616 / 26,694 | 30,811 / 27,980 | 26,956 / 23,600 |
| Greedy | Multi | 28,935 / 22,340 | 30,310 / 27,724 | 31,822 / 28,188 |
| Sampled | Raw | 15,171 / 13,672 | 19,093 / 17,032 | 17,602 / 16,194 |
| Sampled | Log | 17,302 / 15,766 | 16,633 / 14,504 | 16,834 / 15,968 |
| Sampled | Max | 18,634 / 16,314 | 15,681 / 14,248 | 18,159 / 15,756 |
| Sampled | Multi | 17,745 / 16,526 | 15,973 / 15,222 | 16,985 / 15,748 |

| Chunk 61 | Greedy vs BC | Greedy vs trained raw | Sampled vs BC | Sampled vs trained raw |
|---|---:|---:|---:|---:|
| Raw | −7,558 [−13,133, −2,161] | 0 | +658 [−1,685, +2,996] | 0 |
| Log | −7,274 [−12,730, −1,735] | +284 [−4,605, +5,030] | −109 [−2,803, +2,521] | −767 [−3,046, +1,577] |
| Max | −9,879 [−14,966, −4,843] | −2,321 [−6,637, +1,866] | +1,216 [−1,263, +3,749] | +557 [−1,864, +3,036] |
| Multi | −5,013 [−10,376, +165] | +2,545 [−1,801, +6,709] | +41 [−2,059, +2,083] | −617 [−2,845, +1,597] |

Max and multi beat matched raw in chunk-16 sampled points by +3,464 [993, 5,949] and +2,574 [67, 5,072], then trailed it at chunk 32 by −3,412 [−5,893, −998] and −3,120 [−5,687, −728]. Neither retained a resolved advantage at the endpoint. Raw led at chunk 32 in both modes. Greedy and sampled results were not interchangeable; the best trained endpoint in either mode did not establish a gain over its matching frozen baseline.

### Common terminal utilities and tile outcomes

Every policy was scored on the same utilities, irrespective of its training arm. Utility columns are means of final `log1p(score)`, maximum exponent, and milestone sum. Tile entries are counts of games out of 128, not transition rates. Maximum counts are at least one tile at/above the named threshold; multiplicity columns show games with at least 2 / at least 3 such tiles.

| Mode / checkpoint | Log / max / multi utility | Max ≥1024 / 2048 / 4096 / 8192 | ≥2 / ≥3 at 512 | ≥2 / ≥3 at 1024 | ≥2 / ≥3 at 2048 |
|---|---|---|---|---|---|
| Greedy BC | 10.289 / 10.805 / 4.789 | 119 / 78 / 34 / 4 | 108 / 66 | 54 / 8 | 17 / 0 |
| Greedy raw-61 | 10.099 / 10.516 / 4.219 | 115 / 63 / 17 / 0 | 98 / 58 | 46 / 7 | 8 / 1 |
| Greedy log-61 | 10.076 / 10.516 / 4.063 | 106 / 66 / 24 / 0 | 96 / 48 | 42 / 5 | 7 / 0 |
| Greedy max-61 | 10.017 / 10.398 / 4.078 | 108 / 63 / 11 / 0 | 98 / 64 | 41 / 7 | 5 / 0 |
| Greedy multi-61 | 10.231 / 10.727 / 4.578 | 120 / 79 / 22 / 0 | 111 / 65 | 50 / 4 | 7 / 0 |
| Sampled BC | 9.546 / 9.828 / 2.617 | 88 / 24 / 4 / 0 | 64 / 22 | 12 / 1 | 0 / 0 |
| Sampled raw-61 | 9.639 / 9.922 / 2.805 | 94 / 27 / 2 / 0 | 74 / 23 | 15 / 0 | 1 / 0 |
| Sampled log-61 | 9.529 / 9.773 / 2.586 | 86 / 25 / 3 / 0 | 69 / 21 | 12 / 1 | 1 / 0 |
| Sampled max-61 | 9.629 / 9.953 / 2.859 | 93 / 30 / 4 / 0 | 73 / 25 | 17 / 0 | 1 / 0 |
| Sampled multi-61 | 9.617 / 9.906 / 2.766 | 96 / 26 / 1 / 0 | 73 / 24 | 11 / 0 | 0 / 0 |

No evaluated board contained two tiles ≥4096, and no game reached 16,384. On their own objectives, greedy log/max/multi changed by **−.213 / −.406 / −.211** vs frozen BC; the first two intervals excluded zero (−.389 to −.043 log units, −.656 to −.156 exponent steps). Greedy multi improved by **+.359 [−.109, +.805]** milestone units vs raw PPO. Sampled max improved by **+.031 [−.156, +.227]** exponent steps vs raw PPO. Every alternative's own-utility endpoint interval vs raw PPO included zero in both modes. Full per-checkpoint threshold counts and utilities are in the local result.

## Reward, advantage and critic diagnostics

Percent zero reward by phase, with phases `<192` / `192–639` / `≥640` moves. Normalized advantage entries are pooled mean ± SD within each phase; normalization itself is over each full chunk. A nonzero normalized advantage with zero immediate reward can come from future rewards or the bootstrapped baseline.

| Arm | Reward zero overall; early / middle / late | Normalized advantage early / middle / late |
|---|---|---|
| Raw | 27.48%; 31.31 / 26.57 / 26.47% | +.080 ± .454 / +.002 ± .911 / −.044 ± 1.259 |
| Log | 27.64%; 31.93 / 26.58 / 26.57% | +.207 ± 1.067 / −.012 ± .999 / −.094 ± .948 |
| Max | 99.09%; 96.45 / 99.59 / 99.92% | +.174 ± 1.105 / −.005 ± .940 / −.085 ± .995 |
| Multi | 99.69%; 100.00 / 99.62 / 99.59% | +.088 ± .530 / +.020 ± 1.057 / −.081 ± 1.134 |

- Log's mean reward was **.04109 / .00339 / .00110** across phases, compared with **12.34 / 18.12 / 19.44** raw points. Concavity shifts credit toward early score increments; lower loss or lower variance is not evidence of better action gradients. Max had **2,266** nonzero rewards; multi had **776**, including **50 negative** increments, all late. Multi had **zero** direct reward on all **53,648** early transitions.
- The table below separates per-minibatch KL from drift on the same 360 frozen-actor boards. Critic bias/RMSE uses realized remaining objective utility only where the terminal tail was observed in the rollout, and is in each arm's original units. It is a censored in-trajectory diagnostic, not a test of independent action rankings.

| Arm | Warm divisor / selected epoch / held-out MSE | Training entropy / KL / clip | Value loss, chunks 1–16 / 17–32 / 33–61 | Terminal rows; value bias / RMSE | Origin KL / greedy flips at 61 |
|---|---|---|---|---|---|
| Raw | 128 / 3 / .001050 | .494 / .001005 / 2.22% | .001329 / .003636 / .004772 | 15,263; +6,061 / 7,453 points | .074 / 52 |
| Log | .06301 / 6 / .000160 | .482 / .001075 / 2.45% | .000129 / .000089 / .000095 | 16,259; +.232 / .406 log units | .109 / 74 |
| Max | .07228 / 8 / .001938 | .468 / .001111 / 2.50% | .000335 / .000349 / .000281 | 15,352; +.667 / .867 exponent steps | .115 / 56 |
| Multi | .04408 / 2 / .003890 | .504 / .001039 / 2.28% | .000518 / .000889 / .000832 | 16,699; +.854 / 1.117 milestone units | .072 / 56 |

There were no epoch-prefix KL stops or numerical failures. Log's markedly lower critic loss did not translate to better score or lower policy drift. Raw and log are relatively dense; max and especially multi depend heavily on critic/GAE propagation. The pilot does not isolate whether a different estimator or schedule would help these sparse rewards.

## Cost, verification and stop

- Run `overnight-20261201-035716`: **8,155.51 s (2 h 15 m 56 s)** all-in, including compilation, warmup, replay, evaluation and cleanup. Charged totals: **4,220.59 s** for gameplay/probes (52% of all-in), **3,138.78 s** for the counted training chunks (raw / log / max / multi: 791.35 / 783.40 / 781.93 / 782.11 s), and **580.88 s** for the four warm fits, plus shared warm rollout/features and operational/replay time. No arm exceeded 249,856 transitions.
- GPU ceiling **1,800 MHz**; peak **76 °C**, **9,564** telemetry samples, no watchdog abort. Worker, clock application, restoration and post-restore query all exited cleanly. No restart after a safety stop.
- At `gamma=1`, warm-tape and complete evaluation trajectories matched endpoint-minus-initial utility exactly for raw, max and multi; maximum absolute floating-point residual for log was **5.10×10⁻⁷** on evaluations and **4.93×10⁻⁷** on the warm tape. Production CUDA raw first-chunk next state and trace matched the unchanged PPO implementation bit-for-bit. A fresh process restored each arm's zero checkpoint and reproduced the next full state and trace before committing that same round. The input/release hashes, all ten four-arm checkpoint boundaries, and paired results were rechecked offline. **18 focused tests** and a reduced real CPU kernel smoke passed.
- Reproduce the readout with `python -B summarize_rwd_ppo.py overnight-20261201-035716` from `jax_experiments/attention_pair_active/`. Sealed `runs/overnight-20261201-035716/rwd_ppo/result.json` SHA-256: `b47889434e83612a3c988d054d1cc483d1bbbee1e88319d9a6354ea34e47c4b5`. Game rows, traces and checkpoints remain local. No reward, algorithm, or production policy was changed.
