# Packet RC.1 — Reverse curriculum and complete-episode PPO

**Disposition:** Parts A–C completed. Expert starts yielded many more complete episodes and cheaper collection, but did not establish a score gain against frozen BC on held-out starts or ordinary games. The prespecified progression gate failed; Part D did not run. Preserve frozen BC and the historical raw-score PPO reference. Do not scale this pilot.

## A — Actual horizon, not expert distance

The [staging report](packet-rc1.md) records the 480 source-game- and board-disjoint Yeth starts and the canceled first launch. The authorized retry used the same sealed bank. Feasibility used only the **16 selection games per band**, four shared spawn-stream draws per root per policy, not the 24 held-out games per band. Each continuation played until actual game termination. Additional points exclude the source game's accumulated score.

| Expert moves left | BC mode | Actual moves p10 / median / p90 (max) | Additional points mean / SD | Mean multi-legal moves | Episodes/GPU-minute |
|---|---|---|---|---:|---:|
| 16–32 | Greedy | 9 / 63 / 826 (2,036) | 5,379 / 9,470 | 262 | 176 |
| 16–32 | Sampled | 6 / 39 / 286 (1,123) | 1,905 / 3,891 | 104 | 285 |
| 64–128 | Greedy | 37 / 165 / 423 (567) | 3,488 / 3,092 | 207 | 734 |
| 64–128 | Sampled | 13 / 79 / 315 (576) | 2,147 / 2,621 | 129 | 740 |
| **256–512** | Greedy | 73 / 326 / 932 (1,400) | 8,249 / 9,047 | 416 | 304 |
| **256–512** | Sampled | 48 / 150 / 444 (635) | 3,967 / 3,856 | 204 | 668 |
| 1,024–2,048 | Greedy | 189 / 503 / 1,467 (2,585) | 15,592 / 15,849 | 686 | 166 |
| 1,024–2,048 | Sampled | 119 / 330 / 683 (1,252) | 8,744 / 7,061 | 402 | 340 |

The gate required a sampled median between 96 and 900 moves, at least 75% of continuations lasting 32 moves, and at least 50% multi-legal moves. Only the two longer bands passed; their fractions lasting 32 were **98.4% and 100%**, vs **57.8% and 71.9%** for the shorter bands. **256–512** had the shorter actual sampled median. Every legal root action in this selection panel allowed survival of the immediate spawn; continuation outcomes, not immediate legality, screened out the shorter bands. The selected band's sampled trajectories had **9 / 1,131 / 4,545 / 7,354** positions with 1 / 2 / 3 / 4 legal actions; these are opportunities, not measured action improvements. Only **1/64 greedy** and **0/64 sampled** paths in that band increased their starting max exponent; the longest band had **9/64** and **3/64**, respectively. High initial max tiles make progression a stricter secondary metric than points. Feasibility rates are per measured cell, include first-use compilation where applicable, and are not steady-state claims.

## B–C — Matched complete-episode PPO

- Both arms start at the same frozen 396k BC actor. TF32 full D4, T=1, Adam actor/critic `1e-5`/`3e-4`, three epochs, 256-row minibatches, historical reward divisor 128, ordinary advantage normalization, clipped PPO and the existing KL rule. The independent scalar critic uses detached actor features. With `gamma=lambda=1`, each pre-action target is the sum of remaining merge rewards through terminal, and the actor advantage is that target minus its pre-update value. No reset reward, rollout-boundary bootstrap or censored survivor is used.
- Fixed-shape 64-lane refill with separate keys for training, warmup, selection and evaluation. Jobs use a frozen policy per batch, refill only retired lanes, and drain the admitted jobs before an update. Both arms train on the same number of rows per epoch (random permutations without replacement up to the smaller batch rounded down to a minibatch); report collected rows separately. Warm each critic on **24 fit + 8 validation** complete games from its own training distribution. Ordinary/expert observed **31,857/6,852** warm moves; best epoch was 1 for both. Held-out warm RMSE was **7,835/2,350** points on different target distributions; not a head-to-head critic ranking.
- Evaluate before training and after crossing **81,920 / 163,840 / 249,856** transitions in both arms (rounds **4 / 7 / 10**). At those rounds ordinary/expert transitions were **89,213/91,900**, **167,699/165,443**, and **256,329/252,173**. Each used **2,733** Adam minibatches in total, **699,648** row exposures, no KL stops, and 10 policy refreshes. Ordinary completed **255** training episodes; expert completed **1,107**. The replay cost is not part of those scientific counts.
- All checkpoints played the same **128 ordinary development seeds** and **24 held-out games × 2 continuations** in each of the selected and adjacent longer bands. Bootstrap the paired delta by source game (6,000 replicates; do not treat two continuations as two independent games). One training trajectory per arm; exploratory development intervals, no multiplicity adjustment or historical final seeds.

### Learning curves: mean additional points

| Evaluation starts and mode | Frozen BC | Ordinary PPO rounds 4 / 7 / 10 | Expert PPO rounds 4 / 7 / 10 |
|---|---:|---|---|
| Selected, greedy | 7,535 | 6,943 / 7,167 / 7,962 | 6,623 / 7,755 / **9,526** |
| Selected, sampled | 3,360 | 3,201 / 4,396 / 3,085 | 4,009 / 3,636 / **3,888** |
| Longer, greedy | 16,714 | 15,035 / 15,167 / 12,756 | 15,141 / 15,132 / **14,055** |
| Longer, sampled | 8,244 | 7,467 / 7,729 / 8,208 | 7,791 / 8,697 / **10,729** |
| Ordinary, greedy | 36,836 | 31,355 / 34,924 / **34,256** | 32,569 / 34,342 / 33,351 |
| Ordinary, sampled | 16,944 | 17,730 / 18,115 / 16,376 | 16,494 / 18,229 / **19,493** |

| Endpoint expert-start result | Paired vs frozen BC [95%] | Paired vs ordinary-start PPO [95%] |
|---|---:|---:|
| Selected, greedy | +1,991 [−792, +5,578] | +1,564 [−773, +4,316] |
| Selected, sampled | +528 [−389, +1,449] | +803 [−820, +2,457] |
| Longer, greedy | −2,659 [−6,900, +1,255] | +1,299 [−2,668, +5,775] |
| Longer, sampled | +2,484 [−564, +5,926] | +2,521 [−346, +6,226] |
| Ordinary, greedy | −3,485 [−9,109, +2,105] | −905 [−6,150, +4,289] |
| Ordinary, sampled | +2,549 [−716, +5,970] | +3,117 [+27, +6,459] |

The ordinary sampled head-to-head interval nominally excludes zero, by **27 points**; it does not establish a gain over frozen sampled BC or greedy transfer. The historical [short-rollout raw Adam](packet-rwd3.md) endpoint reached **29,277 greedy / 17,602 sampled** at 249,856 transitions, with 61 fixed 4,096-transition rollouts, bootstrapped GAE λ=.98 and 2,928 minibatches. Both complete-episode arms had higher ordinary greedy point estimates than that historical endpoint; this is descriptive, not a causal estimate of full returns versus bootstrapping.

### Survival, tiles, critic and drift

Endpoint mean moves and percentage of continuations that increased their starting max exponent, shown as **BC / ordinary PPO / expert PPO**:

| Starts | Greedy mean moves; max progression | Sampled mean moves; max progression |
|---|---|---|
| Selected | 414 / 414 / 466; 0 / 2 / 6% | 189 / 191 / 210; 2 / 0 / 2% |
| Longer | 785 / 639 / 688; 8 / 0 / 4% | 425 / 427 / 524; 2 / 0 / 4% |
| Ordinary | 1,840 / 1,746 / 1,710; all 100% | 972 / 946 / 1,081; all 100% |

For ordinary greedy play, 4,096-or-higher was **34/22/28 of 128** and 8,192-or-higher **4/3/0** (BC/ordinary/expert); for sampled, **4/3/6** and **0/0/1**. For expert starts, many boards already carried high tiles: at the selected band's greedy endpoint, ≥8,192 was **32/33/35 of 48**, including starting tiles. The progression column isolates actual increases.

Median training-batch MC return SD was **9,776 ordinary / 4,364 expert** points; median pre-update critic RMSE was **10,488 / 4,293** on those different on-policy distributions. For held-out sampled continuations, critic RMSE (k points) on **selected / longer / ordinary** changed from **6.00/5.79/9.70 → 8.12/8.79/13.05** for ordinary PPO and **3.93/6.32/12.77 → 5.83/9.86/18.42** for expert PPO. Expert endpoint residual bias (prediction minus return) was **−203 / −1,230 / +2,023** points; ordinary was **+4,467 / +3,258 / +6,613**. Samples use stride-32 plus the final move of exact terminal continuations; endpoints are measured on each policy's own states, not a fixed-board calibration test. Lower training target SD did not imply superior transfer.

Mean training minibatch KL was **.001590 / .001422** and clipping **3.53% / 2.96%** (ordinary/expert); entropy **.496 / .498**. On 24 fixed selected-band holdout boards, origin-relative endpoint KL was **.0176 / .0298**, with **1 / 0** greedy flips. Few root flips do not imply identical continuations.

## Compute, verification and disposition

- **4,218.09 s (1 h 10 m 18 s)** all-in, including warmup, both processes, compilation, four evaluation milestones and cleanup. Feasibility cells charged **98.56 s**; evaluations about **1,904 s**; counted training collection/optimization **220.53/718.65 s** ordinary vs **103.58/723.15 s** expert. Collection yielded **69 vs 641 episodes/minute** including padding, with **16.6% vs 35.7%** live lane occupancy by dispatched tick. Optimizer cost was essentially unchanged at matched exposure. The expert arm's selected greedy gain was **+1,699 [−676, +4,761] points per all-in GPU-hour**; ordinary greedy transfer was **−2,974 [−7,775, +1,797]** on that same denominator. No positive all-in efficiency was established against BC.
- The authorized retry `overnight-20261201-200951` verified **1,800 MHz**, peak **78 °C**, **4,908** telemetry samples with no abort, and successful worker exit and clock restoration. The canceled run used zero GPU. Fresh-process recovery reproduced each arm's complete first-batch tape and next state before the first commit. Offline checks verified the release and source hashes, contiguous checkpoint ancestry, selections, game summaries, and paired arithmetic. The 20 focused tests and real reduced CPU smoke remain the prelaunch evidence.
- Part D required a positive held-out selected-band greedy lower bound vs BC, a positive point estimate vs ordinary PPO, and ≥90% ordinary greedy retention. The point estimate and **90.54%** retention passed, but the primary lower bound was **−792**, so no progression ran. More complete short episodes improved collection economics; the experiment did not establish that their policy gradients improve greedy play. No algorithm or policy was adopted.

Local artifacts: `jax_experiments/attention_pair_active/runs/overnight-20261201-200951/reverse_curriculum/`. Recompute with `python -B summarize_rc1.py overnight-20261201-200951` from the active experiment directory. Result SHA-256 `4daf59d92183014c207b81647bcb86a60291be0e8a3026ca6a737aa759dfabe8`. Raw banks, trajectories, and checkpoints remain local.
