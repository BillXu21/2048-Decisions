# PPO.13 — Yeth-trained KBC.4 CNN under historical PPO

**Partial, safety-stopped at 913,696 committed transitions.** The unchanged V3 CNN architecture did not reproduce the older CNN's greedy improvement when initialized from the stronger Yeth-trained KBC.4 actor. At the last evaluated checkpoint (749,856), greedy was **7,235 points lower** and T=1 sampled was **8,846 points higher** than its own frozen start. Neither the 1M checkpoint nor its evaluation was reached. No retry, deployment, or reference change.

## Recipe and provenance

- Started solely from the sealed [KBC.4](../kbc4-concurrent-bc.md) **8,000,000-decision** V3 CNN actor, 4,826,049 parameters, SHA-256 `e2656793a2572475383623bde579504d43dbc4ac4ea83bb397f629205a03e918`. The BC optimizer was not carried forward. Credit to Yeth for the upstream dataset, model and training code.
- Used the [historical CNN PPO learner](../cnn_ppo_10m.md): full D4, T=1 exploration, raw merge points `/128`, γ=1 / GAE λ=.98, per-chunk advantage normalization, value target divisor 100, 32×128, three 256-row minibatch epochs, separate Adam actor/critic LRs `1e−5` / `3e−4`, global gradient norm limit `.5`, ratio clip `.85–1.15`, prefix KL stop `>.02`, and no entropy bonus or BC penalty. Reused the independent 818,625-parameter critic with detached absolute actor scores and legal-mask features. Pinned CUDA stack with highest matmul precision; no architecture or reward edits. The nine-step short chunks belong only at 500k/1M; 250k and 750k evaluations use the preceding full boundaries at 249,856 and 749,856.
- Warmed the critic from scratch on **64 frozen T=1 games** at `4500000–4500063`, fit/validation split **56/8 games** (55,073/7,449 rows), next 50 raw merge rewards `/12,800`, eight Adam epochs at `3e−4` with clip 1. Selected **epoch 6**, validation MSE **.001132**, EV **.385**; reset Adam moments for PPO. Evaluations are on `4700000–4700255`, the original historical CNN PPO development panel, with the historical greedy evaluator and sampled T=1 extension in 64-lane groups. Historical confirmation seeds were not used.

## Development gameplay

Intervals are pointwise paired 95% intervals over 10,000 resamples of the 256 shared game seeds; one training seed. ≥4096 columns count games, not percentages.

| PPO transitions | Greedy mean | Greedy Δ vs BC [95% CI] | T=1 mean | T=1 Δ vs BC [95% CI] | ≥4096 greedy / T=1 |
|---:|---:|---:|---:|---:|---:|
| 0 (frozen BC) | 37,692 | — | 16,035 | — | 77 / 4 |
| 249,856 | 32,703 | −4,990 [−8,876, −1,208] | 23,605 | +7,570 [+5,465, +9,781] | 49 / 20 |
| 500,000 | 31,266 | −6,426 [−9,852, −3,011] | 20,378 | +4,342 [+2,506, +6,210] | 38 / 4 |
| 749,856 | 30,457 | −7,235 [−10,642, −3,811] | 24,881 | +8,846 [+6,829, +10,905] | 36 / 20 |
| 1,000,000 | Not reached | — | Not reached | — | — |

- At 750k the changes were **−19.2% greedy / +55.2% sampled**. The difference between the sampled gain and greedy gain was **+16,081** [+12,283, +19,891]. T=1 still scored below frozen greedy BC.
- **Historical CNN, same panel (greedy):** old BC **24,213**, archived 1M **34,077**, archived 10M **48,855**. The KBC.4 frozen start led old BC by **+13,480** [+10,131, +16,877]. PPO.13's 750k checkpoint was **−3,620** [−6,117, −1,011] versus old 1M. The latter is paired by seed, but not matched exposure. The confirmed 10M reference's **50,407** on its separate 1,024-game confirmation remains the project benchmark.
- **Historical [PPO.10](ppo10.md), different development panel (`6120000–6120127`):** at 249,856 the old CNN gained **+4,378 greedy / +6,865 sampled**, and the larger attention arm changed **−7,660 / +2,326** against their own starts. At 1M their changes were **+9,359 / +8,159** and **−5,998 / +2,593**. PPO.13 reproduced the mode split seen in attention, now within the V3 CNN architecture; it does not show which feature of the BC actor, data or resulting trajectories caused the difference. These are within-run contrasts, not paired comparisons across panels.

## Policy drift and critic calibration

Fixed-board statistics use the same 1,741 boards as PPO.10 (717 ordinary snapshots plus 1,024 held-out demonstration boards). KL is mean frozen BC→current T=1 KL, not the optimizer's local KL. The critic predicts pre-action remaining raw merge points on every 32nd visited state on each checkpoint's own complete sampled evaluation trajectories. Positive bias is overprediction. These are not action-ranking tests or common visitation distributions.

| PPO transitions | Greedy flips | KL from BC | Entropy / median legal margin | Full MC EV / bias / RMSE | 50-move EV / RMSE |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | .000 | .637 / 1.157 | −.012 / −10,242 / 13,918 | .359 / 519 |
| 249,856 | 373 | .235 | .465 / 1.985 | .097 / +1,015 / 12,935 | −21.00 / 16,734 |
| 500,000 | 425 | .343 | .456 / 2.044 | .140 / +6,785 / 11,778 | −67.79 / 20,201 |
| 749,856 | 480 | .510 | .438 / 2.228 | .210 / +778 / 11,321 | −61.21 / 17,318 |

- At 250k, KL from BC was **.235**, versus **.051** for the PPO.10 old CNN and **.114** for its larger attention actor on the same fixed board set. By 750k this CNN flipped **27.6%** of probe decisions. Local KL never triggered an optimizer early stop; the mean post-chunk KL over the last 16 committed chunks was **.00337**. These statistics show different policy movement, not a causal finding.
- The warm critic fitted its intended short horizon, not complete returns. At 750k overall full-return EV was **.210**, with early/middle/late EV **.004/.057/.154** (move phases `<192`, `192–639`, `≥640`). The trained critic was no longer fitted to the 50-move label. Better full-return calibration did not coincide with better greedy performance.

## Verification and disposition

- CPU before elevation: KBC.4 actor and historical source/game/probe hashes, legal scorer parity, real 32-transition rollout/GAE/Adam, and bitwise checkpoint restore/replay. Ten focused tests passed. CPU prep SHA-256 `5ea0d375955968e2f94cbc2a261319719b028e3959dfc5d884debaa429b961bb`.
- One guarded launch, `overnight-20261204-063915`. A fresh process reproduced the full 4,096-transition next state, rollout, GAE and minibatch permutations. Both processes recorded the fingerprint `e4b3d2b7fc70900e72e4fa0a118ef07842b387c6931eeeef697ed9ee05c1ae99`.
- Across **224 committed chunks / 10,710 Adam updates**, the learner used **8,269.86 s** (110.5 committed transitions/s). The entire guarded attempt charged **12,089.07 s (3 h 21 m 29 s)**. The watchdog rejected stale/out-of-order telemetry; Windows then recorded loss of WSL heartbeat and acknowledged shutdown. **14,155** valid samples, maximum **1,800 MHz**, peak **74 °C**; clock restore and post-restore query both exited 0. No retry.
- Local `jax_experiments/attention_pair_active/runs/overnight-20261204-063915/ppo13/`: the read-only verifier rechecked all 28 executable release pins, checkpoints and evaluation projections. `offline-closeout.json` SHA-256 `dd4f73395f400dc9b9b3432b8a08eecdbe8ffa3f88d0db1b2b4a6065b8f8a590`; last boundary SHA-256 `f3b15066bc3ca37370ceb2f49cb01a3faa51f79a9b74e45fb9659a1b36627531`. No live success result exists; weights and per-game rows stay local.
