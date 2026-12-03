# Project state

| Best confirmed within project evidence | Checkpoint | Result |
|---|---|---|
| Overall learned policy | `jax_experiments/ntuple_hybrid_v3/ppo_pilot_10m/runs/cnn/SELECTED.pkl` | **50,407.04** mean on **1,024** fresh games, greedy with full eight-way D4. 51.95% reached 4096; 9 games reached 8192. |
| Afterstate TD | `jax_experiments/afterstate_td/bc_initialized/runs/td1/new_12000000.pkl` | **24,926.47** mean on **128** fresh games, 55.47% reached 2048, 6.25% reached 4096. One seed; scratch continuation, 12M new / 13,238,528 cumulative TD transitions. |

See [hashes](references/artifact_index.md), [CNN confirmation](evidence/cnn_ppo_10m.md), and [TD confirmation](evidence/td_long_horizon.md). The TD packet re-evaluated frozen PPO on its own 128 seeds (49,336.41 mean); that is the relevant direct control. The overall designation is for mean score, not rare-tile probability, single-orientation strength, or a claim of general superiority across hardware and protocols.

## What is complete and what to retain

- Search teacher and early learned critics; scratch board-to-action PPO; imitation and afterstate ablations; historical MLP PPO up to 50M with **45M** selected; three generations of neural tuple experiments; V3 BC and 10M PPO per arm; and isolated PPO optimization studies. The V3 CNN actor with full D4 is the strongest deployed configuration. Retain the reference 3-epoch/256-minibatch protocol for comparisons, not as a claim of optimality.
- TD: completed pilot, three-seed 65k screen and 262k continuation, partial matched-time follow-up (eight of nine runs), and the long scratch fallback with one guarded stop and a selected-policy confirmation. Neither MC teacher-return warm start nor the tested BC calibration/repair was accepted. Slow-refresh one-step TD is the strongest observed TD candidate, not stable by default. TD(8) is a comparison arm, not a robust winner.
- The demonstrated failure modes are orientation dependence, cross-compile argmax drift, worsening gameplay despite improved imitation loss, harmful reference anchoring and neural residual branches, fast-refresh TD overestimation, and later excessive bias even with slow refresh. See the [decision index](DECISIONS.md).

## Reproducibility and open questions

Headline arithmetic and selected checkpoint bytes were independently checked from stored files, not independently retrained or replayed. Historical reports include parity and resume checks; most architecture studies used one training seed. Missing source Git identity, absent raw V1 final arrays, and unexecuted work are recorded in the [reproduction guide](references/reproduction.md).

Possible next experiments, **not implemented here or committed plans**: compare stable one-step and longer backups over several seeds with matched starting weights and compute; evaluate Double Q-style selection/evaluation separation and verify calibration against complete own-policy returns; test joint imitation plus value/terminal calibration and compare to scratch; measure PPO gameplay benefit of epoch reuse at fixed minibatch size; audit exact compiled optimizer parity over many chunks; compare architectures under matched data and compute. Longer or full-episode PPO rollouts remain untested as a learning intervention.

## Current research handoff (2026-12-01)

- [Rollout-based policy improvement roadmap](evidence/rollout-review/README.md): test one forced-action intervention under the frozen 396k greedy actor before training a student. PPO is a historical baseline, not the active research direction.
- [Packet F](evidence/rollout-review/packet-f-attempt.md) established exact evaluator and forced-greedy replays and the scoped refill timing. [Packet F.1](evidence/rollout-review/packet-f1.md) finished GPU recovery and the 64-root pilot: one supported label in 56 on-policy roots (0/24 uniform), 1.10 labels per charged GPU-hour, and no resolved root-selection or allocation win. Do not launch broad Packet O; only a bounded, separately authorized follow-up on a specified trigger is worth considering.
- [Packet V.1](evidence/rollout-review/packet-v1.md) fit separate offline MC values. At 128 moves a cheap ridge leaf improved decisions over the raw prefix; attention did not beat ridge, and no model established noninferiority to complete terminal rollouts. No deployed value, expectimax, or TD follow-up.
- [Packet V.2](evidence/rollout-review/packet-v2.md) matched decision time on 48 fresh roots. The 128-move ridge estimate led the point estimates (+1,122 points/query vs greedy), but the interval included harm and the positive GPU-hour economics were not established. Do not scale value-assisted collection.
- [Packet V.3](evidence/rollout-review/packet-v3.md) fit separate Yeth-policy values on 752 disjoint expert games. The best value-greedy arm reached 4,258 vs unchanged BC's 31,776 on paired development seeds; expert value pretraining did not improve own-policy value fitting meaningfully. Keep BC initialization and separate continuation targets.
- [Packet V.4](evidence/rollout-review/packet-v4.md) collected 512 fresh games. Root-balanced gap supervision did not improve matched return-only decisions on 48 new audit roots; 256 versus 48 fit games at fixed row count did not improve action-gap error. No method established positive gain over unchanged greedy.
- [Packet RWD.1](evidence/rollout-review/packet-rwd1.md) audited alternate terminal targets on CPU. Retain raw score; log score is a comparison control and a bounded multi-tile probability head is exploratory. [Proposed Decision Note](.agents/notes/proposed/architecture/2026-11-30-alternative-terminal-rewards.md); RWD.2 has not run.
- [Packet RWD.3](evidence/rollout-review/packet-rwd3.md) ran four matched PPO arms to 249,856 transitions each. No alternative established an endpoint gain against either matched raw PPO or frozen BC. Retain raw score and frozen BC; no scaling, tuning, or RWD.2.
- [Packet RC.1](evidence/rollout-review/packet-rc1-pilot.md) completed ordinary- and expert-start PPO with complete returns. Expert starts collected 4.3× as many games at similar transition counts; held-out greedy gain remained unresolved. No earlier-band progression or scaling.
- [Packet RC.2](evidence/rollout-review/packet-rc2.md) resumed the expert arm to 510,907 transitions. The selected-band greedy gain did not replicate on 128 fresh source games and did not grow with training. Sampled play improved on the selected band, but ordinary greedy play regressed versus frozen BC. No progression or adoption.
- [Packet RC.3](evidence/rollout-review/packet-rc3.md) found no trained checkpoint or blend that beat frozen greedy BC over the tested grid. PPO changed relative action preferences as well as entropy, without improving held-out imitation accuracy. No updates ran.
- [Packet PPO.10](evidence/attention-review/ppo10.md) replayed the historical CNN through 500k and evaluated its archived 1M checkpoint beside a fresh 1M attention run. Both had small early greedy dips; at 1M, CNN gained 9,359 greedy points, while attention lost 5,998 greedy and gained 2,593 sampled points versus their own origins. Retain frozen greedy attention and the confirmed 10M CNN reference.
- [Packet PPO.11](evidence/attention-review/ppo11.md) used the frozen KBC.2 8M origin in three matched 250k arms. Calibrated updates drifted less, without establishing a greedy gain over BC. Verified the full primary result and endpoint grid after a watchdog stop during secondary inference. No extension or policy adoption.
- [Packet PPO.12](evidence/attention-review/ppo12-endpoint.md) completed the calibrated pair at 999,424 after an authorized resume from a [512k telemetry stop](evidence/attention-review/ppo12.md). Fresh 256-game greedy contrasts were unresolved versus both frozen BC and the PPO.11 starts; T=.25 sampled was also unresolved. T=1 sampled cells were omitted for budget. Clocks restored; no deployment or extension.

## PPO and performance handoff (2026-11-28; historical)

Start with the [PPO regression and compute review](evidence/attention-review/README.md). 5A–6C supersede the November 20 next-step list below. Neither scaled attention actor has demonstrated a greedy PPO gain; PPO.10 later found sampled gains for 1M attention. The confirmed CNN above remains the benchmark.

- [5B broad-data BC](evidence/scaled_attention_bc_2026-11-27.md): selected 396k/1M means 35,746/37,495 on BC development games. Prefer the 396k frozen checkpoint for diagnostic cost, not a claim of superior strength.
- [5A and 6A–C results](evidence/attention-review/packets.md): TF32 was fastest; 1M TF32 gameplay incomplete. Both 396k PPO arms lost greedy score by 249,856 transitions. The exact-pair retrofit did not resolve a benefit. Keep the negative results.
- [Next proposed packet](.agents/drafts/2026-11-28-attention-followup.md): evaluate frozen BC and Adam under sampled and greedy policies; then measure action-conditioned advantages before choosing a training intervention. [Efficiency](evidence/attention-review/performance.md): target differentiated actor cost and padded gameplay evaluation. No new run authorized by this review.

## Earlier handoff (2026-11-20; historical)

Read the [attention and exact-pair experiment progress report](evidence/attention_pair_2026-11-20.md) before planning new model work. This is a text-first handoff of local-agent reports, not a separate replay or independent experiment audit.

- Packet 1A/1B audited a bounded expert sample, surveyed 120 spatial cell pairs, and selected a small exact-pair lookup. Packets 2A–2B.2 implemented attention-only (A, 30,849 parameters), parameter-matched nonlookup (B, 34,181), and exact-pair memory (C, 34,182). One seed completed 249,856 PPO transitions/arm from one-epoch BC origins, with mean PPO development scores **12,274.9 / 10,529.0 / 11,086.0** for A/B/C on 128 paired games. No lookup superiority established.
- Packets 3A–3C simplified the active Windows/WSL launch and paired recovery path while preserving historical source and checkpoints. Production CUDA parity was locally reported as passing; Packet 4A later confirmed the corrected launcher's successful live exit.
- Packet 4A trained **12 BC epochs per arm**, selecting **A/e12 = 13,473**, **B/e12 = 14,676**, **C/e8 = 14,732** mean on **128 BC development games**. These selected origins have **not** undergone PPO. Performance is substantially below the earlier 4.8M-parameter CNN BC reference, but the protocols and datasets are not matched enough to isolate model capacity.
- **Next discussion, not an authorized run:** inspect the actual unique expert examples/games used by BC and consider whether model capacity (potentially ~250k–1M parameters), architectural allocation, or training-data coverage is the best lever. The proposed ~2M-transition PPO learning curve was not launched. Keep existing A/B/C artifacts and decisions; no scaling architecture or GPU budget has been approved.

The [older spatial pattern plan](.agents/drafts/history/architecture/2026-11-18-pattern-memory-and-attention.md) records the initial rationale but is not the current task list or an implemented decision.
