# Experiment index

Ordering follows research dependencies, not filesystem timestamps. All listed directories were found. `ntuple_hybrid/` is V1; V2 is `ntuple_fusion_v2/`, not a subfolder of V1.

| Phase / workspace packet | Historic outcome | Read |
|---|---|---|
| `2048_snake_baseline/` and `jax_experiments/` initial critic work | Search teacher retained; learned search-leaf win did not confirm; JAX port exposed action ranking and CPU budget limits | [Initial agent](evidence/initial_agent.md) |
| `jax_experiments/ppo_gpu/` | Scratch masked MLP PPO finished 52.43M transitions; far below teacher | [MLP BC and PPO](evidence/mlp_bc_ppo.md) |
| `jax_experiments/bc_imitation/`, `overnight_afterstate/` | Afterstate architecture and then capacity helped; harder labels and bounded self-learning did not resolve gains | [MLP BC and PPO](evidence/mlp_bc_ppo.md) |
| `jax_experiments/afterstate_ppo/`, `afterstate_ppo_continuation/` | Plain R3 improved; 45M selected after 50M training, not a 50M confirmation; 100M not run | [MLP BC and PPO](evidence/mlp_bc_ppo.md) |
| `jax_experiments/ntuple_hybrid/`, `ntuple_fusion_v2/` | Frozen V1 and joint V2 experiments did not improve full-D4 play; unplanned V1 overrun preserved | [V1 and V2](evidence/ntuple_v1_v2.md) |
| `jax_experiments/ntuple_hybrid_v3/` | Two 30-epoch scratch BC arms; earlier epochs selected; CNN won | [V3 BC](evidence/ntuple_v3.md) |
| `jax_experiments/ntuple_hybrid_v3/ppo_pilot_10m/` | Both completed exact cap; selected CNN 10M, hybrid 7.5M; fresh 1,024-game confirmation | [CNN PPO](evidence/cnn_ppo_10m.md) |
| `jax_experiments/ntuple_hybrid_v3/ppo_benchmarks/` | Fixed-batch timing, short CNN forks, separate optimization audit; optional frozen rollout timings did not run | [PPO optimization](evidence/ppo_benchmarks.md) |
| `jax_experiments/afterstate_td/` | One-step pilot, scratch and teacher-return warm starts for CNN and scalar lookup tables | [TD pilot](evidence/td_initial_pilot.md) |
| `jax_experiments/afterstate_td/followup_01/`, `followup_02/`, `followup_03/` | 3×3 scratch continuations; early refresh advantage reversed; one divergence stop in matched-time packet | [TD follow-ups](evidence/td_followups.md) |
| `jax_experiments/afterstate_td/bc_initialized/`, `bc_repair_01/` | BC calibration and separate head-only repair rejected; scratch fallback 26,999,808 new transitions, one arm stopped, final held-out complete | [Long-horizon TD](evidence/td_long_horizon.md) |
| `jax_experiments/expert_dataset_audit_1a/`, `spatial_pattern_survey_1b/` | Bounded expert-data audit and 120-pair D4 survey; 11-orbit exact lookup proposed; pattern associations are not gameplay effects | [Attention/pattern progress](evidence/attention_pair_2026-11-20.md) |
| `jax_experiments/attention_pair_preflight_2a/`, `attention_pair_feasibility_2b/`, `attention_pair_overnight_2b2/` | A/B/C architecture integration and short one-seed PPO; 249,856 transitions/arm, no established lookup advantage | [Attention/pattern progress](evidence/attention_pair_2026-11-20.md) |
| `jax_experiments/attention_pair_active/` | Infrastructure simplification and CUDA parity; 12-epoch one-seed BC, best selected A/e12, B/e12, C/e8; longer PPO not run | [Attention/pattern progress](evidence/attention_pair_2026-11-20.md) |
| Active Packet 5A | Timings and parity for 30.8k/396k/1M full-D4 scorers; narrow loader identified, no gameplay study | [Scale benchmark](evidence/attention-review/packets.md) |
| `jax_experiments/attention_pair_active/` Packet 5B | Scaled 396k and 1M attention BC to 8M decisions/arm; 1M had higher best development score, 396k took less time; one seed, no PPO | [Scaled attention BC](evidence/scaled_attention_bc_2026-11-27.md) |
| Active Packet 6A | Eight precision timing cells, five live gameplay cells; TF32 fastest, 1M TF32 gameplay incomplete | [Precision evidence](evidence/attention-review/packets.md) |
| Active Packet 6B | Both optimizers regressed on greedy games; 249,856 transitions/arm, no resolved optimizer difference | [PPO audit and early trajectories](evidence/attention-review/ppo.md) |
| Active Packet 6C | Matched retrofit, 999,936 new BC decisions; moving lookup table, negligible direct effect and slower updates | [Memory evidence](evidence/attention-review/packets.md) |
| Active Packet 7A | Frozen 396k comparison: greedy −7,558, sampled +658 unresolved, positive mode interaction; fixed-board drift | [Frozen policy diagnostic](evidence/attention-review/frozen-policy-7a.md) |
| Active D2 | Checked PPO handoff; critic miscalibrated, short-horizon action ranking above chance, full-return ranking unresolved; no D3 fork yet | [Frozen advantage audit](evidence/attention-review/advantage-audit-d2.md) |
| Active B1 | 128 lanes made checked 396k TF32 greedy evaluation 2.09× faster with exact per-seed parity | [Evaluator shape benchmark](evidence/attention-review/eval-shape-b1.md) |
| 2026-11-28 campaign closeout | No supported PPO fork; scoped evaluator gain only; training-efficiency GPU benchmark canceled at UAC | [Campaign closeout](evidence/attention-review/campaign-2026-11-28.md) |
| Active B2/B3 follow-up | 396k reference profile measured; fresh comparison stopped on CUDA memory fault; no learner replacement | [Training efficiency reference and stop](evidence/attention-review/training-efficiency-b2-b3.md) |
| Active isolated B2 | `save_dots` passed exact gradient/state/trace and KL-stop parity; +2.7% PPO throughput, +445 MiB allocator peak | [Selective rematerialization](evidence/attention-review/selective-remat-b2.md) |
| Active B3 | Actual rollout-score reuse changed raw critic inputs, targets and PPO state; rejected as exact replacement before timing | [Target reuse gate](evidence/attention-review/target-reuse-b3.md) |
| Active B3 bootstrap | Compact 32-board bootstrap changed targets and PPO state; rejected as exact replacement before timing | [Compact bootstrap gate](evidence/attention-review/compact-bootstrap-b3.md) |
| Combined B1/B2 | Exact update/trace and frozen rows; 266.95 → 134.23 s warm workload, mostly evaluation | [Combined fixture](evidence/attention-review/combined-efficiency-b1-b2.md) |
| Active B4 | Scalar finite checks exact on CUDA; no reproducible PPO speedup | [Host-check benchmark](evidence/attention-review/host-checks-b4.md) |
| Packet 9A | T=0.25 retained 87.1% of frozen greedy score; cooled PPO still lost 6,848 greedy points at chunk 16 and showed no resolved gain over historical Adam | [Temperature-aware PPO](evidence/attention-review/temperature-ppo-9a.md) |
| Packet F, first attempt | Exact checked development replays; refill 2.38× faster on the warm terminal fixture; recovery hit the parity-stage reserve before the root pilot | [Terminal rollout feasibility](evidence/rollout-review/packet-f-attempt.md) |
| Packet F.1 | Exact GPU recovery and 64 roots; 1/56 on-policy corrections independently supported; no broad operator trial justified | [Terminal rollout pilot](evidence/rollout-review/packet-f1.md) |
| Packet V.1 | Offline afterstate MC fit; 128-move ridge leaf improved over raw prefix on paired holdout, but full-rollout noninferiority and attention gain unresolved | [MC value feasibility](evidence/rollout-review/packet-v1.md) |
| Packet V.2 | Fresh 48-root matched-wall-time test; 128 + ridge led the point estimates but did not establish a positive gain per GPU-hour | [Matched-time value-assisted rollouts](evidence/rollout-review/packet-v2.md) |
| Packet V.3 | Separate expert MC fit; value-greedy play regressed heavily and own-policy initialization transfer did not improve meaningfully | [Expert MC values](evidence/rollout-review/packet-v3.md) |
| Packet V.4 | 512 fresh own-policy games and independent 48-root audit; neither explicit gap supervision nor wider equal-row sampling established a decision benefit | [Action-aware MC values](evidence/rollout-review/packet-v4.md) |
| Packet RWD.1 | CPU audit of saved terminal utilities; next-tile success saturated and no replacement for raw score earned promotion | [Alternative terminal targets](evidence/rollout-review/packet-rwd1.md) |
| Packet RWD.3 | Four matched Adam arms completed 61 chunks; alternative objectives did not establish an endpoint gain over raw PPO or frozen BC | [Alternative-reward PPO](evidence/rollout-review/packet-rwd3.md) |
| Packet RC.1 | Authorized retry completed two matched complete-episode PPO arms; expert starts improved collection throughput but did not clear the held-out greedy progression gate | [Reverse curriculum pilot](evidence/rollout-review/packet-rc1-pilot.md) |
| Packet RC.2 | Exact expert-start extension to 511k transitions; fresh-panel greedy result flat, sampled selected-band score improved, ordinary greedy regressed | [Expert-start extension](evidence/rollout-review/packet-rc2.md) |
| Packet RC.3 | Evaluation only; no temperature or BC/PPO blend beat frozen greedy BC, and fixed-board changes were not just sharpening | [Post-training behavior](evidence/rollout-review/packet-rc3.md) |
| Packet PPO.10 | CNN replay through 500k, archived 1M CNN, and 1M new attention transitions: small first dips in both; later CNN gains in both modes, attention gains only under sampling | [Matched PPO comparison](evidence/attention-review/ppo10.md) |
| Packet PPO.11 | Three KBC.2 arms to 249,856; smaller updates reduced drift but did not establish greedy improvement; watchdog stopped secondary inference after the endpoint grid | [Policy-space calibration](evidence/attention-review/ppo11.md) |
| Packet PPO.12 | Exact continuation of the two calibrated arms to 512,000 committed; 500k greedy result unresolved. Watchdog stopped before later milestones or the fresh panel | [Partial continuation evidence](evidence/attention-review/ppo12.md) |
| Packet PPO.12 endpoint | Authorized exact 512k resume to 999,424; five fresh greedy and three T=.25 cells, no established gain vs. BC or 250k starts | [Completed endpoint evidence](evidence/attention-review/ppo12-endpoint.md) |
| Packet RWD.4 | Two continuous tile rewards reached 196,608 matched transitions; terminal audit stopped both before trained gameplay | [Partial reward comparison](evidence/rollout-review/packet-rwd4.md) |
| Packet RWD.4 repair | Exact audit-only resume to 262,144; 250k greedy gains unresolved; separate telemetry stop blocks fresh panel | [Audit repair and partial comparison](evidence/rollout-review/packet-rwd4-repair.md) |
| Packet RWD.5A | CPU survey of 15 rewards on 640 complete archived games; better value prediction did not establish better action rankings; no PPO nominee | [Offline reward-family survey](evidence/rollout-review/packet-rwd5a.md) |
| TPU.1A | Colab v5e-1 correctness and component timing passed; differentiated actor dominated, 32 lanes outperformed wider rollout cells, and cold-compile budget stopped before a full PPO chunk or recovery | [Single-device TPU qualification](evidence/attention-review/tpu-1a.md) |
| Packet PPO.14 | Exact local complete-episode recovery; 16 paired refreshes, with no established fresh-panel greedy or sampled gain for either objective | [Large-batch complete-episode PPO](evidence/attention-review/ppo14.md) |
| Packet PPO.15 | Exact raw continuation to refresh 64 (5.37M); 512-game greedy and sampled panels did not establish replication or added improvement | [Raw continuation and pre-start closeout](evidence/attention-review/ppo15.md) |
| Packet PPO.16 | T=.75 complete-episode PPO reached 21 refreshes; all 128-game endpoint modes finished without a resolved gain | [Higher-temperature PPO](evidence/attention-review/ppo16.md) |
| Packet PPO.17 | Three ≥2.62M large-batch arms, exact recovery and complete fresh endpoint; no resolved LR or long-GAE gameplay gain | [Fixed-LR and long-horizon comparison](evidence/attention-review/ppo17.md) |

## Evidence labels

- **Recomputed:** arithmetic from existing per-game records or measured checkpoint bytes, with no new inference. See [reproduction](references/reproduction.md) for exact scope.
- **Reported:** historical measurements with a traceable local report, log, config, or summary. A source audit is not a new independent run.
- **Exploratory:** screens, checkpoint selection, partial records, diagnostic replays, short slopes, and single- or few-seed comparisons. Intervals over game seeds are not intervals over training seeds.
- **Hypothesis / proposed:** plausible explanations or possible new tests, not results. “Unverified” means local evidence is missing, inconsistent, or not sufficient to establish the claim.
