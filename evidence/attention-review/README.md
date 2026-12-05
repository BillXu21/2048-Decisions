# 396k PPO regression: research handoff, 2026-11-28

**Update — [TPU.3 long-duration one-epoch PPO](tpu-3.md):** The eight-chip KBC.4 attention run reached 50M transitions with exact preflight restart. On 512 fresh games, the endpoint beat its frozen origin by 45.0% greedy, 48.4% at T=.5, and 50.8% at T=1. This does not isolate the schedule or change the historical CNN reference.

**Update — [Packet PPO.12 endpoint](ppo12-endpoint.md):** Exact authorized resume reached 999,424 transitions per arm. Neither calibrated policy established a fresh-panel greedy gain over frozen KBC.2 or its own 250k checkpoint. No adoption.

**Update — [Packet PPO.12 partial continuation](ppo12.md):** The calibrated pair passed exact restart and committed 512k cumulative transitions. Greedy results at 500k were unresolved versus both PPO.11 starts and frozen KBC.2. Recurrent Windows telemetry loss blocked the later milestones and fresh panel; no further launch.

**Update — [Packet PPO.11 on KBC.2](ppo11.md):** Both policy-space-calibrated arms reduced drift relative to standard PPO, but neither established a greedy improvement over the stronger frozen BC actor. Three matched 250k arms and all endpoint evaluations verified; no extension.

**Update — [Packet PPO.10 CNN replay and 1M attention](ppo10.md):** Both started with small greedy dips. The CNN gained in both modes by 250k and at the archived 1M checkpoint; large attention improved under sampling but did not recover greedy performance by 1M. Same historical highest-precision recipe for both new arms, with faster drift in attention policy probabilities; no causal architecture claim.

**Update — [PPO.13 on the Yeth-trained KBC.4 CNN](ppo13.md):** The historical CNN recipe improved sampled play but reduced greedy play at every evaluated milestone. Exact recovery passed; telemetry stopped the campaign at 913,696 committed transitions. No 1M evaluation, retry, or benchmark change.

**Update — [PPO.14 local large-batch complete episodes](ppo14.md):** CUDA recovery from nonzero Adam and all 16 paired refreshes passed. Neither raw nor log-quadratic PPO established a fresh-panel gain over frozen KBC.4. No reward or policy adoption.

**Update — [PPO.15 exact raw continuation](ppo15.md):** Reached refresh 64 at 5.37M cumulative transitions. The 512-game panel did not replicate the earlier positive refresh-16 greedy estimate or establish a further gain at refresh 64. No deployment change.

**Update — [PPO.16 higher-temperature complete episodes](ppo16.md):** T=.75 reached 21 refreshes and finished all three endpoint modes. The fresh 128-game panel did not establish a greedy or sampled improvement over frozen BC.

**Update — [PPO.17 large-batch fixed LR and long GAE](ppo17.md):** All three arms reached 2.62–2.69M transitions and completed the fresh panel. Larger LR increased policy drift; neither LR nor long GAE established better play. Final evidence was recomputed after a reporting-only failure.

**Update — [Packet 7A frozen-policy result](frozen-policy-7a.md):** Greedy fell 7,558 points; sampled change (+658) is unresolved. The positive mode interaction and fixed-board drift motivate a frozen advantage/continuation diagnostic before any training fork. The original handoff follows.

**Update — [D2 frozen advantage audit](advantage-audit-d2.md):** No checked rollout arithmetic fault. The critic is miscalibrated, but 50-/128-move action ranking beats chance even with split replicates. Full-return ranking and benefit from changed action probabilities remain unresolved; defer a training fork.

**Update — [Campaign closeout](campaign-2026-11-28.md):** The scoped 128-lane greedy evaluator passed exact parity and ran 2.09× faster. No PPO training fork was supported; UAC cancellation blocked training-efficiency measurements.

Keep the 396k BC origin for attention gameplay and the confirmed V3 CNN as the overall reference. **First compare frozen policies under both sampling and greedy play.** Both PPO arms lost greedy score. Training-game aggregates and critic warmup games are available, but neither estimates the change in expected score of two fixed sampled policies on matched games. Do not choose an optimizer or launch a long continuation on this evidence.

1. [Packet evidence: 5A, 6A, 6B, 6C](packets.md); [5B already published](../scaled_attention_bc_2026-11-27.md).
2. [Source audit, historical comparator and recovered early-game statistics](ppo.md).
3. [Performance anatomy, cost bounds, candidate changes and parity gates](performance.md).
4. [Proposed diagnostic sequence and decision rules](../../.agents/drafts/2026-11-28-attention-followup.md). These are specifications for separately budgeted work, not adopted defaults.

Scope: local source, frozen reports, saved aggregate counters and historical metrics; no new model execution. All 21 source files listed in `kernel-lock.json` matched their recorded SHA-256 in this review. The implementation tree has no source Git identity; identify inputs by run IDs, manifests and hashes. Intervals from one training seed quantify game variation only. Use the [project state](../../PROJECT_STATE.md) for selection and [experiment index](../../EXPERIMENT_INDEX.md) for earlier negative results.
