# TPU.17 fixed experiment — results and independent review

**2026-12-12 · All ten arms completed the matched screen; all four planned extensions completed.** Keep raw score, λ=.98 and Adam as the control. Replicate dual Muon, particularly its **late** effect, before choosing an optimizer. Do not promote an arm or start a long run on this evidence alone.

| Locked native policy | Greedy mean | Sampled mean (T=.5) | Greedy ≥8192 | Learner time |
|---|---:|---:|---:|---:|
| A Adam, 50M | 86,006 | 74,884 | 162/512 | 852 s |
| I dual Muon, 50M | 86,296 | 70,854 | 169/512 | 967 s |
| A Adam, 100M | 95,702 | 76,045 | 205/512 | 1,691 s |
| I dual Muon, 100M | **107,603** | **83,957** | **255/512** | 1,919 s |

**At 100M, I − A was +11,901 [6,011, 17,694] greedy and +7,912 [2,557, 13,348] sampled.** The first 50M gave no clear I advantage. The second 50M improved I more than A by 11,611 [3,242, 20,035] greedy and 11,941 [4,200, 19,637] sampled, preserving pairing across both budgets and arms. The late result also appears in online completion scores, medians and trimmed means. It is not just a few 16384 games.

Intervals describe matched game seeds for **one training realization** (training seed 1717), not training-seed variance. Locked panels were prespecified, but the many comparisons and this retrospective emphasis on I still create selection risk. A/G/H/I form a full factorial **only at 50M**. G was never scheduled to 100M. I's late advantage cannot distinguish an actor-only effect from an interaction, or estimate the benefit of adding critic Muon to an actor already using Muon at 100M.

## Evidence

- [Run provenance, integrity, actual budgets and physical compute](integrity.md) — checks against the [submitted fixed protocol](../tpu-17-fixed-experiment.md), all 418 artifacts and 170,908 learner chunks.
- [Gameplay, learning curves, reward × GAE and optimizer factorial](gameplay.md) — paired differences, 512-game distributions, secondary tiles and online counters.
- [Critic growth, prediction and policy learning](critics.md) — original telemetry plus an independent CPU evaluation of the saved models on common boards.

## Research judgment

| Question | Judgment within this run |
|---|---|
| Raw vs multi-tile | Raw better on the score objective at both λ values. Multi-tile did not compensate with higher 8192 reach. No locked terminal utility was exported, so this is not a direct test of success on that other objective. |
| λ=.98 vs 1 | .98 better in both reward families, especially sampled. λ=1 still bootstraps at 128, not full-game Monte Carlo. |
| Bounded vs standard | E improved greedy over D but not sampled. Different fitted initialization and parameterization; no bounded .98 arm. |
| Actor LR | 8e-6 passed short calibration but scored below 4e-6. Weak marginal intervals; two rates do not locate an optimum. |
| Actor Muon | G had the top 50M greedy point estimate but no clear gain over A, and lower sampled score. Its missing extension is the largest identification gap. |
| Critic Muon | H alone provided no convincing policy benefit. Much higher sensitivity, clipping and cost. H is not evidence that instability is helpful. |
| Dual Muon | Positive sampled interaction at 50M mostly offsets weak individual cells; no convincing 50M net win. I led both 100M modes despite poor old-policy value calibration. Promising, not confirmed. |
| Critic AdamW | J substantially restrained growth at effectively Adam speed. No clear score gain; plausible stability control, not an established policy improvement. |
| Beyond 50M | A also developed strong sensitivity and clipping. No numerical failure in any extended arm. Neither stability nor old-policy RMSE reliably ordered policy quality. |

## What to do next, in order

1. **Replicate the raw/.98 A/G/H/I factorial to 100M**, using common starting weights and game panels within each of at least three new, independently seeded training blocks. Vary training rollout and shuffle streams, not just evaluation seeds. Balance arm order. Freeze the rates first. Record 50/75/100M and an equal-learner-time boundary. Make the 100M I−A score contrast primary; predeclare a deployment mode or correct for both. Estimate the actor and critic effects and interaction within each seed; show all seed contrasts and between-seed spread. A paired game bootstrap cannot replace these. If one allocation is tight, first run a complete new block rather than many short screens. At observed times A/G/H/I at 100M would cost roughly two learner hours per block **if** G's early rate holds; budget setup, recovery, evaluations and safety margin separately.
2. **Include a bounded physical [`dispatch_late` comparison](https://github.com/BillXu21/2048-Decisions/blob/b2a6090e6d01641b71498ab24c541133acf5aa41/evidence/attention-review/native-fp32-schedule.md) in that allocation**, after the physical reference gate and before scientific training, if independently staged and time permits. One disposable owner, exact same raw Adam state and fixed geometry, highest matmul precision throughout, separate lower/compile/warm, at least six counterbalanced pairs, full barriers and identical audits. Measure dispatch and end-to-end time; require ≥5% median inclusive gain and ≥5/6 wins, forward/gradient/optimizer/learner parity, forced-stop and terminal fixtures, then reap and verify exact fresh recovery. Discard timing states. Budget failure skips the benchmark, not the science. Keep the original learner across treatments; CPU speed and virtual compilation do not establish a TPU gain or Muon compatibility.
3. **Identify the critic mechanism.** Log held-out on-policy complete returns, bias and residuals by game stage, fixed and current actor features, activation tails, layerwise parameter Jacobians, gradient cancellation and pre/post-clip update norms. Sample sparsely. If I repeats, compare actor Muon + critic AdamW against G/I and a lower critic Muon rate; separate displacement/learning-rate effects from optimizer choice. Preserve fresh recovery for each. Near-total clipping warrants observation, not automatic termination in isolation.
4. **Defer combining multi-tile reward with Muon.** First decide whether terminal utility, raw score or a tile tail is the goal. If utility matters, export it and test bounded .98 against signed .98 with matched critic conditioning. **Defer larger rollout/update geometry** to a separate qualification: [TPU.16](../tpu-16.md) showed throughput upside but changed batch or refresh cadence. **Defer extended production training** until replicated, equal-time results and critic safety checks justify it.

This is a read-only analysis of completed work. No training, reallocation, submission, winner promotion or default change.
