# Packet 5B — scaled attention behavior cloning

**Status:** Exploratory, one training seed; summarized from verified local run records, not independently retrained for this publication. No PPO or final confirmation games were run.

## Protocol

- Two attention-only afterstate actors from Packet 5A: 396,081 parameters (two blocks, width 112) and 1,038,849 (three blocks, width 160). Both used full eight-way D4 scoring, the same initialization seed (`202611181`) and minibatch order, the same expert-action cross-entropy objective, and the original BC optimizer schedule at batch size 256.
- Both made four passes over **2,000,000 distinct decisions from 1,024 games**. The separate validation split contained **40,000 decisions from 64 disjoint games**. The pinned source is [Yeth's 2048 Expert Gameplay Dataset](https://huggingface.co/datasets/yethdev/2048-gameplay-dataset/tree/6361134aa2ee0fb1f9097a45775878734e21fa62). Credit to Yeth for the original AI model, training code, and dataset.
- The same 128 development games were used at all checkpoints (seed base `6110000`, matching Packet 4A). Select each arm by highest mean gameplay score, breaking ties toward the earlier checkpoint. Report actual processed decisions after rounding down to full minibatches.
- The overnight attempt resumed the 396k actor at 4,000,000 decisions and the 1M actor at 999,936, restoring the optimizer and ordering state without repeating committed evaluations. Training-order fingerprints matched at all common checkpoints. No additional seeds or lookup architecture changes.

## Equal exposure and paired scores

Score is mean on 128 games. `≥8192` counts games reaching that tile out of 128. The paired interval resamples game seeds, not training seeds; it does not adjust for repeated looks or checkpoint selection.

| Decisions processed | 396k score | 1M score | 396k / 1M validation CE | 396k / 1M ≥8192 | Paired mean, 1M − 396k (95% game bootstrap) |
|---:|---:|---:|:---:|:---:|---:|
| 160,000 | 13,841 | 16,161 | 0.66566 / 0.64959 | 0 / 0 | +2,320 [+250, +4,441] |
| 499,968 | 18,198 | 17,741 | 0.59108 / 0.57078 | 0 / 0 | −458 [−3,472, +2,705] |
| 999,936 | 20,392 | 22,842 | 0.56944 / 0.54741 | 0 / 0 | +2,450 [−1,407, +6,478] |
| 1,999,872 | 23,278 | 24,333 | 0.54776 / 0.52454 | 0 / 0 | +1,056 [−2,823, +4,833] |
| 2,999,808 | 26,898 | 29,231 | 0.53129 / 0.50920 | 0 / 1 | +2,332 [−2,434, +7,176] |
| 4,000,000 | 28,510 | 32,014 | 0.51766 / 0.49420 | 0 / 1 | +3,504 [−1,171, +8,292] |
| 4,999,936 | 33,258 | 33,513 | 0.50649 / 0.48197 | 3 / 2 | +255 [−5,558, +6,251] |
| 5,999,872 | 33,119 | **37,495** | 0.49761 / 0.47484 | 1 / 1 | +4,375 [−877, +9,575] |
| 6,999,808 | **35,746** | 35,717 | 0.48925 / 0.46571 | 4 / 3 | −28 [−6,490, +6,234] |
| 8,000,000 | 34,164 | 36,346 | 0.48250 / 0.45522 | 2 / 2 | +2,182 [−3,176, +7,677] |

Mean online training cross-entropy over each successive interval: **396k** 0.72798, 0.61798, 0.57487, 0.55544, 0.53196, 0.51801, 0.50299, 0.49372, 0.48082, 0.47556; **1M** 0.71504, 0.60227, 0.55563, 0.53295, 0.50618, 0.49074, 0.47180, 0.46268, 0.44542, 0.44015. Neither arm reached 16384.

## Equal time and interpretation

- The 396k actor reached its selected checkpoint in **111.65 charged minutes**, when the latest measured 1M checkpoint scored **29,231** at ~3M decisions. The 1M actor first exceeded 35,746 at its selected checkpoint after **213.87 charged minutes**. At 8M, the totals were **126.92 and 284.43 minutes**, respectively. Charged time includes per-arm initialization, training, validation, gameplay, and checkpoint work, but excludes shared data preparation and time spent running the other arm.
- Selected 1M minus selected 396k: **+1,749 paired mean**, 95% game-bootstrap interval **[−4,492, +7,602]**, 70 wins and 58 losses. The larger actor had lower loss at every checkpoint, but both actors' scores fell after their selected checkpoints while loss kept improving. The 1M actor met the prespecified plateau rule at 8M (two successive checks without a 1% gain over the rule's current reference); the 396k actor hit the exposure ceiling without meeting it.
- **Recommendation, not a decision or confirmed ranking:** prioritize the selected 396k actor for a separately authorized first PPO pilot. The larger actor may benefit from more compute, but the observed score advantage is uncertain and costly. Further passes on the same BC corpus are lower priority than testing PPO or studying demonstration diversity separately.

## Provenance and operations

- Implementation workspace: `jax_experiments/attention_pair_active/`. Original attempt `overnight-20261127-024930`; continuation `overnight-20261127-054706`. Local `RESULT.md` and `CURVES.md` retain the full tables and artifact references. All 20 full-state checkpoint hashes and both selected actor hashes were verified locally. No files containing weights, datasets, or raw logs are included here.
- The continuation lasted ~5h 05m under the verified 1800 MHz cap. There was no recorded cap violation; peak temperature was 77°C in the continuation and 79°C across both attempts. The training worker exited 0. The Windows owner restored default clocks but returned 1 for lost heartbeat during CPU finalization after the training children exited. The result verified afterward. The finalizer was moved into a supervised child in a later local change; it had CPU regression coverage, not a repeat live UAC run.
