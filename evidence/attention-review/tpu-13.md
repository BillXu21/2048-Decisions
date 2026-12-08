# TPU.13 — Kaggle native-orientation PPO qualification

**Status at submission (2026-12-08 07:31 UTC): accepted, not hardware-qualified.** One private Kaggle version (`billll/2048-tpu13-native-ppo/1`) was pushed for a `TpuV5E8` slice with a server timeout of 14,400 seconds. The account reported **18.75 TPU hours remaining** immediately before the push. This is a quota snapshot, not accelerator consumption. No second submission or Colab request is authorized.

## Provenance and local admission

- The starting actor is the final **original** KBC.8 actor, SHA-256 `7d3efd6bbb4747511cf439acfb7421095d6e3c78652696cbbf75180b1df644b2`: **52,677,632 exposures**, **47,847,400 unique examples**, historical validation CE **0.3136243183374405** on 40,000 decisions. The packet loads actor weights only. PPO starts from zero Adam counts after fitting the unchanged full-D4 critic on trajectories from the selected policy.
- The frozen TPU.3 endpoint is independently pinned to `a6bb842395c9e7f4e530d88a3739320b2a6fe08a401be9f428223101fee88dfc`; its published production executable and reference weights are unchanged. The same-session full-D4 control on KBC.8 is distinct from that historical learning run.
- The notebook sealed **74 source inputs**, ZIP SHA-256 `68ba4b303edca37bed5cf1179035df31fcde8499731a8a9e2c872abc0568f86e`, notebook SHA-256 `643be2236aaecde841383513a52463923719c794f54af92aee6d3a578290553d`. Jupytext structure, source hashes, import resolution, and submission metadata were checked locally.
- The new two-virtual-CPU-rank test passed actual fixed-view PPO gradient reduction, FP32 accumulation at physical/effective 64/128 per rank, pmean-before-clip, forced KL stop, agreement across replicas, complete-game evaluation, and fresh-process **197/197** byte-exact recovery leaves from nonzero actor and critic Adam. The full-row native FP32 behavior probe gave KL `4.08e-10` and maximum probability error `1.22e-5`; the preserved two-row ratio probe gave `3.81e-6` maximum error. These are **not physical TPU results**.

## Predeclared hardware decision

- Qualify a same-session full-D4 control. Screen native stock BF16, targeted FP32 attention, targeted FP32 QKV plus attention, and native FP32 as needed against same-orientation controls. Prefer native only after both distributed parity and fresh-process replay and a ≥5% synchronized speedup at matched geometry. Use only qualified full D4 if native cannot meet the gate. If the engineering gates or the selected policy's calibration and exact recovery do not pass, do not train.
- Start at 8 chips, 4 lanes and 32 physical/effective rows per chip, horizon 128, global effective batch 256. Geometry screens measure synchronized complete-learner execution and actual optimizer steps; strong scaling fixes global work and weak scaling fixes per-chip work. Larger physical/effective batches are not treated as identical global-256 PPO. Selected geometry must qualify again. Compiler memory is admission evidence, not speed evidence.
- Use complete development games for frozen native/full-D4 comparison and temperature trials, including `.5`; use separate critic and LR development data. Reserve the sealed fresh **512-game** greedy/sampled endpoint panel and export time before training. No held-out selection, tree search, random augmentation, or promotion of early checkpoints on score fluctuations.
- The packet keeps the one-epoch, raw merge reward `/128`, γ=1, λ=.98, actor clip `.5`, ratio `[.85,1.15]`, KL-prefix `.02` and critic LR `3e-4` PPO contract. It seals milestones and periodic recovery state while training, and retains completed files on bounded failures. The read-only monitor downloads the pinned version and independently checks file hashes, checkpoint and replay receipts, training counters, and paired endpoint score intervals.

**Pending:** physical precision, geometry, throughput, fallback, calibration, training, fresh games, independent verification of remote artifacts, and actual TPU consumption. The accepted submission does not change the implemented TPU.3 decision.

## 2026-12-08 17:19 UTC — still queued

- The local read-only monitor timed out without a terminal receipt. A separate read-only check of **the same `/1` version** returned `KernelWorkerStatus.QUEUED` about **9 h 48 min after submission**. Kaggle returned no run log.
- TPU quota was unchanged at **1.25 h used / 18.75 h remaining** at Kaggle's reported precision. There is no evidence of accelerator allocation, hardware qualification, training, or downloadable results. This is a queue blocker, not a numerical or learning result.
- The original version remains queued. No cancellation, resubmission, or Colab request was made; TPU.3 remains unchanged.

## Terminal result — engineering fallback passed; no production

Kaggle later marked the same `/1` version **COMPLETE**. The independent local verifier matched the submitted manifest and verified **34 exported files**, including the frozen KBC.8 origin, engineering receipts, and exact-replay leaf hashes. The notebook sealed its export at **622.94 s (10 min 23 s)**. Kaggle quota moved from **1.25 h to 1.43 h used** (**+0.18 h** on the account meter; **18.57 h remaining**). `COMPLETE` indicates the notebook exited normally, not that the training gates cleared.

| Actor execution on KBC.8 | Physical v5e-8 verdict |
| --- | --- |
| Full D4, stock BF16 | Score/D4 gates passed. The component gate failed on probability error `0.04101 > 0.004`, actor-gradient relative L2 `0.04658 > 0.02`, critic update max error `1.656e-4 > 3e-5`, and actor Adam relative L2 `0.04508 > 0.04`. This is not a re-test of the original TPU.3 actor. |
| Fixed native, stock BF16 | Score error `0.56475 > 0.25`; behavior KL `0.04389 > 0.03`. |
| Fixed native, FP32 attention | Behavior KL `0.01501` passed, but score error `0.43511 > 0.25`. |
| Fixed native, FP32 QKV + attention | Behavior KL `0.01182` passed, but score error `0.36733 > 0.25`. |
| Fixed native, FP32 | Same-view stock oracle, distributed reduction and clipping, forced one-step KL stop, replica agreement, and rollout density passed (KL `9.02e-9`, max probability error `9.48e-6`). The per-stage deadline expired after compiling the complete learner, before any benchmark chunk or fresh-process witness. This is a timeout, not a native FP32 numerical failure. |
| Full D4, FP32 | Only engineering-qualified configuration: **197/197 exact leaves** in a fresh process starting at nonzero Adam count **336**. **15,377 synchronized / 14,965 host-inclusive warm transitions/s** over 20 measured chunks, **81,920 transitions and 320 optimizer steps**, at 8 chips × 4 lanes, h128, physical/effective 32 per chip, global effective 256. Not a training-wall rate or a native speed comparison. |

No qualified native throughput or replay meant the geometry and scaling sweeps were not entered. The supervisor selected full-D4 FP32 at the anchor for development calibration. No predeclared temperature met **both** ≥85% greedy retention and ≥5% non-greedy moves on the frozen KBC.8 actor:

| Temperature | Full-D4 mean score | Greedy retention | Non-greedy moves |
| ---: | ---: | ---: | ---: |
| Greedy | 79,594.38 | 100% | 0% |
| .10 | 74,250.69 | 93.29% | 1.53% |
| .25 | 73,619.06 | 92.49% | 3.61% |
| .50 | 62,944.88 | 79.08% | 6.71% |
| 1.0 | 42,759.94 | 53.72% | 13.67% |

### Frozen KBC.8 paired development games

The same **64 complete development games** per setting were independently compared from downloaded per-game records. Both orientations used FP32 on the same weights. Intervals are paired 95% bootstrap intervals (10,000 resamples). These are frozen-policy results, not a verdict about retraining native.

| Play | Native mean | Full-D4 mean | Native minus full D4 (95% CI) | Median moves, native / full | Games reaching 2048, native / full |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy | 2,542.50 | 79,594.38 | −77,051.88 [−89,654.47, −65,254.37] | 207.5 / 3,521.5 | 0 / 58 |
| Sampled, .50 | 2,837.19 | 62,944.88 | −60,107.69 [−68,736.13, −52,004.24] | 226.0 / 2,770.5 | 0 / 55 |

In greedy play, a unique maximum was in a corner on **9.8%** of native transitions versus **57.8%** for full D4; conditional on adjacent moves both having a unique corner maximum, the corner switched on **0.80%** versus **0.014%** of pairs. These describe the completed development games, not causes of the score gap.

**Stopped as designed at the temperature gate:** zero production transitions or checkpoints; critic warmup, LR calibration, calibrated recovery, the matched control, and the locked 512-game panel were not run. No TPU.3 change or resubmission. If another campaign is separately authorized, the evidence favors first testing a finer full-D4 temperature grid between `.25` and `.50` on development data, rather than assuming native's cheaper computation offsets the frozen gameplay deficit. The current data do not establish that any intermediate temperature passes.
