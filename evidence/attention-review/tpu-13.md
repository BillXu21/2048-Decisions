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
