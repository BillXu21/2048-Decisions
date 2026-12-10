# TPU.17 — Final comparison-budget reduction

This supersedes the comparison budgets in the [v4 pre-submission packet](tpu-17-campaign.md). The five treatments, input actor, calibration gates, native reference geometry, and physical admission remain unchanged. No Kaggle submission or accelerator allocation.

## Comparison and extension

- Screen all eligible reward/GAE arms to **50M** each with the existing 25M development cadence. Advance the top two plus raw A (two total if A is already included) to **100M**, then retain **50M** per admitted optimizer branch. Continue the selected healthy configuration or qualified fallback to the measured shutdown deadline; there is no extension row target.
- Reuse the paired greedy confidence intervals after additional development confirmation. If a challenger just outside the top two is still inconclusive against the second-place arm, train the two provisional incumbents and the first ranked close challenger to one matched **75M** rung, only if affordable. Re-rank on common endpoints at the same budget. If the endpoint comparison is incomplete, keep the previous comparable order among valid arms. No locked-panel use.
- The 75M rung and optional AdamW are subject to observed learner service, expected dev-evaluation cost, the checkpoint/shutdown reserve, and at least **20 minutes** for productive extension. The 20-minute allowance governs optional admission; it is not a new stop rule. The **8h50m**, **17 GB target**, and **20 GB hard** limits are unchanged. Before an optional rung, the revised matched stages save **350–400M planned transitions** versus v4, assuming the same number of promoted arms and optimizer branches. This is budget arithmetic, not a throughput estimate.

## Optimizer scope

Retain unchanged Adam and independently calibrated higher-LR Adam; keep optional critic AdamW (`.01` on matrices/kernels, no bias decay) when the time gate fits. [Packet 6B](packets.md) changed only named actor attention/FFN matrices while the critic remained Adam. The existing pilot does not route TPU.17's five HWIO convolution kernels or its dense critic matrices, and its actor relative-update LR calibration does not qualify a critic LR. A real critic Muon branch needs explicit HWIO flattening/group checks, mixed-optimizer initialization and counter/schema support, independent critic LR calibration and exact replay. To avoid delaying this packet, **critic Muon is not admitted or packaged**; no critic Muon measurement is inferred.

## Sealed v5 packet

Directory: `jax_experiments/tpu_qualification/tpu17-stage-v5/`. The local profile and production plan are serialized separately by the exact notebook entrypoint.

| Artifact | SHA-256 |
|---|---|
| Source ZIP, 86 payloads | `ab1eb912d15a3fb2e15c675622aebc91cda4bcea1923e434f2eaddf939e222c1` |
| Notebook | `7d29fe242033915af22e3bbbc4132a92ac426b1982d5245ccc75ddd8bf6f66a7` |
| Kernel metadata | `deb955a6d1b40b883b0525a21caa4b4e7e4648442d233d4ca6a84da92a8a843d` |

## Exact-notebook WSL smoke — passed

- Two focused checks passed: frozen production budgets and refusal to spend protected time on a close rung when the measured estimate exceeds the remaining time. The v4/v5 inventory diff has exactly two changed payloads, `tpu17_campaign.py` and `tpu17_contract.py`; learner, runtime admission, checkpoint writer, and pinned inputs are byte-identical.
- The exact v5 notebook ran **773.36 s (12m53s)** with two virtual CPU devices. All five arms ran real chunks. Tagged injected dev scores left **C and D** tied across two common panels; **B, C and D** ran the extra matched rung. D was retired only after the additional common endpoint. **B, C and A** advanced; an injected nonfinite C boundary was quarantined. The scores exercise control flow, not treatment quality.
- Unchanged Adam, higher-LR Adam (`8e-6` on this reduced fixture), and optional critic AdamW each ran a matched real chunk from shared **Adam 48**. The fitter, common calibration, and gated branch logic still used real arrays and training. Two fresh-process replays matched **198/198** leaves from Adam **16** and **48**. Optional numerical/evaluation failures and the original interrupted-copy fault were isolated. A real extended optimizer chunk ran before simulated rejection of experimental paths, then a real raw-fallback chunk and a simulated deadline.
- **16 actual learner chunks / 16,384 transitions** excluding gates. The independent verifier rehashed **84 artifacts**, including **30 checkpoint records** (14 full, 16 actor-only), checked separate smoke/production budgets and measured **450,933,341 output bytes**. Peak destination accounting was **473,265,552 bytes** under the test's **580 MB target / 650 MB hard** caps. Final checkpoint drain and rehash took **8.40 s**. The exact campaign uses synchronous fallback after the injected async fault; asynchronous overlap remains supported by the [TPU.17L component test](tpu-17l.md), not measured on TPU here.

Local receipts: `jax_experiments/tpu_qualification/tpu17-notebook-smoke-v5/{verified-summary.json,working/events.jsonl,working/chunks.jsonl.gz}`. **Recommendation:** ready for a separately authorized gated launch of **v5**, not qualified on physical v5e-8. Physical raw parity, fresh replay, actual `/dev/shm`/RAM/disk checks, and on-device calibration remain gates; no production or Muon claim.
