# TPU.6 — v5e-1 hardware qualification attempt

**Initial attempt (2026-12-06): blocked before execution.** The one Colab v5e-1 assignment request for `tpu6-qual-v5e1` hit an HTTPS **read timeout (120 s)** and exited **1**. It did not return a confirmed runtime. The server-side listings before and after showed **no active sessions**. Assignment retries were explicitly disabled (`COLAB_CLI_ASSIGN_RETRIES=0`); no second request, fallback hardware or package upload was made during this invocation. There was no active runtime to stop.

**Later authorized retry:** see the [measured v5e-1 report](tpu-6-v5e.md) for the two-arm screen, full learner and replay results, and cache-only miss. The bullets below describe the initial attempt only.

## Scope and evidence boundary

- The unchanged [TPU.6L bundle](tpu-6l.md) was verified locally by SHA-256 (`699e2987b4bab3af0ba0d97968330688b0e59f01337cea2f6e16878423d70522`). It admits only original reference and selective FP32 FFN saving, **32 physical optimizer rows** and **four rollout lanes**.
- Neither isolated screen ran. Synchronized throughput, TPU numerical parity, memory and on-device FFN recomputation are **not measured by TPU.6**. The candidate was not advanced; complete learner comparison and fresh-process recovery were not run. TPU.6L's offline HLO and CPU parity evidence remain separate.
- The cache-only canary was prepared with the exact local TPU.6L minimal-fixture entry and a guard that blocks compiler fallback. A separate cache-disabled cold control was staged. Neither executed: there is **no cache hit, miss, load duration or cold-compile measurement**. The 120 s refers only to the provisioning read timeout.
- The launcher capped execution at 30 minutes from before the assignment request and recorded no accelerator worker execution. No production training or checkpoint writes occurred. Preserve **TPU.3** as the production reference.

Initial local handoff: `jax_experiments/tpu_qualification/TPU6.md` and `tpu6-colab-v5e1/operations.log`. Do not infer a qualification verdict from the initial operational failure.
