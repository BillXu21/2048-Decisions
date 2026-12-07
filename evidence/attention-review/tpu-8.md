# TPU.8 — Single-chip workload geometry audit (blocked)

**No TPU.8 benchmark ran. Keep [TPU.3](tpu-3.md) as the production reference.** On Dec 6 local time (Dec 7 UTC), the single Colab v5e-1 assignment request timed out waiting for an HTTPS response (**120 s**, CLI exit **1**). Colab listed no active sessions before or after the request. No runtime was confirmed, there was nothing to release, and no bundle was uploaded. There was no retry or fallback. TPU.7's Kaggle run was left untouched.

The private audit bundle was sealed and verified locally (58 payloads, SHA-256 `b42aa456fbbcfd5450bb398519b8f28928d93f2bcaae821f14015e359ca30224`). CPU preflight passed the BF16 score and D4 checks for both actors, exercised a small one-epoch PPO case with the original actor, and verified an actual-row-weighted PPO tail and a five-row BC tail. These checks validate parts of the audit implementation; they are not TPU timing, memory, or fresh-process recovery evidence.

Open work: resident-lane and physical-batch curves, hardware accumulation and complete-learner comparisons, and exact hardware replay. No preferred geometry or eight-chip throughput projection is reported. The local runbook and allocation log are in `jax_experiments/tpu_qualification/TPU8.md` and `jax_experiments/tpu_qualification/tpu8-colab-v5e1/operations.log`.
