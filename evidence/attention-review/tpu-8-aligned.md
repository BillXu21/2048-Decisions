# TPU.8 — Geometry and aligned architectures: hardware blocked

**No hardware benchmark ran. Keep [TPU.3](tpu-3.md) as the production reference.** The [earlier TPU.8 geometry packet](tpu-8.md) and this aligned-actor follow-up are separate attempts. The follow-up used the sealed TPU.9L-derived bundle, SHA-256 `0a9819a5875aeb7202e07f0dd3e2eb817237e400583ac02034b5ba89c156c22d`.

| Authorized aligned attempt (UTC) | Colab outcome |
|---|---|
| 2026-12-07 03:51 | v5e-1 assignment POST hit a 120 s HTTPS read timeout; CLI exit 1 |
| 2026-12-07 16:45 | v5e-1 assignment POST returned **Service Unavailable**; CLI exit 1 |

Each invocation issued one request with automatic assignment retries disabled. Both post-attempt server listings showed no active sessions. No runtime was confirmed, no bundle was uploaded, and no fallbacks, benchmark workers, hardware artifacts, production training, or checkpoint changes occurred. Kaggle TPU.7 was untouched. Raw operations logs and the bundle remain private.

## Offline large-batch safety screen

The CPU-hosted virtual v5e compiler produced 27 exact-shape results and pruned nine 2048-row cases using projected memory requirements. Inference, actor gradient, PPO+Adam and BC+Adam compiled for all three architectures at 512 and 1024. At 2048, matched and single-head inference and single-head PPO+Adam compiled. Pruned cases are not compiler failures or measurements.

| PPO+Adam estimated allocated bytes excluding aliases (GiB) | Physical 512 | 1024 | 2048 |
|---|---:|---:|---:|
| Original | 4.74 | 8.00 | Pruned |
| Matched 128-wide, two heads | 2.79 | 5.13 | Pruned |
| 128-wide, single head | 2.74 | 4.53 | 9.00 |

These are compiled argument, output and temporary bytes minus aliases, not observed allocator peaks or execution evidence. A CPU lowering check also confirmed that a direct p512 complete PPO graph uses a true p512 gradient rather than splitting into p256 pieces. Neither check establishes hardware throughput, recovery, an optimal BC/PPO batch, or a distributed recommendation.

Local handoff: `jax_experiments/tpu_qualification/TPU8R.md`, `tpu8r-memory-screen/status.tsv`, and the operations logs under `tpu8r-colab-v5e1/` and `tpu8r-colab-v5e1-retry/`.
