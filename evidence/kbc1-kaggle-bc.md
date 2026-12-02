# KBC.1 — private Kaggle behavioral cloning handoff

Local evidence for `BillXu21/2048-Decisions`, not an independent reproduction or
policy evaluation. Owner: [afterstate imitation and full D4](../.agents/notes/implemented/architecture/2026-11-18-afterstate-imitation-and-symmetry.md).

- The authenticated Kaggle CLI search for `2048 gameplay`, `2048-gameplay-dataset`,
  `yeth`, and matching personal datasets found no usable mirror. Kaggle quota
  reported 30 GPU hours available; this is not a session limit or proof of T4
  allocation.
- Source: [Yeth at `6361134`](https://huggingface.co/datasets/yethdev/2048-gameplay-dataset/tree/6361134aa2ee0fb1f9097a45775878734e21fa62).
  Yeth is the original author of the AI model, training code, and dataset.
- Local conversion matched both upstream SHA-256 digests and verified all
  **54,010,983 filtered decisions across 9,000 games**: train 48,592,790/8,100,
  validation 5,418,193/900 (decisions/games). The corrected source-to-UDLR
  mapping `[2,1,3,0]` replayed every chosen action and merge reward, every
  adjacent spawn, and terminal possibility. No duplicate game IDs or board
  trajectories. The upstream unfiltered file was not tested. Converted manifest
  SHA-256: `c5a5cae0f45f47b8bd9d6d07663f2c16d2133dbb822bff26ddce7341de3182ed`.
- Sealed RL provenance reserves 128 upstream training games and 720 upstream
  validation games. All 2M historical train rows and 40k historical validation
  rows matched the existing 5B board/action/legal arrays. The pilot sample
  contains 8M distinct decision indices covering all 7,972 eligible training
  games. A separate broad validation sample uses the 116 nonreserved games
  outside the 64-game historical panel.
- Local CPU proof (JAX 0.11.1, Optax 0.2.8) verified full-D4 legality and loss
  invariance for both existing sizes, exact next-update replay across a
  sampler epoch boundary for the 396k model, and actor-only NPZ readback.
  Jupytext rendered the private smoke notebook; nbformat validation, cell
  parity and syntax passed. Smoke v1 exposed a missing kernelspec before
  execution; staging now verifies the `python3` kernelspec.
- Kaggle dataset [`billll/2048-yeth-kbc1`, v1](https://www.kaggle.com/datasets/billll/2048-yeth-kbc1/versions/1):
  authenticated status `ready`, metadata `isPrivate: true`, all nine expected
  files listed at the local sizes. Smoke v2 reverified every payload hash
  from the notebook mount; no accelerator was used for preparation or upload.
- [Private smoke notebook](https://www.kaggle.com/code/billll/2048-kbc1-smoke)
  v2 completed on two 15,360-MiB Tesla T4s (one used), CUDA JAX 0.11.1,
  Optax 0.2.8, `highest` precision. Local/GPU legal-logit difference was
  at most `1.79e-7` for either model, with successful CE and D4 checks.
  The 1M checkpoint reproduced the next training update exactly after
  restore; both downloaded file hashes and local actor readback passed.

| 1M batch | Decisions/s (8 warmed steps) | Peak allocator (GiB, cumulative) |
|---:|---:|---:|
| 32 | 437.6 | 0.33 |
| 64 | 450.3 | 0.63 |
| 128 | 450.8 | 1.22 |
| 256 | 424.9 | 2.40 |

Batch 256 preserves the historical update count and qualified checkpoint replay.
The smoke-only rate projects roughly 5.2 hours of training before validation
and overhead; it is not a production throughput measurement.

The approved [private 1M pilot](https://www.kaggle.com/code/billll/2048-kbc1-pilot)
**completed** as version 1 on the qualified T4 configuration: 8M unique
decisions, batch 256, 31,250 updates. Training intervals totaled 6.19 h
(~359 decisions/s); final metrics appeared at 6.26 h in the notebook log,
before the soft pause. Peak JAX allocator usage was 2.39 GiB. The attached
manifest and payload hashes were reverified.
## Pilot comparison

| Processed decisions | Pilot CE, common 40k | 5B CE, common 40k | Pilot accuracy, common | Pilot CE, broad | Pilot accuracy, broad |
|---:|---:|---:|---:|---:|---:|
| 999,936 | 0.544057 | 0.547407 | 75.70% | 0.547848 | 75.46% |
| 1,999,872 | 0.519527 | 0.524537 | 76.99% | 0.524128 | 76.75% |
| 4,000,000 | 0.485535 | 0.494195 | 78.81% | 0.491197 | 78.60% |
| 5,999,872 | 0.464713 | 0.474843 | 79.80% | 0.469437 | 79.49% |
| 8,000,000 | 0.447706 | 0.455219 | 80.71% | 0.450621 | 80.47% |

Compared with [Packet 5B 1M](scaled_attention_bc_2026-11-27.md), the pilot used
the same fresh initializer and seed, batch 256, optimizer schedule and actual
step counts at each shown exposure. Both set JAX precision to `highest`;
hardware and CUDA/XLA runtime differed, and the smaller parity fixture does not
prove bitwise training equivalence. Coverage and sampling differed (8M from
7,972 games in one pass, vs 2M from 1,024 in four passes). The endpoint
CE difference was −0.007513. This is a descriptive single-seed result, not
a controlled effect of data diversity, gameplay gain, or policy selection.
The broader panel has 14,848 decisions from 116 different validation games;
no historical metric is available there.

All five actor/state download pairs passed their SHA-256 sidecars. Each actor
loaded through the unchanged `scaled_actor_checkpoint.unpack` and exactly
matched the actor tensors in the corresponding resumable state. Output:
`billll/2048-kbc1-pilot/1`, `kbc1/`; local copy:
`jax_experiments/kaggle_bc/artifacts/pilot-output/kbc1/`. No gameplay or PPO
run was started to verify these artifacts.

- Local code, configuration, and operating instructions:
  `jax_experiments/kaggle_bc/`. No local RL run was modified.
