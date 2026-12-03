# RWD.4 — Continuous tile objectives: warmup and partial PPO

**Follow-up:** The [authorized audit repair and resume](packet-rwd4-repair.md) confirmed the FP32 accumulation failure mechanism and reached the 250k evaluation. A separate telemetry fault prevented full completion.

**Stopped before the first trained gameplay milestone.** Both arms passed fresh-process CUDA recovery and committed **196,608 matched transitions**, then a float32 terminal telescoping check failed. Log-quadratic utility was nonzero on every observed move but had very small late increments; log top-three remained sparse. No trained policy or final critic comparison was completed.

## Protocol

Both arms start from frozen 8M KBC.2 (`a503106c…04dfde`). Retain PPO.12 C: T=.25, actor LR `1e−6`, independent historical critic LR `3e−4`, γ=1, λ=.98, 32×128 rollout, minibatch 256, three epochs, full D4, explicit TF32 actor and highest-precision critic, same seeds, Adam and clipping/KL safeguards. Archived PPO.12 C is a sealed read-only reference, not a live arm.

- Top-three is `log2(sum(three largest tile values))`; quadratic is `0.5·log2(sum(tile value²))`. Empty cells contribute zero. Rewards are signed pre-action→post-spawn differences, including terminal moves and excluding resets. Integer mass differences precede `log1p`; small increments are not clipped. The squared mass uses two integer limbs to preserve low bits before division. Separate FP32 episode accumulators audited telescoping during training; those sums were not learner inputs.
- Both critics were separately fit from the same random initialization, with 64 complete frozen T=.25 games, 56 fit / 8 validation, and the historical eight-epoch truncated-50 procedure. The 140,475 decisions split **124,100 / 16,375**. Fixed divisors equal the fit-only transformed 50-move target RMS divided by the raw `/128` target RMS (**12.08349**). No raw critic weights were reused.
- Development seeds `6120000–6120063`; fresh gameplay seeds `8316000–8316255` and independent common-tape seeds `8317000–8317031` were locked but not reached. No historical final seeds ran.

## Common warm trajectories

All three targets below use the **same boards and actions**. Phases are move indices <192, 192–639 and ≥640; magnitudes are in native objective units.

| Objective | Exactly zero, all | Zero, early / middle / late | Median nonzero, all | Median / p95 nonzero, late | SD of full remaining return |
|---|---:|---:|---:|---:|---:|
| Raw score | 26.19% | 30.17 / 25.35 / 25.93% | 8 | 8 / 72 | 29,811 points |
| Log top-three | 97.03% | 85.03 / 97.11 / 98.48% | .12553 | .03477 / .19265 | 1.506 |
| Log quadratic | **0%** | 0 / 0 / 0% | `7.41e−6` | `2.49e−6 / 3.13e−4` | 1.547 |

No negative increments occurred on this tape or in the committed training rows; the implementation preserves signed differences. Quadratic is dense by exact nonzero count, but most late increments are tiny. The smaller numerical full-return SD than raw score is in different units and cannot establish better predictability.

| Warm critic | Fixed divisor | Selected epoch / val MSE in network units | Held-out 50-step EV / RMSE÷SD | Held-out full-return EV / RMSE÷SD | Full-return bias |
|---|---:|---:|---:|---:|---:|
| Top-three | .03203076 | 8 / .0005978 | .957 / .208 | .298 / 1.200 | −1.302 |
| Quadratic | .03516554 | 8 / .0011860 | .917 / .288 | .289 / 1.188 | −1.303 |

The warm critics fit the shorter target, not the full return. Full-return SDs were **1.515 / 1.556** and RMSEs **1.818 / 1.849** (top-three/quadratic) on the 8 held-out games; both underpredicted on average. These are comparisons between the warm transformed critics, not against a raw critic fit on the same rows. No independent post-training calibration ran.

## Matched committed training

Both arms committed **48 chunks / 2,304 Adam updates**. Nonzero medians below are count-weighted averages of per-chunk quantiles, not pooled raw-row quantiles.

| Diagnostic through 196,608 transitions | Top-three | Quadratic |
|---|---:|---:|
| Exactly zero, all moves | 96.53% | 0% |
| Exactly zero, early / middle / late | 84.76 / 97.07 / 98.49% | 0 / 0 / 0% |
| Late nonzero magnitude, average chunk median | .04908 | `3.91e−6` |
| Mean post-chunk behavioral KL / TV | .000508 / .00482 | .000489 / .00470 |
| Mean actor gradient norm / ratio clip fraction | 5.247 / .478% | 5.196 / .457% |
| Mean relative actor L2 change per chunk | .0120% | .0119% |
| Unnormalized GAE mean / SD (native units) | .0362 / .1180 | .0412 / .1465 |
| In-chunk bootstrapped fit EV | .959 | .930 |
| Completed training episodes | 90 | 68 |
| Charged chunk cost / throughput | 1,150.43 s / 170.9 transitions/s | 1,138.13 s / 172.7 transitions/s |

All actor gradients exceeded the global norm limit; no chunk hit the KL early stop. Both objectives produced similar measured KL at the same LR. No trained fixed-board drift or imitation audit was saved. Frozen BC on the 64-game development panel scored **46,684** (median **34,956**), lasted **2,244** moves on average, and reached ≥2048 / ≥4096 / ≥8192 in **44 / 25 / 5** games. Mean top-three mass **4,311**, log top-three **11.7882**, squared mass **14,050,219**, quadratic log **11.2886**. No trained-arm gameplay outcomes exist for comparison with these values.

## Stop, diagnosis and verification

- Shared warm verification passed: max float64 terminal telescoping error **`1.07e−14 / 6.04e−14`**; summing FP32 increments in float64 gave **`1.27e−7 / 1.40e−7`**. Committed CUDA FP32 episode totals showed quadratic residuals up to **`1.87e−4`** on top-three-policy paths and **`1.71e−4`** on quadratic-policy paths. An uncommitted chunk then hit the `2e−4` terminal limit. No failing trace was retained, so the precise failing transition and component cannot be identified.
- CPU readback of the sealed states found quadratic running-sum error **`1.94e−4`** on a live game at 2,573 moves. A separate FP32 fixture adding 4,096 increments of `7e−8` to a total of 10 lost all **`2.87e−4`** of the increase. This supports rounding in the audit accumulator as the likely mechanism, not a demonstrated failure in each reward increment. This packet did not change the check or retry.
- `overnight-20261203-062740`: one elevation, **3,422.20 s (57 min 2 s)** all-in, including **766.38 s** shared warmup. The host shut down the worker after its assertion; **3,958** valid samples, max **1,800 MHz**, peak **71 °C**. Restore and post-restore queries exited 0. CUDA allocator warnings occurred but work continued through the committed chunks; the recorded failure was the telescoping assertion, not a telemetry fault.
- Eleven focused tests passed, along with real CPU 128×32 rollout checks and complete-game telescoping fixtures. Offline verification rechecked input and release seals, paired checkpoints, fixed divisors, fresh-process traces and committed statistics. The worker did not write a live result. Local `jax_experiments/attention_pair_active/runs/overnight-20261203-062740/rwd4/offline-closeout.json` SHA-256 `c1b27a5e12f410be182bb36bd53b18f11d734729fd127f1333e574448569de0b`; recompute with `summarize_rwd4.py`. Weights and raw game rows stay local.

**No reward or policy change.** The evidence distinguishes exact sparsity from tiny dense increments, not which objective yields better gameplay. Preserve both partial states; no automatic recovery launch.
