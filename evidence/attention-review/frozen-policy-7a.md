# Packet 7A — short PPO hurt greedy play; sampled gain is unresolved

On the same 128 development seeds, the 396k Adam endpoint lost **7,558** mean points in greedy play and gained an unresolved **658** in frozen T=1 sampled play. The difference between those changes was **+8,216** (paired 95% interval **[+1,883, +14,523]**). The mode matters, but this does not establish that PPO improved its sampled objective. Keep the selected BC actor for attention gameplay and the [confirmed V3 CNN](../cnn_ppo_10m.md) as the overall reference; it is not a matched attention control.

## Matched frozen games

| Selection | Frozen actor | Mean score | Median | Mean moves | Reached ≥4096 / ≥8192 |
|---|---|---:|---:|---:|---:|
| Greedy | BC origin | 36,835.63 | 29,576 | 1,840.0 | 34 / 4 |
| Greedy | Adam 61 | 29,277.34 | 23,782 | 1,540.1 | 17 / 0 |
| Sampled T=1 | BC origin | 16,943.63 | 16,088 | 971.6 | 4 / 0 |
| Sampled T=1 | Adam 61 | 17,601.75 | 16,194 | 1,005.9 | 2 / 0 |

| Contrast | Mean points | Paired 95% interval | Positive / tied / negative seeds |
|---|---:|---:|---:|
| Greedy endpoint − origin | −7,558 | [−13,142, −1,975] | 47 / 0 / 81 |
| Sampled endpoint − origin | +658 | [−1,733, +2,977] | 65 / 0 / 63 |
| Sampled Δ − greedy Δ | +8,216 | [+1,883, +14,523] | 78 / 0 / 50 |

Percentile bootstrap: 10,000 whole-game resamples, with each sampled seed index selecting all four cells together. Intervals are per contrast and conditional on these fixed actors from **one training trajectory**; move rows and checkpoints are not independent replicates.

Against the [predeclared D1 rules](../../.agents/drafts/2026-11-28-attention-followup.md#d1-frozen-22-policyevaluation-comparison-first-zero-updates):

- Greedy harm is resolved against zero. Its upper bound narrowly misses the stricter −2,000 practical-loss threshold.
- The sampled interval excludes a 2,000-point loss at this precision on this block, but allows a 2,000-point gain; no sampled improvement or equivalence was established.
- A positive interaction supports mode sensitivity, **not** the stricter sampled-improves/greedy-falls explanation (sampled lower bound is not positive). The both-modes-harmed rule also does not pass. Sampling the endpoint as-is does not recover the origin's absolute greedy score.

## Fixed-board drift

Full-D4 logits scored on the *same* boards by all six checkpoints. Each cell below gives mean KL(BC ‖ checkpoint) in nats / greedy action changes vs BC. The two on-policy sets are fixed snapshots from sampled origin and endpoint games, not greedy occupancy and not independently sampled board rows. Snapshot steps: 0, 64, 192, 384, 640, 896, 1152, 1536, 2048, 3072; each surviving lane contributes at those times, so the sets are not occupancy-weighted estimates over all moves.

| Adam chunk | Expert (4,096) | Sampled origin (717) | Sampled endpoint (744) |
|---|---:|---:|---:|
| 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 1 | .0020 / 110 | .0023 / 28 | .0022 / 26 |
| 4 | .0035 / 116 | .0037 / 48 | .0042 / 52 |
| 16 | .0164 / 247 | .0170 / 63 | .0142 / 65 |
| 32 | .0396 / 322 | .0366 / 88 | .0371 / 84 |
| 61 | .0732 / 434 (10.6%) | .0675 / 102 (14.2%) | .0833 / 115 (15.5%) |

| Probe set | Mean reverse KL at 61 | Forward KL p50 / p95 / p99 at 61 | Entropy 0 → 61 | Median top-two gap 0 → 61 | Exact top ties 0 → 61 | Centered logit RMS at 61 | Median absolute mean-logit offset at 61 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Expert | .0619 | .0243 / .3164 / .6495 | .480 → .416 | 1.740 → 2.115 | 9 → 15 | 1.287 | 1.145 |
| Sampled origin | .0598 | .0211 / .2837 / .5781 | .675 → .617 | 1.186 → 1.383 | 66 → 82 | 1.254 | 1.731 |
| Sampled endpoint | .0714 | .0245 / .3406 / .6629 | .665 → .598 | 1.224 → 1.480 | 66 → 82 | 1.309 | 1.868 |

Entropy fell on both three-legal-action (expert/origin/endpoint: .305→.264 / .474→.423 / .453→.388) and four-legal-action boards (.602→.521 / .795→.730 / .780→.710). Expert CE rose .483→.557 and agreement fell 78.78%→76.07%. Most flips were not confined to near-ties: 365/434 expert, 71/102 sampled-origin and 81/115 sampled-endpoint flips occurred at BC margin >0.1. On sampled-origin boards, steps <192 vs ≥640 had mean forward KL .043 vs .077 and changed choices 41/256 vs 24/214; on sampled-endpoint boards these were .044 vs .103 and 38/256 vs 35/236. Late drift is substantial, not a general late-stage increase in the *frequency* of flips.

The shift is present within each board set, so changed visitation alone cannot explain it. Larger mean KL on endpoint-visited boards is probe-composition dependent and does not explain which choices caused score loss. Confidence and margin increased while some rankings changed, despite small adjacent-update KL in 6B; the quantities use different references and must not be summed or equated.

## Next diagnostic

Run one **frozen D2 advantage/continuation diagnostic**, not more PPO. The mode interaction is resolved and the fixed-board drift includes consequential-sized margins and late positions; another sample block would refine the sampled return estimate but would not tell whether the updates favored better actions. First audit captured rollout math at origin and Adam-16, then compare the frozen critic to 50-step and remaining-game labels and compare action-conditioned GAE ordering to paired frozen continuations on disjoint non-final games. Cluster uncertainty by root game. Calibration error alone does not establish action misalignment. Do not choose a critic intervention or smaller actor step until the action test distinguishes them; a fresh matched frozen block is needed before claiming a sampled gain.

## Provenance and verification

- Local run: `jax_experiments/attention_pair_active/runs/overnight-20261128-074313/frozen/`; `manifest.json`, `result.json`, `probes.json` and exact source hashes retained locally. Origin: 5B selected BC actor at 6,999,808 exposures, SHA-256 `10223ac64d280b766cc7b86eb8aedd12eb1af63669c8f9302cb3d6956cf8d14b`. Endpoint: `overnight-20261128-020033/muon/ppo_61_adam.pkl`, 249,856 PPO transitions, SHA-256 `f8326d61fb05e4d83932686959ee271fdd8d13a72a037eff9e950edb403af722`. Expert input: 6A `overnight-20261127-205215/precision/expert.npz`, SHA-256 `87f5e0db20590891e9bd1526bf72df1c98ccd35b12d1331ad210fef7927a0ceb`.
- Ubuntu WSL, RTX 4070 Laptop, driver 592.00, JAX/jaxlib 0.11.1 CUDA; explicit TF32 actor GEMMs, full D4, lowest-legal-index greedy ties, legal T=1 categorical log-softmax. PPO development seeds `6120000–6120127`, 256 lanes/128 active, common carry/action/spawn split per lane and step. Shared streams do not imply equal boards or spawn placements across diverging policies. Zero updates; final seeds untouched.
- New sampled cells took 121.4 / 134.2 s. New greedy-origin replay took 255.7 s and exactly matched all 128 stored score, length and max-tile rows before reusing the stored greedy cells. Input/probe hashes and the terminal result seal were recomputed after shutdown; this was not an independent replay of the sampled cells. Probe summary SHA-256 `cddb8dbad9437775d5cefae0eef9b4aafa0d67e0eced1aa9aa504b0d591f390d`.
- 702.05 s all-in of 1,800 s allowed; CUDA loaded clock check passed at 1,800 MHz, peak 73°C, largest recorded telemetry gap 1.04 s. Worker and owner exited 0; default-clock reset and post-reset query both returned 0. No weights, boards, per-game rows or raw logs are published.
