# Packet RC.1 — Expert starts staged; GPU pilot did not start

**Status:** Partial. CPU staging and focused validation passed. Windows canceled the elevation request before the clock owner started. No clocks changed, no GPU time was charged, and no BC continuation benchmark, band selection, GPU recovery proof, or training ran. This is an operational outcome, not evidence for or against a reverse curriculum.

## Verified CPU preparation

Staged **480 legal pre-action boards from 480 distinct Yeth games**: per band, 80 training games, 16 band-selection games and 24 held-out evaluation games. Games, full-trajectory fingerprints and D4-canonical starting boards were disjoint. The source was the pinned Yeth validation corpus; the builder excluded the 5B validation sample and the V.3 validation-origin dev/audit samples. The staging checks bound each position to its upstream line, original move number, legal action and accumulated score. The score reconstructed from tile mass and spawn count agreed with the prefix reward sum. The original score is provenance only and will not enter continuation returns.

| Expert moves left | Games | Median expert moves left | Starts with more than one legal move |
|---|---:|---:|---:|
| 16–32 | 120 | 25 | 120 |
| 64–128 | 120 | 90.5 | 120 |
| 256–512 | 120 | 368 | 120 |
| 1,024–2,048 | 120 | 1,501 | 120 |

Multiple legal actions are not evidence of viable play or improvement. None of these counts measures the frozen actor's actual survival, additional score, tile progression, or throughput.

Twenty focused tests passed. A reduced real CPU smoke test used the frozen actor with the CPU-compatible FP32 scorer, refilled seven jobs through three lanes, verified their complete terminal returns, and ran a real PPO update. This is not full-shape TF32 validation or exact cross-process GPU recovery. The guarded implementation would compare a full first paired batch and its next state before counting training exposure.

## Operational stop

Launch `overnight-20261201-200043` registered a single four-hour reservation, then returned `Win32Exception` reporting that the operation was canceled. The run contains only `request.json`, `no-owner.json`, and `stop.request`; the read-only status check reports shutdown confirmed with no clock owner, worker, watchdog, or checkpoint boundary. No automatic retry was attempted. The one-shot launcher intentionally rejects another fresh attempt without a separately reviewed change. Parts A's GPU work and B–D remain unexecuted. Historical final seeds and checkpoints were untouched.

Local bank manifest: `jax_experiments/attention_pair_active/runs/rc1-yeth/manifest.json`, SHA-256 `cf5b81e7275b98906403d82bd289bdf6c1ddd547dd256b026bebe826d1662bc6`. The boards and per-position provenance remain local. See the [proposed Decision Note](../../.agents/notes/proposed/architecture/2026-12-01-reverse-curriculum-complete-episode-ppo.md) for the comparison and progression gates.
