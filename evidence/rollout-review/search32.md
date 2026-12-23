# Search32 — TPU.25 top-two survival rollouts

Native FP32 [TPU.25](../attention-review/tpu-25-v1.md), local RTX 4070 Laptop. [Protocol](https://github.com/BillXu21/2048-Decisions/commit/99c80d2): fresh games matched by turn-indexed spawns. On full boards at 8192+ with multiple legal moves, estimate the fraction of future turns survived for the actor's top two moves using paired simulation draws independent of real spawns. Stratify the first spawn. Override only for a predicted advantage of at least 1/8 horizon. Subsequent play is greedy except Tree branches at the next decision and backs up the better four-tail mean per first outcome.

## Development: seeds 32010000–32010031

| Arm | Mean | Change | Wins/ties/losses | ≥16384 / ≥32768 | Changes / triggers |
|---|---:|---:|---:|---:|---:|
| Greedy | 287,334 | — | — | 23 / 1 | — |
| Wide (32 × 16 turns) | 283,370 | −3,964 | 12/18/2 | 22 / 1 | 25 / 10,416 |
| Deep (8 × 64 turns) | 305,378 | +18,044 | 14/16/2 | 24 / 2 | 60 / 11,778 |
| Tree (8 × 2 × 4 × 16 turns) | 283,928 | −3,406 | 12/18/2 | 22 / 1 | 27 / 10,360 |

Deep won selection. Its paired 95% percentile interval was −9,126 to +47,032 (10,000 resamples, seed 32033; unadjusted for selection). On seed 32010005 both Wide and Deep lost 213,632 points and Tree lost 222,656. Equal nominal rollout budgets for Wide and Deep; Tree used twice as much.

## Completed confirmation — 2026-12-23

All 512 pairs (32020000–32020511) are now complete. This replaces the interim estimate below. Previously missing Deep seed 32020028 scored 793,596 vs 630,072; the subsequent 480 pairs averaged −3,675. The locked Deep treatment did not demonstrate an improvement.

| Arm | Mean | Median | Peak | ≥8192 | ≥16384 | ≥32768 |
|---|---:|---:|---:|---:|---:|---:|
| Greedy | 342,652 | 363,294 | 795,268 | 496 | 389 | 73 |
| Deep | 340,930 | 366,400 | 795,280 | 496 | 394 | 63 |

Mean difference −1,722 (−0.50%), paired 95% percentile interval [−10,471, +6,974] using 10,000 seed resamples, RNG 32033. Deep won 190, tied 211 and lost 111. Average win +51,151 vs average loss −95,500. Of 44 discordant 32768 outcomes, 17 favored Deep and 27 greedy; these pairs accounted for −3,064,404 points combined, vs +2,182,640 across all other pairs. Descriptive breakdown, not a causal attribution.

Deep changed 1,000 of 227,223 searched actions across 374 games. `confirm32.py` compacted queues while preserving per-seed, per-turn draws; three recorded override estimates reproduced exactly. Final adaptive phase completed 850 games in 15,339 s, sampled peak 86°C with 85°C pause and 87°C stop. `report32.py` independently replayed all 13,232,661 confirmation moves and checked triggers, override rules, paired prefixes and terminal boards. Trace SHA-256 (ascending seed, greedy then Deep) `bca7dd663f0badef4e4223bf3045620cc2e8c266a67a427c698c5a933ecb32e4`.

## Interim fresh block: incomplete at first deadline

**Zero complete 32-pair blocks.** Of seeds 32020000–32020031, only Deep seed 32020028 was unfinished. Its greedy baseline scored 630,072. Do not count the 31 completed pairs as formal confirmation: completion can depend on game length.

Descriptive only: Deep 343,485 vs greedy 320,294 (+23,191), 15 wins / 9 ties / 7 losses. Deep reached 32768 in 5 games vs 3, with 59 overrides at 13,492 triggers. Extremes −328,272 and +463,840. Even assigning zero points to the missing Deep game gives a lower bound of +2,776.625 for this particular 32-seed mean difference, not a population confidence bound. Keep greedy as reference.

## Verification and operations

`tpu25-local/report32.py` independently replayed all 128 development games and checked triggers, overrides and paired prefixes. The same verifier and prefix checks covered the 63 available fresh traces separately. Trace SHA-256, ascending seed then greedy/wide/deep/tree for development and greedy/deep where available for fresh: `bf80f1e7d132f0e23ccced7705cdb78cd3ae284c3e489e5fd4835bda650a7666` and `21c23a0e42f6d60c5d58ddd9e86b46d9d097ee052108e192e37f0cd7cb233fd4`.

The original worker stopped at 80°C. After cooldown, `cool32.py` split simulations into four-turn bursts targeting 25% duty, reduced to 1/6 at 67°C, pause at 70°C, stop at 78°C. Sampled median 51°C and peak 59°C after resumption. The worker exited on the original deadline; no hardware clock lock.
