# Search31 — exhaustive search from first 16384

The [Search30](search30.md) TPU.22 raw and square-root actors each supplied four first-16384 positions from their own greedy games. For source ID i, initial seed 30197000+i, fresh continuation seed 31083000+i, paired across depths. Search only on full boards with multiple legal actions; exact spawn probabilities, all legal actions, matched critic leaves. Scores below are additional raw merge points through termination, excluding the prefix. Actors have different starts; compare within each row group.

| Actor / source IDs | Greedy | D2 | D3 | D4 |
|---|---:|---:|---:|---:|
| Raw 1 | 132956 | 36888 | 32132 | 32132 |
| Raw 3 | 12876 | 157112 | 173360 | 17024 |
| Raw 4 | 157132 | 132796 | 175164 | 146368 |
| Raw 5 | 175080 | 177612 | 167988 | 99496 |
| Raw mean | 119511 | 126102 | 137161 | 73755 |
| √P 0 | 169016 | 44860 | 169256 | 132544 |
| √P 1 | 80216 | 32136 | 75820 | 80400 |
| √P 3 | 169640 | 80436 | 78064 | 167284 |
| √P 4 | 51408 | 34436 | 7556 | 59988 |
| √P mean | 117570 | 47967 | 82674 | 110054 |

Raw D3 gained 17,650 on average but won only two pairs. Excluding source 3 as a sensitivity check gives −29,961. No √P depth beat its greedy mean. No branch reached 32768. Eight starts cannot establish a depth ranking.

| Depth | Wins / losses | Overrides / triggers | Uncached leaves | Summed CPU worker seconds |
|---|---:|---:|---:|---:|
| Greedy | — | — | 0 | 267.91 |
| D2 | 2 / 6 | 317 / 1073 | 108786 | 497.53 |
| D3 | 3 / 5 | 379 / 1310 | 1417451 | 3653.09 |
| D4 | 3 / 5 | 357 / 1108 | 12113182 | 32095.07 |

Timings include different game lengths and varying system load. `native-lab/tpu_qualification/search31_report.py` independently reconstructed eight milestones and replayed 32 terminal traces (140,080 moves), checking paired prefixes and search counters. Local `native-lab/critic-local/search31/summary.json` SHA-256 `ac32a6d3b037ff2ff035e6032455a18c91108a56b5391206118d692e0550e8bc`. This pilot does not assess TPU.25 or top-two rollout search.
