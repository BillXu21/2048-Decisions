# Search.30 — reward-specific D2 expectimax

## Matched late-game continuations

Reconstruct the 24 [Search.27](search27.md) confirmation greedy games (27190000+i, i=0…23) to exactly 300 moves before their original terminal boards. Starting maxima: 17 at 16384, six at 8192, one at 2048. Restart each with fresh `numpy.random.default_rng(30083000+i)` draws paired by turn across policies (uniform empty-cell index, 90:10 tile). Report additional raw merge points to actual death. These retrospectively selected MuonW positions are a stress test, not fresh-start score estimates. One new tape per position.

On completely full boards with multiple legal moves, maximize over legal actions for two decisions, enumerating both spawns exactly. Other turns use greedy native logits. Each [TPU.22 endpoint](../attention-review/tpu-22-v1.md) supplies its matching actor features to its own critic. Multiply remaining values by the saved scale. Raw adds merge rewards; signed and ranked objectives add current post-spawn potential at the frontier or earlier death, with zero remaining value at death. This differs from summing increments only by a root constant; checked against direct increments on each continuation's first search. No mixed-unit raw bonuses.

## Common actor: can these critics improve TPU.19 MuonW?

| Evaluator | Mean | Median | W/T/L vs greedy | Paired mean change vs greedy [95%] | Overrides / searches |
|---|---:|---:|---:|---:|---:|
| Greedy | 49,798 | 17,806 | — | — | — |
| A raw | 28,434 | 7,774 | 6/3/15 | −21,363 [−41,454, −5,708] | 500/1514 |
| B signed | 27,524 | 9,276 | 4/0/20 | −22,273 [−42,947, −5,940] | 600/1663 |
| C √P | 8,323 | 4,820 | 3/2/19 | −41,475 [−65,076, −20,156] | 263/671 |
| D P^.75 | 19,966 | 4,582 | 1/1/22 | −29,832 [−51,568, −11,233] | 353/1024 |

Relative to raw search, signed −910 [−11,041, +8,523], √P −20,112 [−33,736, −8,628], P^.75 −8,469 [−20,866, +3,486]. Signed's higher own-return EV did not translate into a resolved advantage. All four critics were trained under different policies from this common actor. Intervals: 20,000 paired position bootstrap draws, seed 300830, percentile, exploratory without multiplicity adjustment.

Local `native-lab/tpu_qualification/search30.py` and `search30_report.py`: pinned TPU.22 manifest and state hashes, exported actor equality, independent exponent-board replay of all 120 traces including rewards, triggers, first divergence and terminal boards. `report-d2.json` SHA-256 `27a5c45f4c50e788597183edbc0cd36c2a6d012e03ccffbe71a75090d516b2cf`.

## Own actor and critic, same 24 MuonW boards

Both sides now play the same TPU.22 actor between searches. Replayed all 192 traces (`search30_own.py`, `search30_own_report.py`; `own/report.json` SHA-256 `77f4f351707e23b172ca01cba1418f6d4721cfe59de4e0449853808a6ec8f489`). Bootstrap as above, seed 300831.

| Pair | Own greedy | D2 | W/T/L | Change [95%] | Change in own objective [95%] |
|---|---:|---:|---:|---:|---:|
| Raw | 9,070 | 3,705 | 6/1/17 | −5,365 [−9,084, −2,166] | same |
| Signed | 3,829 | 3,233 | 7/3/14 | −596 [−1,534, +153] | +.042 [0, +.125] |
| √P | 3,897 | 3,350 | 8/1/15 | −547 [−1,505, +271] | −.031 [−.159, +.060] |
| P^.75 | 12,256 | 7,395 | 7/0/17 | −4,862 [−10,544, +818] | −9.42 [−51.75, +38.02] |

Signed utility tied 23 times and improved once. Signed and √P lost fewer points than raw, but had far lower greedy baselines. In 20/24 positions the first maximum was bottom left; the large gap against MuonW on its own boards suggests a distribution mismatch. These data do not establish a causal role for corner preference or EV. Evaluate each policy's own starts separately.

## Own actor, critic and source games

Each TPU.22 actor played eight complete greedy games (30197000+i). Rewind each 300 turns, then compare its own greedy and D2 branches through death using the same continuation seed convention as above. Only compare within rows: starting stages differ, including a signed game rewound to turn 63 (max tile 64). Bootstrap seed 300832; eight pairs per row make these intervals fragile.

| Pair | Greedy | D2 | W/T/L | Change [95%] | Overrides / searches | Most frequent first maximum at rewind |
|---|---:|---:|---:|---:|---:|---|
| Raw | 40,428 | 50,080 | 4/0/4 | +9,652 [−15,441, +39,533] | 129/485 | top right 6/8 |
| Signed | 135,510 | 99,889 | 2/0/6 | −35,621 [−90,371, +12,993] | 248/724 | top left 7/8 |
| √P | 124,805 | 82,088 | 3/1/4 | −42,717 [−95,833, +5,546] | 349/1151 | top left 7/8 |
| P^.75 | 53,697 | 16,425 | 1/1/6 | −37,272 [−85,199, −3,018] | 123/375 | bottom right 7/8 |

All alternative mean terminal utilities also declined (signed −.25, √P −14.74, P^.75 −321.49). Raw index 5 reached 32768 only with search (+95,284 points); the other seven averaged −2,581. Post hoc, √P won three and tied one of four 16384 starts (mean +19,820), losing all four lower starts (mean −105,254). Signed lost all three 16384 starts. Test stage effects on fresh prespecified milestone panels before changing the greedy default. Higher own-return EV did not reliably predict a gain here.

`search30_native.py` and `search30_native_report.py` verified all 32 source trajectories, rewind positions and 64 continuation traces. Local `native/report.json` SHA-256 `eeae30149bda8cf31692c12a0364a940fdc0013a3ef8bf6002c0b0ad056a6807`.
