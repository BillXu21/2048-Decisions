# Search42–44 — survival heads, immediate death, and transfer

Local RTX 4070 Laptop, JAX FP32 native greedy, turn-indexed paired spawns, two initial tiles, score through actual termination. Actor and PPO score critic unchanged. [Head training](critic40-41.md). Each search considers only the actor's top two legal actions on full boards at 8192+ with at least two legal actions. Greedy elsewhere. Pointwise 95% percentile intervals, 20,000 paired seed resamples; exploratory comparisons have no multiplicity adjustment.

## Search42 and Search43: learned survival

`tpu25-local/search42.py`, `report42.py`. Enumerate the first spawn exactly (uniform cell, 90:10 tile, dead children zero). Choose second if predicted survival 64 moves after the spawn improves by at least .125 and 256-move survival also improves. **Scalar** learns the survival probabilities from PPO's single score output. **Linear** learns from all 192 frozen features. Both use the same Critic40 training labels. Decisions recur, with no permanent fallback. Verified against 1,000 earlier decision pairs before gameplay.

| Seeds | Arm | Mean | ≥16384 | ≥32768 | Overrides / games changed | Gain vs greedy [95%] |
|---|---|---:|---:|---:|---:|---:|
| 42010000–42010511 | Greedy | 341660 | 399 | 72 | — | — |
| | Scalar | 341883 | 402 | 69 | 138 / 120 | +223 [−2269,+2531] |
| | Linear | 333132 | 399 | 54 | 445 / 249 | −8528 [−13791,−3625] |
| 43010000–43010511 | Greedy | 332758 | 386 | 67 | — | — |
| | Scalar | 336654 | 392 | 68 | 166 / 134 | +3896 [−705,+8516] |
| | Scalar + veto | 336654 | 392 | 68 | 166 / 134 | +3896 [−705,+8516] |

Linear lost 8,751 [−13,483,−4,317] vs scalar. Greedy reached 32768 alone on 19 pairs vs one for linear alone. In 135 games with the first linear intervention within greedy's final 64 turns the total gain was 1,131,488; in the other 114 changed games it was −5,497,988. This uses hindsight, unavailable to a search policy.

Search43 required the linear 16-move survival forecast for greedy to be below .5 and the alternative's higher before allowing a scalar intervention. It never vetoed one. All 512 action, event, risk, point and terminal arrays matched scalar exactly. Scalar across both panels: +2,059 [−565,+4,642], 233/774/17 wins/ties/losses. Bootstrap seeds 42002 per panel, 43004 pooled.

`audit43.py` independently reconstructed triggered boards using exponent mechanics. Of 444,362 scalar decisions, 303 of 304 overrides switched from ≥90% chance of immediate death to ≤10%; that rule selected no extra actions on those traces. Linear switched 284 times between moves both having zero immediate death risk. This motivated a separate, fixed rule on fresh seeds.

## Search44: exact one-spawn guard

On the same type of full board, switch only when the top action has **at least 90%** probability of immediate game over and the second action has **at most 10%**. After a legal move with multiple holes, one spawn cannot fill the board. With one hole, test the two possible tiles for any remaining equal adjacent pair. Requires no critic, learned head, additional actor pass or random search tape. The actor still supplies both choices.

`rule44.py`, seeds 44010000–44012047, 2,048 matched pairs per checkpoint. Both actors used the same seeds, so their results are correlated. A greedy trajectory with no qualifying event is exactly shared. Otherwise play again from the beginning, allowing repeated switches. The comparator checks identical prefixes, the first differing action, and independent tile-value replay including both action risks at every logged trigger. Checked 2,000 afterstates against a separate exponent implementation. Bootstrap seeds 44002 within actor, 44003 across actors.

| Checkpoint | Greedy → guard mean | Gain [95%] | W/T/L | Games changed | Switches | ≥16384 | ≥32768 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2,963,533,824 | 337705 → 338946 | +1241 [+209,+2290] | 461/1552/35 | 506 | 601 | 1587 → 1595 | 252 → 248 |
| 2,580,082,688 | 340224 → 341958 | +1734 [+685,+2938] | 342/1679/27 | 376 | 442 | 1577 → 1585 | 283 → 287 |

This is a modest score gain (0.37% and 0.51%). No resolved change in 32768 probability. Large losses still occur: worst paired losses 396,992 and 268,272. Keep greedy as a reporting baseline; test the guard separately on future hybrid actors.

**Checkpoint follow-up, 2026-12-26.** The earlier [2.58B screen](../attention-review/tpu25-progression.md) suggested regression. On these fresh 2,048 seeds, greedy 2.58B minus final is +2,518 [−5,847,+11,040], ≥32768 +1.51 pp [−0.54,+3.56]. With the guard, +3,011 [−5,390,+11,557]. The large earlier advantage did not replicate. Late saturation is plausible; a decline and a uniquely best checkpoint remain unconfirmed.

## Recovery and verification

Each stored trajectory passed independent replay before its file was finalized. Hashes concatenate traces in arm then seed order for Search42/43 and seed then greedy/guard order for Search44 (shared files once). All 8,050 stored games, 103,704,121 replayed moves. Local `tpu25-local/` directories:

| Directory | Games | Moves | SHA-256 |
|---|---:|---:|---|
| search42 | 1536 | 19700954 | `87b1792a344a1b4ebb489e97adaf10c794e3268dd4f65ea3ea039c7cdbc45ecc` |
| search43 | 1536 | 19498689 | `5b3cf46d390dd4af1ea5d211be3bdefdcf8c9976768d41930cf02f9078b70b5d` |
| search44 | 2554 | 33017214 | `8f6799de183ef2325c91863ea76210a5c8f723c8bb7e0ecd4e602a46c4f67e59` |
| search44-early | 2424 | 31487264 | `1128c3fca05353a15e86ae55685c24aa8fb83a22f5b6840f5970728259a5c4cf` |

No software duty pacing. Thermal guard at 87°C or missing/stale telemetry. Peaks 73°C, 72°C, 77°C and 78°C respectively. During the eight Search44 jobs, 4,196 samples at ≥90% utilization had median 74°C, 98% utilization and 112.7 W; temperature P95 77°C. Different workloads and no controlled cooler comparison.
