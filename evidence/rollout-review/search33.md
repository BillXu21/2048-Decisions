# Search33 — isolating the 1,000 Deep overrides

Reconstructed every intervention in the [Search32 confirmation panel](search32.md) from the verified trace digest. These are selected decisions from 374 of 512 seeds, not new games. At each board take either the actor's first or second choice, then play TPU.25 native greedy to termination on the original turn-indexed spawn tape. Recomputed CUDA logits reproduced all 1,000 recorded action pairs; afterstates and rewards matched independently reconstructed moves. Actor confidence below means the top action's softmax probability at training temperature 0.5, not a calibrated probability of correctness.

`tpu25-local/intervene33.py`, `gpu33.py`, `report33.py`: 2,000 branches and 3,346,467 actions independently replayed. Each seed's first greedy branch reproduced its original greedy score; each final override reproduced Deep. Every intermediate override branch matched the next intervention's greedy branch in total score. Thus the isolated differences sum exactly to Deep minus greedy on every seed, including the aggregate −881,764. They describe the effect of extending a prefix of overrides by one, not the effect of removing one and resuming search.

Local SHA-256: `roots.npz` `f24e0ad02597aab4ec7f1e61a13493fe3a8d9efd22bed5bf529ebcbdbbbafc81`; concatenated branch traces in root order then greedy/override `0b3218c629d5b4c5347d8b64910bf9ec00f51df9a7b618bdbd5d225680e84e62`.

## Short survival vs terminal score

| Selected overrides | Count | Wins/ties/losses | ≥100k gains/losses | Extra turns within next 64 | Mean score change |
|---|---:|---:|---:|---:|---:|
| All | 1,000 | 406/335/259 | 55/55 | +7.28 | −882 |
| Actor probability <.95 | 428 | 199/133/96 | 24/16 | +9.50 | +6,826 |
| Actor probability ≥.95 | 572 | 207/202/163 | 31/39 | +5.62 | −6,649 |
| Lose max-tile corner | 84 | 58/5/21 | 2/9 | +26.24 | −19,192 |
| Other | 916 | 348/330/238 | 53/46 | +5.54 | +797 |

Corner loss means a maximum tile occupies a corner after the greedy slide but none does after the override, before spawning. The subsets overlap. The 84 corner cases illustrate how surviving the next 64 moves and scoring well can disagree. These comparisons are exploratory and thresholds are not independently validated.

## Fresh simulations on the same positions

Reproduced all original estimates. Generated 16 independent blocks of eight paired 64-turn rollouts per action, with first-spawn stratification within each block, using the first 1/4/16 blocks for 8/32/128 draws. Retain if predicted extra survival ≥8 turns. Original selected estimates averaged +16.03 turns; fresh 128 averaged +6.41. At 128, 344 of 1,000 estimates strictly favored greedy. Thermal stop at 87°C after 896 positions; final 104 completed at reduced duty, peak 64°C. `resampled.npz` SHA-256 `9d36727071d8790fc51691fb5bb09e89f70259c9552aa0e5e012ad9c3e69125c`.

| Fresh draws | Retained | Wins/ties/losses | Mean isolated score gain | ≥100k gains/losses |
|---|---:|---:|---:|---:|
| 8 | 326 | 223/43/60 | +10,689 | 23/13 |
| 32 | 273 | 200/30/43 | +16,943 | 24/8 |
| 128 | 258 | 193/25/40 | +19,370 | 24/8 |

At 128, retained mean gain interval [+9,367,+29,906]; rejected 742 averaged −7,924 [−13,175,−2,999]. Confidence below .95: [−158,+14,037]; ≥.95: [−13,457,+88]. Corner loss: [−38,789,−1,451]. Pointwise percentile intervals resample source games with all associated interventions (10,000 draws; seed 33034). No multiplicity adjustment. Effects by maximum tile were inconclusive: 8192 +2,001 (202); 16384 −1,596 (674); 32768 −1,693 (124).

## Reconstructible policy: permanent greedy fallback

Follow the original search until the first proposed override that fails a gate, then play greedy for the rest of the game. The saved branch there gives the exact terminal outcome on these tapes. Include all 512 pairs. Searching again after rejection would visit unobserved positions and is not evaluated here.

| Gate to accept | Mean vs greedy | 95% paired interval | Wins/ties/losses |
|---|---:|---:|---:|
| Actor probability <.95 | +4,054 | [+339,+7,971] | 70/418/24 |
| Fresh 128 confirm | +5,426 | [+983,+10,287] | 66/436/10 |
| Both | +907 | [−2,333,+3,999] | 35/471/6 |

Fresh 128 fallback accepted 107 overrides, scored 348,078 vs greedy 342,652 and reached 32768 in 75 vs 73 games. Intervals use 10,000 paired resamples, seed 33035. This is retrospective selection on the same 512 games. Prioritize independent confirmation of the resampling gate alone; keep greedy as reference.
