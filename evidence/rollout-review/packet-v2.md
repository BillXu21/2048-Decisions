# Packet V.2 — matched-wall-time value-assisted rollouts

**Result:** The 128-move ridge leaf improved the point estimate and action ranking at matched decision time, but the experiment did not establish positive unconditional gain or positive gain per GPU-hour. Keep the frozen greedy actor. Do not fund broad value-assisted rollout collection on this result.

## Design

- Fresh bank of **128** games under the unchanged 396k 5B actor, explicit TF32, full D4, lowest legal UDLR tie-break. Before scoring any returns, choose **48 distinct source games** with a multi-legal root: 16 early (<192), 16 middle (192–639), 16 late (≥640). The sampler picks phase-eligible games without examining scores and one eligible move per chosen game. This phase-balanced panel is not an occupancy-weighted sample of ordinary play.
- Four sealed 12-root blocks. Complete terminal decisions used four paired continuations per legal action; each short method then received the full method's synchronized measured time, rounding to the nearest balanced two-replicate wave. Raw and ridge alternated order after full. The ridge leaf is the exact [V.1](packet-v1.md) fit, not refit: on a live boundary add the greedy next merge and the afterstate estimate; at a terminal add zero. Short prefixes used shared decision keys, with independent draws across replicate indices.
- An independent stream of **eight paired complete trajectories per legal action** scored each locked decision. The reference top and pair signs are noisy estimates, not truth. Unchanged decisions are exact zeros. The exploratory 95% intervals resample games and paired reference replicates, not the decision paths; they are not multiple-comparison adjusted.

## Matched-time efficacy

| Decision | Draws/action, mean | Decision s/root | Live moves/s | Pair signs / top agreement | Gap RMSE | Gain/query vs greedy [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged greedy | — | — | — | .552 / .333 | — | **0** |
| Full terminal | 4 | 8.43 | 1,989 | .601 / .292 | 15,389 | −606 [−3,305, +2,082] |
| Raw 128 | 75 | 8.45 | 3,807 | .590 / .333 | 10,764 | −836 [−3,704, +1,879] |
| 128 + ridge | 74 | 8.42 | 3,769 | **.642 / .375** | **9,520** | **+1,122 [−1,249, +3,513]** |

Short methods matched aggregate decision time within **0.26%** of full (all block ratios within **1.55%**). Full / raw / ridge used 404.4 / 405.5 / 404.1 s and 688 / 12,926 / 12,758 paths; useful tick fractions were 33.0% / 62.8% / 62.8%. Ridge changed 28/48 decisions, raw 30/48, full 31/48. The ridge estimate beat raw by **+1,958 [−16, +4,275]** and full by **+1,729 [−1,249, +4,709]**. On the 16 nominally resolved pair comparisons, ridge agreed on 14, raw 10 and full 13. Greedy ranks the incumbent first and ties all other legal moves; this is a ranking comparator, not a numeric gap predictor.

Ridge gain point estimates by phase were **+4,638 / +99 / −1,369** points/query (16 roots each), so neither a uniform gain nor a prespecified phase trigger was demonstrated. The improvement in pair error partly reflects averaging more independent decision paths and shrinking residual variance. It is not an estimate of recurring policy overrides or whole-game score improvement.

## All-in economics and disposition

Total guarded charge **1,842.85 s (30 min 43 s)**. Independent scoring took 481.1 s; the total shared charge was 628.9 s including source collection, warmup and cleanup. Assigning one third of shared charge to each method gives ~614 s per arm. This is one explicit offline accounting convention; it is not the cost of a deployed or standalone operator.

| Decision | Points per attributed GPU-hour [95% interval] |
|---|---:|
| Full terminal | −171k [−930k, +586k] |
| Raw 128 | −235k [−1,041k, +528k] |
| 128 + ridge | +316k [−352k, +989k] |

Ridge remains the cheapest promising comparator at fixed decision time, not a proven source of economical labels. If separately authorized, use a prespecified ordinary-occupancy panel or independently test the apparent early-game effect with matched controls and a fresh scoring stream. Do not spend a collection budget on the post-hoc positive subgroup, and do not infer an advantage over the unchanged policy from pair agreement alone.

**Provenance:** local run `jax_experiments/attention_pair_active/runs/overnight-20261130-002653/rollout_v2/`, result SHA-256 `ff69d0477ee343164650f4030f1f7a11bcde70312e051ff72e69cce70c0270ce`. A read-only summary verified the fixed panel, decision/scoring seals, recomputed the bootstrap, and checked worker, clock restoration and telemetry. Peak 1,800 MHz / 69 °C; worker and restoration exited 0. No actor updates, refitting, tree search, or historical final seeds. Raw results and weights stay local.
