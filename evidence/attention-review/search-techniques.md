# Inference-time search for the native 2048 actor

2026-12-22 · Literature review and proposed evaluation · No run authorized or executed

**First question.** Can the frozen raw-score critic rank legal moves better than the native actor when we average over the next random spawn? Test that before paying for deeper trees. A second player decision then isolates the benefit of extra lookahead. Keep the original greedy actor as the deployment baseline throughout.

## What the external results establish

These are author-reported results, not local reproductions. Depth labels follow each source. Scores across rows have different evaluators, game counts, training histories and inference budgets.

| Source | Comparison | Interpretation |
|---|---|---|
| [Deep RL dissertation, Fig. 5.6 and Tables 5.10–11](https://kutarr.kochi-tech.ac.jp/record/2000372/files/1258010.pdf#page=62) | At 2.25B training actions, TDA-full scored 337,168 greedy and 544,597 with 3-ply expectimax. The 32,768 rate rose from 19.7% to 58.5%. | Same checkpoint, about 62% higher mean. The 545,303 search score at 2.30B pairs with 308,465 greedy. Mixing peaks would obscure that difference. |
| [Optimistic Temporal Difference Learning for 2048, pp. 8–9](https://arxiv.org/pdf/2111.11090#page=8) | Two-stage 8×6-tuple model with tile downgrading scored 412,785 / 563,316 / 608,679 / 625,377 at 1 / 3 / 5 / 6 ply. Reported game counts were 1M / 10k / 100 / 100. | Most of the observed gain came by 3 ply. Deep estimates are noisy. The incremental ablation also reports 404,288 before search or downgrading and 586,583 with 6-ply search alone. |
| [Hervay, training and search](https://bence.io/research/2048/) | 394,472 greedy. Uses a specialist after 16,384, probability cutoffs and precomputed play in difficult phases. | Useful efficiency design. The earlier suggestion that 394,472 was the highest greedy result overlooked the two-stage paper above. |
| [macroxue, May 2022 results](https://github.com/macroxue/2048-ai) | With lookup tables, depth 6 averaged 690,621 at 196 moves/s and depth 8 averaged 711,769 at 17 moves/s, 1,000 games each. | About 3% more score for over 11× the time per move on that setup. |
| [2048EndgameTablebase, performance and engine design](https://github.com/game-difficulty/2048EndgameTablebase) | Adaptive depth 1–9 plus table dispatch, 1,200 no-undo games, mean 772,353, 86.1% reached 32,768 and 8.4% reached 65,536. | A hybrid system benchmark. Its reported usage breakdown assigns only 26.49% to search mode. |

No multiplier here predicts PPO performance. The TD models learn position values. PPO actor logits support choices within a board, but arbitrary board-dependent offsets can leave the policy unchanged while corrupting cross-board comparisons.

## How to apply the techniques

### Expectimax with a learned leaf

At a player node maximize over legal slides. A slide earns its merge score and produces an afterstate. At the chance node enumerate every empty cell and weight each 2 by 0.9/E and each 4 by 0.1/E, where E is the empty-cell count. The next player observes the spawn before choosing. Preserve that ordering even in batched code.

For an undiscounted raw-score **post-spawn state** critic, use the following local depth convention. Depth counts player decisions including the root.

```text
F(s, d) = 0                                             if terminal
F(s, 0) = V(s)                                          otherwise
F(s, d) = max_a [merge(s,a) + sum_z p(z|s,a) F(next(s,a,z), d-1)]
```

Return the maximizing root action. Confirm the input phase, value scale, reward normalization, discount and terminal masks from the actual checkpoint and learner first. Convert predictions back to compatible units. If training uses discounting, apply it once per transition for a matched backup and document the difference from total score. An afterstate value trained for remaining reward after the slide already integrates the next spawn. Use it directly at that leaf. Never count the immediate merge twice.

The critic estimates returns under its training policy. Maximizing over noisy predictions can amplify errors, especially on boards rarely visited during training. Check sibling action rankings against independent continuations from the same parent. Good global explained variance alone cannot establish useful rankings.

### Spending the search budget

- **Batch and cache first.** Collect leaves across root actions and games, deduplicate identical boards, then scatter predictions back to their original probability weights. Cache leaf values per model and evaluation mode. For backed-up values include node phase, remaining depth and any cutoff context. Preserve orientation for the native network unless symmetry equivalence is verified.
- **Probability cutoffs.** Hervay evaluates unlikely continuations directly. Retain their probability mass. Use a compatible value at the frontier. A cutoff based on cumulative spawn probability makes values path-dependent, so a board-only search cache can silently reuse the wrong result.
- **Adaptive depth.** The tablebase project reduces depth on safe boards and limits rare branches separately. Compare fixed depth with deeper play on crowded boards or after 16,384 at matched elapsed time. Log which moves trigger deeper search. Hard structural pruning can eliminate a necessary escape, so retain all legal root actions in the reference.
- **Tile downgrading.** The optimistic TD paper transforms the root once when a tile of at least 32,768 exists and a rank is missing. Halve tiles above the largest missing rank below the maximum, search the proxy board and play the chosen direction on the real board. This changes score incentives. Its published trigger cannot help reach the first 32,768. Earlier activation would be a separate experiment.
- **Specialists and tablebases.** A stage-specific network changes the evaluator. A tablebase supplies precomputed moves for supported board patterns and needs fallback elsewhere. Validate the pattern, orientation, objective and move legality. A probability of completing a pattern cannot be added directly to raw score. Report coverage and memory separately. Defer both until the plain search baseline is measured.

## Proposed local comparison

[TPU.19 locked results](combined-v1.md) give a historical anchor. Adam reached at least 16,384 in 335/512 greedy games and 32,768 in 8/512. Only 8/335 (2.39%) converted. This motivates a late-game test, although the board quality at first reaching 16,384 may already constrain the outcome.

1. Select one recovered raw-score actor and matching critic. Record hashes and exact evaluator semantics. Verify greedy replay, legal masks, spawn mass, terminal zero, deterministic ties and scalar versus batched backups on hand-checkable boards. Include a 32,768 + 32,768 merge to catch rank overflow.
2. Compare greedy actor, depth 1 critic and depth 2 critic with exact chance enumeration. Depth 1 changes the decision rule. Depth 2 versus depth 1 isolates another player move. If the critic ranks poorly, compare short actor rollouts with a critic tail on a diagnostic subset before scaling depth.
3. Save first-16,384 boards from independent games. Branch each method from identical boards with fresh matched spawn streams. Measure remaining score and conversion. Also run full games from scratch because search changes the boards reaching that milestone.
4. Tune on development seeds. On untouched paired complete games report mean score and paired bootstrap interval, median, tails, tile rates, conditional conversion with denominators, and greedy disagreement. Report hardware, batch size, leaf evaluations, cache hits, synchronized throughput and median/p95 single-game move latency. Separate compilation and warmup. Evaluation seeds quantify gameplay noise only.
5. If deeper search helps, compare probability cutoffs and adaptive depth at equal time. If gains concentrate late, test switching search on at 16,384. If the critic fails the ranking check, investigate value targets before investing in deeper trees.

All project experiments above are proposals. No checkpoint, deployment setting or compute allocation changed.
