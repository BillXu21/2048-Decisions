# Search.23 — local frozen-policy search, 2026-12-21

Keep greedy as default. Depth-three expectimax on crowded boards merits
replication. No complete-game improvement or matched-time advantage established.

Restored [TPU.19 endpoints](../attention-review/combined-v1.md) Adam and
MuonW and checked actor decisions and legal masks on archived [Reward.21](../attention-review/reward21.md)
positions. Each model has its own 128 multi-action roots from four sampled
games and 96 additional multi-action roots with ≤1 empty from 12 other games.
48 full boards are a subset of the latter. No future filtering. Different
root sets preclude ranking the two models by absolute score here.

`native-lab/tpu_qualification/search23{,_deep,_roll,_report}.py`:
full-width raw merge plus expected future value with max at player nodes,
uniform empty position, 90:10 tile 2:4, zero terminal tail, exact oriented
transpositions, own sampled-policy critic ×12800 at nonterminal frontier.
One depth includes a player action and its spawn. Independent slide and
reward checks at roots. The survival-only three-move rule broke ties by
actor score and never overrode greedy. Full depth four evaluated 312720
Adam and 355131 MuonW distinct frontier boards, ~2137 summed worker-seconds
under concurrent CPU load, not a dedicated latency benchmark.

Eight new paired spawn streams per legal action, 12536 continuations,
including the chosen first action then **greedy** to death or 128 moves.
MC4 picks by four 128-move rollouts per action, evaluated on the opposite
four then reversed. Score is incremental raw points, not predicted tails.
Delta vs greedy, pooled over roots; brackets are exploratory 95% percentile
intervals, 20000 resamples clustered by source game seed across both actors.
Few clusters (4/12/11), multiple comparisons, no correction or training repeats.

| Method | Ordinary 256 | Crowded 192 | Full subset 48 |
|---|---:|---:|---:|
| Greedy mean | 3766.6 | 4975.0 | 4709.9 |
| Depth 1 | +23.7 [−5,39] | −7.9 [−34,14] | −27.7 [−166,57] |
| Depth 2 | −26.7 [−76,−4] | +9.7 [−49,60] | −21.3 [−80,25] |
| Depth 3 | — | +26.3 [8,45] | +42.3 [2,97] |
| Depth 4 | — | — | +17.3 [−58,97] |
| MC4 | −93.4 [−163,−12] | −25.4 [−88,46] | −7.5 [−41,45] |

Depth three changed 66/192 crowded choices, 36 wins, 26 losses and
4 ties across changed roots. Adam +27.80, MuonW +24.78. Death by 128
fell from 44/1536 to 43/1536. Removing the two best roots leaves +10.93;
the first and second four-stream halves yield +1.32 and +51.26.
Depth four changed 16/48 full-board choices; removing its single best
root reverses the sign to −1.16. Test conditional depth three on fresh
full games before using it for play or distillation. No cloud allocation.
