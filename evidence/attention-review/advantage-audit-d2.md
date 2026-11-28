# D2 — short-horizon advantage signal survives; full-game alignment unresolved

The frozen 396k audit found no rollout or GAE arithmetic fault on the checked paths. The warm critic was badly miscalibrated for remaining-game return, but its action-conditioned advantages ranked 50- and 128-move sampled outcomes above chance, including when assessed on separate spawn replicates. Full-game ranking and the direction of Adam-16's probability movement remain unresolved. **No D3 fork passes the evidence gate yet.**

## Production PPO handoff

Captured the reference 32×128 time-major rollout and first RNG-derived minibatch at the origin and Adam-16, stopping before either optimizer. Independently summed terminal-aware TD residuals; verified row order, raw merge reward, post-spawn and next-board/key identity, live final bootstrap, global normalization, network target, legal actions, and old selected log-probability. The reference target/optimizer shapes were unchanged.

| Check | Origin | Adam-16 |
|---|---:|---:|
| Largest raw advantage difference vs float64 CPU oracle (reward/128 units) | 5.72×10⁻⁶ | 2.29×10⁻⁵ |
| Largest normalized advantage difference | 2.07×10⁻⁶ | 4.02×10⁻⁶ |
| Largest target difference (network units) | 5.71×10⁻⁸ | 2.64×10⁻⁷ |
| Largest selected log-prob difference, collection shape vs first minibatch | 1.61×10⁻⁵ | 2.72×10⁻⁵ |
| First ratio extrema | .999989–1.000016 | .999992–1.000027 |

Neither captured block ended a game; both exercised all 32 final live bootstraps. Nonzero terminal merge, reset leakage and boundary termination were exercised by separate CPU fixtures at production shape, not by these two live CUDA captures. No first-minibatch ratios clipped. Independent FP32 CPU runs from the same saved boundaries also passed handoff arithmetic checks, but were not a replay of the CUDA TF32 trajectories.

## Calibration on frozen origin games

64 new sampled games, full D4 and T=1, seeds `6150000–6150063`. Fit constant and early/middle/late mean baselines on 16 games (17,585 boards); report on a disjoint 48 (43,609 boards). These are descriptive, move-weighted metrics with game counts, not IID-move inference. All values below are raw merge points; divide by 12,800 for network units. The frozen λ label uses 128 terminal-aware transitions and the frozen critic at the live boundary; it is not a complete return or an online post-update fit.

| Held-out label | Mean label | Critic bias (prediction − label) | Critic MAE | RMSE: critic / global mean / phase mean | Critic explained variance |
|---|---:|---:|---:|---:|---:|
| Next 50 moves | 837 | +123 | 296 | 534 / 539 / 534 | .050 |
| Next 128 transitions, λ=.98 with bootstrap | 1,695 | −735 | 807 | 891 / 584 / 581 | .221 |
| Remaining game | 9,922 | −8,962 | 9,081 | 12,043 / 10,216 / 10,066 | −.010 |

Mean prediction was 960. For the 50-move label, early (move <192) critic RMSE was 159 vs phase-mean 197; late (move ≥640, 34 games) RMSE was 717 vs phase-mean 655. Remaining-game bias was −13,646 early and −5,445 late. At the 48 final **pre-action** boards, mean prediction was 1,240 vs realized final merge 3.83. The realized terminal target includes that merge; the value *after* termination is zero. The direction and staging are consistent with truncated-50 warm labels not representing full returns; these errors alone do not prove that bootstrapped *action differences* have the wrong sign.

## Forced actions with paired continuations

32 distinct held-out game roots: eight per early/late × independent/drift-enriched group; at least two legal actions each. The enrichment used origin-vs-Adam-16 distribution changes, not outcomes. Four streams per legal first move shared spawn and downstream action keys across actions; all continuations followed the frozen origin. 440 branches, of which 104 were predeclared full-return branches across eight roots; 85% of all branches survived 128 moves. No bootstrapped tail was substituted for complete return. Chance is .5 and near-ties/noisy ranks matter. The primary 95% intervals resample roots and then paired replicate indices within root; the split-replicate check is post hoc and uses each 2-vs-2 partition, resampling roots and partitions to check shared-reward sensitivity.

| Horizon | Roots | GAE/return rank agreement, shared replicates (95% interval) | GAE/return rank agreement, split replicates (95% interval) | Outcome change attributed to Adam-16 action probabilities, raw points (95% interval) |
|---|---:|---:|---:|---:|
| 50 moves | 32 | .719 [.594, .784] | .617 [.508, .721] | −0.18 [−17.87, +13.95] |
| 128 moves | 32 | .768 [.594, .813] | .649 [.542, .753] | −0.79 [−29.36, +27.03] |
| Complete game | 8 | .646 [.385, .844] | .578 [.344, .802] | +58.42 [−530.71, +700.83] |

The probability contrast weights action differences by `π_Adam16 − π_BC` at the same root, with downstream behavior fixed to BC; it is not a complete-policy value difference. Of 32 roots, 12 changed greedy choices; the result does not establish a concentration of harmful greedy flips. At 128 moves, root-centered sign agreement was .802 [.596, .836] vs .542 [.477, .622] for the uncentered GAE sign. The former tests relative actions, not whether a globally normalized sampled advantage changes the right probability on the next optimizer step. Shared-replicate estimates contain common reward noise; the split-replicate estimates are less coupled but noisier.

## Decision and provenance

- Do not repair math that passed, or infer that a better critic fit would improve the actor. Short-horizon agreement argues against the prespecified chance-level critic fork; terminal comparison remains inconclusive, not a demonstration that the long horizon is fine.
- Do not launch the actor-LR fork yet: [D1](frozen-policy-7a.md) found greedy harm and drift but no resolved sampled gain/loss, and D2 did not show Adam-16's changed preferences concentrated on worse continuations. Do not extend the original PPO run or switch optimizer/temperature. Keep the same BC and overall CNN references. If returning to the scientific question, isolate longer outcomes for changed greedy choices before choosing a training intervention; proceed to isolated engineering benchmarks meanwhile.
- Run `overnight-20261128-180725/d2/`, RTX 4070 Laptop at loaded 1,800 MHz, driver 592.00, JAX/jaxlib 0.11.1, explicit TF32 actor and FP32 critic. Origin state `be9c710158c00e0899fb9ade480c315b3f307c000933b17750dedbce0b5b10a0`; Adam-16 `abd23abdf6c24b3fabe4dc6b52979f624086a651bc4a377237358e4b2a43d58f`. Branch seeds `6150100–6150227`, disjoint from calibration and existing train/dev/final blocks. Zero updates, no final seeds; inputs fingerprinted before/after. Local manifest SHA-256 `d8d43b7e519354f91b90023a74e598fd249674acd5fadafdc279a6d911caa11e`; result and input/output seals rechecked after shutdown. Raw rows, states and logs stay local.
- 457.69 s all-in of 1,800 s allowed, 75°C / 753 MiB sampled peaks, maximum telemetry gap 1.14 s. Worker and clock owner exited successfully; default-clock reset and post-reset query both returned 0.
