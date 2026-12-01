# Decision Note: Test complete-episode PPO before adopting a reverse curriculum

Status: proposed

## Problem

Short-rollout PPO from the frozen 396k actor did not establish better ordinary greedy play. Both bootstrapped value targets and the starting-state distribution could affect which moves receive useful policy-gradient credit. Expert distance to termination does not measure the learner's actual horizon.

## Proposal

- Stage game- and board-disjoint Yeth pre-action banks at recorded remaining depths 16–32, 64–128, 256–512 and 1,024–2,048. Preserve position provenance and the original score, but never include that score in the continuation reward. Select a short band using separate feasibility games and actual sampled BC survival, not the final evaluation bank or the expert endpoint.
- Compare ordinary-start and selected-band-start complete-episode Adam PPO. Common frozen 396k BC initialization, TF32 full D4 at T=1, historical raw merge-score scaling, detached scalar critic, `gamma=lambda=1`. Fit and warm on observed return-to-go; standardize return-minus-value advantages; no rollout-boundary bootstrap, terminal censorship, or policy-version mixing. Retain the historical PPO schedule and optimizer safeguards where compatible with variable-sized batches.
- Compare around 80k, 160k and 250k transitions at complete-batch boundaries. Evaluate each arm on paired development seeds for ordinary games, held-out starts in the selected band, and longer bands under greedy and sampled play. Distinguish realized environment rows, matched minibatch exposures, updates, rollout cost, and evaluation cost. Report the historical short-rollout PPO evidence as context, not as a controlled third arm.
- Permit one bounded earlier-band batch only after a positive paired held-out greedy lower bound against frozen BC, positive point estimate against ordinary-start PPO, at least 90% ordinary greedy retention, and an all-in time reserve. Preserve prior actor, critic and optimizer state with about a quarter of starts from the previous band. No automatic schedule or repeated progression.

## Acceptance criteria

- Verify legal starts, source-game disjointness, complete terminal traces, exact recomputation after checkpoint restore, and comparable training exposure. Report the distribution of actual horizons and opportunities to choose among legal moves, not a presumed benefit from common expert ancestry.
- Bound all GPU work to four hours with the existing 1,800 MHz cap, thermal watchdog, and verified restoration. Preserve frozen checkpoints and historical final seeds. Do not deploy or scale on inconclusive results.

## Risks

- Positions near expert termination may be doomed under BC, or last much longer than the expert trace. Tile configuration and accumulated experience vary with horizon; the distribution contrast is not a pure causal test of episode length.
- Complete-episode batches have variable size, uneven lane occupancy, potentially higher return variance, and fewer policy refreshes than short-rollout PPO. Lower critic error or more completed games alone need not imply better gameplay.

## Alternatives considered

- Keep the [short-rollout PPO reference](../../implemented/architecture/2026-11-18-ppo-reference-protocol.md): useful as a benchmark, but it does not test exact terminal actor advantages.
- Advance automatically by expert distance or critic loss: neither measures held-out learnability or ordinary-game retention.
- Change rewards, network or search: confounds the starting-state and return-horizon question; out of scope.

## RC.1 staging evidence

The [staging report](../../../../evidence/rollout-review/packet-rc1.md) records 480 verified game-disjoint starts, a passing reduced CPU fixture, and the initial elevation cancellation before GPU execution.

## RC.1 pilot evidence

The authorized retry [completed Parts A–C](../../../../evidence/rollout-review/packet-rc1-pilot.md). The 256–512 expert-distance band passed on actual sampled survival and produced 1,107 training episodes versus 255 from ordinary starts at similar transitions. Held-out greedy gains were unresolved and ordinary greedy transfer was not established. Part D did not pass the gate. No change to the reference or default policy is proposed from this result.
