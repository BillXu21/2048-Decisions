# Decision Note: Evaluate alternative terminal objectives before changing the reward

Status: proposed

## Problem

Complete greedy continuations have noisy action gaps, and improving scalar return error has not reliably improved decisions. Linear rescaling changes neither action order nor standardized signal. Concave score utility and ordinal tile outcomes instead change what the estimates optimize; better decision signal is a hypothesis, not a consequence of lower variance.

## Proposal

- Keep raw cumulative merge score as the benchmark. Compare natural `log(1 + final cumulative score)`, including the score already earned at the root, not the log of remaining return or a sum of logged merge rewards. A future log-score value may need the accumulated score as an input.
- Compare terminal maximum exponent `M`, the probability of reaching the root's next exponent (`M >= root max + 1`, fixed across its actions), and the maximum-tile distribution represented by the cumulative thresholds `P(M >= j)`. Compare terminal counts `P(C_j >= m)` for `m = 1, 2, 3`, where `C_j` counts tiles at or above exponent `j`. Include per-board `log2` top-three and top-five tile mass controls. RWD.1 fixes `j = 9…15` and uses equal threshold weights in the distribution-based scalar comparisons; report the probabilities separately. Maximum progress is irreversible, but terminal large-tile counts may fall after a merge; marginals do not determine arbitrary joint utilities.
- **RWD.1:** Audit sealed F.1, V.2 and V.4 outcomes on CPU. Establish coverage and score clocks first. Compare equal-draw pair discrimination, ties, saturation, milestone frequencies, cross-stream ranking and one-intervention gains scored on disjoint draws in both raw points and the nominated utility. Keep source/fit/dev/audit, expert-origin and own-policy views separate; distinguish disjoint subsets of old draws from historical independent scoring roles. Include unchanged greedy, raw-score selection and the saved ridge comparator where possible.
- **Conditional RWD.2, not authorized by this note:** If evidence warrants a separate packet, compare cheap supervised baselines and matched separate BC-initialized heads without changing the actor. Define support/overflow and fixed thresholds before fresh evaluation, use proper scores and calibration/monotonicity checks for probabilities, and check action choices in both utilities. For nonadditive terminal utilities predict the final outcome conditional on the pre-spawn afterstate; do not add the immediate raw merge reward to a probability or transformed terminal utility.
- **RWD.3, before RWD.2:** Test whether reward choice changes PPO learning even though RWD.1 did not establish better direct Monte Carlo choices. Start four paired Adam arms from the same 396k BC actor: historically scaled raw merge points, increments in natural `log1p` cumulative score, increments in maximum exponent, and signed increments in the equal-weight multi-tile milestone sum. Measure after the spawn and before resetting; at `gamma=1` require the increments to telescope. Warm separate scalar critics on the same sampled game tape; only the log arm adds accumulated score as a critic input. Match the historical full-D4 TF32 T=1 PPO protocol (`gamma=1`, `lambda=.98`), advantage normalization, learning rates, shapes and schedules.

## Acceptance criteria

- Recommend a candidate beyond controls only for meaningful non-saturated decision signal, better reproducibility or learnability on comparable budgets, and no material loss in independently evaluated raw score or desired tile outcomes. Lock practical margins and decisions before fresh evaluation; reused panels are exploratory, not deployment confirmation.
- Report missing outcomes rather than inferring tile layouts from scores. Preserve the frozen 396k actor, own-policy/expert target separation, historical final seeds, and the [current actor](../../implemented/architecture/2026-11-18-afterstate-imitation-and-symmetry.md), [PPO reference](../../implemented/architecture/2026-11-18-ppo-reference-protocol.md) and [TD safeguards](../../implemented/architecture/2026-11-18-bounded-afterstate-td.md) decisions. RWD.1 stops before collection, fitting, training or algorithm changes.
- Bound RWD.3 to 61 chunks per arm and four hours all-in under the existing watchdog. Compare development-seed raw score against the frozen actor and the matched raw-reward arm at 0/16/32/61, with common tile, utility, sampled/greedy and diagnostic metrics. Continue through an inconclusive early result; no automatic safety-stop retry, larger run, tuning, reward adoption or final-seed use.

## Risks

- Concavity can prefer a safer action at the cost of rare high scores. Ordinal outcomes can saturate, tie, or have too few positives; continuous probability predictions do not solve absent labels. Board-level correlation across complete games does not prove useful within-root discrimination.
- Small reused root panels, incomplete action coverage, and sparse milestones can leave rankings imprecise. Separate discovery and scoring keys and count unchanged actions as zero; never select a target or threshold from the audit and present it as independently confirmed.

## Alternatives considered

- Normalize raw points: useful for optimization, not a different statistical signal or objective.
- Model the raw-score distribution: preserves the benchmark utility, but its mean still weights the high tail; defer as a separate control.
- Use raw maximum tile or raw top-k mass, or only next-tile success: exponential weights restore tail leverage; a single threshold can tie or discard progress beyond it.
- Increase rollout budgets or network capacity: prior tests motivate checking the target before scaling the estimator.

## RWD.1 evidence

The [completed offline audit](../../../../evidence/rollout-review/packet-rwd1.md) found no objective that earned a replacement for raw score. Retain log score as a continuous control and one bounded multi-tile probability head as an exploratory candidate for a separately authorized RWD.2. This note remains proposed; no reward or algorithm change has shipped. Promoted from the [original unverified draft](https://github.com/BillXu21/2048-Decisions/blob/6d05a30bec5d6439b0380d1fd7e9a773e6453537/.agents/drafts/2026-11-30-alternative-terminal-rewards.md).

## RWD.3 evidence

The [matched PPO pilot](../../../../evidence/rollout-review/packet-rwd3.md) completed all 61 chunks per arm. Multi-tile led trained greedy means but did not establish a benefit over matched raw PPO or frozen BC; no alternative showed a resolved endpoint gain in its own utility against raw PPO. Keep raw score and frozen BC, and stop without scaling or tuning. RWD.2 remains deferred.

## RWD.4 partial evidence

The [continuous-tile comparison](../../../../evidence/rollout-review/packet-rwd4.md) committed 196,608 matched near-greedy transitions before its FP32 terminal audit failed. Log top-three was 96.53% exactly zero; log quadratic was never zero but had tiny late increments. The shared warm-tape diagnostics did not establish a predictive or gameplay advantage over raw score. Clocks were restored; no retry or objective change.

The separately authorized [audit repair and continuation](../../../../evidence/rollout-review/packet-rwd4-repair.md) preserved learner parity and reached 262,144 transitions before a separate telemetry stop. Both 250k greedy comparisons remained unresolved versus BC and archived raw PPO. No objective change or further retry.

## RWD.5A evidence

The [offline reward-family survey](../../../../evidence/rollout-review/packet-rwd5a.md) compared 15 objectives on 640 archived games. Several logs were easier to predict across states, but no objective passed the independent action-evidence screen. Keep raw merge score; retain log score as a diagnostic control, nominate no objective for PPO, and leave RWD.2 deferred. The local 22M attention artifacts did not contain move tapes.

## PPO.14 evidence

The separately authorized [local complete-episode trial](../../../../evidence/attention-review/ppo14.md) completed 16 refreshes per objective from the KBC.4 22M actor. Log-quadratic complete returns were easier for their critic to predict, but the fresh panel established no raw-score or quadratic-utility gain over frozen BC or the matched raw arm. Keep raw score; no adoption or extension.
