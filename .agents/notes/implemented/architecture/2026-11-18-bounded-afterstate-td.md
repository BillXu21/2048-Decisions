# Decision Note: Gate TD initialization and continuation on gameplay and calibration

Status: implemented

## Problem

Afterstate TD avoids PPO's actor-critic optimization burden, but afterstate returns, teacher rankings and bootstrapped loss are different quantities. Early gains did not show whether the resulting values were calibrated or stable.

## Decision

Use the next-reward convention, legal targets, terminal masks and saved full-state restart packets. Treat selected PPO as the strength reference; keep slow one-step and eight-step as experimental TD alternatives. Inspect complete own-policy returns and gameplay across milestones; refuse the tested BC head fits when gates fail, and stop arms that trip verified degradation/divergence conditions. Record scratch fallback explicitly and never quietly continue a stopped arm.

## Consequences

The early fast-refresh recommendation is superseded by longer three-seed evidence and a divergence stop. Later TD(1) with slow refresh provided the best confirmed TD checkpoint but also stopped for excessive positive bias. TD(8) completed its cap but did not recover its early score peak. Stable long-run TD remains unresolved; target lag is not Double Q, and joint BC/value initialization is proposed. Historical rationale owner: bounded-afterstate-TD note and append-only results in the local TD packet.

## Alternatives considered

- Train from teacher MC fits: worse initial play and severe own-policy optimism did not support adoption.
- Start from raw BC, or from head-only calibration: neither ranking nor absolute/terminal calibration gates were jointly met.
- Copy more rapidly: initially helped short runs, but later inflated predictions and caused a guarded stop.
- Declare eight-step best at 262k: crossed intervals included zero and later learning reversed that mean ranking.

## Results

- [TD pilot](../../../../evidence/td_initial_pilot.md): conventional scalar tuples were faster at the tested budget; CNN TD improved but did not approach PPO.
- [Scratch follow-ups](../../../../evidence/td_followups.md): fast refresh flattened; one replica diverged in the matched-time packet.
- [Long-horizon evidence](../../../../evidence/td_long_horizon.md): both calibration attempts rejected; best TD(1) mean 24,926.47 on 128 held-out games, with bias stop. No TD replacement for PPO established.

### 2026-12-23 - Critic34 frozen TPU25 baseline

CPU diagnostic on 16,384 positions: remaining-score EV .170 overall and .032 within stages. Exact spawn averaging ranked 377/665 non-tied Search33 pairs correctly, with unresolved isolated gain of +1,324 [−1,793, +4,355]. [Methods and limitations](../../../../evidence/rollout-review/critic34.md).

### 2026-12-23 - Critic34 offline afterstate pilot

Five matched small MLPs, 845,606 moves per pass, four passes. Half MC / half TD(.98) led final validation EV (.145) but achieved only 46.3% pair agreement. Pure TD severely underpredicted after four target refreshes. Verified 20 checkpoints; no gameplay promotion. [Training and recovery](../../../../evidence/rollout-review/critic34.md#offline-afterstate-pilot).

### 2026-12-23 - Critic35 warm-start TD pilot

384 frozen TPU25 games, 4,743,812 moves, shared Monte Carlo initialization, 83 target refreshes/pass. TD(.995) reached .166 EV at pass two; TD(.999) ended with lowest realized pair regret but no resolved gain over PPO. Nine checkpoint restores verified. [Matched results](../../../../evidence/rollout-review/critic35.md).

### 2026-12-24 - Critic36 constrained expected TD

Exact spawn averaging at 719,841 afterstates improved final .995 ranking agreement to 52.6% but did not establish an isolated score gain over sampled TD or PPO. Verified all four restores. [Methods and matched comparisons](../../../../evidence/rollout-review/critic36.md).

### 2026-12-24 - Critic36 repeated terminal returns

32,768 verified greedy continuations estimated a single-return EV ceiling of .309 [.284,.333]. PPO captured 96.8% of predictable variance but underpredicted by 29,120 points. Expected TD(.995) reduced absolute error without establishing a decision gain. [Repeated terminal returns](../../../../evidence/rollout-review/critic36.md#repeated-terminal-returns).

### 2026-12-25 - Critic39 PPO tape and frontier values

Three small auxiliary models trained on 2,097,152 frozen-policy PPO transitions showed no resolved gain. Using the native PPO critic after 64 greedy moves added +281 points per reconstructed game [−3,028,+3,449] over survival alone on reused Search33 seeds. Unpaced training triggered the 87°C guard; exact cross-process tape replay remains unresolved. [Methods and limitations](../../../../evidence/rollout-review/critic39.md).

### 2026-12-26 - Critic40–41 survival and milestone heads

Detached linear heads reduced 256/1024 survival Brier error by 20%/15% vs scalar probes. After 512 matched critic updates, weak joint gradients left score MAE unresolved and hurt 1024 survival and 16384 forecasts. No actor update. [Matched design and results](../../../../evidence/rollout-review/critic40-41.md).
