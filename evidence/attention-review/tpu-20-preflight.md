# TPU.20 — alternative rewards, local qualification and submission attempt

2026-12-16. **Kaggle rejected the single push. No TPU.20 run or
physical benchmark is established.** No modification to TPU.19.

## Receipt

* `kaggle quota`: 6.75 of 20 TPU hours used, 13.25 remaining before
  and after the attempt. No separate reservation field. TPU.19 V1 was
  queued at preflight. Budgeting its full six hours left 7.25 hours.
  [Kaggle's TPU documentation](https://www.kaggle.com/docs/tpu.md)
  permits nine hours/session. Seven hours here is a campaign cap.
* Private `billll/2048-tpu20-reward-source/1` became ready and downloaded
  back with the exact notebook-pinned payload SHA-256
  `70ff8e30f4329c96ce12ee6dde35e2f064658f7317f287f3f5d0dc7d01b3a553`.
* Intended private notebook `billll/2048-tpu20-reward-comparison`.
  One `kernels push -p notebook --accelerator TpuV5E8 -t 25200` returned
  **`Kernel push error: Maximum batch TPU session count of 1 reached.`**
  Subsequent status lookup returned HTTP 404; `kernels list --mine
  --search tpu20` returned `Not found`. No version receipt, no queue
  confirmation and no retry. This is a concurrency constraint, not an
  observed exhaustion of weekly hours. No wait or deferred submission.

## Four objectives

Based on [RWD.3](../rollout-review/packet-rwd3.md),
[PPO.18L](ppo18l.md#same-trajectory-reward-audit-on-stronger-actors)
and [TPU.17](tpu-17-results/critics.md). With cumulative raw score S,
exponents e, and actual tile values v (empty = 0), each reward is a
one-move increase in the named potential. Include the real terminal
post-spawn board; exclude resets. No change to the utility definitions.

| Arm | Potential | Model divisor | Fit nonzero | Fit RMS increment / divisor | Holdout RMSE, model units | Holdout EV |
|---|---|---:|---:|---:|---:|---:|
| A | S | 12800 | 73.41% | .00845 | 2.171 | −.071 |
| B | natural log(1+S) | .49964483 | 73.41% | .08699 | 1.024 | .842 |
| C | sum over j=9…15 of min(3, count(e≥j)) | 1.18585095 | .453% | .06125 | 1.791 | .391 |
| D | ½ log₂(sum v²) | .58585003 | 100% | .05806 | 1.185 | .806 |

B alone adds `log1p(pre-action S)/10` through a zero-initialized input
to the hidden layer. Carry the score through bootstrap, shuffled training
rows and evaluation. Compute the log increment as `log1p(merge/(1+S))`.
D uses the equivalent log1p ratio after differencing high/low squared
tile sums separately so small spawns survive FP32 cancellation.
For C a 256 pair can give +1 and a 1024 pair −1; signed, not clipped.

All treatments use the same TPU.16 continued BC actor
`d103b66a766b69adefb848919e8df6c7abf3707c5783db9ce2054232993f6475`.
Collected 64 complete T=.5 games beginning at seed 20170000, every
fourth game held out: 48/113,366 fit games/rows and 16/44,282 holdout.
Fit-only complete-return RMS in natural units: 44,595.28 / 1.74077 /
4.13151 / 2.04111. Match each transformed return RMS in model units
to A; fixed divisors, no online changes. A still uses merge/128 and
value ×100 for GAE. Other arms use 100 × increment/divisor for GAE,
then divide targets by 100. This changes numerical scaling vs historical
multi and quadratic divisors, not objective ordering. Matched 512-step
separate Adam fits on identical row draws. Discard fit optimizer states.
Holdout prediction quality is not evidence for gameplay superiority.

## Qualification

CPU pinned WSL stack ran all four 4,096-row chunks (16 valid updates
each, no prefix stops, max prefix KL .000120), checkpoint round trips,
and both geometry traces. Additional Windows CPU B2048/L64 rollout
audits tested 65,536 transitions and eight forced terminals per arm,
including both signs of C. Recomputed merge points from tile mass and
spawn, checked the potential telescope, reset boards and pre-action
scores, final bootstrap, float64 backward GAE, normalization and returns.
Maximum absolute GAE deviations A/B/C/D: .000119/.000389/.0000662/
.000590 in GAE units. An initial fixed-tolerance test flagged one B
residual (error .000340 on a near-cancelled result); the revised audit
propagates an FP32 magnitude-dependent error allowance through nonterminal
edges, capped at .002, and independently checks both formed targets and
float64 targets. No learner change. Also checked a tiny quadratic
increment beside a 65,536 tile, forced-terminal evaluation, B diagnostics,
clock redistribution simulation and all eight extracted packet traces.
No local test establishes physical replay, throughput or long stability.

## Staged protocol

Native FP32 RMS-readout attention, Muon actor with Adam critic and
fresh moments. TPU.19 2× rate approach: actor stored 8e−6 and matrix
1.53446e−5, critic 6e−4. B2048/L64 preferred; B1024/L32 fallback per
arm. Both use 32 minibatches per 128-step rollout, one epoch, γ=1,
λ=.98, T=.5, .5 gradient clips, [.85,1.15] PPO ratio and .02 prefix KL.
Require physical checks with compiler/allocator headroom and exact
next-chunk digest replay by a freshly acquired owner before training.

Equal synchronized training seconds, not a 400M stop. Rebalance healthy
arms toward common 900-second clock boundaries, shorten the last round
using remaining time and measured audit overhead. Preserve earlier
comparisons and redistribute future time after isolated failures. Record
compile, evaluation, diagnostics and checkpoint costs apart from training;
inclusive training includes chunk checks. Reserve 240 s outside the
supervisor, 360 s for shutdown/publication, and 180 s + 180 s per
healthy arm for endpoint work. Targets can differ by a chunk or be
truncated by a deadline. No ranking-based extension.

Compare at common 100,007,936-row increments and 900-second training
boundaries using 64 paired games per mode. Independent locked 512-game
greedy and sampled endpoints (seed 20597000). Record raw score vectors,
medians, tile maxima, all four terminal and net utilities, current-policy
calibration, reward density and magnitude, GAE, fixed-panel Jacobian,
activation and attention statistics, readout concentration, actor
conditioning, policy KL and measured last-chunk movement. Evaluate raw
gameplay and cross-utility tradeoffs at both budgets. Full state and
actor round trips, atomic receipts and double-hashed inventory after
owner exit; external recovery requires the independently logged pin.
