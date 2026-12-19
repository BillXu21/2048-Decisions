# TPU.22 — ranked rewards, planned 2026-12-19

Follow-up to [Reward.21](reward21.md). One private v5e-8 execution,
25,200-second platform limit (seven hours). The 24,960-second supervisor
budget includes setup, screening, replay, evaluation, checkpoint and
shutdown, with a further 90-second notebook watchdog allowance.
Quota preflight: 11.85 hours remaining; budget 4.85 hours or more
for a separate continuation after recovery and review. No automatic retry.

## Treatments

* A: raw merge score.
* B: signed multi-tile (C in [combined V1](combined-v1.md)).
* C: square root of P.
* D: P to the 3/4 power.

P sums 2.1^e on the largest eight tile exponents with descending weights
1, 1, 1, .5, .25, .125, .0625, .03125; zero for empty. Use terminal
post-spawn minus pre-action potential, never emit a reset reward. Rank
before and after separately. Difference weighted terms before reduction.
With u=√P_before, v=√P_after, C uses ΔP/(v+u), D uses that increment
times (√v + u/(√v+√u)). This avoids log and small differences between
rounded roots. All 523,188 offline moves matched the float64 Reward.21
definitions (atol/rtol 1e−5), with no lost positive ranked increments.

Same TPU.16 BC actor, separate independent native FP32 attention critic
fits with RMS readout. Identical complete games and draws, every fourth
game held out. Match fit-only remaining-return RMS in model units to A
(divisor 12800). Fresh optimizer states. Muon actor, Adam critic,
TPU.19 2× rates, gamma 1, lambda .98, T=.5, horizon 128, one epoch,
PPO ratio [.85,1.15], .02 prefix KL and .5 actor/critic clips.

## Budget and decision rule

Prefer B2048/L64, fallback B1024/L32, both 32 minibatches. Sequential
admission and fresh-owner exact replay. Preserve physical arithmetic,
terminal, GAE, policy, memory, finite-state and recovery gates. Isolate
failed arms, rebalance synchronized training seconds across healthy arms
in alternating 900-second blocks and shorten the tail. Checkpoint after
blocks and at 100,007,936-row increments. No fixed learning target.

Compare raw scores, quantiles, tile attainment and all four terminal
utilities on paired greedy and sampled games at common time and row
milestones (64 games, seed 22081000). Primary endpoint: independent
512 games/mode, seed 22597000. Treat prediction quality as diagnostic.
Compare complete-return EV with EV after centering errors and targets
within each pre-action max tile exponent, separately by arm and mode.
Stage moment sums checked against direct centered residuals; both signs
of forced milestone terminals tested in all four evaluators. Assess
conditioning, policy displacement, density and GAE alongside gameplay.
Report failed arms, unequal budgets and any fallback geometry explicitly.

## Local qualification

Sealed input SHA-256 `bdf50774bd1e83e8a95e158ffd93bed864919664a303828cb348a56e59dae975`.
48 fit games (113366 rows), 16 held games (44282 rows), 512 warm updates.
Model divisors A/B/C/D 12800 / 1.185851 / 12.49597 / 163.21152.
Initial holdout EV −.071 / .391 / .413 / .177; no gameplay ranking.
Extracted-packet WSL CPU checks passed both shape traces, eight forced
terminals in 65536 rows per primary rollout, maximum GAE error .000292,
16 disposable updates per arm at B256/L4 and full-state round trips.
Physical admission and exact cross-owner replay are pending.

## Submission receipt — 2026-12-19

Private dataset `billll/2048-tpu22-ranked-source/1` ready. The archive
download returned HTTP 404; the versioned single-file download of
`tpu22-input.bin` matched the sealed SHA-256 above (19,470,182 bytes).
One `kaggle kernels push -p notebook --accelerator TpuV5E8 -t 25200`
was accepted. [TPU.22 V1](https://www.kaggle.com/code/billll/2048-tpu22-ranked-rewards/versions/1)
reported `QUEUED`. Remote metadata confirmed private notebook 153425050,
TPU v5e-8 and the ranked source dataset. No training result yet.
