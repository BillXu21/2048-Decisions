# Packet RWD.5A — Offline reward-family survey

**Decision: nominate no replacement objective for PPO.** Keep raw merge score. Log score is a useful prediction control, not a policy improvement: complete-return ridge EV rose from **0.080 to 0.840**, but ordinary audit pair-sign agreement stayed **60.1%**, and independent-holdback agreement stayed **45.8%**. No alternative passed the locked action-evidence screen. This CPU survey did not run PPO or test a new policy.

## Coverage and score clock

- **640 complete games / 1,059,763 transitions** across five full-D4, lowest-legal-UDLR greedy banks from the frozen 396k actor (`10223ac64d280b766cc7b86eb8aedd12eb1af63669c8f9302cb3d6956cf8d14b`): final F.1 `overnight-20261129-222655` and the four V.4 banks in `overnight-20261130-013511`. F.1's interrupted predecessor copies were not counted. Game-disjoint split: 304 fit (63,714 thinned rows), 144 unused dev, 192 audit (314,875 rows).
- **22M attention excluded:** the `21999872` artifacts are actor and training checkpoints; the KBC.4 greedy/sampled JSON contains only 128 scores, lengths and maximum tiles per mode. The evaluator wrote game summaries, not move tapes. Inspected RWD.3, RWD.4 and PPO.11/12 also had summaries/checkpoints rather than eligible frozen move tapes. No trajectory was generated to fill a gap.
- Common clock: post-spawn, pre-reset potential differences at `gamma=1`, with each terminal transition included. `log score = ln(1+cumulative merge score)`; all other logs are natural logs of tile values, top-k sums or Lp norms, not logs of increments. Mass is the untransformed tile sum; each legal move adds one unit of age, so its remaining return is survival length. Top-16 and mass use the same underlying quantity but different utility; mass and survival are closely related because every move spawns one 2 or 4.
- Reconstructed the exact last spawn value from the archived key and sole empty cell after matching **20,610** carried-key and recorded-spawn witnesses. All transitions matched legal slides plus a spawn; terminal boards matched game totals, terminality, and maximum tiles. The worst game/objective telescope residual was **1.78e−15** in native units. No policy inference or rollout dispatch.

## Methods

- Phase tags for trajectory diagnostics: maximum tile `<512`, `512–1024`, `≥2048` before the move. Density and return distributions are transition-weighted. Numerical zero means `|r|≤1e−12`; “effective” means `|r| > 1%` of that utility's complete pre-action return SD on the audit tapes. This is a descriptive threshold, not a PPO criterion.
- Fixed, game-balanced ridge readouts with the same features and penalty for every objective. Fit every eighth move plus the final move, using archived fit IDs only; evaluate every audit move. The input is the board after the slide but before the spawn, with cumulative score and move age supplied to every readout. The targets end after 8 or 128 transitions, or at terminal, and subtract the deterministic slide increment already known at the input. For action ranking, add that increment back; neither the critic fit nor the score uses test-game labels as features.
- For each branch root, compare action pairs across disjoint decision and scoring draws, counting ties as no strict agreement. SNR is the root-averaged cross-stream gap signal in RMS units divided by estimated scoring-and-decision mean-gap noise in RMS units; under independent arm keys the variance adds rather than using paired covariance. Bootstrap resamples source roots; return comparisons also resample scores within root. Critic rankings and empirical branch choices are evaluated separately. They are not treated as oracle labels.
- Conservative shortlist screen locked before analysis: on the ordinary F.1 independent holdback, a positive lower 95% bound on strict sign-replication improvement over raw, lower raw-score bound at least −500 points compared with raw selection, and positive lower own-utility gain versus raw; also require at least raw's sign-replication point estimate on the ordinary audit. At most two candidates; reused overlapping panels and unadjusted intervals do not constitute confirmation.

## Reward density and complete remaining returns

Phases below are early/middle/late (**193,425 / 458,477 / 407,861** moves). Magnitudes are native units; quantiles and SD (square for variance) describe the complete *pre-action* remaining return. Correlation pairs are with terminal raw score / terminal max tile; the last column weights completed games equally and uses the terminal utility instead of the remainder.

| Objective | Zero %, E/M/L | Effective %, E/M/L | Late median nonzero `abs(r)` | Remaining p10 / p50 / p90 | Remaining SD | Remaining corr. | Terminal corr. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw score | 28.51 / 25.85 / 26.24 | 0.98 / 1.44 / 1.39 | 8 | 2,400 / 17,300 / 54,700 | 20,600 | .63 / .61 | 1.00 / .96 |
| Log score | 28.51 / 25.85 / 26.24 | 24.46 / 2.32 / 0.45 | 2.47e−4 | .082 / .787 / 2.77 | 1.32 | −.02 / −.01 | .92 / .90 |
| Log max tile | 97.43 / 99.81 / 99.97 | 2.57 / 0.19 / 0.03 | .693 | 0 / .693 / 2.08 | 1.11 | .00 / .04 | .89 / .93 |
| Log top-2 mass | 93.33 / 99.12 / 99.61 | 6.67 / 0.88 / 0.31 | .0572 | 0 / .693 / 2.26 | 1.07 | .02 / .04 | .92 / .92 |
| Log top-3 mass | 89.06 / 98.13 / 98.30 | 10.94 / 1.81 / 1.10 | .0144 | 0 / .693 / 2.32 | 1.04 | .02 / .03 | .92 / .91 |
| Log top-5 mass | 75.33 / 91.51 / 91.23 | 24.38 / 5.71 / 1.46 | .00362 | .067 / .665 / 2.31 | 1.01 | .01 / .01 | .92 / .90 |
| Log top-8 mass | 43.35 / 62.81 / 63.18 | 36.86 / 2.04 / 0.04 | .00121 | .095 / .685 / 2.30 | .988 | .01 / .01 | .92 / .89 |
| Log top-16 mass | 0 / 0 / 0 | 33.10 / 0 / 0 | 5.26e−4 | .106 / .693 / 2.29 | .979 | .00 / .00 | .92 / .89 |
| Log L1.25 | 0 / 0 / 0 | 28.65 / 2.12 / 0.46 | 1.31e−4 | .059 / .672 / 2.29 | 1.01 | .00 / .01 | .92 / .91 |
| Log L1.5 | 0 / 0 / 0 | 23.12 / 2.12 / 0.46 | 2.93e−5 | .032 / .675 / 2.25 | 1.04 | .00 / .02 | .92 / .92 |
| Log L2 | 0 / 0 / 0 | 18.76 / 1.95 / 0.45 | 1.30e−6 | .009 / .686 / 2.18 | 1.07 | .00 / .03 | .91 / .93 |
| Log L4 | 0 / 0 / 35.56 | 10.37 / 0.90 / 0.19 | 5.09e−11 | 6.46e−5 / .693 / 2.09 | 1.10 | .00 / .04 | .90 / .93 |
| Log top-5 L1.5 | 75.33 / 91.51 / 91.23 | 20.55 / 3.22 / 0.58 | 7.37e−4 | .026 / .675 / 2.25 | 1.05 | .01 / .02 | .92 / .92 |
| Total mass | 0 / 0 / 0 | 0 / 0 / 0 | 2 | 366 / 1,940 / 5,270 | 1,930 | .60 / .56 | 1.00 / .95 |
| Survival length | 0 / 0 / 0 | 0 / 0 / 0 | 1 | 166 / 881 / 2,400 | 878 | .60 / .56 | 1.00 / .95 |

Density did not imply useful step magnitude: log L2 was nonzero on every observed step at this tolerance, yet its late median was only **1.22e−6 of full-return SD**, and **0.45%** of late increments passed the effective threshold. Raw gave small rewards frequently and occasional large merges. Untransformed mass and length were dense by construction, but neither had an increment above the effective threshold. Length and mass's terminal correlations with raw round to 1.00, not exact equality.

## State-value prediction (held-out games)

Each cell is **explained variance / RMSE divided by audit target SD**; full bias is signed `prediction − target` divided by that utility's overall full audit target SD. These are observed-action afterstates, not counterfactual decisions.

| Objective | 8 transitions | 128 transitions | Complete | Full bias E/M/L |
|---|---:|---:|---:|---:|
| Raw score | .053/.973 | .172/.913 | .080/.993 | −.62 / −.34 / +.05 |
| Log score | .778/.471 | .973/.166 | .840/.433 | −.43 / −.19 / .00 |
| Log max tile | .333/.817 | .826/.419 | .764/.519 | −.46 / −.21 / −.01 |
| Log top-2 mass | .471/.727 | .906/.308 | .772/.513 | −.48 / −.21 / .00 |
| Log top-3 mass | .598/.634 | .950/.225 | .789/.496 | −.48 / −.21 / .00 |
| Log top-5 mass | .772/.477 | .980/.142 | .801/.483 | −.48 / −.21 / .00 |
| Log top-8 mass | .866/.365 | .989/.109 | .808/.474 | −.47 / −.20 / .00 |
| Log top-16 mass | .918/.286 | .991/.096 | .813/.467 | −.46 / −.20 / .00 |
| Log L1.25 | .824/.420 | .968/.180 | .800/.483 | −.47 / −.21 / .00 |
| Log L1.5 | .681/.565 | .935/.257 | .791/.494 | −.48 / −.21 / .00 |
| Log L2 | .508/.701 | .886/.340 | .779/.506 | −.47 / −.21 / −.01 |
| Log L4 | .370/.794 | .832/.412 | .765/.519 | −.47 / −.21 / −.01 |
| Log top-5 L1.5 | .600/.632 | .930/.267 | .788/.497 | −.48 / −.21 / −.01 |
| Total mass | .044/.978 | .171/.921 | .122/.974 | −.65 / −.35 / +.04 |
| Survival length | .334/.817 | .172/.922 | .122/.974 | −.65 / −.35 / +.04 |

These metrics include predictable progression across states; they do not isolate the contribution of any one feature. For example, short-horizon survival is fixed unless the game ends inside the window. Large gains in these metrics did not carry over to the action rankings below; early complete returns were underpredicted across the family.

## Action evidence by branch stream

- F.1 sealed **2,888** branches with points, lengths and terminal boards. The common family comparison uses **28** ordinary audit roots (4 decision + 4 disjoint shared-key scoring draws per action from the discovery role) and **4** overlapping ordinary audit roots with independent scoring keys (8+4, scoring keys independent across actions). Expert roots (4 audit and 4 discovery) were scored separately and do not enter the screen. Confirmation-only rows and ordinary discovery roots did not enter it.
- V.2 (**1,376** saved branch scores) and V.4 (**3,164**) do not supply corresponding terminal boards or complete branch lengths; only raw and log score are compared. V.2 uses 48 roots with a 4+4 division of its historical scoring draws; V.4 uses 48 audit roots and independent 4+8 historical roles. No source-game tile or length was copied into a counterfactual branch.

| Objective | Audit pair agreement / top ties % | Independent pair agreement / top ties % | Independent pair agreement with raw score % | Audit / independent gap SNR | Critic audit pair agreement / strict top % |
|---|---:|---:|---:|---:|---:|
| Raw score | 60.1 / 10.7 | 45.8 / 0 | 45.8 | .66 / .75 | 58.3 / 25.0 |
| Log score | 60.1 / 10.7 | 45.8 / 0 | 45.8 | .73 / .57 | 57.7 / 28.6 |
| Log max tile | 38.7 / 35.7 | 33.3 / 50 | 33.3 | .65 / .43 | 34.5 / 14.3 |
| Log top-2 mass | 50.6 / 25.0 | 37.5 / 0 | 37.5 | .70 / .51 | 50.0 / 17.9 |
| Log top-3 mass | 54.2 / 21.4 | 33.3 / 0 | 41.7 | .71 / .54 | 54.8 / 25.0 |
| Log top-5 mass | 58.9 / 10.7 | 45.8 / 0 | 45.8 | .73 / .59 | 57.1 / 32.1 |
| Log top-8 mass | 59.5 / 10.7 | 45.8 / 0 | 45.8 | .74 / .60 | 55.4 / 25.0 |
| Log top-16 mass | 60.1 / 10.7 | 45.8 / 0 | 45.8 | .74 / .60 | 58.3 / 28.6 |
| Log L1.25 | 60.1 / 10.7 | 33.3 / 0 | 41.7 | .73 / .57 | 60.1 / 32.1 |
| Log L1.5 | 57.1 / 10.7 | 33.3 / 0 | 41.7 | .72 / .54 | 55.4 / 28.6 |
| Log L2 | 57.7 / 10.7 | 37.5 / 0 | 37.5 | .70 / .50 | 53.6 / 25.0 |
| Log L4 | 57.1 / 10.7 | 37.5 / 0 | 37.5 | .66 / .45 | 53.6 / 21.4 |
| Log top-5 L1.5 | 56.5 / 10.7 | 33.3 / 0 | 41.7 | .72 / .54 | 54.2 / 25.0 |
| Total mass | 58.3 / 10.7 | 54.2 / 0 | 45.8 | .69 / .78 | 57.7 / 25.0 |
| Survival length | 58.3 / 10.7 | 54.2 / 0 | 45.8 | .70 / .78 | 57.7 / 25.0 |

- **No resolved independent gain.** The highest holdback sign estimate (mass/length, **54.2%**) was **+8.3 pp** over raw [−8.3,+25.0] and nominated the same four actions as raw. L2 changed one action; its raw-score contrast versus raw selection was **−200** [−9,781,+7,459]. Log-max changed two; **+4,173** [−8,123,+17,370] is not a resolved gain. Every holdback gap-SNR interval included zero (raw **0.75** [0,1.22], mass **0.78** [0,1.26]). These are local branch contrasts over few roots, not episodic PPO advantage estimates.
- **Score-only check:** log versus raw improved strict pair-sign agreement on V.4 (**60.4% vs 54.9%**, +5.6 pp [+0.7,+10.4]), but raw points from its selected actions were unchanged within uncertainty (**+142** [−1,688,+1,938]). V.2's +1.4 pp [−3.5,+5.6] did not resolve; its raw-score contrast was **+164** [−2,250,+2,686]. Neither panel provides alternate tile-utility labels.
- **Critic action rankings did not track EV.** Full-return log score vs raw EV **.840 vs .080** gave ordinary F.1 critic pair agreement **57.7% vs 58.3%**. The log-top-16 critic had **.813** EV and matched raw's pair agreement. Its action choices scored **+42** [−4,015,+3,746] against unchanged greedy on the ordinary audit; raw critic **−1,434** [−6,060,+2,473]. Critic gain intervals here resample roots with the held-back scores fixed. No deployment inference.

## Reproduction boundary

- Run locally from `jax_experiments/attention_pair_active/`: `python -B -m unittest -v test_rollout_rwd5a`, then `python -B rollout_rwd5a.py runs/rwd5a-offline/result.json` (new output only). Four focused tests passed and two CPU executions produced byte-identical JSON. The pre-analysis conventions are in local `rwd5a_protocol.md`. Aggregate result SHA-256: `9910337ee5d7b23fe19d127cee6cce5927aa1e2308625da33a96b0dd991ee5c2`. Historical verifiers check the source and branch inputs before use; local code/report retain phase distributions and interval details.
- Bound to the archived 396k policies and small reused branches. No evidence here on move-level reward distributions from 8M or 22M attention, no rollout regeneration, final seeds, actor updates, GPU changes or PPO. Nothing changes the frozen attention deployment, the historical 50,407 CNN reference, or the deferred RWD.2 decision.
