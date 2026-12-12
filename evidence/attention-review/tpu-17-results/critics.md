# TPU.17 — critic sensitivity is not a policy ranking

[Review](README.md) · [Methods and integrity](integrity.md) · [Gameplay](gameplay.md)

**At 100M, the strongest policy had the worst fixed-BC return RMSE of the four raw arms.** Critic AdamW kept activations and Jacobians much smaller, without demonstrating better policy scores. Critic Muon drove clipping almost to saturation in both H and I; only I led. This falsifies a simple within-run ordering by diagnostic size, not the possibility of later collapse.

## Three different questions

1. **Training regression:** `.5 × mean((V−target)²)` uses shuffled bootstrap/GAE targets from the current rollout. With constant full batches and no early stops, `sqrt(2 × mean(chunk value_loss))` is a pooled RMSE before each update. Multiply by 12,800 for raw score or 4 for multi-tile utility. It is not complete-return error. Raw rewards enter GAE divided by 128; GAE uses critic output ×100, then targets divide by 100. Signed multi enters divided by 4, without that 100 factor. Do not compare the absolute raw vs multi losses.
2. **Fixed complete-return regression:** 64 initial-policy games split 48 fitting / 16 game-disjoint holdout. Matched 512-step fits, four heads/recipes evaluated separately; log-quadratic diagnostic only. The 1,024 fixed rows are a subsample of those 16 games, with original actor score features and returns. They are neither 1,024 independent games nor returns under the learned policies. Also used for calibration; not a locked scientific test. NRMSE divides by target SD within reward, explained variance removes mean residual bias. E transforms its raw head as `5.25 sigmoid(center + raw/gain) − Φ(board)/4`, predicting remaining utility in the same units as D. This constrains expected terminal utility to 0–21, not the signed increment to be positive.
3. **Policy learning:** pair actual game scores and tile reach under frozen policies. An additive level error can hurt fixed RMSE without destroying useful advantage ordering. Conversely, accurate predictions of the old policy's returns need not produce good advantages on new states. The value function also takes detached current actor scores during training; the fixed probe holds those inputs at BC.

## All-arm 30–50M window and 50M snapshots

Norm: median of chunk means of 16 pre-clip global gradient norms. Clip: fraction of applied critic updates over .5. Train RMSE in score points (A/B/F/G/H/I/J) or utility (C/D/E). Fixed RMSE and bias in the same natural units from the logged physical complete-return probe. `||θ||` is combined L2 of all critic parameters including biases. `J` is local CPU RMS parameter-Jacobian norm in **model output units** on 128 common boards; compare within a reward family.

| Arm | Norm | Clip % | Train RMSE | Fixed RMSE | Bias | NRMSE | Expl. var. | ‖θ‖ | J |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A|.628|54.02|2,431|30,017|+9,141|.970|.147|185|50.8|
|B|1.128|80.59|4,987|28,812|−90|.931|.134|206|31.0|
|C|.074|.50|.175|1.859|+.638|.763|.486|140|29.5|
|D|.236|16.80|.354|1.740|+.079|.714|.491|168|70.6|
|E|.167|6.89|.340|1.739|+.029|.714|.490|147|40.2|
|F|.576|50.39|2,383|28,004|+1,231|.905|.183|187|38.9|
|G|.588|51.55|2,472|27,766|+1,383|.897|.198|187|30.1|
|H|38.56|99.19|3,009|27,740|+3,992|.896|.214|279|863.8|
|I|62.32|99.48|3,188|28,402|+8,032|.918|.226|273|1368.0|
|J|.429|37.37|2,410|29,662|+10,171|.958|.190|149|26.4|

- Matched fit NRMSE raw .918, signed .781, bounded .756 and diagnostic log-quadratic .519. Different labels have different predictability. D improved fixed error vs C but had worse policy scores; B similarly reduced raw bias vs A but played worse. E and D arrived at nearly identical fixed return error despite distinct sensitivity, greedy and sampled behavior.
- The raw λ=1 training residual was roughly twice A's, and D's roughly twice C's. Trace length changes the regression target, so this does not establish a worse predictor at λ=1. Lower multi-tile clip rates may reflect target scale, sparsity or conditioning, not an intrinsically better critic. Actor gradients were already clipped on ≥99.9% of late updates across arms. This is distinct from PPO ratio clipping, rare even for F.
- Among **seven raw arms only** at 50M, descriptive Spearman rank correlations with locked greedy / sampled mean: parameter norm −.04/−.46, logged FC1 RMS .00/−.07, logged eight-board Jacobian +.25/+.25, critic clip fraction +.25/−.11, fixed NRMSE −.21/+.57. These small, dependent, treatment-confounded groups support no stable monotonic rule. They are not a causal analysis or seven independent seed replications.

## Evolution beyond 50M

Raw arms share the same fitted starting critic: L2 33.81, logged FC1 RMS .123, fixed RMSE 28,432, bias +381, independent J 18.69. Time series below use **10/30/50/75/100M** checkpoints. FC1 is post-GELU RMS on the same first 16 held boards, logged on TPU.

| Arm | Parameter L2 | FC1 RMS | Fixed NRMSE |
|---|---|---|---|
|A|79 / 145 / 185 / 223 / 252|1.76 / 2.01 / 2.80 / 6.32 / 20.16|.921 / .969 / .970 / .967 / 1.053|
|H|159 / 238 / 279 / 317 / 352|3.34 / 45.46 / 120.61 / 292.68 / 496.43|.909 / .905 / .896 / 1.032 / .920|
|I|157 / 229 / 273 / 313 / 341|3.01 / 70.75 / 240.14 / 400.95 / 431.45|.960 / .907 / .917 / .952 / 1.256|
|J|77 / 128 / 149 / 161 / 167|1.32 / 1.60 / 2.15 / 2.03 / 2.32|.948 / .937 / .958 / .909 / .904|

| Arm | 50–75M norm / clip / train RMSE | 75–100M norm / clip / train RMSE | 100M fixed RMSE / bias | 100M EV | 100M greedy / sampled |
|---|---|---|---|---:|---:|
|A|1.13 / 73.18% / 2,608|2.78 / 90.99% / 2,863|32,584 / +14,954|.125|95,702 / 76,045|
|H|63.07 / 99.59% / 3,258|85.45 / 99.75% / 3,558|28,473 / +6,978|.205|89,691 / 70,963|
|I|100.33 / 99.72% / 3,296|123.64 / 99.77% / 3,482|38,874 / +26,727|.169|107,603 / 83,957|
|J|.51 / 45.44% / 2,431|.55 / 48.71% / 2,472|28,000 / +3,751|.197|92,000 / 74,263|

This extends [PPO.19L](../ppo19l.md): TPU.16 native norms .585 and 51.0% clipping at 30–50M resembled A here, but TPU.16 ended there. **A does develop substantial later growth**, as did the full-D4 historical run, without proving identical dynamics. H/I grew much earlier. By 75–100M I's gradient norm was ~44× A's while training RMSE was only ~1.22× A's. Residual size alone does not account for the scale. For squared loss the batch gradient combines residuals times parameter derivatives; alignment and cancellation also matter.

## Independent read-only CPU sensitivity check

Loaded hash-verified critic snapshots and the fixed holdout with the original JAX 0.11.2 `value` function, highest precision, no optimizer calls. Recomputed predictions and hidden RMS on **all 1,024** fixed rows and per-board `‖∂V/∂θ‖₂` on the **first 128**, in batches of eight. This widens the archived 16-board activation and eight-board Jacobian probes; it does not add games. Recomputed endpoint fixed errors agree to rounding (small hardware differences). CPU and TPU sensitivity panels differ in sample size; not a cross-device bitwise test.

| 100M | Final residual block RMS | FC1 / FC2 RMS | J RMS / median / p95 | TPU J RMS (8) | corr(V, old return) |
|---|---:|---:|---:|---:|---:|
|A|2.76|20.52 / 23.49|209 / 208 / 305|218|.405|
|H|71.55|575.94 / 119.23|1483 / 1670 / 1890|1546|.456|
|I|35.50|455.43 / 178.60|1868 / 1982 / 2469|1896|.449|
|J|.45|2.31 / 2.92|35 / 34 / 53|38|.445|

I's large median shows this is not one anomalous board. Its fixed 100M error contains a substantial level shift: after subtracting bias the residual SD is about 28.2k, despite 38.9k RMSE. A stronger current policy might reasonably expect higher continuation scores than the initial actor; extrapolation on old boards and features, critic calibration drift or instability could also cause the shift. The static labels cannot separate them. The diagnostic is sensitivity to **parameters**, not board perturbations, action ranking or an estimate of actual optimizer displacement.

AdamW reduced 100M J RMS ~83% relative to A and late clipping by ~42 percentage points at similar throughput. Its mean scores did not clearly improve. H and I have similarly saturated clipping yet different gameplay. Large sensitivities plausibly increase numerical and longer-horizon risk; clipping and adaptive normalization may contain the realized step. Nothing here proves increased sensitivity helps learning, is harmless after 100M, or should be suppressed at any cost. Direct on-policy returns and controlled changes to critic conditioning are needed.
