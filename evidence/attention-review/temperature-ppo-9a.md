# Packet 9A — Temperature-aware PPO from frozen 396k BC

**T=0.25 made the frozen sampled policy substantially stronger than T=1, but did not improve PPO's greedy endpoint.** After 65,536 transitions, greedy play fell from **36,835.63 to 29,987.63** (−18.6%; paired 95% interval for the change **[−12,691, −1,072]**). The equally trained historical T=1 Adam arm scored **30,257.66**; the head-to-head difference was unresolved. Stop at 16 chunks and retain the frozen BC actor as the attention gameplay reference. There is no basis here to promote the temperature-aware training path or extend this trajectory.

## Stage 1 — Frozen temperature sweep

| Policy | Mean | Median | % of greedy mean | Mean / median moves | Reach ≥1024 / ≥2048 / ≥4096 / ≥8192 | Entropy (nats/move) | Non-greedy moves |
|---|---:|---:|---:|---:|---:|---:|---:|
| Greedy (D1) | 36,835.63 | 29,576 | 100.0% | 1,840.0 / 1,518 | 119 / 78 / 34 / 4 | 0 | 0% |
| T=1.0 (D1) | 16,943.63 | 16,088 | 46.0% | 971.6 / 944 | 88 / 24 / 4 / 0 | 0.518 | 22.64% |
| T=0.5 | 25,333.47 | 20,076 | 68.8% | 1,361.9 / 1,186 | 97 / 54 / 11 / 0 | 0.293 | 12.30% |
| **T=0.25** | **32,097.28** | **29,654** | **87.1%** | **1,658.1 / 1,552** | **111 / 69 / 20 / 2** | **0.152** | **6.39%** |
| T=0.1 | 30,139.25 | 27,472 | 81.8% | 1,557.8 / 1,439 | 110 / 72 / 22 / 1 | 0.064 | 2.72% |

Only T=0.25 crossed both gates. It reduced the frozen sampled deficit versus greedy from **19,892 to 4,738 points**. T=0.1 missed both gates. No game reached 16,384.

## Stage 2 — Matched gameplay at chunk 16

| Evaluation mode | Shared frozen origin | T=0.25-trained Adam | Historical T=1 Adam | T=0.25-trained minus origin [paired 95% interval] | T=0.25-trained minus historical [paired 95% interval] |
|---|---:|---:|---:|---:|---:|
| Greedy | 36,835.63 | 29,987.63 | 30,257.66 | **−6,848 [−12,691, −1,072]** | −270 [−5,543, +5,328] |
| Sampled T=1.0 | 16,943.63 | 16,478.31 | 15,170.59 | −465 [−2,973, +2,046] | +1,308 [−973, +3,619] |
| Sampled T=0.25 | 32,097.28 | 33,157.34 | 33,655.38 | +1,060 [−4,398, +6,422] | −498 [−5,755, +4,757] |

Neither sampled comparison established a gain. Even at T=0.25 deployment, the trained candidate did not resolve a gain over playing the frozen actor at T=0.25. Historical T=1 Adam also lost **6,578** greedy points versus the same origin [−12,452, −717]. The experiment shows that shrinking the frozen sampling–deployment gap was insufficient to prevent regression **in this run**; it does not establish equivalence between training arms or isolate the cause. Chunks 32 and 61 were not run because of the greedy regression gate, not a timeout or numerical fault.

## Learning diagnostics and verification

| Diagnostic | T=0.25-trained | Historical T=1 Adam |
|---|---:|---:|
| Origin → endpoint forward KL on 717 fixed boards, both evaluated at T=1 | 0.00819 | 0.01704 |
| Same forward KL, both evaluated at T=0.25 | 0.04120 | 0.08216 |
| Greedy choice changes / legal pair-order changes | 60/717 (8.37%) / 6.27% | 63/717 (8.79%) / 6.13% |
| Training entropy at behavior temperature | 0.1624 | 0.5318 |
| Minibatch KL from rollout behavior / ratio clip fraction | 0.00277 / 4.50% | 0.00100 / 2.17% |
| Realized actor step L2, block matrices / all other parameters | 0.001316 / 0.000741 | 0.001377 / 0.000768 |
| Optimizer minibatches / epoch-prefix KL stops | 768 / 0 | 768 / 0 |

The cooler arm moved less in origin-relative probability KL at either **fixed evaluation temperature**, but changed about as many greedy choices. Its smaller realized parameter steps still produced **more** clipping and higher local KL at its sharper training temperature. The two KL comparisons measure different things: drift from the common origin on frozen boards, and drift from per-chunk behavior on sampled training minibatches.

Critic warmup selected epoch **2 of 8** using **86,906 fit** and **11,187 validation** rows (validation MSE **0.003128** in scaled target units). Thirty rollout games ended across the 16 chunks. The terminal-observed advantage check covered **1,688 rows across 11 chunks**. Median across those chunks: value bias **+3,155 points** (prediction minus realized remaining reward), RMSE **3,349 points**, and correlation of normalized GAE with realized reward-to-go minus value **0.800** (range **0.077–0.971**). This proxy shares the baseline and trajectory with GAE, omits censored tails, and has no matched historical counterpart; it cannot show that changed actions were beneficial or that the critic improved relative to historical Adam.

**Verification:** `overnight-20261128-230744` completed in **36m57s all-in** from launcher registration. Loaded CUDA clocks were verified at **1,800 MHz**; peak **79°C / 2,841 MiB**, longest telemetry interval **1.42 s**. The worker exited cleanly and default-clock reset and post-reset query returned 0. The direct and fresh-process restored first chunk matched exactly on next state and trace, all 17 boundaries (including zero) were checked, the D1 T=1 diagnostic replay matched all historical gameplay rows, and no final confirmation seeds were used. Result SHA-256: `b8cacbbd54b24939420598bcae2782e9c2bc03aefb116de3705cbe400158bf08`. Checkpoints, game rows, and telemetry remain local.

## Protocol

The question is whether reducing the sampling–deployment gap improves PPO on this attention actor. This is a separately bounded experiment, not a continuation of the [closed campaign](campaign-2026-11-28.md) or of the historical Adam trajectory.

- **Stage 1:** Compare T=1, 0.5, 0.25, 0.1 and greedy on PPO development seeds `6120000–6120127`. Reuse the verified [D1](frozen-policy-7a.md) T=1 and greedy game rows. D1 did not save per-move entropy or sampled-versus-greedy decisions; an exact-row T=1 replay adds those diagnostics, not new score evidence. Entropy and disagreement are averaged over live moves, not over games; for greedy the deployed policy has zero entropy and disagreement. “Tile reach” counts games that reached at least the indicated tile.
- **Selection:** Take the highest sampled temperature with mean ≥85% of greedy and ≥5% of live moves differing from lowest-legal-index greedy. If none passes, take the strongest cooled setting that still reaches 5%; if all cooled settings fall below 5%, maximize score retention × the fraction of the exploration target reached, breaking ties toward the higher temperature.
- **Stage 2:** Start a new Adam trajectory from the identical frozen actor (`10223ac64d280b766cc7b86eb8aedd12eb1af63669c8f9302cb3d6956cf8d14b`) with a freshly fit critic. Critic warmup keeps the historical 64 games (56 fit / 8 held out), 50-move returns, eight epochs and held-out selection, but collects games from the selected categorical behavior. The same `log_softmax(raw / T)` supplies rollout action sampling, the old distribution, the new distribution, PPO ratios and KL. The critic still receives unscaled, detached, pre-actor-update scores. Full D4, rollout/minibatch geometry (32 × 128, 256), Adam actor/critic LRs (1e−5 / 3e−4), γ=1, λ=.98, and the float64 epoch-prefix KL stop remain unchanged. The reference target path is retained.
- **Checkpoints and evaluation:** Train to chunk 16 (65,536 transitions) and compare against the shared origin and the historical T=1 Adam checkpoint at equal transitions, using the same development games in all three modes: greedy, T=1 sampled, and selected-temperature sampled. Saved historical rows are reused when available. The 256-capacity / 128-live reference evaluator stays in use for newly measured checkpoints; earlier 128-lane parity was specific to the frozen origin and Adam-61 greedy cells. `save_dots` was not previously qualified on the changed objective. Explicit TF32 is used throughout the actor path.
- **Continuation rule:** At chunk 16 and again at 32, stop for clear greedy regression (≥15% below origin with a negative upper paired interval or ≥10% below Adam, or ≥10% below Adam with a negative upper paired interval). Otherwise extend only if both sampled means hold up (≥90% of selected origin and ≥85% of T=1 origin), and greedy is either ≥97% of origin or ≥90% of origin and ahead of Adam by at least 2% of origin. Positive statistical significance is not a requirement. Reserve time for a complete next checkpoint and evaluation or stop at the verified milestone.
- **Diagnostics:** Measure origin-relative KL, greedy flips and legal pair-order changes on fixed D1 origin boards at both temperatures. Log on-policy entropy, clipping and actual step norms. Compare chunk advantages against realized return minus the pre-update value only on rows with a terminal tail observed inside the rollout; this is a censored, in-trajectory proxy, not an independent counterfactual action ranking.

The paired intervals describe game-seed variation on one training trajectory. Stage 1 selects on the same development block used in Stage 2; neither comparison is final-confirmation evidence. A positive result would be about **cooler behavior plus the matched critic refit**, not an isolated causal estimate of temperature or a new production default.
