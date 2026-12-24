# Critic35 — Monte Carlo initialization and longer TD traces

Local CPU `tpu25-local/train35.py`, same small afterstate MLP, optimizer, return scale, frozen TPU.25 greedy policy and diagnostic panels as [Critic34](critic34.md). Expanded training to seeds 25094000–25094383 (384 complete games, 4,743,812 transitions), disjoint from the 128 validation games and Search33 source seeds. Training NPZ SHA-256 `5185ff2a318de7ae6e5970076293688d8b42af8ffa56016c3a1da5c957bb6772`.

One shared Monte Carlo pass (9,306 updates), then two matched passes per arm (9,306 and 9,311 updates). Restored model and Adam from warm state SHA-256 `a68eaf7f479d44bd750bc31398c44bbe46622e3dbe896fb5a58eb24031af0a58`. Shuffle windows of up to 4,096 consecutive moves, group 16 windows and shuffle rows within group. Recompute TD targets from frozen parameters at each group start, 83 times/pass (~112 updates apart). Include complete suffixes to terminal for target computation; train each row once/pass. γ=1, next reward, terminal afterstate zero. Mix uses equal MC and TD(.999) weights. Identical orders across arms, one initialization.

| Checkpoint | Bias | MAE | EV | Within-stage EV | Pair accuracy | Realized regret |
|---|---:|---:|---:|---:|---:|---:|
| Frozen PPO | +7722 | 91035 | .170 | .032 | 56.7% | 13192 |
| MC warm | +12387 | 99542 | −.020 | −.001 | 48.1% | 14001 |
| MC pass 2 | +56940 | 111290 | −.025 | −.011 | 48.9% | 12621 |
| MC pass 3 | −3821 | 91034 | .136 | .020 | 45.6% | 14487 |
| TD(.995) pass 2 | +4430 | 91119 | .166 | .025 | 49.8% | 14760 |
| TD(.995) pass 3 | +25346 | 96338 | .158 | .023 | 46.5% | 15902 |
| TD(.999) pass 2 | +2740 | 91509 | .161 | .025 | 49.5% | 13168 |
| TD(.999) pass 3 | +51504 | 105867 | .083 | .023 | 48.9% | 12150 |
| Mix pass 2 | +38333 | 101235 | .062 | −.006 | 50.5% | 14306 |
| Mix pass 3 | +13931 | 91039 | .142 | .027 | 47.7% | 12306 |

Rank accuracy excludes 335 tied outcomes; regret averages over all 1,000 selected pairs against the better realized tape outcome. TD(.999) pass 3 chose 460 overrides including 27 of 55 gains and 18 of 55 losses ≥100k. Mean isolated gain vs greedy +2,366 [−560,+5,402], vs PPO critic +1,042 [−2,646,+5,028]. Pointwise paired percentile intervals, 10,000 resamples by 374 source games, seed 35035. No arm established a gain. The warm-start protocol avoided the prior severe negative bias but calibration drifted. Several design choices changed together since Critic34, including windowed shuffling, so effects cannot be attributed to initialization alone. Reused diagnostic panels; no gameplay promotion.

Verified exact suffix targets vs full episodes, terminal masks, masked padding, MC returns, stream hashes and exact next-update replay after warm restore. All nine checkpoints independently reloaded with expected Adam counts and reproduced both prediction panels within 0.2 points.
