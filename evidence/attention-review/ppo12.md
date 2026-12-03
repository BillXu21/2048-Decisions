# Packet PPO.12 — Exact continuation to the 500k milestone; watchdog stop

**Subsequent closeout:** The separately authorized [exact continuation to 999,424](ppo12-endpoint.md) finished the remaining greedy milestones and the fresh endpoint panel within the original combined cap. This document retains the stopped attempt's evidence.

**Partial result.** Reduced-update and near-greedy PPO both resumed exactly from their PPO.11 endpoints and committed **512,000 cumulative transitions**. Both completed the **499,712-transition** greedy development evaluation. Reduced-update scored **47,493**, +808 versus frozen KBC.2 and +2,677 versus its own PPO.11 checkpoint; near-greedy scored **44,159**, −2,526 and −1,213 respectively. All four paired intervals span gains and losses. The same Windows telemetry fault as in PPO.11 stopped the run before the 750k milestone or any fresh-panel evaluation. These results do not settle whether either arm learns a stronger policy at 1M.

## Protocol and exposure

- Continue the exact [PPO.11](ppo11.md) B and C states at 249,856 transitions, preserving weights, critics, both Adam states, ongoing games, device keys, permutation RNG and counters. Reuse its learner and exact runtime. B uses T=1 and actor LR `2e−6`; C uses T=.25 and actor LR `1e−6`. No standard arm, new warm-up, LR calibration, reward change, or training intervention. Full D4, explicit TF32 actor / highest-precision critic; ordinary 32×128 rollouts, raw rewards `/128`, γ=1, λ=.98 and historical minibatch/optimizer safeguards.
- Both first CUDA next-state and rollout/GAE/permutation fingerprints matched across independent processes. Each arm committed **64 new chunks / 262,144 new transitions / 3,072 new optimizer updates**, for 125 chunks and 6,000 updates cumulative. The last published matched pair is at 512,000; uncommitted work is excluded.
- Development panel: unchanged PPO.11 **64** ordinary seeds (`6120000–6120063`), with planned cumulative checks at 499,712 / 749,568 / 999,424. Fresh ordinary seeds `8312000–8312255` were locked before training for five greedy and six secondary sampled cells. **Zero fresh games and zero new sampled cells completed**; the planned later development checks were not reached. Historical final seeds were not used.

## Greedy learning curve

Tile counts out of 64 are ≥2048 / ≥4096 / ≥8192. Intervals are pointwise percentile 95% bounds from 10,000 shared-seed bootstrap draws, not training-seed uncertainty. The first three rows reuse sealed PPO.11 observations; the two 499,712 rows are new.

| Policy | Cumulative transitions | Mean / median score | Mean moves | Tiles | Change vs. frozen BC [95% CI] | Change vs. own PPO.11 start [95% CI] |
|---|---:|---:|---:|---:|---|---|
| KBC.2 BC | 0 | 46,684 / 34,956 | 2,244 | 44 / 25 / 5 | — | — |
| B reduced-update | 249,856 | 44,816 / 39,500 | 2,186 | 48 / 29 / 1 | −1,869 [−12,096, +7,969] | — |
| C near-greedy | 249,856 | 45,372 / 38,462 | 2,221 | 53 / 22 / 2 | −1,313 [−12,239, +9,390] | — |
| B reduced-update | 499,712 | 47,493 / 38,454 | 2,295 | 51 / 27 / 3 | **+808 [−8,286, +9,996]** | **+2,677 [−6,293, +12,101]** |
| C near-greedy | 499,712 | 44,159 / 34,548 | 2,151 | 42 / 21 / 4 | **−2,526 [−14,301, +9,755]** | **−1,213 [−9,696, +7,504]** |

At 499,712, B minus C was **+3,334 [−7,218, +13,541]**. B's mean increased, but its median and 4096 reach fell relative to its start. Neither B's continuation gain nor an overall improvement over BC is established. C retained more of the original policy as measured on fixed boards but had a lower greedy mean than at its start; that change is also unresolved.

## Policy and critic diagnostics

The same 4,717 fixed boards as PPO.11 were used, including 4,000 labeled demonstration positions. Entropy, margin and cumulative forward KL from BC are at common T=1; the margin is the median on multi-legal boards. Imitation statistics use the demonstration subset.

| Policy | Cumulative transitions | Entropy / median margin | Flips / KL from BC | Imitation accuracy / CE |
|---|---:|---:|---:|---:|
| KBC.2 BC | 0 | .4976 / 1.715 | 0 / 0 | 80.50% / .4586 |
| B | 249,856 | .4191 / 2.174 | 365 / .03893 | 79.58% / .4897 |
| B | 499,712 | .4187 / 2.180 | 371 / .04379 | 79.60% / .4984 |
| C | 249,856 | .4887 / 1.750 | 170 / .00437 | 79.73% / .4626 |
| C | 499,712 | .4991 / 1.705 | 222 / .00638 | 79.83% / .4609 |

C's fixed-board KL at its behavior temperature T=.25 rose from **.01875 to .02715**, despite slightly softer common-T=1 logits and slightly better imitation CE. B's centered-logit multiplier grew from **1.299 to 1.368** (C **.990 to .917**). Neither preserving confidence nor changing it established useful greedy improvement. Behavioral KL values at different temperatures are not directly interchangeable.

| 249,856→499,712 interval | B | C |
|---|---:|---:|
| Mean post-chunk behavioral KL / TV | .000556 / .00803 | .000486 / .00458 |
| Chunks in `.0005–.001` band (of 61) | 39 | 22 |
| Actor / critic mean pre-clip gradient norm | 3.035 / .0930 | 4.663 / .1721 |
| Actor / critic norm clipped | 100% / 0% | 100% / 3.45% |
| PPO ratio outside clip range | .283% | .445% |
| Mean actor L2 displacement per chunk (relative) | .01895 (.0248%) | .00911 (.0119%) |
| Raw GAE mean / SD (points) | −140 / 2,524 | −3 / 3,582 |
| EV against current chunk's bootstrapped targets | .947 | .971 |
| Terminal-observed critic bias / RMSE (points; rows) | +13,475 / 15,521; 12,366 | +22,524 / 26,521; 8,308 |

No historical KL early-stop fired. Terminal calibration uses pre-update values only on positions with an observed end in their rollout, not the full independent sampled calibration that would have accompanied the fresh endpoint. Larger C error on those rows does not establish causality: C's behavior, episode lengths and target distributions differ. The three extra committed chunks after the 499,712 evaluation are retained and summarized separately in the local verifier.

## Safety, cost and evidence

- The first registration `overnight-20261203-001838` was canceled at UAC with zero GPU work. The explicitly authorized retry `overnight-20261203-005647` passed capped CUDA preflight and exact recovery. Before attempting it, Windows and Ubuntu driver queries worked and no matching System event explained the previous PPO.11 stop. The watchdog was not changed.
- WSL's required driver query again returned `[GPU access blocked by the operating system]`. The watchdog stopped the worker; both clock restoration and the post-restore query exited 0. All-in **3,451.38 s (57 m 31 s)**; **3,995** valid samples before the stop, **1,800 MHz** maximum, **78 °C** peak. The committed B/C chunks consumed **1,531.00 / 1,524.15 s** (171.3 / 172.0 transitions/s). No subsequent launch or Kaggle workstream changes.
- Ten focused tests passed. Offline verification rechecked the exact PPO.11 parents, source seals, every committed state pair, fresh-process recovery, and paired development summaries. The worker exited 1 and did not write a live result. Separate local `jax_experiments/attention_pair_active/runs/overnight-20261203-005647/ppo12/offline-closeout.json`, SHA-256 `7cf3b6381a1f302183246c7c4409fb8fab28045837796f2eadeff869960a1522`, re-verifies via `summarize_ppo12.py`.
- **Keep frozen KBC.2 as the comparison anchor and retain the existing deployment/reference choices.** No evidence here supports adopting a trained arm. Preserve the 512k checkpoints; do not automatically resume.
