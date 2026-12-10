# TPU.16 — Native FP32 BC continuation and PPO, 2026-12-10

**Result:** Both native learners qualified independently on eight physical v5e chips. BC added **116,543,696** examples in one hour of active updates; PPO started from that BC actor and added **50,003,968** transitions in **14m 09s** of learner wall time. All **239** downloaded files verified. The PPO endpoint improved over its continued-BC origin in both evaluation orientations and both action modes on 512 fresh paired games. Under full-D4 evaluation it still trailed TPU.14 in greedy play; its sampled difference from TPU.14 was unresolved. No promotion, long full-D4 training fallback, or resubmission.

## Run identity and admission

- [Private Kaggle version 1](https://www.kaggle.com/code/billll/2048-tpu16-native-bc-and-ppo?scriptVersionId=1) was the only submission. Kaggle reported `COMPLETE` at the 16:32 UTC check. Sealed notebook time **7,633 s (2h 07m 13s)** against **14,400 s**; quota used **4.68 → 6.81 TPU h** (+2.13 h; 13.19 h remained). Queue time is not accelerator time. One download; no retry.
- One TPU process, eight distinct physical `TPU v5 lite` coordinates; JAX/JAXlib `0.11.2`, libtpu `0.0.50`, NumPy `2.4.6`, Optax `0.2.9`. Initial engineering, including setup, independent proofs and throughput probes, took **1,626 s**. Actual-origin calibration and the separate selected anchor/replay took another **355 s** after BC.
- **BC:** Restored final KBC.11 actor, Adam **186,904**, LR `1e-4`, scheduler and sampler. The Kaggle CPU bridge matched the sealed source and first 256 rows of reshuffled pass 2. The real 232-example tail split **32/32/32/32/32/32/32/8**; the collective gradient matched the actual-count-weighted sum (relative L2 `7.88e-8`) and direct gradient (`6.40e-7`). The clipped update and replica checks passed. Four resumed updates reached Adam **186,908**, exposure **47,848,424**; fresh TPU process replay was exact, and the downloaded BC state arrays compared byte-for-byte. This is not a claim of bitwise CUDA-to-TPU update parity.
- **PPO:** Native initial KBC.11 and selected continued-BC actor each passed the stock view-0 oracle, behavior density, distributed actor/critic gradients, Adam, targets, replica agreement and forced KL stop after one minibatch (normal: 16 updates). Rollout/learner initial KL was `1.27e-8` and `8.51e-9`; maximum probability error `4.15e-5` and `5.19e-6`, respectively. Both real fused eight-chip learners advanced to Adam **144** and passed **197/197** exact fresh-process replay. These proofs cover the actual production config and selected critic; they are not a claim that every saved milestone was resumed.
- Local evidence: `jax_experiments/tpu_qualification/tpu16-run-v2/artifacts/tpu16/`, with `verified-summary.json` in its run directory. Source ZIP SHA-256 `2e4c2565830bb77bd94532239fb2a0e77212fc000e8a9acdd13d62899553b5b7`; downloaded artifact manifest SHA-256 `85d544e4a0a55aa1eb6710e2133233ed0758808bec845f4e90f913e59ac59ded`. The verifier checked bytes, replay receipts, counters, checkpoint and actor seals, and score CIs. A separate read of raw evaluator rows reproduced **560** paired estimates/intervals across score, length, max tile, reach thresholds, and corner behavior.

## Throughput and geometry

**Matched native/full-D4 timing:** Same v5e-8 session, pinned KBC.11 actor and engineering critic, FP32, horizon 128, `(8 chips, 4 lanes/chip, 32 physical rows/chip)`, effective global 256, 4,096 transitions/chunk and 16 updates. Native **76,796** vs full D4 **15,784** synchronized transitions/s (**4.87×**). Full D4 measured **15,399** inclusive; the native engineering anchor did not export a matched inclusive rate. The selected native actor measured **76,997** synchronized, and the long native learner measured **75,156 synchronized / 58,866 inclusive**. These are execution rates for different policies, not an equivalent-policy substitution or an inclusive speed ratio.

| PPO screen | Chips | Lanes/chip | Physical/chip | Global effective | Rollout rows | Full-epoch updates | Sync / inclusive transitions/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Strong | 1 | 32 | 256 | 256 | 4,096 | 16 | 13,387 / 13,222 |
| Strong | 4 | 8 | 64 | 256 | 4,096 | 16 | 48,716 / 45,909 |
| Weak | 1 | 4 | 32 | 32 | 512 | 16 | 11,418 / 10,581 |
| Weak | 4 | 4 | 32 | 128 | 2,048 | 16 | 39,992 / 36,292 |
| Physical | 8 | 4 | 16 | 256 | 4,096 | 16 | 74,581 / 67,582 |
| Physical | 8 | 4 | 64 | 512 | 4,096 | 8 | 85,768 / 75,719 |
| Physical | 8 | 4 | 128 | 1,024 | 4,096 | 4 | 89,585 / 79,216 |
| Physical | 8 | 4 | 256 | 2,048 | 4,096 | 2 | 83,701 / 74,314 |
| Physical | 8 | 4 | 512 | 4,096 | 4,096 | 1 | 80,156 / 71,428 |
| Lanes | 8 | 8 | 32 | 256 | 8,192 | 32 | 85,171 / 79,455 |
| Lanes | 8 | 16 | 32 | 256 | 16,384 | 64 | 90,982 / 87,960 |
| Lanes | 8 | 32 | 32 | 256 | 32,768 | 128 | 95,537 / 93,733 |
| Lanes | 8 | 64 | 32 | 256 | 65,536 | 256 | 99,641 / 98,631 |
| Lanes | 8 | 128 | 32 | 256 | 131,072 | 512 | 101,902 / 101,332 |
| Lanes | 8 | 256 | 32 | 256 | 262,144 | 1,024 | 101,421 / 101,162 |
| Combined | 8 | 8 | 1,024 | 8,192 | 8,192 | 1 | 81,398 / 77,063 |
| Combined screen winners | 8 | 128 | 128 | 1,024 | 131,072 | 128 | 117,357 / 116,676 |

The 8-chip native anchor is the common reference for both scaling axes. The `p16` cell accumulates to 32 effective rows/chip. `p1024` required a larger tape, so it is **not** an independent fixed-4-lane measurement. The faster lane/combined cells change policy-refresh cadence, effective batch, or both. They were measured on physical hardware, **not** replay-qualified for production; the selected baseline retained the global-256, 16-update schedule and was requalified. No BF16 cell was run.

- **BC eight-chip native**, physical rows/chip `16/32/64/128/256/512/1024`: resident **17.7/28.3/41.6/65.5/90.7/111.3/115.1k**, real-inclusive **13.6/19.8/32.7/49.6/73.4/95.0/103.8k** examples/s. Effective global `128/256/512/1024/2048/4096/8192`; not matched optimizer cadence. Strong B256 1/4/8-chip real-inclusive **15.9/24.0/19.8k**; weak p32 **6.6/14.5/19.8k**. Median real-data fetch / transfer / optimizer / total at p32 **2.07 / .94 / 9.05 / 12.92 ms**, versus **5.49 / 1.13 / 69.20 / 78.90 ms** at p1024. Short probes differ from the one-hour continuation's **32.37k active / 30.71k inclusive**. No full-D4 BC comparator.
- **Isolated native components:** synchronized medians of **16.0 ms** rollout + eight-view critic + targets, **42.8 ms** optimizer epoch, **13.7 ms** actor+simulator rollout, **0.541 ms** actor inference, **0.333 ms** eight-view critic inference and **0.509 ms** simulator-only transition. Standalone probes are not additive estimates of fused runtime.
- **Memory/scratch:** BC compiler temporary bytes were **13.9 MB** at p32 and **1,393.5 MB** at p1024; estimated live totals **41.3 / 1,420.9 MB**. Full-D4 PPO anchor compiler temporary **339.2 MB**; native winning combined cell **246.6 MB**, chip-0 allocator peak **272.8 MB** against a **16.91 GB** allocator limit. Compiler temporary size and allocator peaks are distinct measures. No disk-scratch high-water or native-anchor compiler memory was exported.

## Training and diagnostics

- **BC:** **3,600.01 s** in active updates, **3,794.88 s** stage wall; **455,249** additional updates, final Adam **642,153**, total exposure **164,391,096** on **47,847,400** unique examples. Two additional full deterministic passes and 20,848,896 examples into the next; three pass shuffles sealed. LR stayed `1e-4`. The historical 40k scheduler CE went from **.44754** at the first in-run scheduler observation to **.39383** at the last (.8037 → .8309 accuracy). There were 29 such observations and 204 smaller monitoring observations. Both additional pass endpoints were exported and evaluated in complete 16-game greedy development panels in both orientations.
- **Calibration:** On 32 complete development games per temperature, `.5` scored **64,237** vs **54,163** greedy with **9.67%** non-greedy moves; this was advisory, not locked tuning. The eight-view warmed critic modestly improved held-out full-return RMSE (**4.434 → 4.375** in evaluator units). Five seeds each tested `.5/1/1.5/2/4 × 10⁻⁶`. All seed KLs passed `.001`; none met the `.0005` median target. The predeclared below-band rule selected **`4e-6`** (median **.0001483**, max **.0001937**). This does not establish an optimal LR or generalize the TPU.14 LR finding.
- **PPO:** Fresh Adam on the final continued native actor, raw merge `/128`, γ=1, λ=.98, one epoch, Adam, actor/critic norm clips `.5`, ratio `[.85,1.15]`, KL prefix `.02`, critic LR `3e-4`, native view 0 actor and eight-view critic. **12,208** chunks / **195,328** applied updates, no actual KL stops. All **0/0.25/1/2.5/5/10/20/30/50M** milestones and a periodic state sealed; endpoint overshoot **3,968** is one-chunk granularity. No early-score stop.
- **Online completion:** **17,162** games, mean score **63.1k**, mean length **2,910** and mean max-tile exponent **11.57**, from counters, not frozen-policy evaluation. Nonoverlapping checkpoint windows rose from **53.8k** through **61.3k** (10–20M) and **64.5k** (20–30M) to **65.9k** (30M–end). The native frozen 16-game development curves were noisier: greedy **53.5k** at origin, **80.4k** at .25M, **55.1k** at 10M, and **88.5k** at 50M; sampled **53.2/45.6/53.0/74.4k** at those same milestones. They are descriptive, not checkpoint selection.
- **Instrumentation:** Across actual training chunks, median chunk-mean raw actor/critic norms were **2.425 / .433**; **99.996% / 37.63%** of updates clipped those gradients. Mean entropy **.281**, maximum prefix KL **.000137**. The disposable detailed probe ran once at **13.095M**, cost **42.62 s (5.0% of learner wall)**, and had max state discrepancy **`5.93e-7`**, not bitwise observer parity. It did not supply learner state; this does not weaken the separate exact recovery proofs. Observer minibatch median norms/scales **1.869/.269** actor, **.215/1.0** critic; held-out 256-board post-chunk KL **`7.75e-6`**, non-greedy **9.28%**. Actual relative actor/critic updates **`1.00e-4` / `.01025`**. Target, prediction and residual medians **2.783/2.746/.0046**, residual minimum **−2.238**; mean GAE reward/value terms **4.933/−6.201** in rollout units. Layerwise updates and critic activation RMS are in the probe. No game completed in that sampled chunk; the online windows above use all training counters. One detailed sample does not support a longitudinal diagnostic claim or measure endpoint-vs-origin KL.

## Frozen endpoint evaluation

All **20/20** cells in each panel completed: five actors × two evaluation orientations × greedy or sampled `T=.5`; **64 paired development** or **512 paired fresh** games per cell with separate seed ranges. No tuning on the fresh panel. Game-kernel times summed to **79.6 s** for development endpoints and **741.3 s** for fresh endpoints (3.51M and 28.13M evaluated moves), excluding milestone games. Development PPO means were **85,153 / 71,171 / 107,605 / 74,413** in the mode order below; versus continued BC, the two greedy intervals were positive and the two sampled intervals crossed zero. The table gives **fresh mean score / median moves / number reaching 8192**:

| Actor | Native greedy | Native sampled | Full-D4 greedy | Full-D4 sampled |
|---|---:|---:|---:|---:|
| KBC.11 | 51,624 / 2,196 / 34 | 40,484 / 1,878 / 14 | 70,362 / 3,266 / 88 | 56,071 / 2,415 / 28 |
| Continued BC | 68,706 / 3,010 / 92 | 54,422 / 2,386 / 44 | 85,217 / 3,688 / 156 | 74,166 / 3,308 / 111 |
| TPU.16 PPO | **86,404 / 3,645 / 170** | **68,736 / 2,974 / 104** | 103,721 / 3,992 / 221 | 86,402 / 3,694 / 148 |
| KBC.8 | 2,928 / 232 / 0 | 2,921 / 226 / 0 | 74,256 / 3,314 / 112 | 70,432 / 3,104 / 112 |
| TPU.14 | 3,237 / 246 / 0 | 3,367 / 255 / 0 | **116,120 / 5,180 / 288** | **87,905 / 3,715 / 183** |

| Fresh paired score difference | Native greedy | Native sampled | Full-D4 greedy | Full-D4 sampled |
|---|---:|---:|---:|---:|
| Continued BC − KBC.11 | +17,082 [12,872, 21,377] | +13,938 [10,475, 17,367] | +14,855 [9,761, 19,947] | +18,095 [13,541, 22,675] |
| PPO − continued BC | +17,697 [12,558, 22,847] | +14,314 [10,104, 18,591] | +18,504 [12,605, 24,410] | +12,236 [7,149, 17,258] |
| PPO − KBC.8 | +83,476 [79,437, 87,631] | +65,815 [62,372, 69,359] | +29,465 [24,292, 34,783] | +15,970 [10,949, 21,036] |
| PPO − TPU.14 | +83,167 [79,080, 87,332] | +65,369 [61,909, 68,923] | −12,398 [−18,692, −6,059] | −1,503 [−6,971, +3,922] |

95% paired bootstrap intervals (10,000 resamples) describe game-to-game uncertainty, not independent training-seed variation. PPO vs continued BC increased fresh mean length by **669 / 564 / 717 / 491** moves in table order, with all paired intervals above zero. PPO reached 16384 in **3/0/6/0** games in the same order (BC **0/0/2/1**, TPU.14 **0/0/11/0**); no 32768. In native greedy, mean modal corner share fell from **.850** for BC to **.817** for PPO (paired Δ **−.032 [−.057, −.007]**); corner-switch rate was **.006 → .003**, with its paired interval crossing zero. No PPO-vs-BC switch-rate interval excluded zero in the other cells either. These metrics describe play, not a mechanism or target.

**Interpretation:** Native view-0 is useful when trained as its own policy, not a drop-in shortcut for full-D4 actors. The matched geometry established a hardware speed advantage, and one learning seed improved its own BC origin. TPU.14 differs in origin, views, temperature, LR and training budget, so this does not isolate the effect of native versus full-D4 learning or justify a production change. TPU.3 remains the historical reference.
