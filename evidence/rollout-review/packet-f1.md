# Packet F.1 — terminal rollout feasibility complete

**Disposition, 2026-11-29:** All four scientific blocks completed: 128 fresh source games, 64 roots, eight higher-replication audits and 2,888 terminal continuations. One correction passed the exploratory gate on an independent confirmation stream: **1/56 on-policy roots, 0/24 uniform roots, 1.10 supported labels per charged GPU-hour**. Neither the yield nor the held-out query gains justify broad Packet O. This is not evidence that no individual board can benefit.

## Run and validation

- Frozen selected 396k 5B attention actor, explicit TF32 full D4, lowest legal UDLR tie-break, 128 lanes, 16-tick blocks, block-boundary refill, no resets or shortened continuations. The [first F attempt](packet-f-attempt.md) supplied exact evaluator, forced no-op and carried-key replay evidence and six warm queue timings. F.1 reused the hash-bound evidence without repeating the queue timings.
- `overnight-20261129-221619`: all 16 short recovery jobs matched the historical terminal rows and a new uninterrupted run; one sealed ID was retained while the remaining queue restarted in reverse order. Recovery and RNG validation took 16.7 s. The production simulator oracle matched first post-spawn board and reward, with 84 positive merges in 128 jobs. A 4,096-draw masked-spawn check found 9.84% tile-4 draws and counts 796–848 across five equiprobable cells. The run saved the 128 fresh source games and CNN proposals, then exited on a Python iterator-length error in root planning. The first handoff (`overnight-20261129-222218`) hit a duplicate-manifest publication error. Neither dispatched scientific branch jobs or experienced a GPU safety stop; both shut down and restored clocks.
- Final run `overnight-20261129-222655` reused the verified source bank, inherited the original F.1 deadline, and exited 0. Combined guarded charge **3,258.7 s (54 min 19 s)**, including the two pre-branch exits (167.8 and 44.6 s), compilation, and cleanup. The final worker logged 3,611 samples, up to 74 °C and 414 MiB reported VRAM; graphics and SM never exceeded 1,800 MHz. Shutdown, clock restore, and post-restore query passed. No actor updates, PPO, value fitting, historical final seeds, or subsequent packets.
- Read-only audit reproduced all source game scores and lengths, selected source roots, every discovery-only nomination, distinct RNG roles, exact job counts and the analysis from sealed rows. Local data: `jax_experiments/attention_pair_active/runs/overnight-20261129-222655/rollout-f/`. Manifest SHA-256 `f4a15cb281c943caf14e1f77c680b0952ffc0adf6f00c5d06312213a7dd8ee86`; result SHA-256 `b037f0196d3772d7f2091f83b05b0b4c527326ff77e6ef11ffcd2a769605a717`. This is a recomputation from local artifacts, not an independent CUDA repeat.

## Measured cost and variance

Source games consumed **203,542 live moves in 106.9 s** (1,904 live/s), including 203,488 multi-legal opportunities and 54 one-legal structural zeros. The pilot queried one root per game, with 24 uniform, 12 low-margin, 12 CNN disagreement, eight structural-risk, and eight separate expert-transfer roots. CNN scored a prespecified 2,960-board scout, not every move. Enriched quotas were met but are not probability-weighted to ordinary play.

The 2,888 complete jobs were 2,144 discovery, 624 confirmation and 120 independent-key audit jobs. They consumed **3,243,780 live moves / 17,831,936 dispatched lane-ticks** (18.2% useful). In 2,940.6 s of branch stages, the collector delivered **1,103 live moves/s** (3.97M/h) and **6,064 dispatched ticks/s**. That is **45.9 s/root** for branch stages or **50.9 s/root** all-in, with mean 50,684 and median 43,816 live moves/root. The first 16-root block took 722.9 s. The warmed timing fixture's 2,651 live/s did not transfer to the actual staged pilot: all-arm discovery averaged 32.9% useful, confirmation 14.4%, and the small race and independent audit sweeps 7.1% and 5.9%. Result transfers/checks were 15.3 s total; sparse queues and long surviving lanes were the main compute bottleneck.

| Phase (source move index) | Roots | Median remaining moves | Median arm return SD | Median paired difference SD | Same top in splits | Agreeing non-tied pair signs |
|---|---:|---:|---:|---:|---:|---:|
| Early (<192) | 16 | 1,310 | 23,161 | 23,036 | 5/16 | 47/86 |
| Middle (192–639) | 18 | 1,054 | 20,506 | 27,568 | 6/18 | 50/91 |
| Late (≥640) | 22 | 513 | 12,572 | 16,560 | 7/22 | 74/107 |
| Expert transfer | 8 | 391 | 7,189 | 8,121 | 4/8 | 28/38 |

Return SDs are in raw points. Split halves used 4+4 or 8+8 paired replicates; top ties take the lowest legal action, while ten tied pair signs are excluded from the sign denominator. Across the eight audit roots, the top matched on 2/8. On those audits, 42 arm pairs with four draws/mode gave median paired versus independent variance **336M vs 506M points²**; overlapping arms/roots and the tiny per-arm sample make this descriptive, not a coupling efficiency guarantee.

## Corrections, root selection and allocation

Fixed discovery used eight pairs on every legal arm and nominated the best challenger if its observed advantage was at least 500 points. The independent eight-pair label gate required mean ≥500, nominal one-sided t lower bound >0 and a positive mean with any one replicate removed. The pre-gate held-out estimates below include zero for no nominations. They do **not** estimate the confirmation-gated operator or recurring overrides; that would need a third independent scoring stream. The intervals are descriptive bootstrap intervals over games and within-root confirmation replicates, not multiple-comparison-adjusted.

| Panel | Nominated / roots | Supported / roots | Held-out points/query (95% interval) |
|---|---:|---:|---:|
| Uniform | 15/24 | 0/24 | −1,820 [−6,110, +2,370] |
| Low-margin | 7/12 | 0/12 | −2,333 [−7,089, +1,965] |
| CNN disagreement | 9/12 | 0/12 | −2,038 [−6,280, +2,010] |
| Structural risk | 2/8 | 1/8 | +1,440 [−3,808, +6,947] |
| Targeted pooled | 18/32 | 1/32 | −1,279 [−4,058, +1,332] |
| Expert transfer | 5/8 | 0/8 | +154 [−828, +1,415] |
| All on-policy | 33/56 | 1/56 | −1,511 [−4,046, +844] |

The sole label was a late structural-risk board (+15,392 points on confirmation; nominal lower bound +1,681); it was in the discovery-game half, not the audit-game half (0/28 there). For all 33 on-policy fixed nominations, discovery advantage exceeded its held-out estimate by an average **11,355 points**. The all-on-policy pre-gate estimate stayed negative dropping any one source game (−1,916 to −1,054). The approximate 64-query MDE was 2,375 points (80% power, two-sided 5%): inconclusive for small positive effects. The nominal one-sided 95% upper support rate for **uniform** queries is 11.7%, not a bound for pooled enrichment. Uniform opportunity-weighted pre-gate estimates were −1,819 points for equal-game weighting and −1,118 for length weighting; the saved-root design is not an online trigger.

- **Matched cost, not matched outcome:** At ≈1.08M live moves uniform had 0/24 support and targeted had 1/23; at or below the measured 777.7 s comparison budget uniform had 0/24 and targeted 1/24 (600.4 s used; the next complete block would not fit). This is one event, not reliable enrichment. Stage-only throughput for fixed targeted discovery plus confirmation was 4.50 labels/h versus zero uniform; it excludes source, audit, and setup.
- **Adaptive vs fixed on the same eight random audit roots:** Fixed 8, selective 8→16, and fixed 16 all nominated five and supported **0/8**. They required respectively **353,206 / 496,325 / 603,321** live moves, including their own confirmation. Selective saved 17.7% of live work vs fixed 16 but cost 40.5% more than fixed 8 for the same supported-label count. Actual adaptive extensions took 334.2 s; the remaining all-arm extensions took 304.6 s. Policy-specific work charges account for reused IDs; standalone equal-clock runs of the three allocation policies were not measured.
- **Collection economics:** At **1.10 labels per F.1 charged GPU-hour**, a linear projection is **90.5 h for 100** or **452.6 h for 500**. With one event the uncertainty is large; changing the collector or the root distribution invalidates that projection. Even extrapolating the targeted fixed-stage-only 4.50/h point rate would take ~22 h for 100 labels before overhead.

**Recommendation:** Do not launch broad Packet O, mass label generation, or distillation. The five-label screen and a credible path to 100 labels in ≤10 h were not met. Keep the exact terminal collector and its data. If separately authorized, first assess a prespecified structural-risk trigger on fresh source games with a frequency/control comparison and independent scoring; treat the single observed label as a hypothesis, not a selector win. A practical bottleneck is noisy long returns, compounded by underfilled short stages; faster padding alone would not fix discovery optimism. No broader performance optimization, shortened horizons or alternate learner was tested.
