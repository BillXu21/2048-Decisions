# TPU.25 checkpoint progression — 2026-12-25

`tpu25-local/progress38.py` used the [original 512-pair protocol](tpu-25-v1.md#fresh-512-pair-confirmation), native greedy FP32, 32 CUDA lanes, no search. Rechecked the endpoint trace digest. All 1,920 new terminal games passed independent mechanics replay (24,393,334 moves). SHA-256 of concatenated new NPZs in filename order: `dca482a5583919a2d4dc731f56ef2ccb6d038d7b23caa984e94c626d7c4b6c5a`.

| Transitions | First 128 mean | ≥32768 /128 | Full 512 mean | Median | ≥16384 /512 | ≥32768 /512 |
|---:|---:|---:|---:|---:|---:|---:|
| 1,036,578,816 | 273953 | 2 | 270419 | 290400 | 335 | 5 |
| 1,506,340,864 | 291517 | 5 | — | — | — | — |
| 1,976,102,912 | 318375 | 12 | — | — | — | — |
| 2,445,864,960 | 336541 | 15 | 328918 | 363976 | 383 | 59 |
| 2,580,082,688 | 362010 | 22 | 351908 | 367520 | 414 | 77 |
| 2,714,300,416 | 328273 | 15 | — | — | — | — |
| 2,848,518,144 | 354909 | 18 | 343968 | 366724 | 404 | 74 |
| 2,963,533,824 | 341425 | 17 | 330898 | 343300 | 379 | 64 |

Initial seeds 25094000–25094127. Planned 512 comparisons: final minus 2.446B +1,980 [−15,853,+19,826]; final minus 2.849B −13,070 [−30,732,+4,461]. No resolved late gain. Pointwise paired percentile intervals, 20,000 seed resamples, RNG 38001.

Added 2.580B after it led the screen. On just the other 384 seeds, 2.580B beat final 348,541 to 327,389 (+21,152 [+618,+41,367]); ≥32768 was 55 vs 47 (+2.08 pp [−2.60,+6.77]). These seeds were excluded from checkpoint selection but previously used for endpoint evaluation. This suggests late score regression; no established 32768 regression or global optimum. Actor SHA-256 `891551515d083ff9fa8448c69ae4f074712f8012ce74984714d2a94459d50839`. Use a fresh panel before changing the deployed reference.

RTX 4070 Laptop with external cooler, no software pacing, 87°C emergency cutoff, stop on failed or stale (>3 s) telemetry. Three runs took 502/469/239 s with peaks 68/81/81°C. Among 2,481 samples, 1,632 had ≥90% utilization (median utilization 98%, temperature P95 80°C). Peak power 121.14 W. CPU replay and writes interrupt GPU load; no controlled cooler comparison.
