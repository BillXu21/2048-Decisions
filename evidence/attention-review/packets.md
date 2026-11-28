# Packet evidence ledger

Reported from `jax_experiments/attention_pair_active/runs/` (prefix for the run IDs below). These are results from the original workers and CPU finalizers, not independent replays. The separate [audit](ppo.md) labels new arithmetic. Timings are for the recorded single laptop GPU and clock/watchdog regime, not portable capacity claims.

### 5A — capacity and cost (`overnight-20261122-183352/BENCHMARK.md`)

| Parameters | Warm PPO transitions/s | BC decisions/s | Full-D4 input boards/s | Rollout / targets / actor / critic seconds | Sampled device peak MiB |
|---:|---:|---:|---:|---|---:|
|30,849|736.8|8,079|30,124|0.138 / 0.483 / 1.567 / 3.241|972|
|396,081|297.9|1,347|5,572|0.550 / 1.111 / 8.697 / 3.248|2,814|
|1,038,849|157.8|633|2,711|1.180 / 1.928 / 19.444 / 3.250|5,034|

Four populated-state PPO chunks timed after a cold chunk, without checkpoint I/O; BC used eight warmed steps on one real batch; inference 12 synchronized 256-board calls. Legality, ties, terminal handling, gradients, remapped D4 score (max error 1.49e−8), exact fresh-process next state and trace passed on checked cases. No learning curve. The old loader's epoch covered 160,000 rows/128 games; the subsequent [5B study](../scaled_attention_bc_2026-11-27.md) changed coverage as well as scale relative to early attention. Do not assign the BC gain to architecture alone.

### 6A — precision (`overnight-20261127-205215/RESULT.md`)

| Size | FP32 / TF32 / BF16 / FP16 PPO transitions/s | BC decisions/s, same order | Sampled device peak MiB, same order |
|---|---|---|---|
|396k|297.3 / 321.3 / 317.9 / 318.2|1,359 / 1,598 / 1,531 / 1,535|2,215 / 2,215 / 2,221 / 2,221|
|1M|157.5 / 186.9 / 172.9 / 172.9|634 / 787 / 689 / 689|3,873 / 3,876 / 4,285 / 4,285|

Three warm chunks/cell, eight timed BC steps. FP32 masters, policy reductions and separate critic; FP16 actor loss scaling 128. Optimized logits showed 13/19 explicitly TF32 GEMMs for medium/large (not a hardware counter). All eight passed short PPO and fresh-process resume. TF32 greedy flips vs FP32: 3/4,096 and 8/4,096 on validation boards; mean forward KL 3.85e−7 and 3.13e−7. BF16 had 18 and 15 flips. Reduced allocator use with 16-bit inputs did not mean lower sampled whole-device peak.

Only five live 128-game cells finished; all paired comparison intervals included zero. 396k TF32 mean 36,420, Δ +674 [−4,433,+5,391] vs stored FP32. Large BF16 and FP16 completed; large TF32 hit reserve, neither FP32 replay started. Worker/clock owner exited successfully; launcher returned 1 for incompleteness, no partial block counted. Short checks neither certify gameplay equivalence nor test learning parity.

### 6B — optimizer comparison (`overnight-20261128-020033/RESULT.md`)

Identical 396k origin, shared warmed critic and initial rollout/permutation streams. Adam actor 1e−5; Muon only eight attention/FFN matrices, LR 2.56938e−5, five Newton–Schulz steps, β=.95, RMS .2, FP32 momentum, no Nesterov/decay; other leaves Adam. Disposable eight-minibatch calibration rewound state; matched median matrix update initially, not during training (1.90× Adam, other leaves 1.02×). Both used explicit TF32 actor, critic Adam. Exact next state and trace on fresh process. No confirmation seed.

| Transitions per arm | Adam mean; paired Δ from BC [95%] | Muon mean; paired Δ from BC [95%] |
|---:|---|---|
|0|36,836|same actor|
|65,536|30,258; −6,578 [−12,439,−995]|29,936; −6,900 [−12,498,−1,286]|
|131,072|33,212; −3,624 [−9,305,+2,010]|32,894; −3,942 [−9,630,+1,636]|
|249,856|29,277; −7,558 [−13,025,−2,037]|30,011; −6,825 [−12,125,−1,663]|

Identical 128 PPO development seeds, greedy full-D4. Endpoint Muon−Adam +734 [−3,272,+4,725]; 4 games ≥8192 at origin, none at either endpoint. All 48 updates/chunk ran; mean KL .000991/.001007, clip fraction .02196/.02371; finite, no stop. Warmed 317.1/315.9 transitions/s, ~789/792 s per arm for 61 warmed-equivalent chunks; 3,373 s all-in including both arms, warmup, replay, evaluations and operational work. Peak sampled 2,845 MiB, 78°C, no sampled cap excursions. This resolves the short-run greedy regression on these seeds, not its cause.

### 6C — matched exact-pair retrofit (`overnight-20261128-030755/RESULT.md`)

B/C each 401,054 parameters (4,973 new); initial residual zero, gradients possible, exact initial frozen greedy replay. Same continuing BC stream, retained backbone moments, LR floor 3e−5; all backbone weights trainable. At 0 / 249,856 / 499,968 / 999,936 new decisions B scored 36,420 / 33,510 / 30,967 / 37,486; C scored 36,420 / 31,419 / 35,229 / 36,679. Endpoint C−B −807 [−5,814,+4,541]; neither endpoint resolved against frozen. No continued plain-backbone control. Final validation CE .48247/.48268.

218/232 rows moved, 215 hit on probe; lookup-only centered RMS .0001385, zero-table ablation flipped **0/4,096**. Whole-branch host/device comparison showed four flips even at exact-zero initialization: use the isolated ablation. Final cumulative BC 1,539 vs 1,330 decisions/s (~14% lower with lookup). All four paired boundaries and eight game rows verified, complete, 3,109 s all-in; no PPO, new data or fresh confirmation games. Deprioritize this implementation, not all pattern representations.
