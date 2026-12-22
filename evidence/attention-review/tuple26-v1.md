# Tuple26 V1 — native PPO actor with a row/column lookup, 2026-12-22

[Private GPU run](https://www.kaggle.com/code/billll/2048-tuple26-native-actor/versions/1),
notebook 153996970. Both workers reported exit 0 at ~811 s, ahead of the
three-hour cap. Notebook SHA-256 `68b8de3b7b18582a9176fd785e8def39ce6aa429154b2f2bc0b1890cc7087d54`.
Log receipt SHA-256 `987649e619709ae0eb22352f189af2364843b6f1bfdcf84066557565ff7de95f`.
Local verification passed for 18 files, all 14 checkpoint states and Adam
counts. CPU replay on the same 40k examples reproduced final cross-entropies
within 1e-6 and the exact 9,748 ablation flip count.

Fresh scratch BC, not a PPO weight continuation. The native PyTorch port
reproduced all 512 greedy actions in a CPU comparison loading the TPU19
MuonW actor; max logit discrepancy 0.00001145. Native candidate-afterstate
scoring, 160-wide conv stem, 16 absolute spatial tokens, three five-head
blocks, ordered flattening and 32-wide context. The extra branch looks up
four rows and four columns in one zero-initialized base-18 four-cell table
of 8-vectors. Project the row and column at each cell together and add to
the stem before attention. No orientation ensemble or augmentation.
1,038,849 vs 1,881,217 parameters; this compares models, not equal capacity.

One T4 per arm, FP16 autocast with FP32 master parameters and Adam, batch
512, 15,625 updates, 300-step warmup then cosine 3e-4 to 3e-5. Shared
initial logits, seed 260026 and identical unique non-reserved expert rows
(row order SHA-256 `2b23a16423abf2661d047b3cea26b6b201844997915ebace2328aed16a9cdc07`).
Credit to Yeth for the expert dataset, original AI model and training code.
Historical 40,000-row validation panel; accuracy delta in percentage points.
Last two columns disable the learned table in the trained hybrid only.

| Examples | Native CE | Tuple CE | Δ accuracy | Disabled CE | Changed choices |
|---:|---:|---:|---:|---:|---:|
|65,536|.86195|.84041|+1.215|.8682|2,879|
|262,144|.74266|.71264|+1.973|.8110|9,617|
|999,936|.66223|.62739|+2.543|.7347|8,722|
|1,999,872|.62312|.58252|+2.375|.7193|8,738|
|3,999,744|.56344|.52756|+1.900|.6959|9,507|
|5,999,616|.52999|.49337|+1.973|.6892|9,517|
|8,000,000|.51485|.47843|+2.023|.6852|9,748|

Summing each segment's examples divided by measured throughput gives
711.0 vs 717.1 training seconds (11,253 vs 11,155 decisions/s, −0.86%).
Peak allocated GPU memory 988.4 vs 1,003.3 MiB. Different physical T4s
and one run each do not isolate the marginal cost of the lookup.

Final accuracy 76.88% vs 78.9025%. The tuple model was ahead at all
seven measurements on this one stream. Its learned table matters to the
trained network, but removal is an out-of-distribution perturbation.
No full-game score, D4 comparison or replicated training advantage follows.
