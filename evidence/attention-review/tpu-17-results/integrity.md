# TPU.17 — provenance, verification and physical cost

[Review](README.md) · [Protocol](../tpu-17-fixed-experiment.md) · [Gameplay](gameplay.md) · [Critics](critics.md)

## Retrieval and identity

- Kaggle CLI reported `COMPLETE`. The submission receipt says version **2**. Retrieved paginated outputs explicitly from `billll/2048-tpu17-adaptive-native-ppo/2` ([private notebook](https://www.kaggle.com/code/billll/2048-tpu17-adaptive-native-ppo?scriptVersionId=2)). Pulled notebook metadata: private, `TpuV5E8`, attached `billll/2048-tpu17-sealed-v5-source`. All three pulled cell sources match the local submitted compact notebook exactly after joining Jupyter source lines. The serialized notebooks differ; the pulled notebook is not a byte-identical transport. The prior submission receipt pins [dataset v3](https://www.kaggle.com/datasets/billll/2048-tpu17-sealed-v5-source/versions/3); the returned run pins the actual payload independently of that alias.
- Rehashed the local v4 ZIP, its 89 inventoried payloads and corresponding extracted files; verified the notebook loader's pin, production plan and manifest/progress source hashes. The compact loader checks the opaque payload before extraction. Local submission metadata and notebook hashes match the [original receipt](../tpu-17-fixed-experiment.md). The supervisor's generic inherited `staging_sha256` is not the TPU.17 payload identity; use `source_sha256`.

| SHA-256 | Digest |
|---|---|
| v4 source | `23b38e4c62191a77cafec4871f6b019a91407e53b8bc559a76c1793324885470` |
| Submitted compact notebook | `e3c85ef64862af8b9579e076c9333a58e89a0a66d9f8ee49ab0a867194cb4ca0` |
| Submitted metadata | `f4527823ea9eed5ea9023c10140ff52a65736aef7ca589e25b87d2d8758df2b3` |
| Output `artifact-manifest.json` | `6de813cca34cdb2f40a255a33dc9ac61b4d1ff780542e7de0b2c8a5e971fd497` |
| Continued BC actor | `d103b66a766b69adefb848919e8df6c7abf3707c5783db9ce2054232993f6475` |
| Reference warm critic | `58adad101ac5a986162d6dd13c3c6cf44fa3f3813acaef0186e74530806629a2` |

## Admission, ownership and recovery

One process per owner, eight distinct v5e coordinates in a 2×4 slice. JAX/JAXlib 0.11.2, libtpu 0.0.50, NumPy 2.4.6, Optax 0.2.9 after environment setup. Actor native orientation 0 and independent eight-view critic, FP32/highest, temperature .5, horizon 128, 4 lanes per chip, global 256 (32/chip), one epoch. Ratio .85–1.15, global norm .5 per network after reduction, prefix KL .02, γ=1. The prior ownership failure is documented [here](../tpu-17-ownership.md).

| Supervisor stage | Start s | Duration s | PID |
|---|---:|---:|---:|
| Environment + stack | 0.86 | 28.32 | — |
| Physical anchor | 29.18 | 138.86 | 103 |
| Physical replay | 168.04 | 38.70 | 3199 |
| Prepare, fit, calibration, witnesses | 206.76 | 735.12 | 5004 |
| Experimental replay | 941.88 | 94.58 | 19074 |
| Train, diagnostics, evaluation, close | 1036.46 | 12896.61 | 21503 |

All seven subprocess stages exited zero. Unrounded stage intervals do not overlap. The sealed supervisor waits, cleans the process group and reaps before the next call. Notebook start logs agree. Experiment owners drained at elapsed 933.56, 1027.78 and 13919.30 s. These are process and runtime receipts, not an independent hardware occupancy trace.

- Physical oracle passed, normal and forced distributed checks had exact replicas and 16/1 steps. Initial KL 8.51e−9; maximum probability difference 5.19e−6; forced density fixture ratio error zero. Physical reference replay 197/197 at Adam 144, distinct PIDs, same context, prepared/replay JSON hash chain intact. Raw route matched the old environment exactly and passed parameter/moment tolerances. Five target audits each covered 4,096 rows; maximum GAE disagreement 9.20e−6. These particular audit chunks had **zero terminals**.
- Ten exact disposable next-chunk replay receipts at update 16 from the replay PID: A/B/C/D/E/F/J 198 leaves each, G 188, H 193, I 183. Sealed code reconstructs the mixed optimizer template, compares all next-state fingerprints and checks the gate hash before restoring fresh origins. This review verified receipts and stored checkpoint contents. Temporary gate/digest files and physical expected-state binaries were not exported; no new TPU replay or independent reconstruction of those deleted witnesses is claimed. These gates are **not** fresh resumes from 100M.
- Independently matched **418/418** declared paths, sizes and hashes, 1,796,916,951 bytes, no unexpected files inside the artifact root except the manifest itself. Verified 132 recovery records/seals (88 actor-only and 44 full), 40 pins, zero eliminated arms. Full sets are ten each at origin, disposable admission, periodic and matched 50M, plus four additional finals. For nonextended arms final aliases matched50. Matched/final actor exports equal state leaves; full critics agree with milestone exports. Verified float finiteness/FP32, counters including partition counts, settings, simulator steps and complete-game totals, actor identities across duplicate exports and all 88 milestone critic L2 norms against logs. Origin actor, RNG, sampler and environment match across arms; A/B/F/G/H/I/J share raw critic bytes, C/D share signed critic, E separate. Optimizers start fresh. Storage peak 1.818 GB, queue depth ≤2, no recorded fallback or writer fault.

## Actual cost, not scheduled cost

Nominal 10 × 50M plus 4 × 50M optional = 700M. **All executed**: 700,039,168 transitions, 170,908 chunks, 2,734,528 updates and 239,048 online completions. Every chunk valid, 4,096 transitions and 16 applied updates on both networks, no early stop. All milestones reached. Actual 50/75/100M boundaries 50,003,968 / 75,001,856 / 100,003,840; 195,328 updates at 50M and 390,640 at 100M. No skipped, quarantined, incomplete or failed arm, no missing diagnostic or evaluation. B/C/D/E/F/G end at 50M by design. No log-quadratic PPO arm.

| Arm | End M nominal | First 50M s | Total learner s | All-run transitions/s | Steady first 50M/s | Median ms/chunk¹ | Eval s² |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 100 | 851.6 | 1690.5 | 59,155 | 59,808 | 68.21 | 77.6 |
| B | 50 | 834.3 | 834.3 | 59,932 | 59,932 | 68.17 | 37.6 |
| C | 50 | 835.8 | 835.8 | 59,826 | 59,825 | 68.26 | 44.4 |
| D | 50 | 838.8 | 838.8 | 59,614 | 59,613 | 68.54 | 38.0 |
| E | 50 | 838.1 | 838.1 | 59,663 | 59,662 | 68.41 | 37.4 |
| F | 50 | 836.6 | 836.6 | 59,773 | 59,771 | 68.32 | 38.7 |
| G | 50 | 907.1 | 907.1 | 55,123 | 56,072 | 72.84 | 43.0 |
| H | 100 | 918.1 | 1818.8 | 54,985 | 55,365 | 73.77 | 66.9 |
| I | 100 | 966.7 | 1919.4 | 52,101 | 52,541 | 77.71 | 71.2 |
| J | 100 | 838.1 | 1673.6 | 59,753 | 59,660 | 68.47 | 66.1 |

¹ Steady and median exclude each arm's first chunk only, through 50M. First calls A/G/H/I cost 15.63/15.43/15.04/15.02 s; other arms .057–.061 s. Consistent with distinct executable setup, not separately measured compilation. All-run rates include these costs. ² Sum of logged development and locked evaluation times, separate from learner; common setup/diagnostic/checkpoint costs not arbitrarily charged to arms.

`train_until` times through `block_until_ready` **and** `Cell.check`, excluding emit and checkpoint calls. Sum **12,193.11 s** (57,413 transitions/s); development 258.44 s, locked 262.55 s. Train-stage residual ≈182.5 s includes diagnostics, restoration, persistence and other overhead, not exclusively I/O. Manifest wall **13,933.46 s = 3h52m13s** (50,242 transitions/s) of the 21,600 s cap. Last notebook conversion log at 13,953.13 s. Neither is a Kaggle quota billing receipt. The disposable reference's 76,723 synchronized transitions/s is **not** a matched treatment timer.

### Muon economics

Matched steady seconds/transition vs A: G **+6.66%**, H **+8.03%**, I **+13.83%**, J **+0.25%**. Equivalent throughput losses ~6.25%, 7.43%, 12.15%, 0.25%. The penalties persist at 30–50M (A/G/H/I 59.75/56.16/55.21/52.42k transitions/s). Shared session, fixed arm order, no kernel trace: these are physical end-to-end optimizer-configuration costs, not isolated Newton–Schulz timings. Mixed routing, extra matrix operations, state traffic and compilation may all matter.

I spent **229 s more** than A through 100M. At A's observed 100M learner time I had reached only ~88.0M by cumulative chunk timing. Its 100M scores are +12.4% greedy / +10.4% sampled at +13.5% learner time. Ratios of endpoint score to time would slightly favor A but conflate the common BC starting score and nonlinear learning. No locked equal-wall panel exists. The measured gain warrants replication, not an efficiency victory. H alone and G at 50M do not establish a return on their extra cost.

## Reproduction boundary

Local review workspace `t17-review/`, raw files under `output/tpu17/`. From the authorized local workspace, `python t17-review/integrity.py files`, `states.py`, `chunks.py`, `results.py check`, `results.py contrasts`, `results.py diag`, `extra.py` (each script under `t17-review/`). `probe.py` used WSL Ubuntu `.tpu17l-cpu-venv/bin/python` with the hash-checked v4 Python snapshot. No notebook execution or model training. Raw data, logs, scripts and weights stay in the implementation workspace. Methods and aggregate evidence are published here.
