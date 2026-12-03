# KBC.4 — concurrent CNN and attention BC on Kaggle

Both arms reached the requested endpoint in [private notebook v1](https://www.kaggle.com/code/billll/2048-kbc4-concurrent-bc): **21,999,872 cumulative attention decisions** and **8,000,000 CNN decisions**. No gameplay or PPO was run.

## Contract

- Two Tesla T4s (15,360 MiB each), JAX/JAXLIB 0.11.1, Optax 0.2.8. One device per model, separate parameter and optimizer placement, shared read-only mmap.
- Attention resumed the sealed [KBC.1](kbc1-kaggle-bc.md) 8M boundary, update 31,250, using the established [KBC.3](kbc3-throughput.md) FP16 path and FP32 master weights/Adam, batch 256. The original cosine schedule reached its `3e-5` floor at update 2,500 and did not reset. Training consumed 13,999,872 new eligible rows, disjoint from the first 8M.
- The original 4,826,049-parameter V3 CNN started fresh in FP32, batch 256, with the same optimizer schedule and exact KBC.1 first-pass row order. This compares existing architectures on common data, not matched parameter counts or perfectly matched initialization.
- Preflight validated the KBC.1 attachment hashes, reconstructed its sampler, and checked exact next-update replay after export and restore for both arms. The 40k historical and 14,848-row broader validation panels match KBC.1; both actors are evaluated in FP32.
- Credit to Yeth as the original author of the published AI model, training code, and dataset. Dataset v1 preserves the original upstream license and reserved-game flags.

## Validation curves

| Arm | Cumulative decisions | Train CE since previous milestone | Historical CE / accuracy | Broad CE / accuracy |
|---|---:|---:|---:|---:|
| Attention (KBC.1) | 8,000,000 | 0.45379 | 0.44771 / 80.71% | 0.45062 / 80.47% |
| Attention | 12,000,000 | 0.43473 | 0.42192 / 81.99% | 0.42672 / 81.43% |
| Attention | 16,000,000 | 0.41191 | 0.40041 / 82.93% | 0.40524 / 82.73% |
| Attention | 20,000,000 | 0.39522 | 0.38983 / 83.44% | 0.39282 / 83.65% |
| Attention | 21,999,872 | 0.38403 | 0.38047 / 83.85% | 0.38137 / 83.65% |
| V3 CNN | 999,936 | 0.66469 | 0.62438 / 71.55% | 0.62029 / 71.67% |
| V3 CNN | 1,999,872 | 0.61413 | 0.60351 / 72.70% | 0.60397 / 72.46% |
| V3 CNN | 4,000,000 | 0.58842 | 0.57260 / 74.29% | 0.57320 / 74.32% |
| V3 CNN | 5,999,872 | 0.56314 | 0.55029 / 75.46% | 0.55171 / 75.03% |
| V3 CNN | 8,000,000 | 0.54419 | 0.53483 / 76.31% | 0.53313 / 76.15% |

At equal 8M exposure, the original attention pilot had lower common-panel CE by **0.08713** and higher accuracy by **4.40 percentage points**. That is a supervised imitation comparison, not a gameplay ranking. The continued attention actor's common-panel CE fell by another **0.06723**; continuation changes both exposure and training precision, so this does not isolate either effect.

## Runtime and artifacts

- Attention sustained about **460 decisions/s** across its milestone training windows; CNN sustained **226 decisions/s**. Attention finished first; CNN continued on GPU 1. Account consumption increased from 6.79 h to 16.70 h (about **9.91 h**); the notebook logged the CNN endpoint at about 9.91 hours from start, below the requested 12-hour timeout.
- During the **8.50 h** overlap, the two workers processed 20,877,056 decisions at **682.6 decisions/s aggregate**, including their validation and checkpoint overhead. Peak active JAX allocation was 2.40 GiB on attention and 1.12 GiB on CNN.
- The private output `kbc4/` contains `curves.png`, validation/throughput JSON, per-arm actor and state archives, and SHA-256 sidecars. No weights or raw output bundles are published to this repository.
- All **25** downloaded checkpoint pairs passed their SHA-256 checks and local restore. Actor tensors exactly matched those in each corresponding training state. Final attention/CNN updates were **85,937 / 31,250**.

| Final artifact | SHA-256 |
|---|---|
| Attention `21999872-actor.npz` | `f8529d028c87a35c7b783ee520754e37a3b1dee88ddb3c7b2ad7ae9d4c1de9c5` |
| Attention `21999872-state.npz` | `bb52a3395efd9bc2d7ea90312b50b63dd9fab4d10c55d351603b091c5eefe15f` |
| CNN `08000000-actor.npz` | `e2656793a2572475383623bde579504d43dbc4ac4ea83bb397f629205a03e918` |
| CNN `08000000-state.npz` | `8b74823c0c69ab674538127c975f22f5317e7db741601721ec1454f931c9eab9` |
