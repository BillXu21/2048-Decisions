# TPU18 v1 — recovered 2026-12-16

[Private run](https://www.kaggle.com/code/billll/2048-tpu18-native-attention-ppo/versions/1)
completed on December 15. The notebook log matched the
[sealed input and half-rate amendment](native-attention-scaling-local.md)
and printed primary SHA-256 `ef0c34f492780f4e25c510d8479c7817dc49104c62104479c96d3a65c82b678d`.
External recovery verified 144 files, 42 milestone receipts, export hashes
and evaluation counts. Fresh-owner replay receipts: 257 leaves each for
Adam/AdamW, 249 each for Muon/MuonW, 206 for G. No failed candidates.
All 109,867 new chunks had consecutive counters, valid flags, 16 updates
and no prefix stops. G resumed at 50,003,968. All ended at 100,003,840.
Primary sealed at 9,280 s; supervisor exited zero at 10,339 s.

Locked 512 games per mode, seed 17909351. Rates include chunk audits
but exclude evaluation, export and compilation.

| Critic | Greedy | Sampled T=.5 | Training rows/s |
|---|---:|---:|---:|
| Historical CNN G |104,991|85,187|60,708|
| Attention Adam |140,224|99,938|60,953|
| Attention AdamW |137,156|94,040|60,851|
| Attention Muon |133,047|93,097|58,182|
| Attention MuonW |140,433|102,140|57,533|

Paired game bootstrap (5,000 draws, NumPy seed 18, percentile 95%):
Adam minus G +35,233 [28,460,42,345] greedy and +14,750 [8,945,20,603]
sampled. MuonW minus Adam +208 [−7,882,8,043] and +2,202 [−4,434,8,716].
One training seed; intervals only cover game variation. Full configurations
differ in initialization and critic training history; no architecture-only
attribution or clear optimizer winner.

Optional screen completed 17 probes after sealing. Isolated batch and
rollout peaks at reference LR were 1,024 and 128 lanes/chip respectively.
Combined inclusive throughput rose from 60,434 to 118,047 rows/s on
the disposable Adam endpoint with both LRs doubled, global 1,024 and
128 lanes/chip. **Correction 2026-12-16:** refresh interval grew **32×**
(4,096 → 131,072 transitions; previously reported as 16×) and updates per transition
fell 4×. No matched learning test or geometry promotion.

[Conditioning trajectories, calibration and long-run recommendation](tpu-18-conditioning.md)
