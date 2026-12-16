# Decision Note: Separate PPO engineering parity from algorithm changes

Status: implemented

## Problem

Full-D4 CNN optimization dominated the measured V3 chunk. Host statistics transfers and a Python optimizer loop offered apparent speedups, but changing stop rules, order or minibatch size may change the learned policy.

## Decision

Benchmark from immutable copies. Preserve exact NumPy order, float64 epoch-prefix KL stop, state/Adam/RNG, full D4 and learning configuration in the reference run. Require evidence for both speed and semantic parity for engineering replacements, and held-out learning evidence for changes to update count or minibatches.

For multi-device BC, benchmark strong scaling at fixed global batch and
weak scaling at fixed local batch against same-session one-device
controls. Also sweep physical batch sizes independently on each architecture
and precision, including independent one-learner-per-device controls; do
not infer the best physical batch from an old global-batch default.
Separate compilation, warm-up, resident updates and end-to-end loading.
Require unchanged numerical gates and exact fresh-process recovery for
the selected topology, precision and batch before production use.

## Consequences

Reference unchanged. Fast FP32 scan rejected as exact equivalent; strict scan and bulk transfer experimental, approved only for the checked cases, not broad production parity. No architecture-specific epoch count is established. Historical owner: `ppo_benchmarks` isolated PPO throughput audit note.

## Alternatives considered

- Switch to one epoch or 512 minibatch mid-study: faster, but changes learning and breaks the matched study protocol.
- Reuse log probabilities as critic features: loses the offset required by raw score features.
- Treat low KL, high EV or extra in-sample surrogate gain as learning evidence: not a substitute for gameplay.

## Results

- [Benchmark evidence](../../../../evidence/ppo_benchmarks.md): strict scan improved optimizer timing; near-threshold reasons to reject fast scan persisted. The paired short learning pilots and epoch diagnostics did not justify a settings change. Horizon measurements remained incomplete.

### 2026-11-28 - Attention packet evidence

5A and 6A verified exact next-state recovery on the checked shapes/modes. TF32 was fastest; 1M TF32 gameplay was incomplete. Exact continuation does not establish equal learning; actor updates dominate scaled PPO time. [Measured costs](../../../../evidence/attention-review/performance.md).

### 2026-11-28 - 396k reference profile and memory stop

The TF32 reference at Adam-16 measured 317.7 transitions/s in one warm trace; differentiated actor updates accounted for about 61% of chunk wall time. The first rematerialization comparison stopped at a CUDA module-load memory fault, with verified clock restoration and no completed comparison or automatic retry. CPU host-transfer parity is not CUDA adoption evidence. [B2/B3 report](../../../../evidence/attention-review/training-efficiency-b2-b3.md).

### 2026-11-28 - Isolated selective activation saving

For the checked 396k TF32 Adam-16 fixture, `save_dots` passed first gradient, BC state/metrics, complete PPO next-state/trace and injected epoch-prefix KL-stop parity across six fresh processes. Median PPO throughput rose 2.7% at roughly 445 MiB extra allocator peak; BC timing ranges overlapped. Keep it opt-in for this scope, not a new default or a 1M result. [B2 evidence](../../../../evidence/attention-review/selective-remat-b2.md).

### 2026-11-28 - Reject exact rollout-score substitution

On the actual time-major 396k TF32 target path, rollout-score reuse changed 14,662/14,681 legal logits as well as critic values, targets and complete next-state/trace. The untimed audit explicitly rejected an interchangeable replacement, and timing did not run. [B3 evidence](../../../../evidence/attention-review/target-reuse-b3.md).

### 2026-11-28 - Reject exact compact bootstrap substitution

At the 396k TF32 Adam-16 boundary, compact final-board scoring changed all 112 legal bootstrap logits and 26/32 consumed values; the unchanged time-major path matched. Advantages, returns and next-state bytes changed, so the gate withheld timing. [Compact bootstrap evidence](../../../../evidence/attention-review/compact-bootstrap-b3.md).

### 2026-11-28 - Combined exact B1/B2 workload

Selective activation saving plus 128-lane frozen greedy evaluation matched the full Adam-16 update/trace and historical game rows in six fresh processes. One warm PPO chunk + BC minibatch + frozen game block took 266.95 vs 134.23 seconds; evaluation drove the gain, not learner throughput. Retain scoped opt-ins and original defaults. [Combined benchmark](../../../../evidence/attention-review/combined-efficiency-b1-b2.md).

### 2026-11-28 - Device finite reductions do not clear speed gate

Scalar device finite checks passed exact 396k TF32 gradient, next-state/trace and forced-KL-stop parity, but the PPO median improved only 0.7% and timing ranges overlapped. Keep the reference checks and the previously verified B1/B2 opt-ins without adding this candidate. [B4 evidence](../../../../evidence/attention-review/host-checks-b4.md).

### 2026-12-02 - KBC.3 Kaggle T4 behavioral-cloning throughput

Disposable 1M batch-256 FP16 measured 431–442 decisions/s versus 384–390
FP32 with close matched short losses; retain FP32 reference and qualify
FP16 separately before production use. Concurrent attention/CNN was feasible
on one T4 each; data-parallel attention failed the original parameter gate
at global 256, while global 512 passed one-update tolerance but changes
the exposure-to-step schedule. No loader or distributed default changed.
[KBC.3 evidence](../../../../evidence/kbc3-throughput.md).

### 2026-12-03 - TPU.1A single-device component qualification

Colab v5e-1 passed integer, full-D4, cross-backend FP32/BF16 and PPO arithmetic fixtures. The differentiated actor dominated timed updates; widening beyond 32 lanes reduced resident rollout throughput. Compilation used the bounded window before a complete PPO chunk or checkpoint replay. Keep the historical reference; qualify one fixed resident chunk and fresh replay before broadening the TPU sweep. [TPU.1A evidence](../../../../evidence/attention-review/tpu-1a.md).

### 2026-12-04 - PPO.14 local streamed complete-episode recovery

The sealed TPU.1C checkpoint's one-epoch schedule, objective, optimizer and RNG survived the TPU.1D migration check on CPU. On local CUDA, both complete-episode arms reproduced the next tape and state from nonzero Adam in a fresh process: physical 256, effective 16,384 with actual-count tails, one epoch, and FP32 accumulation. This qualifies exact recovery within the local protocol only. The fresh gameplay panel did not establish a gain; leave the reference update protocol unchanged. [PPO.14 evidence](../../../../evidence/attention-review/ppo14.md).

### 2026-12-05 - TPU.3 sustained eight-chip single-epoch PPO

Reproduced the TPU.2 eight-chip global-256 path at 11,506 warm transitions/s, then verified global normalization and reduction, clipping, 16 steps per optimizer per full chunk, and exact fresh-process recovery on all 197 state leaves of the separate one-epoch learner. It sustained 26,759 transitions/s over 100 synchronized chunks and 24,237/s including development evaluation and checkpointing in the training window. This is a qualified separate regime, not a bitwise replacement of the historical reference. [TPU.3 evidence](../../../../evidence/attention-review/tpu-3.md).

### 2026-12-05 - TPU.4 checkpoint inventory and blocked profile

Five trained endpoints verified locally, covering four distinct full-D4 architectures. The v5e-1 worker stopped before profiling on misplaced XLA dump flags; the assignment was released. A different Colab assignment blocked the corrected launcher before it started. No hardware efficiency or 16-token padding conclusion; retain the TPU.3 reference. [TPU.4 partial evidence](../../../../evidence/attention-review/tpu-4.md).

### 2026-12-05 - TPU.4 v5e-1 measured padding and three-architecture comparison

One v5e-1 run reproduced exact single-epoch recovery (197 leaves) and measured 2,765 transitions/s for the original full chunk. All three qualifying architectures favored optimizer b32 and rollout l32 among tested shapes; joint D4 failed the BF16 numerical gate before timing. Individual short-attention arrays used eight times dense logical storage under compiler tiling, not proven padded arithmetic or proportional peak-memory waste. Preserve the TPU.3 distributed reference; profile equivalent attention-layout and rematerialization candidates before adoption. [TPU.4 hardware evidence](../../../../evidence/attention-review/tpu-4-v5e.md).

### 2026-12-05 - TPU.5 short-sequence attention layout on v5e-1

Dense block-diagonal packing matched the reference bitwise on the tested next states and both layouts replayed all 197 leaves exactly at batches 32/128/256. It reduced full-chunk scratch by 27%/11%/10% without shrinking the largest score allocation, and reduced throughput by 1%/10%/11%; keep the original fused-QKV scorer and the TPU.3 distributed global-256 reference. Stock joint BF16 missed only the original D4 symmetry gate; FP32 attention operands passed without changing thresholds, with isolated timing only. [TPU.5 evidence](../../../../evidence/attention-review/tpu-5.md).

### 2026-12-06 - TPU.6L local compiler and attention qualification

CPU-hosted virtual v5e compilation produced TPU HLO, buffer assignments and cache artifacts without accelerator execution. Selective FP32 FFN saving removed three b32 expansion clones, passed sealed CPU parity/replay, and increased PPO+Adam scratch from 207.39 to 266.34 MiB. The QKV layout moved rather than removed the paid copies; no-remat and integrated fixed-16 failed component parity. Stage only reference and selective saving for later b32/l4 qualification; preserve the TPU.3 sharded reference. [TPU.6L evidence](../../../../evidence/attention-review/tpu-6l.md).

### 2026-12-06 - TPU.6 hardware qualification blocked before execution

The single free v5e-1 request hit a 120-second HTTPS read timeout before confirmed assignment. Colab listed no active sessions afterwards; no upload, cache canary, isolated benchmark or learner ran, and no allocation was retried. The selective FP32 FFN arm remains unqualified on hardware; keep TPU.3 as the production reference. [TPU.6 evidence](../../../../evidence/attention-review/tpu-6.md).

### 2026-12-06 - TPU.6 v5e-1 selective FFN saving screened and replayed

The authorized v5e-1 retry removed three FFN expansion recomputation clones and accelerated isolated b32 PPO+Adam by 3.19%, but slowed the full l4/b32 learner by 2.62% and increased its scratch by 26.77%. Complete numerical parity passed and both arms replayed 197 leaves exactly in fresh processes. The hardware cache canary missed on key with compilation blocked. Keep TPU.3 unchanged; the local optimizer gain is not a deployment win. [TPU.6 measured evidence](../../../../evidence/attention-review/tpu-6-v5e.md).

### 2026-12-06 - TPU.8 geometry audit blocked on v5e-1 assignment

The single Colab v5e-1 request timed out before confirmed allocation. Colab showed no active sessions afterward; no bundle was uploaded, no TPU benchmark ran, and no retry or fallback was attempted. Local CPU preflight does not establish a hardware geometry recommendation. Keep the TPU.3 reference unchanged. [TPU.8 evidence](../../../../evidence/attention-review/tpu-8.md).

### 2026-12-07 - TPU.8 aligned-actor large-batch screening and Colab blockers

Twenty-seven virtual v5e compiler cases supplied large-batch memory estimates; single-head PPO+Adam compiled at physical 2048 with an estimated 9.00 GiB excluding aliases, not a hardware qualification. The aligned Colab requests timed out and returned Service Unavailable, respectively; neither produced a runtime, hardware timing, or recovery receipt. No fallback or automatic retry. Keep TPU.3 unchanged. [TPU.8 aligned evidence](../../../../evidence/attention-review/tpu-8-aligned.md).

### 2026-12-07 - TPU.7 reproduced eight-chip one-epoch TPU.3 throughput

The original stack reproduced 26,937 transitions/s over 100 synchronized chunks. The newer stack reached 27,582/s (+2.40%) with +4.73% compiler scratch and a substantially shorter cold compiler receipt. The common-input numerical gates passed; each stack replayed all 197 leaves bitwise from nonzero Adam in a fresh process. A random matched actor measured 33,915/s over 30 chunks (no gameplay or full replay qualification). CPU policy rollout is well below the modeled break-even rate. Preserve TPU.3; this is audit evidence, not a production change. [TPU.7 evidence](../../../../evidence/attention-review/tpu-7.md).

### 2026-12-07 — KBC.9L local data-parallel BC

The local traces isolated the FP32 shared output-bias failure mode:
roundoff in an analytical null gradient is amplified by Adam near epsilon.
Zeroing that gradient passed the RTX FP32 sequential-shard probe but did
not resolve FP16 stem-gradient sign changes. The original tolerances and
production reference remain unchanged. The same-session dual-T4 matrix
is staged only; no cloud run or deployment was authorized.
[KBC.9L evidence](../../../../evidence/kbc9l-local-bc-qualification.md).

### 2026-12-07 — KBC.9L dual-T4 qualification

The unchanged T4 replay reproduced the archived global-256 failure and
identified the shared scalar head bias as its offending coordinate.
With that null derivative zeroed, the three FP32 models passed
global-256 numerical and fresh-process recovery gates, measuring
724–772 end-to-end decisions/s. Distributed FP16 remained outside the
unchanged numerical gate despite exact recovery. Faster FP32 shapes
require exact recovery at their own shapes before use. No production
training or promotion. [Measured T4 evidence](../../../../evidence/kbc9l-dual-t4-qualification.md).

### 2026-12-08 - TPU.12 combined native-orientation audit blocked at Colab allocation

The sealed combined packet verified all 13 virtual checks and the 197-leaf native FP32 CPU replay from nonzero Adam. Its one free v5e-1 assignment request hit a 120-second read timeout; the final server check found no active session. No upload, runtime benchmark, hardware recovery, retry, fallback, or Kaggle submission occurred. Native BF16 remains unqualified and TPU.3 remains unchanged. [TPU.12 evidence](../../../../evidence/attention-review/tpu-12.md).

### 2026-12-08 - TPU.12 v2 retry timed out before Colab assignment

The separately authorized 03:14 UTC v5e-1 request used the v2 bundle with explicit highest FP32 actor precision. It hit the 120-second read timeout (exit 1), and the final server check found no active sessions. No upload, hardware execution, retry, fallback or production change occurred. TPU.3 and the Kaggle campaign remain untouched. [Updated TPU.12 evidence](../../../../evidence/attention-review/tpu-12.md).

### 2026-12-08 - TPU.12 v2 request at 04:38 UTC blocked before assignment

One separately authorized free v5e-1 request used the unchanged verified v2 bundle and hit the 120-second read timeout (exit 1). The final server check found no active sessions. No bundle upload, hardware timing or recovery, retry, fallback, or Kaggle submission. TPU.3 remains unchanged. [TPU.12 evidence](../../../../evidence/attention-review/tpu-12.md).

### 2026-12-08 - TPU.12 v2 request at 05:36 UTC timed out at Colab assignment

One separately authorized free v5e-1 request with the unchanged v2 bundle hit the 120-second read timeout (exit 1). The final server check found no active sessions. No upload, TPU execution, retry, fallback or Kaggle submission occurred. Native hardware qualification remains blocked and TPU.3 is unchanged. [TPU.12 evidence](../../../../evidence/attention-review/tpu-12.md).

### 2026-12-08 - TPU.12 v2 request at 06:35 UTC timed out at Colab assignment

One separately authorized free v5e-1 request used the unchanged v2 bundle and hit the 120-second read timeout (exit 1). The final server check found no active sessions. No upload, TPU execution, retry, fallback, or Kaggle submission occurred. Native hardware qualification remains blocked and TPU.3 is unchanged. [TPU.12 evidence](../../../../evidence/attention-review/tpu-12.md).

### 2026-12-08 - TPU.13 native-orientation qualification submitted to Kaggle

One private v5e-8 version was accepted under a 14,400-second cap after verifying 18.75 TPU quota hours and the final original KBC.8 identity. The sealed local packet passed two-virtual-rank reduction, clipping, and 197-leaf fresh-process recovery from nonzero Adam. Physical gates, fallback, training, endpoint games, and consumption remain pending; TPU.3 is unchanged and no resubmission is authorized. [TPU.13 evidence](../../../../evidence/attention-review/tpu-13.md).

### 2026-12-08 - TPU.13 still queued after the read-only monitor timed out

At 17:19 UTC Kaggle still reported the sole `/1` version queued, about 9 h 48 min after submission, with no run log and no observed TPU quota change. No hardware gates, training, evaluation, or artifact verification can be credited; the original version was left queued without cancellation or resubmission. TPU.3 is unchanged. [TPU.13 queue evidence](../../../../evidence/attention-review/tpu-13.md).

### 2026-12-08 - TPU.13 finished calibration-gated with no production

The sole Kaggle v5e-8 run exported 34 independently verified files in 623 s (+0.18 h on the account TPU meter). Full-D4 FP32 alone passed engineering qualification, including 197-leaf fresh replay and 15,377 synchronized transitions/s. Native mixed modes failed unchanged score gates; native FP32 passed numerical checks but timed out before throughput/replay. Frozen native scored far below full D4 on 64 paired development games. No tested full-D4 temperature passed both gates, so no production or held-out evaluation ran. TPU.3 remains unchanged. [TPU.13 terminal evidence](../../../../evidence/attention-review/tpu-13.md#terminal-result--engineering-fallback-passed-no-production).

### 2026-12-08 - TPU.14 fixed full-D4 FP32 production campaign submitted

One private v5e-8 version was accepted under a four-hour cap with 18.57 TPU quota hours remaining. It reuses the verified TPU.13 full-D4 FP32 geometry and final KBC.8 actor, with `.30/.35/.40/.45` development trials and the prescribed `.25` fallback; numerical, critic, LR and exact-recovery gates still precede training. No alternative execution or training arm was submitted. TPU.14 hardware results are pending and TPU.3 is unchanged. [TPU.14 submission evidence](../../../../evidence/attention-review/tpu-14.md).

### 2026-12-09 — TPU.15 adapted native BC/PPO blocked at Colab assignment

The only v5e-1 request timed out before a session was confirmed; the
server showed no active sessions afterward. Local FP32 proof restored
the sealed KBC.11 Adam and scheduler across the pass boundary and
passed two-logical-CPU exact recovery. No TPU execution, timing,
retry, or Kaggle submission occurred. The BC→PPO notebook is staged
disabled; require actual eight-chip numerical and recovery evidence
before production. TPU.3 is unchanged.
[TPU.15 evidence](../../../../evidence/attention-review/tpu-15.md).

### 2026-12-09 — TPU.15 separately authorized Colab retry

The unchanged sealed packet's one v5e-1 request at 14:57 UTC again hit a
120-second assignment read timeout, and no active session remained.
No upload, hardware execution, further retry, fallback, or Kaggle
submission. No qualification status changed.
[Retry receipt](../../../../evidence/attention-review/tpu-15.md#separately-authorized-colab-retry--2026-12-09-145728-utc).

### 2026-12-09 - TPU.14 production and locked 512-game evaluation verified

The sole v5e-8 run selected `.45` and actor LR `1e-6`, passed calibrated reduction/density gates and 197-leaf fresh replay, then trained full-D4 FP32 for three hours from final KBC.8 weights with fresh PPO Adam. It completed 162,209,792 transitions and 633,632 updates at 15,019 training-wall transitions/s. All 169 files and reached milestones verified; 512 paired fresh games per mode showed +38,404 greedy / +20,816 sampled versus KBC.8 and +27,320 / +16,174 versus final TPU.3, with all four intervals above zero. TPU.3 remains the unchanged historical reference; no resubmission. [TPU.14 results](../../../../evidence/attention-review/tpu-14.md#2026-12-09--production-complete-and-independently-verified).

### 2026-12-09 — TPU.15 Colab retry at 20:17 UTC

The one separately authorized v5e-1 request again hit a 120-second
assignment timeout; Colab showed no active session afterward. No
upload, hardware execution, further retry, fallback, or Kaggle
submission. [Retry receipt](../../../../evidence/attention-review/tpu-15.md#separately-authorized-colab-retry--2026-12-09-201745-utc).

### 2026-12-09 — PPO.18L full-D4 long-run learning and optimizer audit

TPU.14's sealed counters cover 44,297 online completions: early dip, then higher late mean score; fixed-board origin KL reached .369 at the final checkpoint despite low within-chunk KL. `2e-6` missed the three-seed post-chunk cap on one seed. Five CPU checkpoint probes preserved nonzero Adam and separated LR from clipping; final critic gradients were concentrated on high-residual rows, and simple unit scaling or Huber did not establish a fix. Retain the reference recipe; recommend an isolated, matched LR trial rather than combine treatments. No GPU, cloud, production change, or TPU.16 submission. [PPO.18L evidence](../../../../evidence/attention-review/ppo18l.md).

### 2026-12-09 — TPU.15 rapid 60-minute Colab request blocked at allocation

The sole newly authorized v5e-1 request at 22:50:46 UTC used the unchanged sealed TPU.15 bundle and no retries. Assignment hit a 120-second read timeout (exit 1); the server reported no active sessions afterward. No upload, BC or PPO execution, hardware recovery, throughput, precision result, or projection exists. No fallback, Kaggle submission, or production change. [Verified operations evidence](../../../../evidence/attention-review/tpu-15.md#rapid-qualification-request--2026-12-09-225046-utc).

### 2026-12-10 — TPU.16 native FP32 BC and PPO qualified on v5e-8

The sole version passed independent physical BC and PPO qualification, including a real 232-example weighted BC tail, exact fresh BC recovery, and 197/197 exact PPO replay at Adam 144 on both the engineering and selected actors. Native PPO measured 4.87× the same-session full-D4 synchronized rate at the matched global-256 geometry. Continued BC added 116.54M examples in one active hour; native PPO followed with 50.004M transitions and 195,328 updates. Both locked panels completed. PPO improved on its continued-BC actor in all four fresh orientation/action cells; versus TPU.14 under full D4 it was behind greedy and unresolved sampled. The faster sweep geometries changed training cadence and remain diagnostic only. One submission, 239 verified files, 2.13 TPU quota hours; no fallback or promotion. [TPU.16 hardware, training and evaluation evidence](../../../../evidence/attention-review/tpu-16.md).

### 2026-12-10 — PPO.19L native critic growth and preserved-Adam probes

Matched TPU.16/TPU.14 logs through 50,003,968 transitions show similar early critic-gradient growth despite flat or falling value RMSE; at 30–50M the native median was .585 with 51.0% of updates clipped versus .687 and 57.8% on TPU.14. Common-board CPU probes show growing critic parameter sensitivity at 50M, not the magnitude of TPU.14's 162M regime. Sealed-Adam CPU sweeps separated actor LR, actor norm clip, critic norm clip and PPO ratio excursions; no treatment or default changed. The single native observer's 42.62 s charge made its 4% gate unreachable before the learner finished; prefer bounded recurring summaries and fixed-board scoring over replay. CPU only, 9m 53s of model work; no cloud or production run. [PPO.19L evidence](../../../../evidence/attention-review/ppo19l.md).

### 2026-12-10 — TPU.17L local checkpoint and arithmetic smoke; campaign blocked

Real native CPU learner chunks verified immutable capture across explicit device-buffer donation, bounded async queueing, atomic publication, measured retention, synchronous fallback on an injected partial write, and exact fresh-process replay on 197 leaves from Adam 16. Available critic/target cells and independent terminal/bootstrapped GAE checks passed, as did a one-seed calibration seam with a rejected bad-density fixture. The local bundle is not a production submission packet; no sealed TPU.17 controller, approved five-arm configuration, or Kaggle notebook was available. Do not submit; require the real adaptive smoke and physical TPU storage/throughput checks. No cloud or production changes. [TPU.17L evidence](../../../../evidence/attention-review/tpu-17l.md).

### 2026-12-10 — TPU.17 exact production packet passed the local adaptive smoke

The pinned v4 production notebook completed its WSL miniature in 9m53s: five actual arms, matched critic fitting/calibration, paired advancement and ties, isolated nonfinite/evaluation/optional-optimizer/write failures, three sealed-origin optimizer branches, extended training, raw fallback and measured shutdown. Both nonzero-Adam fresh replays matched all 198 leaves and 73 artifacts verified. Ready for separately authorized gated Kaggle submission, not accelerator-qualified; physical v5e-8 gates, storage headroom and throughput still precede training admission. Muon omitted, no submission or treatment promotion. [TPU.17 packet and evidence](../../../../evidence/attention-review/tpu-17-campaign.md).

### 2026-12-10 — TPU.17 v5 reduces comparison budgets and protects extension

The resealed packet uses 50M per screen, 100M for the advanced set, 50M per optimizer branch, and one affordable 75M cutoff-tie rung. Exact-notebook WSL smoke verified 84 files and ran 16 real learner chunks, including the tied B/C/D comparison, all three admitted optimizer branches, extension and raw fallback; both 198-leaf replays passed. Critic Muon is not admitted because the existing actor-only pilot does not qualify critic HWIO groups or state/calibration/recovery. AdamW remains budget-gated; the runtime and output caps are unchanged. Ready for separately authorized gated v5e-8 submission, with physical gates pending. No submission. [TPU.17 v5 evidence](../../../../evidence/attention-review/tpu-17-budget.md).

### 2026-12-11 — TPU.17 TPU ownership crash isolated and repaired locally

Kaggle v1 passed the unchanged physical reference replay (197 exact leaves) but the adaptive worker's replay child hit `/dev/vfio/1` busy while its parent still owned the slice; zero campaign training chunks. The repaired CPU-only supervisor waits for the owner to exit before launching each next phase. The exact notebook passed WSL exclusive-ownership validation with two 198-leaf replays, 16 real chunks, and 91 independently verified artifacts. An injected first replay failure was reaped; a second fresh owner qualified the unchanged raw checkpoint and raw-only training closed durably. The repair preserves the v5 training plan and has not been submitted or physically requalified. [TPU.17 ownership evidence](../../../../evidence/attention-review/tpu-17-ownership.md).

### 2026-12-11 — TPU.17 fixed reward, GAE and optimizer packet locally verified and submitted

The user replaced adaptive long training with fixed 50M treatment comparisons and budgeted A/H/I/J critic-stability extensions. The sealed v4 WSL miniature verified all ten treatment replays, real mixed Muon/Muon updates, sequential owner exits, candidate failure isolation, async-to-sync publication and budgeted shutdown across 190 artifacts. One six-hour-cap private v5e-8 notebook version was accepted; physical and endpoint results remain pending. No winner promotion or automatic resubmission. [Fixed experiment and receipt](../../../../evidence/attention-review/tpu-17-fixed-experiment.md).

### 2026-12-12 — TPU.17 fixed experiment completed and independently reviewed

Kaggle v2 passed physical v5e-8 admission, sequential ownership and all ten exact nonzero replay gates. Rehashed 418 artifacts and verified 132 seals. All ten arms reached 50,003,968 transitions; A/H/I/J reached 100,003,840, totaling 700,039,168 in 13,933 s. The 50M factorial showed no clear Muon main effect; a positive sampled interaction did not beat Adam. At 100M dual Muon beat Adam by 11,901 greedy / 7,912 sampled on paired locked games, with ~14% higher steady time per transition and pronounced critic sensitivity. G stopped by design at 50M, so no 100M factorial. AdamW contained growth without a clear score gain. Replicate before promotion; one training seed. [Verified runtime, results and next experiments](../../../../evidence/attention-review/tpu-17-results/README.md).

### 2026-12-13 - Native attention critic and geometry qualification remains local

Four native FP32 attention-critic optimizer paths passed local asymmetric-value, detached-feature, kernel-shrinkage and fresh-process recovery checks (1,012 exact output leaves total). Historical G's full 50M continuation loaded with both actor counters and the critic counter at 195,328. All requested geometry axes traced, and one global-512 CPU chunk executed. Synthetic publication tests rejected tampering and isolated a failed optional owner. These are not physical throughput, memory, or long-run learning results. Use the original learner and keep scaling behind independently recovered primary outputs. No cloud submission or geometry promotion. [Qualification and limitations](../../../../evidence/attention-review/native-attention-scaling-local.md).

### 2026-12-13 - Bounded same-allocation probes after primary sealing

The revised plan permits bounded batch and rollout measurements after the CPU supervisor reaps the primary owner and verifies the standalone manifest. Disposable workers receive a copied healthy checkpoint. Local tests passed early shutdown, memory refusal, optional failure and tamper rejection. Keep 50% allocator headroom and a 600-second shutdown reserve; stop on missing telemetry or worker failure. Retain independent external recovery and reserve extended exploration for a separate allocation. No physical reacquisition or geometry promotion. [Updated recovery policy and offline diagnostics](../../../../evidence/attention-review/native-attention-scaling-local.md).

### 2026-12-13 - Offline v5e memory is not a geometry selection criterion

Dual-Muon native attention offline XLA estimates were 79.39 MiB/chip for the original fused geometry and 3,109.63 MiB/chip for the isolated global-16,384 optimizer. This is capacity evidence, not an allocator peak or hardware speed result. Replace provisional 1,024-batch / 32-lane caps with a per-chip planning estimate, at least 50% headroom, progressive physical compiler and allocator checks, and stop on measured throughput saturation. Keep the primary geometry unchanged and require matched learning evidence before promotion. [Capacity model, XLA samples and historical throughput](../../../../evidence/attention-review/native-v5e-memory.md).

### 2026-12-13 - TPU18 fixed critic rate after failed screening

The Windows five-rate calibration admitted no candidate. By operator direction the TPU18 packet uses half the historical matrix LR for both attention Muon treatments despite the second-chunk movement miss. Local refinement was stopped. Movement, gradient magnitude and fixed-BC regression are advisory for this experiment; physical correctness, finite states, ownership and exact replay remain mandatory. The sealed packet passed local input and geometry checks. Quota preflight required authentication; no submission. [Protocol amendment and packet evidence](../../../../evidence/attention-review/native-attention-scaling-local.md).

### 2026-12-13 - TPU18 submission receipt

After sign-in the account had 16.12 TPU hours available. Private dataset version 1 matched the local SHA-256 on download. Kaggle accepted one private TpuV5E8 submission, billll/2048-tpu18-native-attention-ppo version 1, initially queued. This supersedes the earlier authentication blocker only. No physical verdict or automatic resubmission.

### 2026-12-16 - TPU18 v1 recovered

All five arms reached 100M. Attention Adam exceeded historical G on both locked panels. MuonW led numerically but its paired differences from Adam included zero. Seventeen post-seal probes completed without promotion. [Recovery and results](../../../../evidence/attention-review/tpu-18-v1.md).

### 2026-12-16 - TPU18 conditioning and continuation evidence

The normalized head Jacobian stayed near 13.89; historical G reached 146 total J, almost entirely head energy. Both attention Muon treatments showed late backbone growth. MuonW contained weight scale but four features held 92.6% of endpoint head-weight sensitivity. Prefer Adam as the continuation reference with MuonW as challenger, pending matched learning validation. Corrected the scaled refresh ratio to 32x. [Read-only trajectory and calibration study](../../../../evidence/attention-review/tpu-18-conditioning.md).

### 2026-12-16 - TPU19 long continuation staged

The operator selected a brief three-shape physical screen in place of the proposed extended comparison. The staged packet preserves TPU18 Adam and MuonW optimizer states and uses batch-adjusted kernel shrinkage with alternating 25M blocks. Local migration, shape, decay and partial publication checks passed. No physical result yet. [Protocol and local evidence](../../../../evidence/attention-review/tpu-19-plan.md).
