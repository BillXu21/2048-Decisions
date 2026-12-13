# Native attention critic and scaling — local qualification, 2026-12-13

**Local only.** No new cloud allocation or submission. The earlier
[TPU.17 v2 study](tpu-17-results/README.md) supplies the historical
eight-view CNN results. Its G recovery passed local full-state loading:
50,003,968 transitions, 12,208 chunks, 195,328 updates in both actor
optimizer groups and the critic. Continuing it to 100,003,840 requires
12,207 new chunks. This is a planned continuation, not a measured endpoint.

## 2026-12-13 production amendment — operator-selected half rate

The five-rate screen **failed**. The operator chose **0.0005363111267797649**
for both attention Muon and MuonW matrices (0.5× historical), despite
second-chunk movement 1.6821× versus the original 1.65× bound. Local
refinement stopped without a verdict. No further LR search for primary.
Movement, gradient magnitude and frozen-BC regression are advisory; they
do not establish on-policy performance. Mandatory physical target checks,
finite state, legal actions, exact fresh-owner replay and recovery checks
still apply to every participating arm. Record genuine candidate failures
and continue survivors; skip scaling if the primary is partial.

Private TPU18 input payload SHA-256
`eb0015e4713061170dedd17e0cbc402b209f391296a2dfa056f055e545ff8a81`.
Local checks validated the notebook, extracted inputs, G restore, five
chunk traces, isolated replay mismatch and partial-result sealing.
**Submission update, 2026-12-13:** After sign-in, Kaggle reported
16.12 TPU hours remaining of 20. The private dataset
`billll/2048-tpu18-native-source/1` downloaded back with the exact hash
above. Kaggle accepted [TPU18 version 1](https://www.kaggle.com/code/billll/2048-tpu18-native-attention-ppo)
with `TpuV5E8` and a 21,600-second limit. Initial status QUEUED.
One submission only. This is not physical qualification or a training result.

## What is being compared

One native single-view pre-action critic, independent from the actor:
128-wide convolution, absolute positions, two four-head pre-LN blocks,
ordered flattening, detached score and legality features, 192 hidden
units, RMS-normalized readout. No orientation augmentation or symmetry
constraint. All arms use the continued-BC TPU.16 actor, original TPU.17
G/I actor Muon settings, raw reward, γ=1, λ=.98, T=.5, FP32, 8×4×128,
one epoch, global batch 256. Critic Adam vs Muon crossed with no decay
vs kernel-only shrink of 3×10⁻⁶ per accepted update, after rate scaling.
Each arm targets 100M. G and I are the actor-matched historical controls
for the unregularized pair. No actor-matched historical W controls.
The comparison changes orientation, normalization and architecture
together. Do not credit attention alone or divide CPU by TPU rates.

The archived holdout is used directly. Fitting rows were reconstructed
with the TPU.17 protocol: 64 games, seed 17170000, every fourth held
out, 512 shared Adam updates of 128 rows. CPU matched 62/64 game
lengths but only four resampled boards at identical indices. The data
are not bitwise identical. On the 1,024 archived BC rows the initial
attention RMSE was 31,499 points vs 28,432 historical CNN. Parameter
Jacobian RMS on 128 rows was 41.62 vs 18.69. The attention readout
accounted for 11.1% of squared sensitivity; fixing its RMS to ~1 did not
prevent large backbone sensitivity.

## Earlier CPU integration screen, before independent calibration

WSL Ubuntu, JAX 0.11.2 / Optax 0.2.9, eight logical CPU devices.
One warmed chunk followed by four rotating synchronized repeats per
arm from common state. Wall includes the learner audit, not compilation,
serialization or evaluation. A separate continuation reached 32 updates
(8,192 unique training transitions). Muon arms used the historical CNN
critic rate here; these are not outcomes at a newly admitted rate.

| Critic | Sync / audited transitions/s | BC RMSE | Jacobian RMS | Greedy / T=.5 |
|---|---:|---:|---:|---:|
| Adam |230.57 / 230.51|33,201|17.70|49,087 / 41,509|
| Muon |211.75 / 211.70|33,365|18.84|48,594 / 40,254|
| AdamW |227.65 / 227.57|33,071|17.64|49,087 / 41,509|
| MuonW |213.51 / 213.47|33,365|18.84|48,594 / 40,254|

All 1,012 fresh-process recovery leaves were exact. Sixteen paired games
per mode; Muon minus Adam −493 [−1,449, 0] greedy and −1,256 [−3,778, 48]
sampled. Early returns remained substantially overpredicted. No winner.

## Actor cross-check

On 88 TPU.17 arm/milestone combinations, actor Muon displaced parameters
about 1.6× farther per sampled 16-update chunk through 50M (median relative
ppm A/G/H/I 104.8/168.0/105.4/168.6). BC → I at 100M: parameter norm
110.05 → 110.07, last residual RMS 10.61 → 11.71, context RMS 14.66 →
18.14, last scaled attention logit RMS 2.07 → 1.89, mean top-singular
energy share of 12 routed matrices 2.824% → 2.822%. Policy probability
Jacobian RMS at T=.5 was 31.39 → 31.33. Activations use legal candidates
on 128 fixed boards; Jacobians use 32. H's context RMS also reached 18.41.
Moderate activation growth is not unique to actor Muon; no analogous
runaway sensitivity was detected on this panel. Keep the actor unchanged.

## Scaling and recovery qualification

The original learner is the fallback and only primary implementation;
no optimized learner has physical qualification for these treatments.
All seven isolated global batch sizes (256–16,384), seven lane counts
(4, 16, 32, 64, 128, 256, 512), and the joint maximum passed JAX shape
tracing. A Windows CPU check (JAX 0.11.1 / Optax 0.2.8) executed one
4,096-transition, global-512 chunk with eight updates and diagnostics.
This is neither TPU memory evidence nor a throughput result.

**Execution revision, 2026-12-13:** the earlier separate-allocation
requirement now applies only to extended exploration. After all primary
exports and evaluations, the CPU-only supervisor reaps the owner, checks
all 42 milestone receipts, hashes the closed files twice and publishes
the standalone primary manifest. It verifies the manifest, copies the
Adam endpoint to disposable storage and launches bounded workers in the
same allocation, then verifies the primary again. No worker receives
the primary directory. Recover the completed output externally against
the independent pin. A local manifest alone cannot protect unpublished
files after a fatal notebook termination.

Alternate batch and rollout probes. The [offline memory study](native-v5e-memory.md)
supersedes the provisional 1,024/32 caps with per-geometry estimates
and measured throughput stopping. Reserve 600 seconds for shutdown, cap optional
work at 1,800 seconds and each worker at 300 seconds. Require at least
50% allocator headroom. Stop on missing telemetry, unsafe memory estimates
or worker failure. Synthetic tests covered disposable copies, low time,
memory refusal, worker failure and post-publication tampering. Physical
reacquisition is untested.

Scaling first isolates optimizer work on a fixed 16,384-row tape and
rollout work at batch 256. Escalation requires allocator telemetry,
compiler estimates and headroom; combined cases require measured gains
and LR checks. The optional matched pilot uses the same completed state,
fresh evaluation seeds and both data and time comparisons. No throughput-only
promotion. Physical admission, recovery, memory, 100M results and scaling
performance remain unmeasured.

## Independent Windows CPU calibration

JAX 0.11.1, Optax 0.2.8. Three seeds (17111, 17227, 17339), each with
two consecutive full chunks. All 42 chunks completed 16 updates (672
total); max prefix KL .00006130, max fixed-panel KL .00003979, ratios
.9034–1.1329, zero measured excursions. WSL attempts were incomplete
after a service failure; no WSL rows were pooled into the Windows grid.
Windows first-pass JSONL SHA-256
`6e1b32a07474a55f855936fa9b02808347e8fa801373dd3473272dea400c4256`.

Pairs below are chunk 1 / chunk 2. Movement is the ratio of median
actual L2 displacements to attention Adam, not nominal LR. Prediction
RMS and MSE gain are means over seeds on the archived fixed 1,024 BC
rows in normalized units. Positive gain means lower MSE. Rate factors
multiply the historical critic matrix LR .0010726222535595298.

| Rate | Relative movement | Prediction movement | MSE gain | Outcome |
|---|---:|---:|---:|---|
| Adam |1 / 1|1.2554 / .4905|−.3113 / −.6899|reference|
| .125 |.2760 / .4815|.7206 / .5141|−.0401 / −.4323|movement and gain|
| .25 |.4448 / .8455|.7834 / .5184|−.0333 / −.4546|gain|
| .5 |.8409 / 1.6821|.8709 / .5522|+.0076 / −.5329|movement|
| .75 |1.2710 / 2.5634|.9622 / .5972|−.0013 / −.6718|movement and gain|
| 1 |1.7127 / 3.4618|1.0651 / .6154|−.0740 / −.7900|movement and gain|
| AdamW |1 / 1|1.2551 / .4904|−.3103 / −.6877|passed|

No original Muon rate passed. Require median movement ratio in
[.35,1.65] separately for each chunk position. For every seed/chunk
require prediction displacement ≤2.5× baseline plus 1e−7 and gain
≥ min(0, baseline gain) − max(1e−7, .25 × |baseline gain|).
At .25× the mean comparison masks a failed first chunk on seed 17339.
At .5× the second displacement ratio exceeds 1.65 despite acceptable
regression and policy metrics. Do not round this into a pass. These
historical selection gates are superseded by the production amendment.

## Read-only follow-up on the earlier screen

From update 16 to 32 at the historical CNN rate, probe the same 128
BC boards. Retention is the norm of the sum divided by the sum of norms
of individual fixed-return regression gradients at update 32. It is not
the gradient of the actual PPO tape. Prediction changes apply the critic
weights first, then refresh detached actor scores, in 12,800-point units.

| Critic | Gradient retained | Critic-driven RMS | Actor-feature RMS | Relative critic move |
|---|---:|---:|---:|---:|
| Adam |48.49%|.48561|1.82e−6|1.221%|
| Muon |45.68%|.64205|1.77e−6|4.110%|
| AdamW |47.76%|.47166|1.74e−6|1.223%|
| MuonW |45.68%|.64202|1.86e−6|4.110%|

In this short interval, actor-feature drift was negligible next to
critic movement. The sampled actor moved about .0165% in all four arms.
These are actual endpoint differences, not accumulated step lengths.
The investigations also accept independently verified recovered
milestones and run outside the primary training path.
