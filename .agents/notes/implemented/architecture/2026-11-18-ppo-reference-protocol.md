# Decision Note: Keep the confirmed full-D4 CNN as PPO reference

Status: implemented

## Problem

The original MLP BC policy was strong relative to its predecessors but needed self-generated improvement. Then V3 produced stronger BC starts with different architectures. An apples-to-apples control was needed; wider models made old minibatches impractical.

## Decision

Historical afterstate PPO used γ=1, GAE λ=.98, the deployed D4 policy and an independent pre-action critic with detached actor features and truncated-50 warm returns. Keep no reference KL for the reference protocol, and keep the confirmed V3 CNN 10M actor as the project benchmark. The V3 run maintained 32×128, 3 epochs/256 minibatch and exact 10M per arm; keep those as a comparison control, not a proven optimal recipe. Selection uses D4 development mean, never held-out performance, and need not use the latest weights.

## Consequences

Retained benchmark: CNN at 10M, not hybrid at 7.5M or MLP 45M. Preserve both selected checkpoints and resumable state. Existing training budgets are closed. Historical successor to the MLP continuation as current strength reference; it does not invalidate the MLP's distinct results or prove asymptotic superiority. Original owners: `afterstate_ppo`, `afterstate_ppo_continuation`, `ppo_pilot_10m` verified notes.

## Alternatives considered

- Anchor to the frozen BC reference: coefficient-1 KL capped learning in the tested MLP regime; not a verdict on all regularizers.
- Warm a critic on full returns: unsuitable fit for short-horizon GAE in the early study.
- Evaluate 50M or latest only: 45M was the MLP development winner, and V3 hybrid selected 7.5M.
- Only run V3 CNN: both arms were needed to test whether hybrid closed its BC gap under self-generated learning.

## Results

- [MLP history](../../../../evidence/mlp_bc_ppo.md) corrects the early mislabelled 50M confirmation. The conditional 100M continuation did not run.
- [V3 PPO evidence](../../../../evidence/cnn_ppo_10m.md): CNN led the 1,024-game paired mean, but historical MLP had more rare 8192 games. Single orientation is not interchangeable.

### 2026-11-28 - Attention packet evidence

Both 396k TF32 arms lost greedy score from the same strong BC origin by 249,856 transitions on 128 matched dev games, despite low local KL. Keep the frozen origin; no optimizer or long-run conclusion. [Audit and historical comparison](../../../../evidence/attention-review/ppo.md).

### 2026-11-28 - Packet 7A frozen policy diagnostic

On 128 matched development seeds, the Adam endpoint lost 7,558 greedy points; its sampled change was +658 (paired 95% interval [-1,733, +2,977]). The positive mode interaction does not establish sampled improvement. Retain the BC origin and test frozen advantage alignment before a training fork. [Packet 7A evidence](../../../../evidence/attention-review/frozen-policy-7a.md).

### 2026-11-28 - D2 frozen advantage audit

The origin and Adam-16 PPO handoff passed the checked arithmetic and live bootstrap cases. The warm critic was poorly calibrated for remaining score, but action-conditioned GAE beat chance for 128-move continuation ranks even on separate spawn replicates. Whole-game alignment and benefit from Adam's changed action probabilities were not resolved. Do not select a D3 training fork yet. [D2 evidence](../../../../evidence/attention-review/advantage-audit-d2.md).

### 2026-11-28 - Cooler behavior did not prevent greedy regression

Packet 9A chose T=0.25 on the frozen 396k actor (87.1% of greedy mean; 6.39% non-greedy moves). After 16 Adam chunks with a matched critic refit, greedy lost 6,848 points against the common frozen origin, with no resolved gain over historical T=1 Adam in any matched evaluation mode. Stop at the regression gate; keep the frozen attention origin and historical CNN reference, with no temperature-aware default or extension. [Packet 9A evidence](../../../../evidence/attention-review/temperature-ppo-9a.md).

### 2026-12-01 - Packet RWD.3 alternative PPO rewards

Four matched 396k BC-initialized Adam arms finished 249,856 transitions each. Log score, maximum exponent and signed multi-tile milestones did not establish an endpoint gain over raw PPO or frozen BC. Retain the historical raw-score PPO reference and keep frozen BC for attention gameplay. [RWD.3 evidence](../../../../evidence/rollout-review/packet-rwd3.md).

### 2026-12-02 - Packet PPO.10 matched CNN and larger-attention comparison

Both actors dipped slightly at 65k; by 249,856 transitions the historical-recipe CNN replay gained 4,378 greedy points while 1M attention lost 7,660 against their own origins. At 1M the archived CNN gained 9,359 greedy and 8,159 sampled points; attention lost 5,998 greedy but gained 2,593 sampled. This persisted at the historical highest precision and does not isolate architecture or critic causality. Retain the confirmed 10M CNN reference and frozen greedy attention; no further training in this packet. [PPO.10 evidence](../../../../evidence/attention-review/ppo10.md).

### 2026-12-02 - Packet PPO.11 policy-space calibration on frozen KBC.2

T=.25 qualified (93.79% retention, 6.03% non-greedy moves); disposable behavioral KL selected actor LR `2e−6` at T=1 and `1e−6` at T=.25. All arms finished 249,856 transitions. Reduced/near-greedy updates lowered drift, but endpoint greedy changes (standard −8,660; reduced −1,869; near −1,313) did not establish improvement over the frozen origin. The watchdog interrupted five secondary cells after all endpoint evaluations; restored clocks and stopped. No deployment or reference change. [PPO.11 evidence](../../../../evidence/attention-review/ppo11.md).

### 2026-12-03 - Packet PPO.12 stopped exact continuation

Both calibrated PPO.11 arms passed exact restart and committed 512,000 cumulative transitions. At 499,712, reduced/near-greedy changed +808/−2,526 versus frozen BC and +2,677/−1,213 versus their own PPO.11 starts; all paired intervals spanned zero. A repeated Windows telemetry fault stopped execution before later milestones and the fresh endpoint panel. Clocks were restored; no further launch or policy change. [PPO.12 partial evidence](../../../../evidence/attention-review/ppo12.md).

### 2026-12-03 - Packet PPO.12 endpoint after authorized resume

The exact 512k resume finished both arms at 999,424 within the original combined four-hour cap. On 256 fresh ordinary games, B/C greedy changed −662/+2,052 versus BC and +1,522/−815 versus their own PPO.11 starts; all intervals spanned zero. The T=.25 sampled grid was inconclusive and T=1 was omitted for budget. No adoption or further extension. [PPO.12 endpoint evidence](../../../../evidence/attention-review/ppo12-endpoint.md).

### 2026-12-03 - RWD.4 continuous utilities under near-greedy PPO

Both transformed-reward arms passed exact recovery and committed 196,608 transitions from KBC.2. An FP32 terminal telescoping check stopped the run before trained gameplay evaluation. Log quadratic was dense but had tiny late increments; log top-three remained sparse. Neither established a benefit over raw score. Preserve frozen BC and both partial states; no retry. [RWD.4 evidence](../../../../evidence/rollout-review/packet-rwd4.md).

### 2026-12-03 - RWD.4 authorized audit-only resume

FP64 audit and independent next-state parity passed. The archived diagnostic again exceeded its FP32 tolerance, while actual emissions and FP64 sums verified. The two arms reached 262,144 committed transitions; 250k greedy gains versus BC and archived raw remained unresolved. A separate stale-telemetry stop precluded later milestones and the fresh panel. Clock restoration verified; no adoption or further launch. [Repair and partial endpoint](../../../../evidence/rollout-review/packet-rwd4-repair.md).

### 2026-12-04 - PPO.13 historical recipe from the KBC.4 CNN

On the original 256-game PPO development panel, a much stronger Yeth-trained CNN origin lost 7,235 greedy points and gained 8,846 T=1 sampled points at 749,856 transitions, with both pointwise intervals excluding zero. This shows the mode split can occur within the V3 CNN architecture. The watchdog stopped the run at 913,696 committed; clocks were restored and no retry ran. Retain the historical PPO benchmark and frozen BC for greedy use of this actor. [PPO.13 evidence](../../../../evidence/attention-review/ppo13.md).

### 2026-12-04 - PPO.15 canceled before GPU ownership

CPU verified the exact raw PPO.14 refresh-16 state and locked the independent 512-game panel, but Windows elevation was canceled. No clocks changed, CUDA recovery or training ran, or new gameplay evidence was produced. Keep the existing checkpoints and reference decision. [PPO.15 pre-start closeout](../../../../evidence/attention-review/ppo15.md).

### 2026-12-05 - PPO.15 exact raw continuation endpoint

The authorized retry passed exact recovery and completed refresh 64 (5,372,046 transitions, 358 Adam updates per optimizer). On the new 512-game panel, refresh 16 did not replicate its earlier positive greedy estimate; refresh 64 was +32 versus BC and +2,523 versus refresh 16, both unresolved. Sampled contrasts were also unresolved. Keep frozen BC and the historical CNN reference; no extension or adoption. [PPO.15 endpoint](../../../../evidence/attention-review/ppo15.md).

### 2026-12-05 - PPO.16 higher-temperature complete episodes

The T=.75 raw run passed exact recovery and completed 21 refreshes (1,390,471 transitions). On 128 fresh games it changed +3,987 greedy, −641 at T=.375 and −3,920 at T=.75 versus frozen BC; all intervals included zero. Higher observed exploration does not establish better play. Retain frozen BC and the historical PPO reference; no temperature-default change or extension. [PPO.16 evidence](../../../../evidence/attention-review/ppo16.md).

### 2026-12-05 - PPO.17 fixed LR and long-horizon GAE

All three one-epoch, effective-65,536 arms passed exact recovery and reached 2.62–2.69M transitions. Higher MC actor LR increased drift and clipping without a resolved gameplay gain; 8,192-move GAE improved collection throughput but was a compound treatment and did not establish a gameplay advantage. All fresh cells verified offline after a reporting-only field mismatch; clocks restored. Keep frozen BC and the historical PPO reference unchanged. [PPO.17 evidence](../../../../evidence/attention-review/ppo17.md).

### 2026-12-05 - TPU.3 long-duration one-epoch attention PPO

At 50,003,968 transitions, the eight-chip raw-score run improved over its frozen KBC.4 attention origin by +27,743 greedy, +24,192 at T=.5, and +15,381 at T=1 on 512 fresh paired games; all pointwise intervals excluded zero. The 50M checkpoint was also the development-selected endpoint. Preserve this checkpoint as a stronger candidate than its own origin; one training seed without a matched comparator does not establish an epoch-count effect or replace the historical CNN reference. [TPU.3 evidence](../../../../evidence/attention-review/tpu-3.md).

### 2026-12-09 — PPO.18L reward and critic checks on stronger policies

Bounded CPU tapes from TPU.14 and KBC.11 verified terminal telescopes, rare multi-tile/max events, and dense but usually tiny late log-quadratic increments. Higher common-board critic explained variance did not establish better held-out short action rankings; unit rescaling did not demonstrate stabilization or comparative policy learning. Retain raw merge reward, isolate GAE and any future objective ablation, and do not promote a reward from these four-game cohorts. [PPO.18L evidence](../../../../evidence/attention-review/ppo18l.md#same-trajectory-reward-audit-on-stronger-actors).

### 2026-12-12 — TPU.17 matched raw, multi-tile, GAE and bounded-critic results

At 50,003,968 native FP32 transitions per arm, multi-tile versus raw averaged −7,039 greedy / −6,096 sampled, and λ=1 versus .98 averaged −7,763 / −12,629 across the other factor. All four pointwise paired 95% intervals excluded zero. Bounded terminal utility recovered 6,666 greedy versus signed multi at λ=1, with sampled change unresolved. Better fixed-BC return error did not consistently predict better gameplay. Keep raw/.98 as control; one training seed, no bounded .98 cell or locked terminal utility. [Contrasts, confidence intervals and curves](../../../../evidence/attention-review/tpu-17-results/gameplay.md).

### 2026-12-16 - TPU20 equal-time reward preflight and rejected submission

Qualified four matched native attention reward paths locally. A seven-hour request fit the reported weekly hours after allowing all six hours for TPU19. The private dataset round-tripped; Kaggle rejected the single notebook push at its one-batch-TPU-session limit. No execution or reward ranking, no retry. [Definitions, numerical qualification and submission receipt](../../../../evidence/attention-review/tpu-20-preflight.md).

### 2026-12-16 - Combined native campaign staged

Checked both private inputs, six treatments across three geometries, equal-time continuation scheduling and phase isolation. [Combined preflight](../../../../evidence/attention-review/combined-native.md).

### 2026-12-16 - Combined native V1 accepted

Kaggle acknowledged operator cancellation of TPU19 V1 and queued the single nine-hour combined replacement. [Submission receipt](../../../../evidence/attention-review/combined-native.md).

### 2026-12-19 - Combined V1 recovered

Both continuations exceeded one billion lifetime rows. Raw and signed milestones reached 553M each; both log paths failed physical reward admission. Paired raw-score intervals crossed zero in both comparisons. [Recovery and measurements](../../../../evidence/attention-review/combined-v1.md).

### 2026-12-19 - Offline ranked tile screen

Across 80 games superlinear tile growth avoided merge penalties, but no proxy beat raw short-score ranking. No adoption. [Offline evidence](../../../../evidence/attention-review/reward21.md).

### 2026-12-19 - TPU22 ranked comparison queued

Kaggle accepted one private seven-hour v5e-8 submission after source verification. [Plan and receipt](../../../../evidence/attention-review/tpu-22-plan.md).

### 2026-12-21 - TPU22 ranked comparison recovered

Pinned recovery passed for all four arms at 619-621M rows each. Square-root ranked utility led greedy score and signed milestones led sampled score, but all paired mean score intervals included zero. Retain raw as reference. [Recovery and measurements](../../../../evidence/attention-review/tpu-22-v1.md).

### 2026-12-21 - TPU24 MuonW continuation queued

Kaggle accepted [private V1](https://www.kaggle.com/code/billll/2048-tpu24-muonw-training/versions/1) once, ID 153973962, v5e-8, 18420 s cap, training cutoff 18240 s from bootstrap. Pulled cells and attachments verified; local notebook SHA-256 `3fc4e4fed8d0573e4d99f3101dac68e854da49493a56ec615664fb7d8175227b`. Resume TPU19 raw MuonW at 1036578816 rows, B2048/L64, full optimizer state; gameplay evaluation deferred to local. CPU boundary test with advanced counters crossed 2147479552 to 2147545088 using uint32 transitions, matching 249 replay leaves and both update counts. Physical admission and completion pending.

### 2026-12-21 - TPU24 cancelled; TPU25 mixed starts queued

Kaggle acknowledged TPU24 cancellation with 5.15 TPU hours remaining. [Private TPU25 V1](https://www.kaggle.com/code/billll/2048-tpu25-muonw-training/versions/1) queued once, ID 153984388, v5e-8, 18420 s cap including setup, training cutoff 18240 s from bootstrap. Pulled cells and attachments verified; local notebook SHA-256 `5d1f3aac21f34075752ed9bd02f039881f09283cd453b2bde3f97b6cc9f24768`.

Resume TPU19 raw MuonW at 1036578816 rows with optimizer state. Each lane saves the first available pre-action 8192 and 16384 boards from its original game, then branches once from 8192 and twice from 16384 when available, with new randomness, before resetting fresh. Forced branches and cache clearing passed. CPU test advanced counters across 2147479552 to 2147545088, both updates 847984, exact replay of 257 leaves. Physical admission and local fresh-game evaluation pending; mixed-start training scores are not full-game results.

### 2026-12-23 - TPU25 recovered and evaluated on local CUDA

Verified 94 files and 29 checkpoint pairs through 2,963,533,824 lifetime transitions. On 32 matched native greedy games, TPU25 scored 343,802 vs TPU19 MuonW 277,640 (+23.8%), reaching 32768 three times vs zero. The RTX 4070 Laptop completed both panels with independent replay in 59.86 s excluding startup and loading. [Training and evaluation](../../../../evidence/attention-review/tpu-25-v1.md#local-gpu-evaluation).

### 2026-12-23 - TPU25 fresh 512-pair confirmation

Native greedy TPU25 averaged 330,898 vs TPU19 MuonW 270,419 (+22.4%; paired gain 95% interval +45,049 to +76,198). Reached 32768 in 64 vs 5 games. All 1,024 terminal traces passed replay. [Fresh CUDA panel](../../../../evidence/attention-review/tpu-25-v1.md#fresh-512-pair-confirmation).

### 2026-12-23 - TPU25 pilot CPU/GPU cross-check

All 64 pilot games matched on score, length and terminal board; 63 matched action for action. CUDA took 59.86 s vs 4,322.73 s on CPU with different batch sizes and workloads. [Trace comparison](../../../../evidence/attention-review/tpu-25-v1.md#cpu-cross-check-of-the-pilot).

### 2026-12-25 - TPU25 late checkpoint progression

1,920 new replayed games. No resolved 512-pair gain from 2.446B to 2.964B. Screen leader 2.580B beat final by 21,152 points [+618,+41,367] on 384 seeds outside selection; 32768 difference unresolved. Unpaced CUDA peaked at 81°C with the external cooler. [Matched progression](../../../../evidence/attention-review/tpu25-progression.md).

### 2026-12-26 - TPU25 larger matched checkpoint comparison

On 2,048 new matched seeds the greedy 2.58B checkpoint scored 340,224 vs final 337,705, +2,518 [−5,847,+11,040]. The earlier large lead did not replicate. Late regression remains unconfirmed. [Checkpoint follow-up](../../../../evidence/rollout-review/search42-44.md#search44-exact-one-spawn-guard).
