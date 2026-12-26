# Decision Note: Do not promote the tested neural tuple hybrids

Status: implemented

## Problem

Tuple-indexed features might cheaply encode useful positional patterns. V1 asked whether a cheap frozen-actor residual helped; it could not decide whether learned tuples work in different architectures.

## Decision

Use non-tuple controls and full-D4 paired gameplay to judge complete models. Do not promote the tested V1 frozen additive branch, V2 nonlinear fusion branches, or V3 scratch hybrid. Retain scalar N-tuple TD as a distinct research comparison; it does not share the neural embedding policy design.

## Consequences

Rejected for deployment: the tested hybrid configurations, not the class of tuple representations. V2 moved to joint updates after initial frozen residual evidence (critic drift was suspected, not isolated). V3 replaced the residual retrofit with a scratch comparison controlling approximate capacity. No pooled-token or embedding freeze ablation identifies individual causal components. Historic owners: V1, V2, V3 BC and V3 PPO architecture notes in their local packets.

## Alternatives considered

- Continue plain MLP PPO: a small protocol-sensitive benefit remained possible; used as a control, not evidence for fusion.
- Add dense residual capacity without tuples: similarly harmful or worse in V1/V2.
- Promote V3 on numeric table movement or single-orientation improvement: neither established a deployed D4 gain.

## Results

- [V1/V2](../../../../evidence/ntuple_v1_v2.md): preserve the counter overrun, the stopped/skipped extensions and the positive plain control result.
- [V3 BC](../../../../evidence/ntuple_v3.md) and [PPO](../../../../evidence/cnn_ppo_10m.md): hybrid lost in deployed D4 both before and after PPO, even though it gained in PPO.

### 2026-11-28 - Attention packet evidence

The 6C parameter-matched exact-pair retrofit cost about 14% BC throughput, changed 218/232 rows but zero of 4,096 probed greedy choices in the lookup-only ablation. Paired endpoint difference remained unresolved. [6C evidence](../../../../evidence/attention-review/packets.md).

### 2026-12-22 - Tuple26 native actor BC pilot launched

[Private V1](https://www.kaggle.com/code/billll/2048-tuple26-native-actor/versions/1) (153996970) reported RUNNING; pulled cells, T4 configuration and Yeth corpus attachment verified. Local notebook SHA-256 `68b8de3b7b18582a9176fd785e8def39ce6aa429154b2f2bc0b1890cc7087d54`. Three-hour cap, target 8M identical non-reserved expert decisions per model, fresh shared initialization. Native PPO architecture versus adding zero-initialized four-cell row/column embeddings before attention. Single orientation, unequal capacities, no D4 deployment conclusion.

CPU PyTorch port reproduced TPU19 MuonW greedy actions on 512/512 expert boards (max logit difference 0.00001145). Both arms passed next-update replay. Removing lookups after 6400 CPU training examples changed 7/512 held-out choices. GPU results and gameplay pending.

### 2026-12-22 - Tuple26 recovered and Tuple28 queued

At 8M examples native accuracy was 76.88% vs 78.9025% with lines. Local checkpoint and CPU validation checks passed. [Tuple26 evidence](../../../../evidence/attention-review/tuple26-v1.md). Gameplay deferred.

[Private Tuple28 V1](https://www.kaggle.com/code/billll/2048-tuple28-overnight/versions/1) queued once, ID 154014245. Pulled notebook cells, T4 configuration and corpus verified; local notebook SHA-256 `11363db6a315b2f7efd47f6fc8b46e40254d24ca63a9fd05c39a62b1150d31ea`. Ten-hour cap, fresh paired lines vs lines plus nine native 2x2 patches, seven shuffled passes over 47,847,400 eligible rows, 31 planned checkpoints per arm. CPU next-update replay passed for each architecture. No matched plain control beyond the pilot; GPU results pending.

### 2026-12-22 - Tuple28 V1 recovery and held-out imitation

Both arms completed seven passes. Verified 68 files and 62 checkpoints; lines had lower validation CE at 29/31 measurements. On 116 additional expert games, endpoint accuracy was 91.817% lines vs 91.477% lines plus squares (paired 95% difference +0.064 to +0.626 percentage points). One training seed; gameplay pending. [Recovery and curves](../../../../evidence/attention-review/tuple28-v1.md).

### 2026-12-22 - Tuple28 fresh gameplay

Lines won 21/32 matched greedy games, averaging 120,929 vs 99,555 with squares. Paired 95% interval for the difference [-1,040, +44,066]; mean advantage unresolved. All 64 terminal traces passed independent mechanics replay. [Gameplay evidence](../../../../evidence/attention-review/tuple28-v1.md#fresh-greedy-games).

### 2026-12-22 - Tuple29 parallel BC continuation submitted

Private [uniform V1](https://www.kaggle.com/code/billll/2048-tuple29-uniform/versions/1) (154161413) and [late V1](https://www.kaggle.com/code/billll/2048-tuple29-late/versions/1) (154161412) submitted once each, both queued. Pulled cells, T4 configuration and both source attachments verified. Submitted notebook SHA-256 respectively `2a8bb53b2955534a9f1ee3d22a4cdd2ef6605072d04aa12e60666b7f301eaca9` and `c0614f150d71dc791f98f92c2d9f838310f7fdaac6faa3e908d0fd598c9815cb`.

Each resumes both [Tuple28 endpoints](../../../../evidence/attention-review/tuple28-v1.md) with Adam. Nine-hour cap each; target 287,084,400 additional decisions per arm, B512, 560,712 updates, 24 checkpoints, LR 3e-5 to 8e-5 over 3,000 steps then cosine to 1e-5. Late sampling by max tile below 4096 / 4096 / 8192 / 16384: 12/22/62/4%. CPU next-update replay passed for both models; all twelve sampling streams checked, 18–19 late-arm draws per 16384 row. Extended 16384 monitor covers 10,859 rows but only five validation games. GPU execution and results pending.

### 2026-12-22 - Tuple29 uniform and late BC recovered

All four workers finished at Adam 1,214,876. Verified 108 files, 96 full checkpoints and 12 reconstructed streams. Uniform lines led overall (92.23%); late lines led at 8192 (89.39%) and on the five-game extended 16384 monitor (83.76%). Both architectures traded some early accuracy for higher late accuracy. [Recovery and matched endpoints](../../../../evidence/attention-review/tuple29-v1.md).

### 2026-12-22 - Tuple29 additional validation

On 116 games outside the training monitors, uniform lines led overall (92.295%). Late lines gained 0.744 percentage points over uniform lines at 16384, improving on all six qualifying games, while losing 0.199 points overall. [Paired CPU validation](../../../../evidence/attention-review/tuple29-v1.md#additional-expert-games).

### 2026-12-22 - Tuple29 local CPU rollout benchmark

`tuple29/bench29.py` (SHA-256 `ca5cce5eef546c675894a2683a527362f20339ad73ea32e2d08f55a4c8976040`) compared uniform endpoints, FP32, i7-12700H. Warm medians of three 32-lane × 64-turn runs, alternating order: eager PyTorch (three threads) to JAX CPU (default threading) 129 to 617 decisions/s lines, 106 to 404 squares. JAX `lax.scan` used precomputed integer spawn ranks; compile plus first run 5.19/4.27 s. Both matched actions on 512 expert boards each (maximum absolute logit gaps .000916/.000183) and matched actions, rewards and final boards over 2,048 opening moves per model. Concurrent workload and differing thread budgets limit timing attribution. Full games, late-trained checkpoints and search throughput untested in this benchmark.

### 2026-12-22 - Tuple29 complete gameplay

Late lines led at 127,298, beating uniform lines by 31,358 points (23/32 wins; paired 95% interval +5,924 to +58,209). Improvement over the Tuple28 lines parent was unresolved. Squares showed no clear sampling advantage. All 128 new terminal games passed replay on reused seeds. [Gameplay and limitations](../../../../evidence/attention-review/tuple29-v1.md#matched-complete-games).

### 2026-12-25 - Tuple37 sampling continuations launched

Private [Late V1](https://www.kaggle.com/code/billll/2048-tuple37-late/versions/1) (155023466) and [Variants V1](https://www.kaggle.com/code/billll/2048-tuple37-variants/versions/1) both reported RUNNING. Requested dual T4 and 32,400 seconds each. Pulled cells, privacy, accelerator and inputs matched. Submitted notebook SHA-256 respectively `313585bfcdea2cd862075ba0c89f8a6309f3b37f7479a2e390d726091bbb983f` and `949721456c9bbd08668cd1d02884157e06fd0b6be94a2276d21d312f1620c0fb`.

Resume Tuple29 Late model and Adam at step 1,214,876. Lines and Squares retain 12/22/62/4% stage shares (below 4096 / 4096 / 8192 / 16384). Two further Lines workers use 6/12/74/8% or retain Late shares with within-stage weights 2.5/2/1.5/1/.75 for 0/1/2/3/4+ vacancies. Seed 370037, B512, seven pass equivalents targeted, quarter-pass saves, LR 1e−5 to 6e−5 over 3,000 updates then cosine to 5e−6. Actual progress and checkpoint recovery pending.

### 2026-12-26 - Tuple37 V1 notebooks recovered

Three Lines workers completed 1,869,040 lifetime Adam steps. Late Squares saved at 1,858,990 before the internal deadline exit. Both receipts and all four last-save hashes matched. Late Lines led final reference accuracy at 92.145%; no gameplay selection yet. [Validation and recovery](../../../../evidence/attention-review/tuple37-v1.md).

### 2026-12-26 - Tuple37 matched terminal gameplay

Replayed 3,584 games and 17,412,480 moves. Constrained led the 256-seed screen. Late Lines final led the fresh 512-seed panel at 116,200 vs Tuple29 Late Lines 112,192 (+4,008 [−2,368,+10,492]). It reached 8192 in 294 games. No resolved score lead. [Panels and provenance](../../../../evidence/attention-review/tuple37-v1.md#matched-greedy-gameplay).
