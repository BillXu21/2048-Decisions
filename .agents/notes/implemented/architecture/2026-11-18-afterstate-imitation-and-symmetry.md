# Decision Note: Learn candidate-afterstate policies and evaluate full D4

Status: implemented

## Problem

The snake heuristic was useful as a teacher, but learned search leaves did not confirm an advantage under matched time. Board-to-four-action imitation also trailed the scratch PPO baseline despite strong demonstrations. The initial data-shift explanation preceded the architecture and label audits.

## Decision

Use the search teacher for complete game demonstrations, not in the learned deployment path. Score legal candidate afterstates with shared weights; train on hard actions where no teacher score vectors exist and within-state soft preferences where available. Select by development gameplay, confirm on untouched paired games, and make full D4 scoring part of the deployed policy. In V3 it is also part of the differentiated scorer. Keep the single view only as a diagnostic, not an equivalent runtime shortcut.

## Consequences

Retained: afterstate comparison, episode-level splits, D4 and gameplay-based checkpointing. Preference values are logits, not calibrated returns. Paired policies should share seed blocks, a runtime/compile regime, transforms with mapped actions, tie-break and legality. Cross-compile roundoff at close logits can change whole games. Historical owners: BC imitation, BC architecture ablation, overnight capacity/supervision, and scratch D4 BC implementation notes in the implementation workspace.

## Alternatives considered

- Keep search and learn the leaf: ranking improved but the equal-time confirmation did not win.
- Train the original four-action MLP longer, or change only the teacher: controlled architecture/width changes had clearer gains; the stronger-label factorial and bounded on-policy relabelling did not settle a benefit.
- Use the latest checkpoint or lowest held-out CE: later epochs did not reliably improve complete gameplay.

## Results

- [Search and MLP evidence](../../../../evidence/mlp_bc_ppo.md): afterstate scoring and capacity improved play; early TTA discrepancies motivated in-process pairing.
- [V3 BC](../../../../evidence/ntuple_v3.md): CNN e8 and hybrid e3 outranked their later checkpoints. [PPO confirmation](../../../../evidence/cnn_ppo_10m.md) made the inference dependence even more pronounced.

### 2026-11-28 - Attention packet evidence

Scaled full-D4 attention passed the 5A parity fixtures. Broad-data 5B BC reached selected means of 35,746 and 37,495; neither a capacity-only comparison nor a held-out architecture win. [5B evidence](../../../../evidence/scaled_attention_bc_2026-11-27.md).

### 2026-11-28 - B1 exact 396k greedy evaluation shape

On the 128 paired development seeds, the 128-lane evaluator reproduced every score, length and max tile at the frozen BC and Adam-61 checkpoints and ran 2.09? faster on both. This is an opt-in for the tested greedy TF32 workload, not parity for other actors, modes, shapes or runtimes. [B1 evidence](../../../../evidence/attention-review/eval-shape-b1.md).

### 2026-11-29 - Packet F terminal continuation parity and queue timing

The frozen 396k TF32 full-D4 evaluator, forced-greedy no-op and carried-key tail replay matched the checked development outcomes. At 128 lanes, the warm block-refill fixture reproduced every fixed-slot result and delivered 2.38× the useful moves/s, with essentially unchanged dispatched moves/s. Recovery hit the parity-stage reserve before its final equality check; the fresh-root pilot never began. Keep the existing evaluator and validate the collector before an operator trial. [Packet F evidence](../../../../evidence/rollout-review/packet-f-attempt.md).

### 2026-11-29 - Packet F.1 terminal recovery and pilot

The 396k TF32 full-D4 collector passed the GPU restart and RNG fixtures and completed 64 roots. Independent confirmation supported one correction across 56 on-policy roots (none on 24 uniform roots); selective allocation produced no extra labels on eight audited roots. Retain the frozen policy and exact collector; do not start a broad operator trial from these data. [Packet F.1 evidence](../../../../evidence/rollout-review/packet-f1.md).

### 2026-11-29 - Packet V.1 offline MC value feasibility

Board-only value readouts fit saved 396k greedy returns without actor changes. A 128-move ridge leaf improved decisions over the raw prefix on the archived paired panel, but no leaf demonstrated noninferiority to full rollouts or a benefit from attention. Keep the actor and terminal anchors unchanged; do not deploy a learned leaf or search on these results. [Packet V.1 evidence](../../../../evidence/rollout-review/packet-v1.md).

### 2026-11-30 - Packet V.2 matched-time value-assisted rollouts

The 128-move ridge leaf led the matched-time point estimates on 48 fresh roots, but its gain over frozen greedy and its gain per charged hour did not exclude harm. Do not scale rollout collection on this result. [Packet V.2 evidence](../../../../evidence/rollout-review/packet-v2.md).

### 2026-11-30 - Packet V.3 expert MC values

Fitting a separate expert value improved expert-return error without preserving BC gameplay when used for greedy decisions. Expert value-trained trunk initialization did not establish a benefit over BC initialization for separate own-policy values. Preserve the BC policy and its representation. [Packet V.3 evidence](../../../../evidence/rollout-review/packet-v3.md).

### 2026-11-30 - Packet V.4 action-aware own-policy MC

After 512 fresh games, adding root-balanced action-gap loss did not improve gap error or establish a decision benefit over matched return-only training. No value-based rule cleared the fresh terminal audit gate against unchanged greedy. Preserve the BC policy and keep ridge as the cheap value comparator. [Packet V.4 evidence](../../../../evidence/rollout-review/packet-v4.md).

### 2026-12-02 - Kaggle 1M behavioral cloning pilot

KBC.1 qualified the existing full-D4 scorer and validated portable checkpoint
readback. A single 1M run reached common-panel CE 0.447706 at 8M unique
decisions, versus 0.455219 in historical 5B at the same exposure. Different
hardware and sampling make this descriptive; no gameplay or selection
conclusion follows. [KBC.1 evidence](../../../../evidence/kbc1-kaggle-bc.md).

### 2026-12-02 - KBC.2 gameplay on the original BC development panel

All five historical 1M actors exactly replayed their 5B per-seed results.
The gameplay-selected Kaggle 8M actor averaged 47,148 greedy, +10,802
[+4,141, +17,632] against 5B at equal exposure and +9,653
[+3,632, +15,787] against the 5B selected origin. Its T=1 sampled
difference against that origin was unresolved (+635 [−2,329, +3,623]).
Retain as an exploratory frozen candidate, not a deployment or PPO
origin change. [KBC.2 evidence](../../../../evidence/kbc2-gameplay.md).

### 2026-12-03 - KBC.4 concurrent full-D4 behavioral cloning

Independent T4s completed the 1M attention continuation at 21,999,872
decisions and scratch V3 CNN at 8M, with 683 decisions/s during overlap.
Common-panel CE was 0.38047 and 0.53483 respectively; the equal-exposure
8M KBC.1 attention CE was 0.44771. Both used the identical 8M prefix and
the same validation panels, but this is not a parameter-matched ablation
or a gameplay ranking. All 25 actor/state pairs verified locally.
[KBC.4 evidence](../../../../evidence/kbc4-concurrent-bc.md).

### 2026-12-05 — KBC.6 attention continuation and KBC.7 architecture exploration

The KBC.6 1M continuation reached 37.0M cumulative unique decisions and
73,965 greedy, +11,322 against its frozen KBC.4 origin on the same fresh
256 T4 games. KBC.7 joint D4 and 256-wide independent D4 both trained;
joint D4 trailed the original actor on matched historical CE, and the
KBC.7 gameplay calibration timed out, so those scores are diagnostic only.
Keep the continuation as a frozen candidate; do not change the governing
scorer choice from the exploratory results.
[KBC.6–7 evidence](../../../../evidence/kbc6-kbc7-attention-bc.md).

### 2026-12-06 — KBC.6–7 gameplay follow-up

All 33 frozen-actor panels completed, with exact same-T4 control replay
and exact reproduction of the previously diagnostic KBC.7 games.
On the matched development panel, the wide and KBC.6 larger arms
outscored the original at 4M; joint trailed it at 8M. These are one
training seed per arm and not an orientation-only comparison.
[Completed gameplay evidence](../../../../evidence/kbc67-completed-gameplay.md).

### 2026-12-07 — KBC.8 continuation and matched independent attention

The original actor finished 47.85M unique examples and reached 52.68M
cumulative exposures across the pass boundary. Historical CE reached
0.31362, but the qualified paired development gain against its frozen
parent was unresolved. The 1.08M matched independent actor's CE fell
between the original and joint-D4 references at equal exposure; none
of the matched gameplay intervals resolved a gain. Preserve the
reference choice. [KBC.8 evidence](../../../../evidence/kbc8-attention-continuation.md).

### 2026-12-09 — KBC.11 native-view BC adaptation

One full eligible pass of native-only expert BC raised native greedy
score from 2,874 to 49,667 on the locked 256-game panel, while full-D4
score fell from 80,651 to 69,360. Both paired changes resolved on game
seeds; neither is replication over training seeds. Keep the native
candidate separate and retain the frozen KBC.8 full-D4 reference.
[KBC.11 evidence](../../../../evidence/kbc11-native-bc.md).

### 2026-12-21 - Frozen TPU19 expectimax screen

Depth three gained 26 points over 128 moves on crowded roots but varied across spawn streams. Keep greedy pending whole-game confirmation. [Search.23](../../../../evidence/rollout-review/search23.md).

### 2026-12-22 - Closed-loop Search27 on frozen MuonW

Conditional D1 lost 22/24 full games; D3 won 3/8. A single D2 intervention reconverged exactly in 23/24. A five-turn survival veto selected in development gained only 191 points on 24 fresh pairs (paired 95% interval -795 to +1444), with identical maximum tile in every pair. Keep greedy. [Full-game evidence and verification](../../../../evidence/rollout-review/search27.md).

### 2026-12-22 - Search30 reward critics on transferred boards

All four D2 critics reduced mean remaining score on 24 MuonW late-game positions, both with MuonW and against their own greedy actors. Signed and square-root critics lost less against their own actors, but their greedy baselines were much lower. All 312 terminal traces replayed. [Matched results and limitations](../../../../evidence/rollout-review/search30.md).

### 2026-12-22 - Search30 on each actor's own positions

Eight matched rewinds per TPU.22 actor: D2 mean remaining score changed by +9,652 raw, −35,621 signed, −42,717 square root and −37,272 three-quarter power. A single 32768 recovery drove the raw gain. No reliable benefit from higher remaining-return EV. Replayed 32 source games and 64 terminal branches. [Own-policy pilot](../../../../evidence/rollout-review/search30.md#own-actor-critic-and-source-games).

### 2026-12-23 - Search32 local TPU25 top-two rollout protocol

Launched `tpu25-local/search32.py` (SHA-256 `82603517ee1cd53a7d22071ef321fb6fe8b371248c673b6d33ae8e6eb4eb0d11`) on the [frozen TPU25 endpoint](../../../../evidence/attention-review/tpu-25-v1.md). Native greedy until a full board at 8192+ with multiple moves. Compare actor top two by simulated survival using common random draws independent of game draws. Switch only on at least 1/8 horizon advantage. Root-only 32×16 vs 8×64 per action; tree 8 first spawns × 2 second actions × 4 tails × 16, maximizing after averaging tails. Tree has twice the rollout budget. CUDA reversed-candidate fixture passed all three.

32 matched terminal games per arm from seed 32010000 for selection by mean score gain, then lock the single winner even if negative and compare against greedy on up to 512 new pairs from 32020000 in fixed blocks of 32. Deadline-limited partial confirmation is exploratory. RTX 4070 Laptop, software pacing and thermal watchdog. Outcomes pending.

### 2026-12-23 - Search32 thermal stop and bounded resume

Initial software pacing failed to prevent an 80°C sample during Deep. Watchdog stopped the worker; last logged valid peak 79°C excludes the triggering sample. Greedy and Wide independently replayed all 32 development pairs: Wide changed 25 of 10,416 decisions searched, 12 wins / 18 ties / 2 losses, mean −3,964 including a −213,632 loss. Trace digest `5d4cae8f24898237ad5327eea4b5cd04d8edf71837bb6867bd33185f45504f7a`. One Deep game saved. After cooldown, `cool32.py` resumed within the original deadline with four-turn search slices, 25% target duty (1/6 at 67°C), cooldown at 70°C and stop at 78°C. CPU fixture matched all three original action-value pairs exactly. Confirmation pending.

### 2026-12-23 - Search31 first-16384 depth pilot

Verified all 32 terminal continuations. TPU.22 raw D3 gained 17,650 on four starts but lost two pairs; no square-root depth beat greedy on average. D4 used 12.1M uncached leaves and lost five of eight pairs. [Matched scores and costs](../../../../evidence/rollout-review/search31.md).

### 2026-12-23 - Search32 overnight top-two results

Deep (8 × 64) led development by 18,044 points vs matched greedy. The deadline left 31 of 32 fresh pairs complete, descriptively +23,191 with 15 wins / 9 ties / 7 losses. No complete confirmation block. Replayed 191 terminal games; peak after cooldown 59°C. [Results, missing-seed bound and limitations](../../../../evidence/rollout-review/search32.md).

### 2026-12-23 - Search32 completed 512-pair confirmation

The preliminary Deep advantage did not replicate. Deep scored 340,930 vs greedy 342,652 (−1,722; paired 95% interval −10,471 to +6,974), reaching 32768 in 63 vs 73 games. All 1,024 games passed independent replay. Keep greedy. [Full panel and thermal results](../../../../evidence/rollout-review/search32.md#completed-confirmation--2026-12-23).

### 2026-12-23 - Search33 intervention audit

Replayed 2,000 one-action continuations. Of 1,000 Deep overrides, 258 still met the survival threshold with 128 fresh draws per choice. On reused seeds, permanently reverting to greedy at the first failed recheck gained 5,426 points on average vs greedy; confirmation on fresh games pending. [Isolated scores and retrospective fallback](../../../../evidence/rollout-review/search33.md).

### 2026-12-26 - Search42–44 survival heads and immediate death

Linear survival search lost 8,528 points per game on 512 fresh pairs. The scalar rule almost exclusively avoided immediately fatal spawns. A pure mechanics check gained 1,241 [+209,+2,290] for final TPU25 and 1,734 [+685,+2,938] for 2.58B over the same 2,048 fresh seeds. No resolved 32768 gain. [Methods, replay and caveats](../../../../evidence/rollout-review/search42-44.md).
