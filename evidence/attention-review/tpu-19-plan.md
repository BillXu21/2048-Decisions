# TPU.19 — staged continuation plan, 2026-12-16

Supersedes the proposed extended learning comparison in the
[TPU.18 conditioning review](tpu-18-conditioning.md) for this allocation.
This is a **preflight plan**, not a physical result. One private v5e-8
notebook, original native FP32 attention PPO. No new architectures or
reward treatments. Quota preflight returned 13.25 TPU hours remaining;
the per-run six-hour limit is the operative constraint.

## Brief selection at startup

| B | L/chip | Rows per rollout | Minibatches | MuonW kernel shrink/update |
|---:|---:|---:|---:|---:|
| 1024 | 16 | 16,384 | 16 | .000011999946 |
| 1024 | 32 | 32,768 | 32 | .000011999946 |
| 2048 | 64 | 65,536 | 32 | .000023999748 |

One warm-up and three timed consecutive disposable chunks per treatment
per shape. Compare inclusive throughput by harmonic mean over both arms
on shared healthy geometries; prefer B2048/L64 within 5% of the fastest.
If healthy sets are disjoint, retain separately qualified geometries and
report the confound. No extended comparison or LR sweep. Require physical
stack and ownership, allocator/compiler headroom, independent GAE, legal
actions, finite states, counters, full screen updates, prefix stop checks
and fixed-policy KL/ratio checks. A newly acquired training owner must
reproduce the selected checkpoint's next chunk exactly before training.

Use 2× TPU.18 rates for actor and critic including fallback paths, no
further increase for B2048. Prior 2× hardware evidence was only a brief
Adam probe. For MuonW apply `1−(1−3e−6)^(B/256)` to old kernels after
gradient LR routing; preserve decay-only exposure per transition assuming
the full one-epoch schedule. No decay on actor, positions, norms or biases.

## Continuation and deadline

From the two [V1](tpu-18-v1.md) 100,003,840 checkpoints retain the trained
actors, critics, all optimizer buffers, 390,640 updates, RNGs and original
four lanes per chip; append seeded lanes. Discard benchmark updates.
Alternate 25M blocks, 40 per healthy arm. Whole-rollout endpoint:
1,100,017,664 each. Verify full-state and actor exports every block.
Monitor gameplay in both modes, complete-return calibration, centered
logits, activation and parameter scales, feature concentration, sensitivity,
clipping and movement. Evaluate after +25M and each +100M with extra
locked panels at +500M and +1B. Isolate failed candidates; on deadline
preserve balanced partial progress. Validate ledgers and receipts, reap
the owner and publish a rehashed standalone manifest. External recovery
is still required. At 118k rows/s the steady training portion alone is
~4.71 h. Completion is conditional on physical throughput and overhead.

Local input SHA-256 `5953d00378c902563cd0837f9a8170d7637376ab1070ba49bb01104add52480e`.
Verified both source states from the extracted packet, all six shape
traces, retained optimizer leaves and live lanes, kernel-only shrinkage
under zero gradients, selection, partial publication and tamper rejection.

**Runtime follow-up:** On Windows CPU, a disposable MuonW B1024/L16
chunk advanced 100,003,840 → 100,020,224 transitions and both update
counters 390,640 → 390,656. All 16 updates were valid, no prefix stop.
Maximum prefix KL .00006242; fixed-panel KL .00006578, excursion mass
.00000590, ratio range .9267–1.2096. Jacobian RMS 16.86. The exported
actor and full state passed round-trip checks. Reloading the checkpoint
reproduced every next-chunk leaf digest in the same CPU process. This
does not replace the mandatory fresh-owner physical replay.
