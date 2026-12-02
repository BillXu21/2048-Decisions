# Qualify a private Kaggle path for larger attention BC

Unverified draft for `BillXu21/2048-Decisions`; does not change the active
afterstate/full-D4 decision or select a production actor.

- Retain full-D4 candidate-afterstate hard-action BC and the existing 5B actor
  formats. Treat Kaggle as an additional compute environment, not a new learner.
- Pin the exact Yeth revision, preserve the filtered upstream splits, and keep
  expert-start RL reservations out of BC train and validation. Preserve the 5B
  validation panel for comparisons; broader metrics use other whole games.
- Gate a one-pass, up-to-8M-unique 1M pilot on qualification of the actual
  attached dataset, accelerator/runtime, FP32 model/loss parity, D4 mapping,
  batch throughput, and exact next-update replay after restoring.
- Compare checkpoint curves descriptively against 5B's four passes over 2M.
  Report material differences; do not select a replacement policy based on CE
  or claim that changing data coverage alone caused any measured difference.
- Review the completed pilot for a Results append to
  [the existing architecture owner](../notes/implemented/architecture/2026-11-18-afterstate-imitation-and-symmetry.md).
  The [KBC.1 handoff](../../evidence/kbc1-kaggle-bc.md) records verified
  checkpoint readback and a −0.007513 endpoint CE difference on common data,
  with no gameplay or deployment claim.
