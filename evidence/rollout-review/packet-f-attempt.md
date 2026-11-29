# Packet F: verified terminal queue timing, pilot not reached

**Disposition, 2026-11-29:** Incomplete. The single guarded attempt `overnight-20261129-212806` stopped at the parity-stage cleanup reserve while replaying incomplete IDs in the recovery fixture. Exact evaluator replay and the six warm timing legs completed. There were **zero fresh source games and zero scientific roots queried**. This is neither a zero-label result nor evidence for or against rollout-based policy improvement.

## What ran

- Windows/Ubuntu WSL2, RTX 4070 Laptop, driver 592.00 and JAX 0.11.1. The guard verified the existing 1,800 MHz loaded ceiling. It recorded 1,626 samples (73 °C and 417 MiB peak reported by telemetry). Worker exit 1, owned shutdown confirmed; clock restore and post-restore query both returned 0. All-in elapsed **1,449.9 s (24 min 10 s)**, below the 25-minute parity envelope and the two-hour packet limit. No retry.
- Source was the selected 396k 5B BC actor (`10223ac64d280b766cc7b86eb8aedd12eb1af63669c8f9302cb3d6956cf8d14b`), explicit TF32, full D4, lowest legal UDLR index on ties. The 128-lane engine uses 16-tick blocks, forces only tick zero, takes the greedy action thereafter, and publishes only true terminals. Job-owned keys use the ordinary evaluator's split-3 carry/spawn convention; scientific roles and pairing were defined but not run.
- The ordinary evaluator matched the 128 historical development rows, and the traced evaluator and forced-greedy no-op each matched every score, length and maximum tile. All 128 carried-key tail replays matched the corresponding source outcomes after lane reversal. The first-move oracle (including positive merge rewards) and 4,096-draw masked spawn marginal check ran before timing; their details were only scheduled to publish after recovery, so no GPU marginal counts are reported. The CPU fixture independently covered first-action/merge, invalid actions, terminal masking, reordered queues and restart from sealed rows.
- During the GPU recovery fixture, 97/144 terminal rows survived in four valid atomic journal chunks (25 before the injected interruption). The worker hit its reserve during the resumed queue. No final comparison against all 144 uninterrupted reference rows, full parity seal, or pilot authorization was produced.

## Work and throughput measured

Three alternating fixed-slot/refill comparisons used the same 272 immutable jobs drawn from 44 historical development tail boards (a cost fixture, not a random root panel). Each timing row was published only after exact per-ID outcome equality, including terminal board, return, length and saved prefixes/snapshots, with the first fixed-slot run. The top-level benchmark did not seal because it depended on completing recovery; the six timing rows were retained and their arithmetic recomputed.

| Warm queue | Wall s, median (range) | Live moves/s | Dispatched moves/s | Useful lane-ticks | Mean amortized s/terminal job |
|---|---:|---:|---:|---:|---:|
| Fixed microbatches, no refill | 216.73 (216.54–217.75) | 1,113 | 6,076 | 18.3% | 0.797 |
| Block-boundary refill | 91.00 (90.94–91.03) | 2,651 | 6,009 | 44.1% | 0.335 |

Both methods completed **241,215 live moves per leg**; they dispatched **1,316,864** and **546,816** lane-ticks respectively. Refill gave **2.38×** higher live throughput (**9.54M live moves/warmed hour**) with almost unchanged dispatched throughput. Padding and the longest surviving lanes dominated this queue; synchronous result transfers/checks were about 0.6–1.2 s/leg. This does not establish throughput on fresh roots, short adaptive batches, other actors or other shapes. The cold forced-greedy replay took 123.35 s for 235,515 live moves, including the first compile.

## What the attempt cannot answer

Pilot cost per root, phase-dependent variance, split-stream ranking reproducibility, confirmation-supported labels/hour, matched-cost selection effectiveness and fixed-versus-adaptive scientific allocation efficiency were **not measured**. No unbiased query gain, useful-effect threshold, or 100–500-label collection budget can be inferred.

**Planning sensitivity, not a collection estimate:** Applying the measured warmed refill rate to the handoff's *assumed* 40,000 live moves/root gives 15.1 s/root, excluding cold work, source games, root selection, scheduling and audits. At hypothetical 5% / 10% / 20% support, 100 labels would take about 8.4 / 4.2 / 2.1 GPU-hours at that rate; 500 would take about 41.9 / 21.0 / 10.5 h. The actual costs could be higher or lower, and zero support remains possible. Even at this warm rate, 100 labels in 10 h would require at least 4.2% support before overhead.

**Recommendation:** Revise Packet F before considering Packet O. Finish and seal recovery before the timing repetitions; use a short, prespecified terminal recovery fixture and price optional repeats against the remaining parity-stage wall time. The six warm legs alone consumed 924 s, and ordinary, trace and forced-greedy full replays took another 371.5 s. Reuse the evidence from the exact warm timing legs for planning, not as a substitute for recovery. Once parity is complete, prioritize the first complete 16-root block with disjoint confirmation, keeping the full horizons and guard. Do not switch to a value model or change the deployment policy on this evidence. A revised GPU attempt needs separate authorization; no Packet O or distillation was launched.

## Reproduction boundary

Raw artifacts remain local under `jax_experiments/attention_pair_active/runs/overnight-20261129-212806/rollout-f/`: `manifest.json`, `reference-check.json`, `forced-check.json`, `tail-check.json`, `benchmark-plan.json`, `queue-timing-1.json`–`queue-timing-6.json`, and `recovery/`. The registered release hashes matched the executable source on disk at readout; the run manifest SHA-256 is `683dce0042cf9bb667281bcefec6804f020095f03f4884e0bc361897858f853f`. The workspace was not a Git repository. These are locally executed checks and recomputed timings, not an independent repeat. No training, value fitting or final seed use.
