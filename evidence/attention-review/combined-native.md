# Combined TPU.19 and TPU.20 — preflight, 2026-12-16

Private `billll/2048-native-combined-training`. At preflight, Kaggle
reported TPU.19 V1 queued and 13.25 TPU hours remaining. Dry run:
`kaggle kernels push -p combined-sealed/notebook --accelerator TpuV5E8 -t 32400`.
Notebook SHA-256 `c79ee80043b6cde82e9ef6d14adcec614703824639601635442c4a862999664e`.
Both original private version-1 dataset pins are checked before extraction.

## Submission receipt — 2026-12-16

After manual cancellation by the operator, Kaggle returned
`CANCEL_ACKNOWLEDGED` (“Canceled by request.”) for
`billll/2048-tpu19-native-continuation/1`. Quota still showed 13.25 TPU
hours remaining. Both local seal hashes matched. One execution of the
command above returned “Kernel version 1 successfully pushed.”
[Combined V1](https://www.kaggle.com/code/billll/2048-native-combined-training/versions/1)
returned `QUEUED`. Remote metadata confirmed private notebook 152668173,
TPU v5e-8 and both source datasets. No retry. Physical admission,
training and output recovery are unverified at submission.

## Execution plan

The nine-hour ceiling leaves 30 minutes outside an 8.5-hour internal
budget. From notebook start: aim for 15 minutes setup and physical
screen, then approximately five hours for [continuations](tpu-19-plan.md)
and three for [rewards](tpu-20-preflight.md). Stop the last TPU owner
by 8:14 and reserve the remainder for verification and shutdown.
Screen overruns reduce continuation time. All clocks include phase
overhead; balance arms by synchronized chunk seconds excluding that overhead.

Keep the six-cell physical screen, 5% preference, optimizer migration,
matched decay, diagnostics, 25M checkpoints and milestone panels. Replace
the billion-row stop with alternating 300-second clock targets, shortened
near shutdown. Reap the owner, verify both endpoints, hash and make A
read-only before B. Log its independent recovery pin and recheck after B.
If A is incomplete, preserve it and skip B. Reward admission starts on
the common selected geometry (2048/64 if split), with 1024/32 fallback.
Retain matched fits, disposable admission, fresh-owner exact replay,
900-second and 100,007,936-row comparisons and independent locked endpoints.
No row cap. Use measured audit and panel costs to shorten final rounds.

Local evidence: executed the sealed notebook extraction against downloaded
inputs, checked CPU-only supervisor imports, traced all 18 arm/shape paths
and checked historical versus fresh update counts. Simulated five-hour
continuation clocks reached 8385.30 and 8385.52 seconds at unequal rates
and passed the prior row cap. A simulated B admission failure left the
synthetic A seal verifiable. These are control-flow tests, not TPU results.
