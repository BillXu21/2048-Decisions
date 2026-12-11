# TPU.17 — Fixed reward, GAE and optimizer experiment

This packet replaces the proposed adaptive long-training launch, not the historical evidence in [the ownership repair](tpu-17-ownership.md). One training seed is a screen, not a definitive comparison; a long continuation is outside scope.

## Design

- Common actor: the continued TPU.16 BC checkpoint. Physical reference gates precede the new learner on v5e-8 and use the proven sequential TPU.16 launcher. The supervisor imports no JAX and forces CPU selection in its own process. It waits and reaps between physical reference workers and experiment prepare, replay, and continuation. Replay checks each configuration's exact mixed-state digest from a disposable nonzero optimizer state. Measured runs rewind to their separately sealed fresh origins.
- Fit raw, signed multi-tile, bounded terminal multi-tile, and diagnostic-only log-quadratic critics to matched complete-game rows, with game-disjoint holdout. A/B/F/G/H/I/J share the exact raw fitted critic bytes, and all other treatments also start with fresh optimizer state. Train native FP32 (8 chips, global batch 256, horizon 128, one epoch, gamma 1, temperature `.5`, ratio `[.85,1.15]`, `.02` KL-prefix and `.5` actor/critic clips).
- A/B/C/D/E retain the previous reward definitions and GAE choices. A is the shared raw/.98 Adam baseline for F (distinct higher actor Adam LR), G (actor Muon), H (critic Muon), I (both), and J (critic AdamW). Adam critic LR `3e-4`; J subtracts `3e-4 × .01 × weight` on rank-two weights and HWIO kernels after the Adam transform, with no bias decay. Calibration uses multiple seeds and the `4/8/12/20/30/50e-6` actor grid. F is skipped if a higher safe rate is not available.
- All admitted arms have the same 50M nominal comparison budget. Healthy A/H/I/J extend at common 75M/100M boundaries if projected learner and evaluation cost fit. No ranking feeds training decisions. The target is 4–5 hours, with a 6-hour hard cap and no open-ended extension. Common development and disjoint locked endpoints are native greedy and sampled; locked factorial comparisons use the matched 50M boundaries, not whichever endpoint trained longest. Full-D4 is deferred.

## Muon choices

[Packet 6B](packets.md) used eight attention/FFN matrices for a two-block actor and Adam on the remainder. Here the same named groups cover **12 matrices** in the actual three-block actor. The critic routes five HWIO convolution kernels and two hidden dense matrices. HWIO uses reduction axes `(H,W,I)` and output axis `O`, i.e. `(H×W×I,O)` with restoration to the original shape; the five convolution matrices are `(162,64)` and four `(576,64)`. Biases, normalization, embeddings/stem, and output heads are routed to Adam. No optimizer partition is inferred from rank alone.

The pinned Optax transform uses global norm clipping once, after full gradient reduction and before partitioning; five Frobenius-preconditioned Newton–Schulz iterations, FP32 momentum with `.95` coefficient, no Nesterov, and shape scaling `0.2*sqrt(max(rows,columns))` as in [Liu et al.](https://arxiv.org/abs/2502.16982). [Jordan's Muon notes](https://kellerjordan.github.io/posts/muon/) motivate reserving Muon for hidden matrices and flattening convolution kernels. FP32 Newton–Schulz is the screening choice, not a claim of peak throughput. Both Muon and its Adam-routed leaves use zero decay. Primary Muon rate changes apply to Muon leaves only.

G matches actual actor displacement to Adam under independent held-out KL and ratio guards. H measures critic displacement, prediction RMS change, and regression progress on fixed boards with independent complete returns. I takes the exact admitted G actor and H critic rates and must pass the joint safety gate without tuning either. The mixed checkpoint schema includes the full transform pytrees (including partitioned momentum and counters), parameters, RNG, environment and sampler; restore constructs the same optimizer structure and replay compares every state leaf. Learner timing by arm supports actual TPU overhead comparisons, not estimates from CPU.

## Qualification

The focused WSL routing check passed on the actual actor schema and critic topology: all 12 actor and seven critic groups produced finite FP32 updates with original leaf shapes. Doubling only the Muon rate exactly doubled routed deltas without changing Adam-routed deltas; both partition counters advanced. The schedule test verified exactly 700M planned transitions with all arms admitted. This is component evidence, not a launch gate by itself.

The exact v4 notebook subsequently completed in **2,105.58 s** under an exclusive process lock acquired before JAX imports. The verifier checked all ten common fresh origins, all ten exact nonzero-optimizer replays, actual A–J chunks, mixed G/H/I schema recovery, matched I rates, distinct F rate, and **190 rehashed artifacts**. Replay counts were **188 actor Muon**, **193 critic Muon**, **183 dual Muon**, and **198** for each Adam-family configuration. The verifier checks every leaf of the actual template, not a common leaf count. E trained to its reduced primary boundary, then was quarantined on an injected fault without stopping F–J. The fixture published asynchronously before an interrupted copy triggered synchronous fallback. A and H ran real continuation chunks; the measured local time guard stopped optional I/J extensions, finalized their primary states, and exported a smoke-only paired greedy/sampled endpoint. Total: **12 chunks / 12,288 transitions**. The original verifier expected all optional mini-extensions; the final verifier instead checked that the actual optional-phase budget exit protected all ten required primary paths and at least one mixed continuation, with no change to the sealed packet.

Earlier local trials found that tiny-probability actions made the absolute ratio extrema reject unchanged Adam despite low KL and excursion mass, and that mixed state has fewer leaves than Adam. The final check logs extrema, uses an old-policy-mass out-of-band ceiling `.05` alongside held-out KL `.001` and the unchanged applied KL prefix `.02`, and compares all schema leaves exactly. A subsequent trial caught a missing AdamW check import; the final packet runs that check and treats failure as specific to J.

## Submitted packet

One private `TpuV5E8` run, **21,600 s** outer timeout and internal cap, was accepted as [Kaggle notebook version 2](https://www.kaggle.com/code/billll/2048-tpu17-adaptive-native-ppo?scriptVersionId=2), initially **queued** with **13.11 TPU hours** available before launch. The 3,355-byte notebook attaches [private dataset version 3](https://www.kaggle.com/datasets/billll/2048-tpu17-sealed-v5-source/versions/3); its downloaded opaque payload matched the sealed ZIP before submission. No automatic resubmission.

| Artifact | SHA-256 |
|---|---|
| Source ZIP / private dataset payload | `23b38e4c62191a77cafec4871f6b019a91407e53b8bc559a76c1793324885470` |
| Compact production notebook | `e3c85ef64862af8b9579e076c9333a58e89a0a66d9f8ee49ab0a867194cb4ca0` |
| Pinned Kaggle metadata | `f4527823ea9eed5ea9023c10140ff52a65736aef7ca589e25b87d2d8758df2b3` |

Local qualification: `jax_experiments/tpu_qualification/tpu17-fixed-smoke-v4/verified-summary.json`. Submission receipt: `jax_experiments/tpu_qualification/tpu17-fixed-upload-v4/kaggle-attempt-1/submit-receipt.log`. Physical admission, throughput, and scientific results are pending.
