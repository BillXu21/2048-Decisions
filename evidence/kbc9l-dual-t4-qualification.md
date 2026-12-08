# KBC.9L — measured dual-T4 qualification

[Private Kaggle v1](https://www.kaggle.com/code/billll/2048-kbc9l-dual-t4-qualification/versions/1)
completed the qualification-only run in about 100 minutes. It used two
15,360 MiB T4s on PCIe (`PHB`), JAX/JAXLIB 0.11.1, and the sealed Yeth v1
sample from KBC.3. No production training ran. A local audit matched
the notebook source pins, verified 36 actor/state files by SHA-256, and
compared all saved uninterrupted/replayed tensor bytes.

## Original KBC.3 failure reproduced on T4

This resolves the coordinate left unverified in the
[local report](kbc9l-local-bc-qualification.md). The **unchanged** KBC.3
global-256 step reproduced the archived `2.0109938e-4` parameter gap
and `1.3345e-6` reduced-gradient relative L2. Both local gradients
matched their isolated shard references exactly. The offending coordinate
was the shared scalar output bias, where direct and reduced gradients were
`−9.430e-9` and `+2.270e-9`. Clipping was inactive (global norm ≈0.210).
Bias-corrected Adam yielded denominators `1.943e-8` and `1.227e-8`,
and updates `+1.45596e-4` and `−5.55031e-5`. That scalar bias's true
legal-softmax CE derivative is zero. A branch starting from four real
prior Adam updates had a smaller raw parameter gap (`4.66e-6`).

The candidate that zeros only that analytical-null derivative kept all
original gates (`1.5e-4` parameters, `2e-4` Adam, `0.003` CE).
At global 256, all three FP32 architectures passed both the repeated
comparison and exact fresh-process recovery. Maximum parameter gaps over
the recovery fixture were `1.18e-5` (original), `4.95e-6` (matched two
heads), and `7.03e-6` (single head). All three FP16 fixtures recovered
bitwise on the same layout and passed overflow rollback/retry, **but
failed the numerical comparison** (`1.22e-3`–`1.30e-3` max). The first
outlier on T4 was a stem weight in each FP16 arm, not the shared bias.

## Same-session scaling

All 72 scaling cells and 36 independent cells produced timing. Three
12-update windows per scaling mode measured resident and end-to-end
throughput, excluding compilation and first dispatch; rates below are
mmap-to-update decisions/s. FP32 passed 33/36 numerical controls.
FP16 passed the 18 single-device controls but failed all 15 distributed
controls that had a feasible direct reference. At two × 512 local
(global 1,024), the distributed path was timed in all six cases, but
every direct single-GPU global-1,024 reference OOMed, so those cells are
unqualified, not numerical failures or proven maximum capacity.

| FP32 architecture | Strong: global 256, 1 → 2 GPUs | Weak: local 128, 1 → 2 GPUs | Fastest dual measured cell with numerical pass | Best independent aggregate |
|---|---:|---:|---:|---:|
| Original | 374 → 772 (**2.06×**) | 397 → 772 (**1.94×**) | 807 (64/GPU; global 128) | 851 (32 per job) |
| Matched two heads | 356 → 724 (**2.03×**) | 379 → 724 (**1.91×**) | 776 (32/GPU; global 64) | 783 (32 per job) |
| Single head | 380 → 756 (**1.99×**) | 415 → 756 (**1.82×**) | 809 (32/GPU; global 64) | 845 (32 per job) |

Rates slightly above 2× in short fixed-global windows are not evidence
of general superlinear scaling. Weak and independent runs do not preserve
the same global-batch learning recipe. FP16 timed up to 922/s distributed
and 918/s across independent jobs; neither result waives the FP16
collective numerical gate.

**Disposition:** FP32 at **global 256 (128 per T4)** is the configuration
with both applicable T4 gates for all three architectures. Faster FP32
shapes change optimizer steps per exposure and still need exact recovery
at their selected shape before any campaign. Do not adopt distributed
FP16 or infer a gameplay/architecture ranking from these results.
