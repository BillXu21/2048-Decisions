# KBC.2 — gameplay evaluation of the Kaggle 1M pilot

The **8M-exposure actor** had the highest greedy mean among five candidates.
Its mean was **47,148**, +10,802 versus historical 5B at 8M and +9,653 versus
5B's gameplay-selected 6M origin. The T=1 comparison against that origin
was unresolved. This is development-panel evidence, not held-out confirmation.

## Protocol

- [KBC.1 pilot](kbc1-kaggle-bc.md) and [historical Packet 5B](scaled_attention_bc_2026-11-27.md).
  All ten checkpoint sources were digest-verified; the historical 6M actor
  also matched the sealed selected export exactly.
- Existing full-D4 afterstate evaluator, 256-lane shape, exactly 128 live
  game seeds `6110000–6110127`, complete games. All five re-evaluated 5B
  actors exactly reproduced archived per-seed scores, lengths, and max tiles.
  T=1 reused the existing sampled scan with identical seed panel and shape.
- Select the highest greedy mean across the five pilot checkpoints, earliest
  exposure on ties. Report pilot minus 5B paired score differences, 20,000
  whole-seed bootstrap draws, pointwise percentile 95% intervals. Intervals
  are not adjusted for multiple looks or selection and do not include
  training-seed or training-environment uncertainty.

## Greedy gameplay

Tile columns are counts **out of 128** reaching at least 2048 / 4096 / 8192.
No actor reached 16384. Length is in moves, mean / median.

| Exposures | Pilot mean / median score | 5B mean / median score | Pilot length | 5B length | Pilot tiles | 5B tiles | Paired mean [95% CI] | W/T/L |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 999,936 | 24,547 / 20,052 | 22,842 / 16,770 | 1,326 / 1,195.5 | 1,239 / 996 | 53 / 11 / 0 | 45 / 15 / 0 | +1,705 [−2,205, +5,698] | 68/0/60 |
| 1,999,872 | 27,697 / 21,922 | 24,333 / 18,312 | 1,469 / 1,251 | 1,312 / 1,088.5 | 58 / 14 / 1 | 54 / 12 / 0 | +3,364 [−1,087, +7,949] | 74/0/54 |
| 4,000,000 | 36,839 / 33,348 | 32,014 / 30,946 | 1,857 / 1,766 | 1,654 / 1,638.5 | 85 / 35 / 0 | 74 / 21 / 1 | +4,824 [−722, +10,156] | 77/0/51 |
| 5,999,872 | 42,414 / 36,602 | 37,495 / 33,116 | 2,085 / 1,908.5 | 1,886 / 1,716 | 86 / 46 / 4 | 86 / 35 / 1 | +4,919 [−1,220, +11,136] | 65/0/63 |
| 8,000,000 | 47,148 / 38,464 | 36,346 / 28,944 | 2,290 / 2,036 | 1,829 / 1,536.5 | 97 / 54 / 3 | 78 / 34 / 2 | +10,802 [+4,141, +17,632] | 81/0/47 |

Selected versus selected (pilot 8M, 5B 6M), greedy: **+9,653**
[+3,632, +15,787], paired median +8,168, 75/0/53. This is not an
equal-exposure comparison.

## T=1 sampled, gameplay-selected actors

| Checkpoint | Mean / median score | Mean / median length | ≥2048 | ≥4096 | ≥8192 |
|---|---:|---:|---:|---:|---:|
| Pilot 8M | 19,231 / 16,908 | 1,075 / 1,008.5 | 25.00% | 3.91% | 0% |
| 5B 6M origin | 18,596 / 16,544 | 1,051 / 989.5 | 22.66% | 3.13% | 0% |

Paired mean **+635** [−2,329, +3,623]; paired median +524; 66/0/62.
No resolved sampled-policy improvement or PPO readiness claim. Freeze
the 8M actor as an exploratory candidate; do not replace the historical
origin or start additional training on this result alone.

## Cost and provenance

- 1,536 complete games, 2,441,476 useful moves in 84.07 evaluation minutes
  (~484 useful moves/s, including first compilations); 84.71 min all-in,
  or 1.41 local GPU-hours. No Kaggle accelerator quota used.
- RTX 4070 Laptop GPU, CUDA JAX 0.11.1, `highest` precision, 1,800 MHz cap,
  peak 73 °C. Existing Windows clock owner confirmed default-clock
  restoration. No concurrent RL run was stopped or modified.
- Local run `jax_experiments/attention_pair_active/runs/overnight-20261202-145242/kbc2/`
  retains full per-seed rows and `result.json`. Selected portable actor
  `08000000-actor.npz`, SHA-256
  `a503106cd3a42ddcca5479fad3873bdce6523014ea3330c4120a895b2034dfde`.
  Downloadable under the private KBC.1 pilot outputs; no weights or raw
  trajectories are published in this repo.
