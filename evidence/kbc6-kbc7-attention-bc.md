# KBC.6–7 — attention continuation and architecture exploration

[KBC.6 v2](https://www.kaggle.com/code/billll/2048-kbc6-dual-attention/versions/2)
and [KBC.7 v1](https://www.kaggle.com/code/billll/2048-kbc7-exploratory-attention/versions/1)
both completed; both were observed running concurrently. Each used independent
Tesla T4s with FP32 Adam and master parameters. All four selected FP16 training
at physical batch 256. Outputs and portable checkpoints are available through
the two private Kaggle versions, not through this public repository.

## KBC.6: a stronger continuation, not an architectural ablation

The original 1,038,849-parameter attention actor resumed KBC.4 at 21,999,872
decisions with its original optimizer and sampler history; it reached
**36,998,656** unique cumulative decisions (+14,998,784 new decisions), shy of
40M. The fresh 3,180,481-parameter actor (224-wide, seven 32-dim heads, five
blocks) reached its throughput-set target of **5,002,240** unique decisions.
Both used the same disjoint one-pass stream at equal cumulative exposure.

| Actor | Historical CE / accuracy | Broader CE / accuracy | Median train-only decisions/s | Peak active allocation |
|---|---:|---:|---:|---:|
| Original 1M continuation | 0.34604 / 85.25% | 0.34584 / 85.43% | 456.6 | 3.33 GB |
| Fresh ~3M | 0.44701 / 80.52% | 0.44489 / 80.79% | 177.6 | 4.60 GB |

The original history went from CE 0.38047 at the KBC.4 boundary to 0.37218
near 26M, 0.35161 near 34M, and 0.34604 final. The larger actor recorded
0.51929, 0.49441 and 0.45874 at the 1M, 2M and 4M milestones, respectively.
The original exported 26M, 30M, 34M and final; the larger arm exported 1M,
2M, 4M and final. Neither arm reduced LR on plateau; the continuation used
`3e-5` throughout and the scratch arm reached it after its scheduled cosine.

The local archive did not exactly reproduce on T4: 78/128 attention scores
and 54/128 CNN scores matched per seed. Both arms passed the required exact
same-T4 replay gate before training. On the locked fresh 256-game panel
(`1862406000–1862406255`), frozen greedy means were 48,291 (KBC.1 attention),
62,643 (KBC.4 attention), 41,282 (KBC.4 CNN), and 51,684 (selected PPO CNN,
evaluation only). Final scores:

| Actor | Greedy | T=.25 | T=1 |
|---|---:|---:|---:|
| Original 1M continuation | **73,965** | 67,891 | 38,440 |
| Fresh ~3M | 47,210 | 45,372 | Not run |

The continuation gained **+11,322** greedy points per game over its own
frozen KBC.4 origin, paired on the same seeds (95% pointwise percentile
bootstrap interval +4,673 to +18,119; 10,000 paired resamples, seed 204807;
153 wins, 102 losses, one tie). This is evidence for the trained endpoint,
not for architecture superiority or across-training-seed reproducibility.

## KBC.7: both models trained; gameplay calibration did not finish

The joint model uses five 128-wide blocks and two 64-wide heads. Each
candidate's eight oriented afterstates form one 128-token sequence with
shared 16-position embeddings, no orientation IDs, fused QKV, and unrestricted
cross-orientation attention. D4 permutes the orientation groups; pooling over
those groups restores invariance before the spatial scorer. The wide model
uses four 256-wide blocks and four 64-wide heads, retaining independent
16-token orientation scores and the existing mean across eight scores.
Both use FF expansion 4. For board batch `B`, fused QKV logical shapes are
`[4B,128,3,2,64]` and `[32B,16,3,4,64]`, respectively. These dimensions
are a TPU tiling hypothesis, not a TPU benchmark result.

| Arm | Parameters | Unique decisions | FP32 / FP16 preflight decisions/s | Median train-only decisions/s | Peak active allocation | Final historical / broader CE |
|---|---:|---:|---:|---:|---:|---:|
| Joint D4 | 1,080,193 | 12,660,992 | 330.7 / 397.6 | 451.8 | 2.34 GB | 0.44856 / 0.44795 |
| Wide independent D4 | 3,336,577 | 5,513,472 | 154.5 / 185.1 | 196.0 | 4.27 GB | 0.44264 / 0.44487 |

The arms passed T4 legality, FP32/FP16 symmetry, finite-gradient, and exact
next-update recovery checks. Exact ties retain index-based greedy behavior.
They used the original KBC.1 source order, the same held-outs as KBC.6, and
never repeated an example. Both ran about 8.15 hours from production start,
reached `3e-5` after the cosine schedule, and had zero plateau reductions.

| Nominal exposure | Original 1M | KBC.6 ~3M | KBC.7 joint | KBC.7 wide |
|---|---:|---:|---:|---:|
| 1M | 0.54406 | 0.51929 | 0.57808 | 0.52414 |
| 2M | 0.51953 | 0.49441 | 0.55373 | 0.49595 |
| 4M | 0.48554 | 0.45874 | 0.51814 | 0.46116 |
| 6M | 0.46471 | — | 0.49926 | — |
| 8M | 0.44771 | — | 0.48004 | — |
| 12M | 0.42192 | — | 0.45294 | — |

Values are historical CE at aligned counters. The 12M original 1M is the
KBC.4 continuation, not a scratch run held at the same LR schedule. The
joint model trailed the reference at matched exposure. At 4M the two larger
models were close on CE; this is not a demonstrated improvement.

On the established 128-game development panel (`6110000–6110127`), the
joint arm scored 21,588 at 1M, 30,928 at 4M, 38,021 at 8M, and 44,394
final; the wide arm scored 46,614 final. **Treat these as diagnostic
only:** the KBC.7 control hit its 25-minute deadline before satisfying the
same-T4 replay gate, so no qualified match to archived KBC.1 scores was
established. The two final scores are at different exposures. There were
no complete sampled panels in KBC.7. Do not rank architectures on these games.

## Artifacts and resource limits

- KBC.6 `kbc6/` is about 186 MB and KBC.7 `kbc7/` about 208 MB, far under
  15 GB. Each retains the final and one recent recovery state per arm, the
  requested milestone actors reached in the session, checkpoint SHA-256
  sidecars, full metric/LR histories, and per-seed gameplay for completed panels.
- A local CPU audit verified **31** checkpoint files (14 from KBC.6, 17
  from KBC.7), reloaded all actors and all eight recovery states, and checked
  actor/state tensor equality, stream digests, Adam counters, exposure counts,
  plateau replay and completed gameplay panels. The Kaggle preflights additionally
  verified exact next-update recovery on T4.
- KBC.7 was capped at ten hours; its notebook conversion logs start around
  9 h 40 min elapsed. The account's December 5 reset was observed afterward
  (30.00 GPU hours available); cross-reset per-run billing cannot be inferred
  from the refreshed balance.
- No TPU benchmark, new PPO training, or additional GPU run was performed.
