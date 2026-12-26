# Critic40–41 — detached and joint survival and milestone heads

Local CUDA/CPU, final TPU.25 actor frozen throughout. No actor reward changes. The seven linear outputs add 1,351 trainable parameters; fixed standardization can be folded into the weights. Keep these as diagnostics. [Fresh gameplay](search42-44.md) found that better survival prediction did not make this a safe action selector.

## Critic40: What is already in the critic?

`tpu25-local/features40.py` cached the 192 normalized pre-output features for [Critic35](critic35.md)'s 4,743,812 original greedy moves from 384 games and separate held and search boards. CUDA values matched the previous held score and exact first-spawn candidate panels within 0.141 points. No gradients to PPO. `heads40.py` trained sigmoid readouts from the raw scalar prediction, the 192 features, or the features via a 64-unit GELU hidden layer (12,807 parameters). Four shuffled passes, B8192, AdamW decay .001, respective learning rates .04/.006/.001, one-fifth rate on final pass. Torch seeds 40001/40002. Inputs standardized on training rows with SD floor .05. Checked exact next update after model/optimizer/RNG restore and independent NumPy/SciPy predictions for all exports.

Labels: alive **after** H moves iff remaining length > H; eventual maximum tile at least K, excluding boards already at K. Terminal maxima included new merges. No 65536 positives, so omitted that head. Only 46 training games reached 32768. Held-out evaluation used [Critic36](critic36.md#repeated-terminal-returns)'s 1,024 positions from 128 disjoint games × 32 independent continuations, restoring original stratum weights. Brier score is mean squared forecast error against individual binary outcomes, lower better. Pointwise 95% intervals resample source games 5,000 times (40004). No model selection on gameplay seeds.

| Target | Scalar | Linear | 64 hidden | Scalar minus linear [95%] |
|---|---:|---:|---:|---:|
| Survive 16 | .001854 | .001564 | .001522 | .000290 [−.000049,.000849] |
| Survive 64 | .005291 | .004468 | .004463 | .000823 [−.000074,.002027] |
| Survive 256 | .016301 | .012994 | .013374 | .003307 [.001877,.004974] |
| Survive 1024 | .055941 | .047272 | .047188 | .008669 [.006169,.011549] |
| 8192 | .031829 | .031142 | .031103 | .000687 [.000232,.001241] |
| 16384 | .162810 | .159382 | .159836 | .003428 [.001008,.006944] |
| 32768 | .136398 | .134825 | .134642 | .001573 [.000734,.002543] |

Linear 64-step survival Brier on [Critic39](critic39.md)'s selected 1,000 hard pairs (16 futures per candidate, enumerating first spawn for predictions): .21568 vs scalar .34056. But MSE for the **difference** between actions was .06665 vs .06648; improvement −.00017 [−.00688,+.00663], 10,000 source-game resamples, seed 42003. Difference labels remain noisy. The boards were selected by a previous search algorithm.

## Critic41: Does joint training interfere?

`joint41.py` reloaded the TPU.25 critic and all 59 MuonW optimizer leaves at update 1,788,848. Fixed 512-lane mixed-start tape sampled at T=.5. 16 × 128 turns, 1,048,576 training rows, 137 episode ends. Eight additional chunks for delayed survival labels only; never carry labels across terminations. Milestones use actual hits, zero on death before a hit, otherwise the frozen Critic40 prediction at the chunk boundary. Score uses the same frozen GAE(.98) targets in both arms. This isolates critic updates on a fixed tape; it does not measure long-run feedback into a changing actor.

Identical 512 B2048 updates, shuffle seed 41001. Both start from Critic40 linear heads, Adam 3e−4 for head weights. Auxiliary masked binary cross-entropy sends zero or .01 times its gradient into the shared representation. Original score objective and MuonW routing unchanged. Checked the first detached update against a standalone score update, GAE recurrence, survival across boundaries, terminal hit/miss/reset fixtures, counters, eight restores and exact next updates. CUDA logged a failed 2 GiB allocation request during setup; execution recovered and all checks completed. Peak 75°C. Fixed tape SHA-256 `bc12071a4011efedce10e3cb25fe00dfc00e481f75b2be09c525400a7f7a6888`.

| Held-out quantity | Detached | Joint | Joint minus detached [95%] |
|---|---:|---:|---:|
| Score EV vs 32-draw means | .90480 | .90528 | — |
| Score MAE vs 32-draw means | 31,907 | 31,866 | −41 [−176,+83] |
| 256 survival Brier | .013935 | .013653 | −.000282 [−.000802,+.000246] |
| 1024 survival Brier | .051913 | .057667 | +.005754 [.003526,.008056] |
| 16384 Brier | .159385 | .161250 | +.001865 [.000764,.003075] |

`evaluate41.py`: paired source-game resamples (5,000; 41003). No resolved score degradation in this short test. Joint training hurt two auxiliary forecasts; other auxiliary intervals included zero. Greedy evaluation differs from the sampled training policy. One initialization, one auxiliary weight, many comparisons. No TPU cost or convergence claim.
