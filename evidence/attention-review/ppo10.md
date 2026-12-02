# Packet PPO.10 — Historical CNN replay and 1M attention PPO

**Result:** Both new arms had small, unresolved greedy dips at 65,536 transitions. The CNN then improved, while the larger attention actor lost greedy strength through 1M despite improving under sampling. At 1M, compared with their own BC origins, the CNN gained **36.6% greedy / 47.5% sampled**, and attention changed **−16.4% greedy / +13.9% sampled**. Attention's loss persisted under the historical highest-precision update and at four times the former 396k pilot budget. This narrows the explanation, but does not isolate architecture from BC data or starting-policy geometry.

## Protocol and reproduction audit

- **CNN (4,826,049 parameters):** V3 e8 selected BC actor, not the trained PPO selection. The archived zero-update state matched the selected actor, independent warmed critic, fresh Adam moments, and initial environment. Replay supplied missing early actor checkpoints through **500,000**; the compatible historical checkpoint at exactly **1,000,000** was reused. The 500k replay and archived 1M checkpoint are not claimed to be one continuous new trajectory.
- **Attention (1,038,849 parameters):** Packet 5B large, selected at 5,999,872 BC decisions. Same historical training seeds and arithmetic as the CNN, with its own critic. Warm labels were next `min(50, remaining)` merge rewards `/12800`, from 64 complete frozen T=1 games, split 56/8 by game; eight Adam epochs (`3e−4`, global clip 1), best validation MSE, then reset optimizer moments. Attention selected epoch 8 (58,303 fit and 7,119 validation decisions): MSE **.001313**, EV **.453**. Archived CNN warm MSE **.001072**, EV **.290**, over its own games, not the same target distribution.
- **Common learner:** Used historical `core.py` actor–critic update unchanged for CNN and rebound only the scorer for attention. The actors score all legal afterstates, average **logits** over all eight D4 orientations, then mask with `−1e9`. Historical CNN and attention D4 action maps match exactly. Independent **818,625-parameter** historical critic uses the pre-action board and four detached absolute scores `/100` plus four legal flags, inverse-permuted into each view; it receives the **pre-update** logits. It does not use normalized log probabilities as value features.
- **Arithmetic:** 32 ordinary environments × 128 steps, reset only after true terminal; raw merge rewards `/128`; γ=1, λ=.98, live boundary bootstrap, terminal reset masked, one advantage normalization per chunk, critic target `(A+V)/100`. Three fresh host permutations, minibatches of 256, ratio clip `.85–1.15`, half MSE for the critic, separate Optax global norm clips `.5` then Adam actor `1e−5` / critic `3e−4`; historical NumPy float64 epoch-prefix KL stop `>.02` **after** the update. No entropy bonus, BC penalty or value clipping. Retained the original nine-step (288-row) tail at each 500k stage boundary, including the 32-row final minibatch.
- **Precision and differences:** Both new arms use FP32 weights, gradients and optimizer state and JAX `highest` matmul precision; each keeps its original actor architecture and afterstate adapter (historical CNN masks scores after scoring; attention zeros illegal inputs before scoring and masks after scoring). The read-only 396k reference is the original explicit TF32 actor/highest critic trajectory, with its own recorded training seeds and bootstrap batching. The current runtime is the pinned CUDA JAX 0.11.1 / Optax 0.2.8 stack; launch, telemetry and evaluation differ from the historical study. The current development panel is `6120000–6120127` for every arm and mode, not historical `4700000–4700255`; historical confirmation seeds were not run.
- **Archives versus replay:** All first 61 CNN chunk records (through 249,856) agreed on clip fraction and matched actor loss, KL and value loss within **9.5e−8 / 5.1e−9 / 6.1e−9** respectively. Later metrics diverged (e.g. 500k boundary actor loss **+.0692 archived / −.0561 replay**); aggregate agreement early is not a bitwise historical trajectory claim. Exact recovery below compares this run to its own independent first-chunk traces.

## Gameplay on 128 paired ordinary development seeds

**Mean / median score / mean moves; counts reaching ≥2048 / ≥4096 / ≥8192** out of 128. No 16384 games. Greedy is lowest-index legal UDLR argmax on ties; sampled is T=1. Each cell is a frozen complete-game evaluation, not a training-game aggregate. The 396k greedy rows and sampled endpoints were reused; sampled 65k/131k rows are newly evaluated. The sampled endpoint tapes were also replayed for critic calibration and exactly matched archived scores, lengths and max tiles.

| Actor | Transitions | Greedy | Sampled |
|---|---:|---|---|
| CNN | 0 | 25,579 / 25,614 / 1,352; 73 / 8 / 0 | 17,179 / 15,748 / 966; 36 / 0 / 0 |
| CNN | 65,536 | 24,567 / 25,104 / 1,315; 70 / 3 / 0 | 17,474 / 15,990 / 980; 36 / 1 / 0 |
| CNN | 131,072 | 27,374 / 27,982 / 1,441; 83 / 7 / 0 | 20,081 / 17,306 / 1,106; 51 / 0 / 0 |
| CNN | 249,856 | 29,957 / 30,986 / 1,556; 93 / 9 / 0 | 24,044 / 23,032 / 1,281; 66 / 6 / 0 |
| CNN | 500,000 | 29,027 / 28,222 / 1,513; 88 / 10 / 0 | 23,351 / 23,298 / 1,251; 68 / 3 / 0 |
| CNN (archive) | 1,000,000 | 34,938 / 34,794 / 1,767; 102 / 25 / 0 | 25,337 / 27,242 / 1,332; 74 / 9 / 0 |
| 1M attention | 0 | 36,529 / 33,318 / 1,843; 83 / 31 / 1 | 18,633 / 16,928 / 1,050; 34 / 3 / 0 |
| 1M attention | 65,536 | 35,487 / 32,594 / 1,782; 76 / 39 / 0 | 20,149 / 16,706 / 1,110; 42 / 7 / 0 |
| 1M attention | 131,072 | 30,982 / 25,710 / 1,614; 66 / 20 / 1 | 19,527 / 16,496 / 1,081; 37 / 7 / 0 |
| 1M attention | 249,856 | 28,869 / 27,236 / 1,508; 68 / 19 / 0 | 20,959 / 17,680 / 1,155; 46 / 3 / 0 |
| 1M attention | 500,000 | 30,880 / 28,762 / 1,610; 78 / 16 / 0 | 23,713 / 20,062 / 1,280; 58 / 7 / 0 |
| 1M attention | 1,000,000 | 30,531 / 29,610 / 1,579; 78 / 19 / 0 | 21,226 / 18,078 / 1,157; 52 / 4 / 0 |
| 396k Adam | 0 | 36,836 / 29,576 / 1,840; 78 / 34 / 4 | 16,944 / 16,088 / 972; 24 / 4 / 0 |
| 396k Adam | 65,536 | 30,258 / 23,136 / 1,575; 60 / 24 / 0 | 15,171 / 13,672 / 884; 24 / 1 / 0 |
| 396k Adam | 131,072 | 33,212 / 27,088 / 1,698; 71 / 28 / 0 | 19,093 / 17,032 / 1,072; 35 / 5 / 0 |
| 396k Adam | 249,856 | 29,277 / 23,782 / 1,540; 63 / 17 / 0 | 17,602 / 16,194 / 1,006; 27 / 2 / 0 |

### Change versus each actor's own BC origin

Points **[pointwise paired 95% interval]** and percentage of the corresponding BC mean. 10,000 bootstrap resamples of 128 shared game seeds; no checkpoint-selection, multiplicity or training-seed adjustment.

| Actor | Transitions | Greedy change | Sampled change |
|---|---:|---|---|
| CNN | 65,536 | −1,012 [−3,546, +1,502]; −4.0% | +296 [−1,806, +2,425]; +1.7% |
| CNN | 131,072 | +1,795 [−831, +4,469]; +7.0% | +2,902 [+622, +5,182]; +16.9% |
| CNN | 249,856 | +4,378 [+1,761, +7,025]; +17.1% | +6,865 [+4,574, +9,246]; +40.0% |
| CNN | 500,000 | +3,448 [+650, +6,223]; +13.5% | +6,172 [+3,920, +8,473]; +35.9% |
| CNN (archive) | 1,000,000 | +9,359 [+6,157, +12,487]; +36.6% | +8,159 [+5,282, +11,025]; +47.5% |
| 1M attention | 65,536 | −1,042 [−6,493, +4,270]; −2.9% | +1,516 [−1,034, +4,161]; +8.1% |
| 1M attention | 131,072 | −5,548 [−10,771, −458]; −15.2% | +894 [−1,905, +3,720]; +4.8% |
| 1M attention | 249,856 | −7,660 [−12,916, −2,506]; −21.0% | +2,326 [−468, +5,176]; +12.5% |
| 1M attention | 500,000 | −5,650 [−10,898, −511]; −15.5% | +5,080 [+2,083, +8,005]; +27.3% |
| 1M attention | 1,000,000 | −5,998 [−10,973, −1,243]; −16.4% | +2,593 [+19, +5,200]; +13.9% |
| 396k Adam | 65,536 | −6,578 [−12,360, −1,023]; −17.9% | −1,773 [−4,009, +501]; −10.5% |
| 396k Adam | 131,072 | −3,624 [−9,122, +1,678]; −9.8% | +2,149 [−519, +4,868]; +12.7% |
| 396k Adam | 249,856 | −7,558 [−13,227, −1,990]; −20.5% | +658 [−1,696, +3,009]; +3.9% |

- **Early decline was not the distinction.** At 65k, the CNN and large attention both lost about 1,000 greedy points, with broad intervals. By 250k the CNN's greedy gain exceeded large attention's by **12,038 [5,951, 18,192]**; the two attention actors' greedy changes differed by only **−102 [−7,550, +7,504]** (large minus 396k).
- **The modes split for attention.** At 1M its sampled improvement exceeded its greedy improvement by **8,591 [3,448, 13,843]** points. Its 1M sampled lower bound is marginal; the prespecified 500k sampled comparison was stronger. For the CNN at 1M the same interaction was **−1,200 [−5,365, +3,046]**.
- **Relative gain is not absolute leadership.** At 1M the CNN led trained large attention by **4,406 [369, 8,452] greedy** and **4,111 [842, 7,342] sampled**. But its greedy mean **34,938** was below both frozen attention origins by point estimate; against the 1M attention BC origin the difference was **−1,591 [−6,450, +3,251]**. On the separate historical development panel the archived 1M CNN scored **34,077**. The confirmed historical 10M CNN remains the project reference.

## Behavior and critic calibration

The fixed probe is 717 archived ordinary BC snapshots plus 1,024 subsampled held-out demonstration boards, unchanged across checkpoints. Margins are legal top-two logit gaps on multi-legal boards. KL is mean **BC→current policy** (natural logs), not a sum of training KLs. Flips count changed greedy actions out of 1,741. Critics were evaluated separately on **their own frozen sampled complete games** from the development panel, every 32 moves, predicting undiscounted remaining raw merge points. Those evaluation distributions differ; this is observational calibration, not a test of action ranking.

| Actor | Transitions | Entropy / median margin | Greedy flips / KL from BC | Full remaining-score EV / bias / RMSE (points) |
|---|---:|---:|---:|---:|
| CNN | 0 | .508 / 1.969 | 0 / 0 | −.006 / −10,171 / 13,186 |
| CNN | 65,536 | .485 / 2.084 | 102 / .0057 | .066 / −3,918 / 9,459 |
| CNN | 131,072 | .477 / 2.103 | 137 / .0172 | .272 / −1,093 / 7,642 |
| CNN | 249,856 | .454 / 2.279 | 195 / .0514 | .206 / −1,593 / 10,360 |
| CNN | 500,000 | .466 / 2.198 | 251 / .1135 | .245 / +3,549 / 9,725 |
| CNN (archive) | 1,000,000 | .464 / 2.251 | 379 / .2953 | .219 / +3,331 / 12,022 |
| 1M attention | 0 | .567 / 1.449 | 0 / 0 | −.008 / −11,461 / 15,317 |
| 1M attention | 65,536 | .536 / 1.563 | 156 / .0209 | .050 / −7,338 / 14,270 |
| 1M attention | 131,072 | .507 / 1.731 | 191 / .0517 | .052 / −3,907 / 13,264 |
| 1M attention | 249,856 | .457 / 2.164 | 249 / .1137 | .108 / +455 / 11,832 |
| 1M attention | 500,000 | .413 / 2.481 | 289 / .2154 | .157 / −3,977 / 12,180 |
| 1M attention | 1,000,000 | .371 / 2.905 | 375 / .4194 | .158 / +2,055 / 10,926 |
| 396k Adam | 0 | .585 / 1.391 | 0 / 0 | −.007 / −10,835 / 14,930 |
| 396k Adam | 65,536 | .581 / 1.387 | 123 / .0160 | .039 / −2,546 / 9,041 |
| 396k Adam | 131,072 | .538 / 1.586 | 167 / .0378 | .082 / −2,388 / 11,390 |
| 396k Adam | 249,856 | .524 / 1.631 | 207 / .0682 | .150 / +2,412 / 9,527 |

At initialization, the separate **50-step** check on the same sampled tapes gave EV **.369 / .333 / .346** and RMSE **499 / 549 / 528** for CNN / 1M / 396k. By 1M the critics were no longer fitted to 50-step returns: against that label their mean biases were +19,278 (CNN) and +15,433 (attention). On full returns at 1M, phase EV was around zero for both in moves <192, **.026/.028** in moves 192–639 and **.128/.146** in moves ≥640 (CNN/attention). The CNN had higher overall full-return EV at every positive checkpoint, but at 1M had **larger** RMSE and signed bias. This does not show that attention's critic alone caused its regression.

## Optimization, cost and interpretation

Each row is an exposure interval ending at the shown milestone. Norm is mean actor pre-clip global norm; grad clip is percent of updates above `.5`; ratio clip is percent of sampled ratios outside `.85–1.15`; local KL is minibatch old→new KL before the update. Post-chunk KL/TV use the first 256 rollout rows after updates. Training EV is measured against the same chunk's bootstrapped targets, using the final critic and original actor features (up to the first 1,024 rows), **not** held-out full-return calibration.

| Actor | Interval end | Norm / grad clip | Ratio clip / local KL | Post-chunk KL / TV | Training EV | Transitions/s |
|---|---:|---:|---:|---:|---:|---:|
| CNN replay | 65,536 | .800 / 92.8% | .31% / .000182 | .000541 / .00789 | .568 | 107 |
| CNN replay | 131,072 | .854 / 94.4% | .33% / .000185 | .000526 / .00768 | .882 | 110 |
| CNN replay | 249,856 | .876 / 91.3% | .29% / .000171 | .000513 / .00721 | .973 | 110 |
| CNN replay | 500,000 | .910 / 91.0% | .46% / .000247 | .000704 / .00847 | .982 | 110 |
| CNN archive | 1,000,000 | — | .58% / .000296 | — | .981 | 201 |
| 1M attention | 65,536 | 2.551 / 100% | 3.39% / .001439 | .002623 / .01993 | .670 | 145 |
| 1M attention | 131,072 | 2.534 / 100% | 3.19% / .001338 | .002709 / .01978 | .907 | 149 |
| 1M attention | 249,856 | 2.574 / 100% | 3.57% / .001524 | .003479 / .02077 | .947 | 149 |
| 1M attention | 500,000 | 2.780 / 100% | 3.96% / .001689 | .003588 / .01979 | .971 | 149 |
| 1M attention | 1,000,000 | 2.967 / 100% | 4.23% / .001896 | .004030 / .02018 | .974 | 150 |
| 396k Adam archive | 65,536 | 2.727 / — | 2.17% / .000998 | — | — | 300 |
| 396k Adam archive | 131,072 | 2.725 / — | 2.00% / .000920 | — | — | 317 |
| 396k Adam archive | 249,856 | 2.735 / — | 2.37% / .001057 | — | — | 317 |

No KL early stops on the new arms; their critic gradients did not cross `.5`. At 250k attention's post-chunk KL was **6.8×** the CNN's despite **smaller relative parameter displacement** per chunk (about **.10% vs .18%**). The same optimizer therefore made larger changes in attention's action probabilities, even though clipping both actors kept local KL well below the guard. By 1M, attention had sharpened more (entropy **.567→.371** versus **.508→.464**); it had higher cumulative KL but about the same number of greedy flips. Flip count alone is not an explanation.

**What this rules out:** The attention regression did not require TF32, the smaller actor, or a 250k stop; the historical learner can improve both sampled and greedy performance from the CNN origin. Evidence is consistent with the sampled objective and different effective policy changes interacting with a stronger, differently trained attention BC origin. Bootstrapped critic EV alone also fails as a discriminator. One training seed, different BC corpora and labels, different starting scores and margin distributions, and the historical 1M CNN substitution prevent assigning the difference to architecture, critic or a single hyperparameter. Keep frozen greedy attention and the established 10M CNN benchmark; no further training or adoption.

### Verification and GPU cost

- Final run `overnight-20261202-070144` completed 123 CNN replay chunks (500k, **5,862** updates) and 246 attention chunks (1M, **11,724** updates); the historical 1M CNN incurred inference only. Replay training cost **4,568.84 s** (109 transitions/s), attention **6,706.94 s** (149 transitions/s), and evaluations **4,782.03 s** in total. Archive throughputs come from the old logs, not a current speed comparison.
- The first launch `overnight-20261202-065317` completed warm-up and disposable traces but committed **zero PPO transitions**: a host validator expected legacy arm names. Clocks were restored. The one reviewed continuation retained that initial state and the same deadline. Both first CUDA next-state/rollout/GAE/optimizer traces matched the independent process exactly. CUDA logged an allocator allocation warning in each launch; the watchdog did not trip, and it was not the cause of the initial host failure.
- Combined guarded time **16,576.48 s (4 h 36 m 16 s)**, including both launches, recovery, evaluation and cleanup. **19,380** telemetry samples, max graphics/SM **1,800 MHz**, peak **79 °C**; both clock restores and post-restore queries exited 0. The fixed release/input hashes (28/16), checkpoints, paired summaries and intervals were rechecked offline. Seven focused tests and real reduced CPU actor/GAE/Adam checks passed.
- Local evidence: `jax_experiments/attention_pair_active/runs/overnight-20261202-070144/ppo10/` and `summarize_ppo10.py`. Sealed `result.json` SHA-256 `d028258d63f17c8b6450f8602120cabee312fc9abf4d0b9dedb33f351e402b15`. Weights, per-game rows and traces stay local.
