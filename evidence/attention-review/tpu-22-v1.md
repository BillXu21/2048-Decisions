# TPU.22 V1 — recovered 2026-12-21

[Protocol and definitions](tpu-22-plan.md) · [Private run](https://www.kaggle.com/code/billll/2048-tpu22-ranked-rewards/versions/1)

All four qualified. √P led greedy score and 16384 attainment, signed
milestones led sampled score. No pairwise raw mean difference resolved
on either locked panel. Keep raw as reference. One training run per arm.

## Recovery

Kaggle COMPLETE, supervisor exit 0 sealed at ~24116 s. Downloaded version
1 and ran the verifier extracted from the pinned input against log SHA-256
`b6f53ada68ec6376081afcea0e605adb2cd51e565a54bbae069b3bd0444393cc`.
258 inventoried files (1,570,247,508 bytes), 64 full-state/actor pairs.
All four matched 263 fresh-owner replay leaves at B2048/L64; all 37834
chunks valid with 32 updates, no stops. Worst prefix KL .000489.
Quota check 5.15 hours remaining. No continuation submitted.

| Arm | Endpoint rows | Updates | Sync seconds | Inclusive rows/s |
|---|---:|---:|---:|---:|
| A raw |620167168|302816|5616.33|108774|
| B signed |620560384|303008|5616.40|108892|
| C √P |619249664|302368|5615.91|108669|
| D P^.75 |619511808|302496|5615.97|108710|

## Locked gameplay

512 complete paired games per mode, seed 22597000. Rounded raw score,
exact maximum tile counts. Last column: paired mean difference vs A,
95% percentile bootstrap, NumPy RNG 22, 20000 index resamples per mode
(greedy first). Evaluation noise only; exploratory, no multiplicity adjustment.

| Arm/mode | Mean | p10 / median / p90 | <8192 / 8192 / 16384 / 32768 | Δ vs A [interval] |
|---|---:|---|---|---|
| A greedy |228386|77982 / 206778 / 367168|74 / 184 / 253 / 1|—|
| B greedy |229220|90245 / 179004 / 368393|59 / 214 / 239 / 0|+834 [−11998,13564]|
| C greedy |233965|80219 / 235304 / 368015|62 / 178 / 271 / 1|+5580 [−6902,18085]|
| D greedy |222547|79690 / 178758 / 366785|78 / 187 / 247 / 0|−5839 [−18495,6776]|
| A sampled |196572|72916 / 176722 / 343099|96 / 226 / 190 / 0|—|
| B sampled |198597|78801 / 176812 / 341778|87 / 248 / 177 / 0|+2025 [−10102,13923]|
| C sampled |194465|69500 / 176550 / 342174|98 / 231 / 183 / 0|−2107 [−14099,9994]|
| D sampled |192545|64166 / 176424 / 343086|108 / 224 / 180 / 0|−4027 [−16586,8326]|

Other mean terminal utilities (signed, √P, P^.75), greedy then sampled:
A (11.748,181.79,2516.15)/(11.047,168.67,2253.84);
B (12.090,183.14,2529.50)/(11.389,170.60,2280.80);
C (11.838,184.72,2569.47)/(11.074,168.31,2241.68);
D (11.635,179.58,2469.68)/(10.938,166.76,2219.06).
For net means subtract (0, 2.15056, 3.16478) from each triple;
initial utilities matched across all eight panels. Raw net equals score.

Greedy ≥16384: C 272/512 vs A 254/512 (+3.52 percentage points,
paired interval −2.3 to +9.4) and B 239/512 (+6.45 points, +0.4 to
+12.5, exploratory). The median straddles a steep part of the score
distribution: C p45/p55 179120/266366 vs A 177560/266188.
Sampled ≥16384 favored A. All twelve within-mode pairwise mean score
intervals included zero, even C minus D greedy (+11419, −1178 to +24222).

## Matched development means, greedy/sampled

64 games/mode, reused seeds. Rows rounded to millions. D led the final
development greedy panels but finished last on the independent endpoint.

| Budget | A | B | C | D |
|---|---|---|---|---|
|100M|116012/99785|115957/100186|112190/89804|121833/108262|
|200M|146189/133654|158302/130170|157966/128064|156712/133110|
|300M|183312/160325|158786/146293|195485/142798|174342/153770|
|400M|198874/167181|195329/170787|213520/177727|198828/180875|
|500M|183930/171317|204652/187324|205094/168680|210883/178852|
|600M|210967/214744|226887/208935|228797/189926|249547/204893|
|900s|117130/118132|121236/106257|139582/104884|122645/112647|
|1800s|149563/147066|156040/134805|152509/141271|164650/131732|
|2700s|142726/144234|175427/147935|161599/146808|180848/152505|
|3600s|205909/169720|183380/161335|183338/178046|208989/172976|
|4500s|211489/196448|211644/163022|181359/187452|217717/175383|
|5400s|191688/190688|222416/195023|207248/211527|221959/206061|

## Calibration and conditioning

Each entry greedy/sampled. Centering within pre-action maximum exponent
leaves a large B advantage in predicting remaining utility. However, adding
current potential to both target and prediction gives a different question:
how predictable is the final utility? Error variance stays RMSE²−bias²;
divide by game-length-weighted variance of terminal utility instead.
This diagnostic uses different utilities and trajectories, not a common
raw-score prediction test. High remaining-return EV need not imply superior
action ranking.

| Arm | Remaining EV | Within-stage EV | Terminal EV | RMSE in own units |
|---|---|---|---|---|
| A |.331/.275|.092/.082|.244/.300|86004/78732|
| B |.802/.767|.586/.532|.203/.230|1.62/1.64|
| C |.624/.574|.107/.102|.194/.275|34.22/32.25|
| D |.481/.393|.105/.090|.253/.300|664.65/670.22|

| Arm | Mean nonzero % / effective RMS / GAE SD | Critic norm | Block 2 RMS 100M → end | Block 2 peak / centered logits RMS | Critic / actor Jacobian RMS | Top four / centered % | Last actor relative move / KL |
|---|---|---:|---|---|---|---|---|
|A|72.49 / 1.375 / 36.37|442|60 → 653|.968 / 111|19.72 / 35.86|36.0 / 27.0|.000592 / .000119|
|B|.460 / 7.072 / 12.01|355|30 → 247|.896 / 71|17.76 / 20.30|56.2 / 44.0|.000589 / .000138|
|C|37.83 / 1.271 / 18.72|410|32 → 294|.918 / 98|24.39 / 26.93|54.7 / 43.4|.000581 / .000123|
|D|37.42 / 1.409 / 25.53|420|49 → 438|.923 / 107|18.04 / 23.71|40.2 / 37.4|.000587 / .000193|

Endpoint probe GAE p05/median/p95: A −4.23/−.64/3.05, B −1.56/−.20/.96,
C −5.11/−.01/4.86, D −.78/3.04/6.00. All trained with Adam critics.
The older [TPU.19](combined-v1.md) MuonW checkpoint has more training
and different evaluation seeds; its absolute score is not a matched control.

Mean actor/critic gradient clipping fractions: A .912/.041, B .843/.008,
C .877/.007, D .868/.013. Mean KL .000136–.000139. Greedy/sampled
critic biases in own units: A −24713/−2685, B −.453/.003,
C −11.31/−1.03, D −138.02/15.58. At pre-action max 8192 alone,
greedy EV was .090/.701/.133/.123 for A/B/C/D.

For one long continuation, favor TPU.19 `muonw-1036578816.state.npz`
with its optimizer intact. It already averaged 270651 greedy and 235640
sampled. TPU.19 Adam was ahead on point estimates but unresolved, with
second-block RMS 1844.5 vs 14.1. This prioritizes numerical headroom;
neither future Adam failure nor superior MuonW learning is established.
