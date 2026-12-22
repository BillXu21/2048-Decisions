# Search.27 — closed-loop search, 2026-12-22

**Keep greedy.** The selective five-turn survival veto's development
gain did not replicate convincingly. Shallow critic search often hurt.
These are conditional searches, not a test of unrestricted every-turn
expectimax. No training, new Kaggle allocation or policy change.

## Fresh confirmation

After the initial 16 Veto 5 development pairs, froze full-board trigger,
five turns, ≥5 percentage points and native MuonW actor; no other method
was selected or compared on the 24 new seeds 27190000–27190023.

| Metric | Greedy | Veto 5 |
|---|---:|---:|
| Mean score |284704.8|284895.7|
| Median score |320414|322166|
| Total moves |264727|265035|
| ≥16384 |17/24|17/24|
| ≥32768 |0/24|0/24|

Paired mean +190.8 (+0.067%), bootstrap 95% interval [−794.7,1444.4],
median difference 0, eight wins, five losses, eleven ties. Dropping the
largest win (+11208) gives −288.2. Maximum tile identical in every pair.
All 48 fresh trajectories replayed; all 7156 eligible veto decisions
independently checked, 33 overrides. `confirm/summary.json` SHA-256
`b56563edb604504c3bd120815b08f370722d1e67f6ce12d73a791e26b0e46da2`.
The entire local campaign ran from about 01:36 to 05:18 EST, including
overlapping workers. Wall time excludes subsequent publication.

Local CPU only. Frozen [TPU.19 MuonW](../attention-review/combined-v1.md)
at 1,036,578,816 rows. Native orientation, same FP32 actor and sampled-policy
critic, evaluator and chance semantics as [Search.23](search23.md). New
complete games from two tiles with turn-indexed common randomness (NumPy
default_rng starting at seed 27043000, one uniform for ordered empty-cell
index, one for 90:10 tile 2:4). This couples spawn draws, not coordinates
on different boards. Raw merge score to death, no extra terminal value.
Search and greedy do not have equal compute budgets.

## Protocol

On boards with multiple legal actions, D1/D2/D3 enumerate all player moves
and spawns at each depth when there are no empty cells. Back up immediate
merge reward plus mean future score (90:10 spawn, uniform empty location),
maximizing at player nodes. At the frontier use the matching critic times
12,800 for live positions, zero for death. Close D1 instead allows one
empty and requires top-two logit gap ≤0.5. Once stops using D2 after the
first override. Late D2 starts after reaching 8192. Greedy elsewhere.

Shield maximizes the chance of surviving five turns assuming optimal
subsequent survival actions, with no learned leaf. On full boards only,
override greedy only for strictly better survival; the veto variants
require ≥5 percentage points improvement at horizon 5 or 7. These
policies still follow the actor outside the trigger, so modeled survival
is not the realized survival probability of the complete hybrid.
Greedy actions on previously seen identical oriented boards can be reused.

The local D3 comparison used 3,298,500 uncached leaf evaluations over
2,660 searches, 886 overrides and 82,886 played moves. Eight search games
took 10,214 summed worker seconds under varying concurrent CPU load.
Score differences by seed were +190036, −97860, −968, +212384, −96664,
−303264, +36260 and −720. Six reached 16384 vs five for greedy, yet one
search game stopped with 4096 while greedy scored 387192. The earlier
short-horizon gain did not establish a reliable full-game improvement.

The first nine Late D2 results matched the ordinary D2 terminal score on
eight seeds. Independent replay showed identical board suffixes in those
eight cases starting between turns 3537 and 4203. Late D2 gained 236848
on the ninth comparison (seed 27043007). Both treatments still trailed
greedy on average in those nine games.

## Complete-game development comparisons

Each row uses the first N paired seeds from 27043000. Differences and
exploratory 95% percentile intervals are paired by game (NumPy RNG 27,
20,000 bootstrap samples). These reflect spawn variation for one frozen
model. Different panels, sequential tuning and multiple comparisons:
do not select by comparing absolute scores between rows.

| Method | N | Greedy | Search | Mean Δ [interval] | W/L/T | ≥16384 greedy → search |
|---|---:|---:|---:|---|---|---|
| D1 |24|279290|134705|−144585 [−193639,−95686]|2/22/0|15 → 3|
| D2 |24|279290|229531|−49760 [−108406,10196]|7/17/0|15 → 12|
| Close D1 |24|279290|214824|−64466 [−127420,1275]|8/14/2|15 → 11|
| Once D2 |24|279290|278693|−597 [−1791,0]|0/1/23|15 → 15|
| D3 |8|275086|267486|−7600 [−120812,96451]|3/5/0|5 → 6|
| Late D2 |9|264018|258032|−5987 [−95858,78950]|5/4/0|5 → 5|
| Shield 5 |10|272029|275185|+3156 [−39525,52976]|4/6/0|6 → 7|
| Veto 5 |20|278476|283157|+4682 [285,11750]|11/2/7|12 → 12|
| Veto 7 |20|278476|283010|+4535 [222,11428]|11/3/6|12 → 12|

The single override did change the move in every game. All 23 ties
rejoined the exact greedy board and then stayed identical, median 296
moves to rejoin (39–1677). The one exception lost 14328. Repeated D2
averaged +378 after 128 moves from first disagreement but lost 1920 moves
per game by death. Short-window scores do not measure survival well.

Veto 5 changed 35/6203 opportunities. Its median paired delta was +28;
the two biggest improvements accounted for 82608 of 93632 net points.
Veto 7 changed 39/6178, matching 15/20 Veto 5 final scores and trailing
by 147 points on average. Worker times 245.6 vs 5376.8 seconds included
reuse of 217258/221361 vs 217122/221244 cached greedy decisions, under
variable contention. This is not an end-to-end latency comparison.
No treatment in this development panel made 32768.

Development verification: 195 saved traces including eight duplicate
greedy runs (identical action and reward sequences); seeds, spawns,
legality, merge rewards, stopping boards and paired prefixes replayed.
`search27_summary.py` local summary SHA-256
`2dae5d6b542daa1ebc0c9ec7b528d2a8bac5eb80008d0d7d210a4128fb70e3d8`.
`search27_veto_audit.py` independently recomputed survival using a
max-survival rather than min-death recursion on all 6203 Veto 5 roots.

## Isolating one decision

For the first seed, exploratory paired replays of selected disagreement
boards: force greedy vs the observed search action, then use greedy for both,
with fresh paired JAX spawn keys, 32 trials per board. These boards were
chosen after observing outcomes, not a random sample of all disagreements.
Changes are search minus greedy mean incremental score, truncated at death
or the indicated number of moves. Last column counts identical boards
by move 1024. All joined pairs stayed joined with equal scores.

| Method and turn | Δ128 | Δ512 | Δ1024 | Rejoined |
|---|---:|---:|---:|---:|
| D2 747 |10.9|8.8|165.5|27|
| D3 844 |−2.5|−35.2|−14.0|31|
| D1 2142 |−27.1|−7.9|−2.5|30|
| D2 5733 |−1.2|1.1|0|32|
| D3 5734 |0.4|−1.1|0|32|
| Close D1 5902 |−1.5|−245.4|−612.9|31|

Of 192 paired trials, 65 rejoined by 128, 153 by 512 and 183 by 1024.
Median time among rejoined trials: 177 moves. Five positive and four
negative final differences; four deaths per arm. The original D3 game
outscored greedy by 190,036, but only 1,204 points separated the policies
at greedy's death. Their last common pre-action board was turn 5734.
Every fresh fork there rejoined. The original result does not establish
that this particular override was valuable: future search decisions and
spawn variation both matter, and repeated search can also shorten games.

Local scripts: `native-lab/tpu_qualification/search27*.py`. The fork
experiment is distinct from closed-loop gameplay and cannot rank methods.
