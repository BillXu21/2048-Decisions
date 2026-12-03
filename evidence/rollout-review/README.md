# Can rollouts improve the frozen greedy actor?

**Research handoff, 2026-11-29.** Start with a one-move intervention, not a new learner. At a saved board, compare a forced challenger with the incumbent, then let the *same deployed greedy actor* finish both games. Ask whether a rule chosen on discovery streams increases expected points on fresh streams, **including zero contribution from decisions it leaves alone**. Only then train a student. The operator can fail even when the largest observed action return looks impressive.

1. [Evidence, primary literature and competing algorithms](literature.md)
2. [Which roots, how many rollouts, and what constitutes evidence](allocation.md)
3. [JAX execution and laptop cost model](compute.md)
4. [Distillation, afterstate values and truncation](learning.md)
5. [Known-model stochastic search](search.md)
6. [Ordered implementation packets, controls, budgets and stop rules](packets.md)

**First request to an implementer:** packet F only. Freeze the 396k 5B origin, reproduce its evaluator, time complete forced-first-action greedy continuations, then measure split-stream reproducibility and label yield in a bounded stratified pilot. Reuse the guarded launcher. Benchmark useful completed moves, not padded moves. Do not open final evaluation seeds.

**Execution:** [The first Packet F attempt](packet-f-attempt.md) established exact development replays and a 2.38× queue-refill speedup on its fixture. [Packet F.1](packet-f1.md) completed GPU recovery and all 64 scientific roots; only one of 56 on-policy roots passed independent confirmation. Do not launch broad Packet O on this evidence.

**Value alternative:** [Packet V.1](packet-v1.md) recovered own-policy MC labels from saved paths. A 128-move ridge leaf beat the raw prefix on the archived paired panel, but the result did not establish noninferiority to full rollouts or an advantage from attention. Keep it as a replication candidate only; do not add search.

**Fresh matched-time test:** [Packet V.2](packet-v2.md) gave the ridge leaf 74 draws/action versus four full rollouts at the same decision time. Ridge led the point estimates, but a positive gain over unchanged greedy and a positive yield per GPU-hour were not established. Do not scale collection.

**Expert-value alternative:** [Packet V.3](packet-v3.md) improved expert-return prediction but strongly lost paired gameplay when the values replaced BC decisions. Expert value pretraining did not establish transfer over BC initialization.

**Action-aware own-policy values:** [Packet V.4](packet-v4.md) collected 512 new games and tested a matched gap loss on 48 fresh terminal-scored roots. The loss did not improve action-gap error or measured gain over the return-only control. At equal source-row count, 256 versus 48 games did not establish a decision benefit. No value policy advanced to gameplay.

**Alternative outcomes:** [Packet RWD.1](packet-rwd1.md) reused sealed runs on CPU. Only F.1 retained counterfactual terminal boards. Neither log score nor any tile utility established better decisions than raw score. Log score is a supervised control and a bounded multi-tile head is exploratory only; no RWD.2 ran.

**Alternative rewards in PPO:** [Packet RWD.3](packet-rwd3.md) ran four matched 61-chunk Adam arms from frozen BC. Multi-tile led trained greedy means, but no alternative established an endpoint gain over raw PPO or frozen BC. No arm was scaled and no default changed.

**Offline reward family:** [Packet RWD.5A](packet-rwd5a.md) separated state-value prediction from action evidence on 640 archived games. No one of the 15 objectives earned a PPO nomination; raw merge score stays the baseline.

**Complete episodes and expert starts:** [Packet RC.1](packet-rc1-pilot.md) used actual frozen-BC survival to select the 256–512 expert-distance band. Shorter sampled episodes improved collection throughput, but held-out greedy gains and ordinary-game transfer were unresolved. No earlier-band progression ran.

**Fixed-band extension:** [Packet RC.2](packet-rc2.md) evaluated the exact expert continuation on 128 fresh source games. The earlier greedy gain did not replicate, and further training did not improve greedy selected-band score. Sampled gains did not justify a curriculum or policy change.

**Behavior audit:** [Packet RC.3](packet-rc3.md) compared temperature grids, imitation and greedy logit blending without training. BC's greedy mean led both panels. The PPO policies sharpened and changed rankings, but the sampled gains did not yield a stronger policy at the best tested temperature.

**Decision boundary.** This is an exploratory evidence review at repository baseline `3074f18`, not adoption of API, a change to PPO defaults, or authorization to run. The [current state](../../PROJECT_STATE.md), [implemented owners](../../DECISIONS.md), [temperature result](../attention-review/temperature-ppo-9a.md), and earlier failed value/search interventions remain in force. Historical means refer to different seed sets unless explicitly paired. No independent retraining or gameplay replay in this review. The new arithmetic uses recorded timings and a small saved D2 table; other yields, budgets and gates below are design assumptions.
