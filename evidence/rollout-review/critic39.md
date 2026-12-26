# Critic39 — reuse PPO rollouts and evaluate the native critic directly

Frozen final TPU.25 actor and critic, local CUDA. Evaluation reuses [Search33](search33.md)'s 1,000 selected Deep interventions from 374 of 512 source games, with two independently replayed terminal action outcomes per position. All results are retrospective. The first candidate is greedy; ties in the search estimate retain it.

## Native critic at rollout leaves

`tpu25-local/leaf39.py` started from each candidate's afterstate, stratified first spawn rank, and paired 16 independent random tapes across candidates (RNG [39002, block start], eight roots per block). Follow greedy for up to 8 or 64 more actions. Compare fraction still alive against mean accumulated points including the root merge plus 12,800 × PPO value on live frontier boards, zero continuation at death. No new reward or trained parameters. Replayed all 32,000 truncated paths independently through death or the 64-step frontier. Peak 77°C. `leaf.npz` SHA-256 `e727b60c5bfb6b1d8be138bb78292f1f6525de5098888f16e997c84d1bf11437`.

| Selection rule | Overrides /1000 | Isolated gain per decision | Reconstructed gain per game |
|---|---:|---:|---:|
| Exact first-spawn PPO | 458 | +1324 | +1161 |
| Survival 8 | 414 | +2168 | +2803 |
| PPO leaf 8 | 521 | +3400 | +4083 |
| Survival 64 | 486 | +3717 | +5385 |
| PPO leaf 64 | 541 | +4440 | +5665 |
| Both favor alternative at 64 | 407 | +4943 | +5759 |

Game reconstruction accepts the original Deep override only while the rule agrees, permanently reverting to greedy on first rejection. Sum the isolated score changes over the accepted prefix only, including zero for 138 games without an intervention. `report39.py` checks prefix ordering and full telescoping. Pointwise 95% percentile intervals from 10,000 resamples of source games (39003 for decisions; 39004 for games). PPO leaf 64 vs greedy +5,665 [+57,+11,346]; vs survival 64 +281 [−3,028,+3,449]. Both vs survival +374 [−2,181,+2,814]. No resolved incremental critic benefit. Selection, multiple comparisons and panel reuse preclude promotion. These estimates do not apply to unrestricted search on every root.

## Auxiliary PPO tape pilot

`aux39.py` restored TPU.25's final 512 lanes including mixed-start state and keys, then ran its sampled T=.5 policy and native critic frozen for 32 chunks of 128 turns. 2,097,152 transitions including 261 episode ends and 222,875 non-greedy actions. One 45,313-parameter afterstate MLP per arm, identical initialization and batches, 1,024 Adam steps each at 3e−4, B2048, gradient clip .5, score scale 200,000. Q = immediate merge + predicted remainder. Absolute fits selected Q to V + raw GAE(.98); centered fits selected Q minus its policy-weighted legal mean to raw GAE; one-step replaces that advantage by r + masked next V − V. No auxiliary gradients reach PPO. This tests weak standalone models, not joint optimization of PPO's critic.

| Model | Ranking on 665 non-ties | Isolated gain vs greedy [95%] |
|---|---:|---:|
| Native PPO | 56.69% | +1324 [−1747,+4333] |
| Absolute | 45.26% | +1173 [−2198,+4404] |
| Centered | 47.52% | −1584 [−5352,+2036] |
| One-step | 45.86% | −1658 [−5336,+1795] |

Checked action legality, rewards, terminal masks, backward GAE reference, 12 model/Adam restores and first-snapshot next-block replay. Shared paced tape SHA-256 `2b0fe5bc9f200145dd3d9cb1caae4c6f3dc71735a8b2b9e1bcfcf531d5cc1dfd`. Unpaced run hit the 87°C guard after the 16-chunk snapshot. A restart failed exact tape equality; kept the original separate, reran from scratch with pacing (peak 76°C). At 16 chunks, non-greedy and terminal counts agreed but predictions differed by up to 97 points and one of 3,000 pair selections changed. Cross-process tape reproducibility remains unresolved. No live PPO update or TPU throughput claim.
