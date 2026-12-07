# KBC.6–7 — completed frozen-actor gameplay follow-up

All 33 panels in the separate [evaluation-only T4 ×2 run](https://www.kaggle.com/code/billll/2048-kbc6-kbc7-gameplay-completion/versions/1)
completed. The frozen 8M control exactly reproduced the earlier T4
confirmation panel. On the 128-game development panel it differed from
the local archive but exactly reproduced on a second same-T4 replay. All
five previously diagnostic KBC.7 panels reproduced exactly. No weights
were updated. This supplements [the original run report](kbc6-kbc7-attention-bc.md).

| Nominal exposure | Original | KBC.6 larger | KBC.7 joint | KBC.7 wide |
|---|---:|---:|---:|---:|
| 1M | 23,589 | 30,201 | 21,588 | 32,135 |
| 2M | 31,028 | 39,137 | 27,168 | 34,096 |
| 4M | 34,256 | 44,844 | 30,928 | 47,058 |
| 6M | 41,652 | — | 37,731 | — |
| 8M | 46,342 | — | 38,021 | — |
| 12M | 49,422 | — | 43,370 | — |

The table uses greedy mean on the locked 128-seed dev panel. At 4M the
wide actor scored +12,802 [95% pointwise paired bootstrap: +6,632, +19,068]
against the original; the KBC.6 larger arm scored +10,588 [+4,740, +16,637].
At 8M joint D4 scored −8,321 [−15,139, −1,815] against the original.
These are paired across game seeds, not replicated training seeds or a
parameter-matched test of orientation mixing.

| Final actor | Dev greedy | Dev T=.25 | Dev T=1 | 256-game confirmation greedy |
|---|---:|---:|---:|---:|
| KBC.6 original continuation | 78,789 | — | — | 73,965 |
| KBC.6 larger | 49,307 | — | — | 47,210 |
| KBC.7 joint | 44,394 | 46,655 | 21,453 | 47,937 |
| KBC.7 wide | 46,614 | 47,114 | 24,848 | 46,763 |

KBC.6 larger's missing confirmation T=1 result was **21,935**; its original
confirmation T=.25 was **45,372**. The 26M/30M/34M original continuation
checkpoints scored 66,437 / 66,186 / 67,992 on development. Endpoints are
not exposure-matched, and the 256 confirmation seeds were reused from KBC.6,
not a new held-out panel. No production promotion follows.
