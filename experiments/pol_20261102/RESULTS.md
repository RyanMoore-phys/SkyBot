# Local engine probes for RES-015 IMP-07, 2026-11-02

Real ViZDoom, synchronous, one stream, 6 tics a decision, 160 x 120, skill 3, uniform policy over the 16 slots with slots 13 and 14 played as no-ops, no learner. A pre-flight, not evidence for a decision: the host record is `pol_20261102_kills`. Scripts: [`kills_probe.py`](kills_probe.py), [`kills_probe2.py`](kills_probe2.py). Run from the repo root with `PYTHONPATH=.`.

`kills_probe.py`, 20 game-minutes per run, 51.6 s wall for all 18:

| Map | Seed | Kills fire on / off | Items fire on / off | Deaths fire on / off |
|---|---|---|---|---|
| MAP32 | 1 | 147 / 186 | 8 / 5 | 97 / 74 |
| MAP32 | 2 | 102 / 157 | 4 / 5 | 103 / 77 |
| MAP32 | 3 | 112 / 144 | 4 / 4 | 112 / 78 |
| MAP01 | 1 | 23 / 11 | 28 / 33 | 17 / 12 |
| MAP01 | 2 | 20 / 10 | 23 / 34 | 12 / 10 |
| MAP01 | 3 | 24 / 9 | 26 / 25 | 18 / 11 |
| MAP29 | 1 | 0 / 3 | 19 / 5 | 19 / 5 |
| MAP29 | 2 | 7 / 6 | 26 / 5 | 26 / 4 |
| MAP29 | 3 | 5 / 5 | 17 / 4 | 18 / 3 |

`kills_probe2.py`, 15 game-minutes per run:

| Map | Seed | KILLCOUNT on / off | HITCOUNT on / off | DAMAGECOUNT on / off | Deaths on / off |
|---|---|---|---|---|---|
| MAP32 | 1 | 102 / 112 | 57 / 0 | 555 / 0 | 72 / 56 |
| MAP32 | 2 | 81 / 107 | 101 / 0 | 980 / 0 | 75 / 57 |
| MAP01 | 1 | 23 / 9 | 18 / 0 | 351 / 0 | 17 / 9 |
| MAP01 | 2 | 12 / 8 | 4 / 0 | 40 / 0 | 9 / 8 |
| MAP29 | 1 | 0 / 3 | 0 / 0 | 0 / 0 | 16 / 5 |
| MAP29 | 2 | 6 / 6 | 10 / 0 | 565 / 0 | 20 / 4 |

**Reading.** With firing removed, KILLCOUNT does not fall to 0, and on MAP32 it rises. So it credits deaths the player did not cause; monsters killing one another is the likely cause and was not separately checked. HITCOUNT and DAMAGECOUNT are 0 in all six no-fire runs. Firing also goes with more deaths. On MAP29 items track deaths, about one per life, so items can partly count lives there. The two scripts differ in frame budget only, and MAP01 seed 2's KILLCOUNT moved from 20 to 12 between them, so the numbers carry that much noise.

[`rescore.md`](rescore.md) and [`rescore.json`](rescore.json) are `tools/policy_bench.py rescore` on the kept runs on `main`, 2026-11-02; [`queue_receipt.json`](queue_receipt.json) records the activation.
