# tests/

Standalone `__main__` scripts, not pytest. Each prints numbered contract lines and ends with `[name] ALL PASS`. `run_all.py` shells out to them in tiers.

    PYTHONPATH=. python tests/run_all.py unit|contract|legacy|categorical|all
    PYTHONPATH=. python tests/<group>/_<name>_smoke.py          # one suite

Suites are grouped by the **subsystem under test**, which mirrors the packages of `developmental_ai/` where one exists (reorganised 2026-10-28; file
names did not change, so a suite is still found by `_<name>_smoke`). Tests are queued on `main`, not run on the development machine
(see [ASS-013](../docs/assurance/ass-013-unattended-test-campaign.md)).

| Folder | What it holds |
|---|---|
| `unit/` | part-level tests (`run_all.py unit`) |
| `categorical/` | the categorical system tests CT-01..08 and BND-01..07, their library and manifest, the context-hold suite ([ASS-012](../docs/assurance/ass-012-categorical-system-testing-protocol.md), [GOV-015](../docs/governance/gov-015-corrective-plan-categorical-findings.md)) |
| `world_model/` | RSSM, predictive-coding core and its pilot, replay, growth, encoder, dream training ([GOV-016](../docs/governance/gov-016-predictive-coding-core-plan.md)) |
| `policy/` | PPO, options and skills, competence, goals, consolidation, real-time credit |
| `curiosity/` | intrinsic reward terms, novelty, farm detection, anticipation and consequence |
| `perception/` | vision, fovea, symbolizer, sensors, spatial memory, counters, the viewer |
| `environments/` | the universal brain's games and adapters, launchers, rewind, parallel and streaming stepping |
| `loop/` | the learning loop's lifecycle: lifelong stepping, resume, persistence, guards and latches |
| `infra/` | the infra stack, autoscaler, telemetry, configuration keys |
| `foundation/` | the foundation package ([improvement plan](../docs/governance/gov-004-improvement-plan.md)) and its A/B |
| `campaign/` | the campaign driver, the evaluator, the arm boot check, the report tools, the launcher check |
| `ops/` | operations scripts: brain mirror, log cap, incident bundle, the secrets scan |
| `audits/` | regression suites born of audit and fix waves |
| `probes/` | ad-hoc diagnostics and analysis scripts (not part of any tier) |
| `viewer/` | fixture data for the viewer suites |

A suite reads the repository root from its own location (`ROOT = dirname(dirname(dirname(__file__)))`); move a suite only together with that line.
