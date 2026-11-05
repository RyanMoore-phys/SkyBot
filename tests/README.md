# tests/

Standalone `__main__` scripts, not pytest. Each prints numbered contract lines and ends with `[name] ALL PASS`. `run_all.py` shells out to them in tiers.

    PYTHONPATH=. python tests/run_all.py unit|contract|legacy|categorical|all
    PYTHONPATH=. python tests/<group>/_<name>_smoke.py          # one suite

Suites are grouped by the **subsystem under test**, which mirrors the packages of `developmental_ai/` where one exists (reorganised 2026-10-28; file
names did not change, so a suite is still found by `_<name>_smoke`). Tests are queued on `main`; the development machine may run **fast CPU suites as a pre-flight** (owner, 2026-10-29: new suites before they are staged, and any other suite that runs in about a minute or less), recorded in the register of [ASS-013](../docs/assurance/ass-013-unattended-test-campaign.md) section 9. A local pass is necessary, not sufficient, and is never evidence for a decision.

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

The two RSSM recommendation suites are `world_model/_rssm_experiments_smoke.py`
(mechanisms, gradients, causal isolation and persistence) and
`campaign/_rssm_experiment_program_smoke.py` (schedule, measurement and invalid
evidence). Both are contract-tier tests. They start no environment or learning
pilot. Host learning/adoption evidence follows
[ASS-025](../docs/assurance/ass-025-rssm-experiment-protocol.md); results and pending
work are in [ASS-026](../docs/assurance/ass-026-rssm-experiment-implementation-findings.md).

`campaign/_campaign_stop_start_smoke.py` covers the owner stop and start, log durability, stranded supervisors and the status report (ASS-013 section 14).
`campaign/_rssm_efficient_program_smoke.py` adds ASS-025 Amendment 1 contracts
for shared controls, early futility, measured concurrency admission, isolated
costs, ten-seed power and per-arm failure/resume handling. Its 19 tests use CPU
fixtures; hardware and learning evidence still comes from the queued host stages.
