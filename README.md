<div align="center">

# Developmental AI — SkyBot

**A curiosity-driven neurosymbolic reinforcement-learning agent that learns Minecraft from scratch.**

[![CI](https://github.com/RyanMoore-phys/Developmental-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/RyanMoore-phys/Developmental-AI/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776AB.svg?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Status: research](https://img.shields.io/badge/status-active%20research-orange.svg)](#the-standing-principle)

No demonstrations, no videos, no recipe book, no reward for things a human
thinks are important. It gets pixels and buttons, and has to find out what
they do.

[Architecture](docs/architecture/arc-001-architecture.md) ·
[Replication](docs/operations/ops-006-replication.md) ·
[Operations](docs/operations/ops-005-operations.md) ·
[Incident record](CLAUDE.md)

</div>

> [!NOTE]
> **Current scope (branch `Adjustments`, 2026-10-25).** This branch develops the human-like learning program
> ([GOV-008](docs/governance/gov-008-human-like-learning-motivation.md)) on a single universal brain
> ([ADR-004](docs/decisions/adr-004-retire-the-legacy-brain-on-this-branch.md)); Doom is the development proxy and Minecraft is the target game,
> returning after Doom. The Minecraft-only description in this file is the project's original motivation and is kept as history.

> [!NOTE]
> This is an active research project, not a library. The headline objective —
> chopping a tree — **has not been learned yet**, and the README says so on
> purpose. See [the standing principle](#the-standing-principle).

## Contents

- [The standing principle](#the-standing-principle)
- [Architecture](#architecture)
- [What's inside](#whats-inside)
- [Requirements](#requirements)
- [Quickstart](#quickstart)
- [Hardware](#hardware)
- [Documentation](#documentation)
- [Repository layout](#repository-layout)
- [Contributing](#contributing)
- [Citation](#citation)
- [License](#license)

---

## The standing principle

> **Meaning and skill are earned from experience, never declared.**

This is a constraint, not a slogan. The build fails if a scripted macro appears
in the config — `tests/policy/_no_scripted_skills_smoke.py` enforces it. If you think
you need to hand the agent a "chop tree" primitive, the answer is no, and the
test will say so.

The honest consequence: **chopping a tree has never been learned.** Across the
project's history, 399 blocks broken produced exactly 1 log; a later run reached
13,305 breaks and 35 logs, with every log-related skill still at 0/20. Most
apparent "progress" turned out to be the agent finding a way to get paid for
doing nothing — staring at the sky (96% of its drive), sitting in a villager's
trade menu (77% of its income), holding attack against an unreachable trunk.

That scoreboard is kept deliberately visible. It is the point of the project,
and it is why every reward change here is judged against block counts rather
than against the reward number — which has been wrong every single time.

---

## Architecture

```mermaid
flowchart LR
  ENV["Minecraft (MineRL)<br/>pixels · inventory · buttons"]
  SENS["Sensor bus + spatial memory<br/><i>report, never classify</i>"]
  WM["RSSM world model<br/>DreamerV3-style"]
  CUR["Curiosity<br/>ICM · learning progress · imagination"]
  VIS["Vision magnet + fovea"]
  VLM["Local VLM (optional)<br/>symbol grounding"]
  KG["Knowledge graph"]
  REW["Reward assembly<br/>channel-gated"]
  POL["PPO actor-critic<br/>+ options / skills"]

  ENV --> SENS --> WM
  WM -->|prediction error| CUR --> REW
  ENV --> VIS --> REW
  VIS --> VLM --> KG
  REW --> POL
  WM -->|latent state| POL
  POL -->|actions| ENV
```

Everything above is owned by one loop, `core/developmental_loop.py`. See
[`docs/architecture/arc-001-architecture.md`](docs/architecture/arc-001-architecture.md) for streams, subsystems and the
full reward structure.

---

## What's inside

| piece | where | role |
|---|---|---|
| DreamerV3-style RSSM world model | `world_model/rssm.py` | predicts latents; the substrate for imagination |
| PPO actor-critic | `policy/actor_critic.py` | the shared policy every skill copies from |
| Options / SMDP | `policy/options.py` | skills as temporally-extended actions |
| ICM + learning-progress curiosity | `curiosity/` | the intrinsic drive |
| Imagination curiosity | `curiosity/imagination_curiosity.py` | the drive that survives a mastered world |
| Vision magnet + fovea | `llm/vision_scaffold.py` | curiosity-ranked visual seeking |
| Local VLM (optional) | `llm/vlm_symbolizer.py` | symbol grounding from pixels |
| Knowledge graph | `knowledge_graph/` | asserted and retracted facts |
| Sensor bus | `sensors/` | transducers that report, never classify |
| Spatial memory | `spatial/` | egocentric occupancy, successor map |
| The loop that owns all of it | `core/developmental_loop.py` | reward assembly, stepping, training |

Two design rules worth knowing before reading the code:

**Senses vs meanings.** A sense is a transducer reporting a physical quantity
without naming it; a meaning classifies. Senses may feed the policy. Meanings
are evaluation-only — the agent is never handed a label it did not earn.

**Reward channels are not interchangeable.** `intrinsic` is zeroed while a GUI
is open; any penalty placed there is erased exactly when it is needed. Before
adding a reward term you must answer: which channel, is it gated, does it
survive occlusion, and what does it pay while the agent does nothing?

---

## Requirements

| | needed for | notes |
|---|---|---|
| Python 3.9+ | everything | use a venv; system Python lacks the deps |
| PyTorch | everything | CPU is enough for the test suites |
| MineRL + Java | training | built from source; see [`docs/operations/ops-003-minerl-build.md`](docs/operations/ops-003-minerl-build.md) |
| A Minecraft (Paper) server | training | see [`docs/operations/ops-002-game-server.md`](docs/operations/ops-002-game-server.md) |
| NVIDIA GPU, 8 GB+ | training | see [Hardware](#hardware) |
| Ollama | optional | serves the local VLM for symbol grounding |

The unit and contract test tiers need only Python and the packages in
`requirements.txt` — no GPU, no Minecraft.

---

## Quickstart

```bash
git clone https://github.com/RyanMoore-phys/Developmental-AI.git
cd Developmental-AI
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt

PYTHONPATH=. ./venv/bin/python tests/run_all.py unit       # ~3s
PYTHONPATH=. ./venv/bin/python tests/run_all.py contract   # ~10s
```

Tests are standalone `__main__` scripts, not pytest. Each prints numbered
contract lines and ends with `[name] ALL PASS`.

The two tiers mean different things. A **unit** failure is a bug in a function.
A **contract** failure means a design claim stopped holding — those docstrings
name the live incident and the measured numbers, and one going red is a
finding, not a chore.

Training does not run on a laptop. See **[`docs/operations/ops-006-replication.md`](docs/operations/ops-006-replication.md)**.

---

## Hardware

The reference deployment is deliberately modest, and every number below was
measured rather than estimated:

| | reference | note |
|---|---|---|
| GPU | 8 GB VRAM | tight. The world model peaks near 6.7 GB in fp32 |
| RAM | 16 GB | forced `batch_size` 16 → 8 and made a local 3B VLM unaffordable |
| Disk | 256 GB | all brain state lives here, unbacked |
| CPU | 6 cores | the Minecraft clients compete with torch |

**Throughput is the binding constraint**, not capability: ~0.6 environment
steps/second against a ~10/s ceiling, which makes the configured 4M-step budget
roughly 77 days. Spend better hardware on throughput first.

---

## Documentation

Start with the [documentation control index](docs/README.md), which is the
register of canonical documents, their status, naming rules, and maintenance
requirements.
The index links to the [security policy](docs/security/sec-001-security-policy.md),
[contributor and change guide](docs/governance/gov-007-contributor-and-change-guide.md),
[decision records](docs/decisions/), and [claims and evidence register](docs/governance/gov-005-claims-evidence-register.md).

| collection | use it for |
|---|---|
| [`docs/governance/`](docs/governance/) | research roadmap, next objectives, audit findings, and improvement planning |
| [`docs/architecture/`](docs/architecture/) | system design, flow maps, infrastructure, and universal-game architecture |
| [`docs/operations/`](docs/operations/) | replication, deployment, runtime operations, CI, and monitoring |
| [`docs/assurance/`](docs/assurance/) | evaluation protocols, audits, system reports, and verification plans |
| [`docs/research/`](docs/research/) | current research questions, proposals, and experiment plans |
| [`docs/foundation/`](docs/foundation/) | assumptions, A/B protocol, milestones, and telemetry inventories |
| [`docs/decisions/`](docs/decisions/) | accepted design decisions and their consequences |
| [`docs/security/`](docs/security/) | security policy, threat model, and reporting process |
| [`CLAUDE.md`](CLAUDE.md) | agent-facing working rules and the chronological incident record |

If you read only one supporting document, make it `CLAUDE.md`. It is written
for coding agents working on this repo, but it is the most useful thing here
for a human too: every rule in it exists because something broke.

---

## Repository layout

```
developmental_ai/     the agent
  core/               the loop that owns everything
  world_model/        RSSM, replay buffer
  policy/             actor-critic, options
  curiosity/          ICM, learning progress, imagination
  sensors/  spatial/  slots/   perception and memory
  environments/       Minecraft adapter (the only engine-specific file)
  infra/              gates, ledger, empowerment, advisor
configs/              minecraft_skybot.yaml is the one that matters
tests/                standalone contract + unit suites
scripts/              provisioning, deploy, launch, exporters
docker/               CI runner and monitoring stacks
docs/                 everything above
  governance/         controlled plans, objectives, audits
  architecture/       system and integration design
  operations/          setup and runtime procedures
  assurance/           protocols, audits, and reports
  research/             proposals and experiment plans
  foundation/           shared assumptions, contracts, and registers
  decisions/            durable architecture decision records
  security/             security policy and threat model
```

---

## Contributing

See the controlled [contributor and change guide](docs/governance/gov-007-contributor-and-change-guide.md)
for documentation, evidence, decision, and security practices.

CI runs on GitHub-hosted runners for every push and pull request. Deployment
workflows run on a self-hosted runner and are gated to the upstream repository
— a fork's pull request cannot reach it.

If you change a reward term, say in the PR what it pays while the agent does
nothing. That question has caught more bugs here than any other.

---

## Citation

If this work is useful in your research, please cite the repository:

```bibtex
@software{moore_developmental_ai,
  author = {Moore, Ryan},
  title  = {Developmental AI — SkyBot: a curiosity-driven agent that learns Minecraft from scratch},
  year   = {2026},
  url    = {https://github.com/RyanMoore-phys/Developmental-AI}
}
```

---

## License

MIT — see [`LICENSE`](LICENSE).

The MineRL dependency and the Minecraft client it builds carry their own terms;
this licence covers the code in this repository only.
