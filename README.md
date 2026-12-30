<div align="center">

# SkyBot

**An attempt to grow a human mind from code: one brain that starts like an infant, learns only from what it lives through, and never stops learning.**

[![CI](https://github.com/RyanMoore-phys/SkyBot/actions/workflows/ci.yml/badge.svg)](https://github.com/RyanMoore-phys/SkyBot/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.15](https://img.shields.io/badge/python-3.15-3776AB.svg?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Status: research](https://img.shields.io/badge/status-active%20research-orange.svg)](#where-it-stands)

No demonstrations, no scripted skills, no pretrained weights. It sees through its own eyes, moves, and has to find
out what its movements do.

[The goal](#the-goal) ·
[Highlights](#highlights) ·
[Where it stands](#where-it-stands) ·
[Architecture](docs/architecture/arc-001-architecture.md) ·
[November review](docs/assurance/ass-039-progress-and-error-review-2026-11.md) ·
[Working notes](CLAUDE.md)

</div>

> [!NOTE]
> This is an active research project, not a library. It has not yet finished a Doom level or learned to chop a tree
> in Minecraft, and this file says so on purpose. See [where it stands](#where-it-stands).

## Contents

- [The goal](#the-goal)
- [Highlights](#highlights)
- [Results we overturned ourselves](#results-we-overturned-ourselves)
- [Where it stands](#where-it-stands)
- [Principles](#principles)
- [Architecture](#architecture)
- [How a change is tested](#how-a-change-is-tested)
- [Games and environments](#games-and-environments)
- [Requirements](#requirements)
- [Quickstart](#quickstart)
- [Compute](#compute)
- [Documentation](#documentation)
- [Repository layout](#repository-layout)
- [Contributing](#contributing)
- [Citation](#citation)
- [License](#license)

---

## The goal

**Create a human mind from code.** Most AI is given what people already know, by reading what they wrote. SkyBot gets
none of that: it is meant to grow the way a child does, by living in a world, acting in it and learning from what
happens. We call this *Human Artificial Intelligence*
([ADR-015](docs/decisions/adr-015-human-artificial-intelligence-developmental-path.md)).

**The largest goal is consciousness.** No test can prove it, so we use the most careful yardstick we know: 14 properties
that scientific theories tie to consciousness, collected by Butlin, Long and colleagues in *Consciousness in Artificial
Intelligence: Insights from the Science of Consciousness* ([2023](https://doi.org/10.48550/arXiv.2308.08708)). By our own
reading, SkyBot today has 2 of them by the way it is built, 4 in part, 7 not, and 1 has never been measured. **We do not
claim that SkyBot is conscious,** and the paper is clear that having all 14 would not prove it. Each property, where
SkyBot stands and what would have to change:
[GOV-041](docs/governance/gov-041-consciousness-indicator-baselines.md).

One brain, never reset, is meant to climb through every stage:

| stage | what it has to learn |
|---|---|
| Watching | how a physical world behaves: things fall, things need support |
| Its own body | reaching, touching, sitting, crawling, walking |
| Objects | picking up, pushing, using; that a hidden thing is still there |
| Games | using what it already knows in worlds it has never seen |
| One day, robots | the same mind in the real world |

Today it is at the start: watching, and learning to reach. It sees only in first person, and has only the senses a
human body has. The stages and their measures are in
[GOV-035](docs/governance/gov-035-developmental-curriculum.md).

On the way there, the aim is an agent that learns forever, at the best quality it can, in any environment. The same learning
process runs in every stage. Benchmarks and checkpoints measure it; they are never the reward.

A change is judged by four things:

- how fast the agent learns a new environment;
- what it retains from old ones;
- whether it stays able to learn as it ages;
- whether there is a ceiling.

The project started as a Minecraft agent. Games, Minecraft included, are now later stages on the developmental path.
Until then they serve as benchmarks that check the learner works, each beside a known-good reference learner
([GOV-034](docs/governance/gov-034-reference-anchored-foundation-ladder.md)). Evidence is read bottom-up
([ADR-010](docs/decisions/adr-010-learning-evidence-is-read-bottom-up.md)).

---

## Highlights

### It teaches itself to reach, with no reward

<img src="assets/readme/reaching-first-person.gif" width="688" alt="Two views through SkyBot's own eye. Left, its first four told reaches: the hand ends 17 to 42 cm from the red ball. Right, its last four in the same life: the hand ends 1 to 2 cm from the ball.">

*What SkyBot sees, at the speed it lived. Left: the first four reaches of one life. Right: the last four of the same life,
about 10,000 movements later. This is one extra life recorded for this page, and the reaches were not picked by how they went.*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/reaching-dark.png">
  <img src="assets/readme/reaching-light.png" width="760" alt="Chart: SkyBot's hand ends 30 cm from the target at birth and 2 cm away after 9,000 movements. The same life with hardly any study stays near 30 cm.">
</picture>

SkyBot is born knowing nothing about its arm. It moves at random, studies what it lived, and then *imagines* what a
movement would do before making it. After 10,240 movements, under two hours, its hand ends 2 to 4 cm from the target.
The same life with hardly any study stays at about 30 cm. This held in 3 of 3 seeds
([GOV-038 §3.8.3](docs/governance/gov-038-learning-efficiency-plan.md)).

### What else holds up

| result | numbers | evidence |
|---|---|---|
| **It remembers what it no longer sees.** A cue is shown once, then hidden, and it must act on it later | Right about 99 % of the time in the seeds that learn; without the memory, always at chance (50 %) | **4 of 5 seeds: a full claim, independently audited** ([GOV-036](docs/governance/gov-036-working-memory-plan.md)) |
| **It finds a cause 30 seconds back.** It looks through a diary of its own life | Its first guess is right 88 to 95 % of the time; the most recent, the most surprising or a random event is right 0 to 6 % | 3 of 3 seeds, a screen ([GOV-039 §8.17](docs/governance/gov-039-looking-back-plan.md)) |
| **It learns some physics just by watching.** Impossible events surprise it more than possible ones it has never seen | It expects things to fall and to need support; an untrained model expects neither | 9 of 9 fresh seeds ([GOV-037 §5.6](docs/governance/gov-037-world-model-rebuild-plan.md)) |

**Read these with their limits.** The arm has two joints, and the target is told to SkyBot as a posture to feel for, not
found by eye. When SkyBot looks back, what it notices is learned, but the way it counts causes is a fixed method we wrote.
A screen of three seeds is an early result, not proof. All of it runs on one 8 GB graphics card.

## Results we overturned ourselves

- **"It understands physics": 94 to 100 % on our first test.** We then added a fairer comparison, events that are possible
  but new. Most of the result was surprise at anything unfamiliar
  ([ASS-045](docs/assurance/ass-045-d0b-novelty-control.md)). The world model was rebuilt, and the table above uses the
  fairer test.
- **Months of "failed" experiments.** A standard reference learner, run beside SkyBot on the same game, showed that SkyBot's
  default policy could not learn at all. Every behaviour result before 26 November 2026 was withdrawn as unmeasurable
  ([ASS-037](docs/assurance/ass-037-default-path-audit-and-reference-test.md)).
- **"Progress" that was being paid for nothing:** staring at the sky, sitting in a trade menu, or attacking a tree it could not
  reach. Changes are now judged by what SkyBot does, never by its reward
  ([November review](docs/assurance/ass-039-progress-and-error-review-2026-11.md)).

---

## Where it stands

As of December 2026, written plainly:

- **The policy problem was found and fixed.** For most of 2026 the default policy read only the world model's
  fixed features and could not learn even ViZDoom's simplest task. This was found on 25 November by comparing
  SkyBot with a standard reference learner on the same game. Every behaviour result before then measured a learner
  that could not learn, so those results are unmeasurable rather than failures.
- **The `hybrid` policy learns, and is now the default** (owner, 2026-12-10). It has its own image encoder beside
  the world model's latent. On the fixed learner it learns ViZDoom `basic` in 4 of 4 seeds, where the old default
  (the latent alone) failed 0 of 3 ([GOV-036](docs/governance/gov-036-working-memory-plan.md) section 6.1). The
  world model itself is unchanged and still learns only by predicting; reward never reaches it.
- **The learner's instability was found and fixed** (December). Too many large update steps per sample flipped
  learned choices; calmer settings (minibatch 256, 4 epochs) hold what is learned, confirmed in 5 of 5 seeds over a
  maze, then `basic`, then the maze again ([RES-019](docs/research/res-019-ppo-code-audit-2026-12.md) section 8).
- **Memory works over short delays.** The working memory (`policy.memory: lstm`) has been the default since 15 December.
  Longer delays are not solved yet ([GOV-036](docs/governance/gov-036-working-memory-plan.md)).
- **A new world model, WM2, is the default** (18 December). It sees the world as a few things that persist, and learns
  only by predicting. It has not learned that a hidden thing is still there; that is now to be learned by acting
  ([GOV-037](docs/governance/gov-037-world-model-rebuild-plan.md)).
- **Reaching for a ball it has to find by eye** works in some brains only
  ([GOV-038](docs/governance/gov-038-learning-efficiency-plan.md) section 3.9).
- **Learning from its own guesses about causes** works in 1 of 3 seeds: with less study, a third to two thirds of its
  guesses are wrong ([GOV-039](docs/governance/gov-039-looking-back-plan.md) section 8.20).
- **The current problem is sight.** About one brain in three never comes to see something small, such as the ball, and
  very long studies sometimes collapse. These are two separate faults, both under test (GOV-038 sections 3.10.6 to 3.15).
- **No permanent brain exists yet.** Every brain so far is a throwaway. The first one that is kept waits for its
  safeguards: whole saves, a pause at any time, backups and security ([GOV-040](docs/governance/gov-040-ready-for-birth-plan.md)).
- **No outside knowledge in the brain:** weights written by a language model or any other outside model are never
  used in a SkyBot brain ([ADR-016](docs/decisions/adr-016-no-llm-written-weights-in-skybot.md)).
- **Firm findings so far:**
  - a larger share of new data in replay helps;
  - replay windows that cross episode boundaries help;
  - a brain that has toured other games learns a new one worse because of its old replay memory, not its
    weights.

---

## Principles

**Learned, not declared.** Meaning, skills, goals and checkpoints are earned from experience, never scripted.
`tests/policy/_no_scripted_skills_smoke.py` fails the build if a scripted macro appears.

**One universal brain, one learning process.** Every reward term, world-model loss and drive runs the same way in
every game, with no `if game == ...` branches. A term that would need engine state is re-derived from pixels,
sound, the agent's own senses and its buttons.

**No engine reads.** The agent is rewarded only for things a player could perceive. Adding a game means writing a
game interface and a checkpoint detector, nothing more.

**Senses, not meanings.** A sense reports a physical quantity without naming it. A meaning classifies, and meanings
are used only for evaluation: the agent is never handed a label it did not earn.

**Rewards that pay for nothing are bugs.** Before a reward term is added, four questions get answered:

- which channel does it pay into?
- is that channel gated?
- does it survive occlusion?
- what does it pay while the agent does nothing?

---

## Architecture

```mermaid
flowchart LR
  ENV["Game<br/>pixels · sound · buttons"]
  SENS["Senses + spatial memory<br/><i>report, never classify</i>"]
  WM["WM2 world model<br/>things that persist, several steps ahead"]
  RB["Replay memory"]
  DRV["Intrinsic drives<br/>curiosity · learning progress · appraisal"]
  REW["Reward assembly<br/>channel-gated"]
  POL["PPO policy<br/>hybrid: own CNN + world-model latent"]

  ENV --> SENS --> WM
  ENV --> RB --> WM
  WM -->|prediction error| DRV --> REW --> POL
  WM -->|latent| POL
  ENV -->|frame| POL
  POL -->|actions| ENV
```

One loop, `developmental_ai/core/developmental_loop.py`, owns stepping, reward assembly and training. The
[architecture document](docs/architecture/arc-001-architecture.md) has the full picture.

| piece | where | role |
|---|---|---|
| WM2 world model | `world_model/wm2.py` | predicts what its slots, the picture and the body do next ([ADR-017](docs/decisions/adr-017-world-model-rebuild.md)); the older RSSM (`world_model/rssm.py`) is kept as the control |
| Replay memory | `world_model/`, `memory/` | what the world model trains from |
| PPO actor-critic | `policy/` | chooses actions; default `policy.arch: hybrid` (own CNN beside the detached latent); working memory `policy.memory: lstm`, on by default ([GOV-036](docs/governance/gov-036-working-memory-plan.md)) |
| Body planner | `policy/body_planner.py` | moves the body by imagining first; off by default |
| Curiosity and learning progress | `curiosity/` | intrinsic drives |
| Affect | `affect/` | learned appraisal of events ([ADR-012](docs/decisions/adr-012-affective-memory-principles.md)) |
| Senses and spatial memory | `sensors/`, `spatial/` | transducers that report, never classify |
| Game interfaces | `environments/` | Doom, gym games, small worlds, Crafter, Minecraft |
| The loop | `core/developmental_loop.py` | owns everything above |

Paths are relative to `developmental_ai/`.

---

## How a change is tested

- Every new behaviour sits behind a switch that is off by default. Each change makes one difference.
- **A dry run first.** It checks that the switch had its effect, using a counter, not just that it was configured.
- **A positive control.** Before a wave that teaches the policy is read, a control run on the same code must still learn.
- **Every job must be able to tell something new.** Gates and controls are tried on existing records before anything waits
  for them.
- **A three-seed screen.** Arms that don't lean favourably stop for futility. Seeds 4 and 5 run only for an arm
  that does.
- **An A/A twin.** The same arm on other seeds measures how much runs differ by chance.
- **The claim rule.** A behaviour claim needs at least 4 of 5 one-hour seeds favourable beyond that chance level
  ([ASS-007](docs/assurance/ass-007-adaptability-evaluation-protocol.md)).
- Predictions are written into the protocol before any result, and nulls and negatives are recorded as such.

---

## Games and environments

| environment | where | used for |
|---|---|---|
| Small physical worlds in MuJoCo: a reaching arm, a play world, a room of buttons and lamps | `tools/devworld/` | the developmental path: body, curiosity, looking back |
| ViZDoom scenarios: `basic`, `defend_the_center`, `my_way_home` | `tools/reftest/vizdoom_scenario_env.py` | the reference ladder, run against a stable-baselines3 reference learner |
| Cue T-maze | `tools/reftest/cue_tmaze_env.py` | the memory question |
| Gym games shown as pixels: CartPole, FrozenLake, CliffWalking, Taxi and others | `configs/games/gym/` | memory and replay findings |
| Small purpose-built worlds: hazard, door, gift, chaser and others | `configs/games/minimal/` | single-mechanism tests |
| Doom (Freedoom) | `configs/games/doom*.yaml` | on hold until the reference ladder passes |
| Crafter, Minecraft (MineRL) | `configs/crafter.yaml`, `configs/minecraft_skybot.yaml` | the original targets |

No game file is in this repository. See [`roms/README.md`](roms/README.md) for where each one comes from;
`scripts/fetch_roms.sh` fetches Freedoom.

---

## Requirements

| | needed for | notes |
|---|---|---|
| Python 3.15 | everything | pinned 2026-12-10 after the matched learning check passed ([OPS-012 section 12](docs/operations/ops-012-slurm-cluster.md)); 3.10 only for MineRL |
| PyTorch | everything | CPU is enough for the test suites |
| ViZDoom | Doom and the reference ladder | `pip install vizdoom` |
| MuJoCo | the developmental worlds (D0 onward) | in `requirements.txt`; headless rendering needs `MUJOCO_GL=egl` |
| NVIDIA GPU, 8 GB | training | see [Compute](#compute) |
| MineRL + Java, a Paper server | Minecraft only | [OPS-003](docs/operations/ops-003-minerl-build.md), [OPS-002](docs/operations/ops-002-game-server.md) |
| Ollama | optional | a local vision-language model, off by default |

The unit and contract tests need only Python and `requirements.txt`: no GPU, no game.

---

## Quickstart

```bash
git clone https://github.com/RyanMoore-phys/SkyBot.git
cd SkyBot
python3.15 -m venv venv && ./venv/bin/pip install -r requirements-py315.lock.txt   # exact tested versions
# or the looser floors: ./venv/bin/pip install -r requirements.txt

PYTHONPATH=. ./venv/bin/python tests/run_all.py unit
PYTHONPATH=. ./venv/bin/python tests/run_all.py contract
```

Tests are standalone `__main__` scripts, not pytest. Each prints numbered contract lines and ends with
`[name] ALL PASS`.

A **unit** failure is a bug in a function. A **contract** failure means a design claim stopped holding. Its
docstring names the incident and the numbers behind it, so a red contract is a finding, not a chore.

Training and the reference tests do not run on a laptop. See
[`docs/operations/ops-006-replication.md`](docs/operations/ops-006-replication.md).

---

## Compute

All of this runs on a small home lab:

- **One training host:** an 8 GB GPU, 32 threads and 40 GB of RAM. It runs the GPU work and real-time Doom.
- **A Slurm cluster:** four machines, the training host included, that run CPU work and the reference-test waves
  ([OPS-012](docs/operations/ops-012-slurm-cluster.md)).

The GPU's 8 GB limits how many runs fit at once (about 1.5 to 3.7 GB each), and runs are sized to where
learning shows rather than run long by default. When a change needs more compute, the order is: shrink the model,
then the number of streams, then the stepping rate
([ADR-005](docs/decisions/adr-005-compute-pressure-order.md)).

---

## Documentation

Start with the [documentation index](docs/README.md). It is the register of every controlled document, with its
status, naming rules and upkeep rules.

| collection | use it for |
|---|---|
| [`docs/assurance/`](docs/assurance/) | test protocols and their results; the November review is ASS-039 |
| [`docs/decisions/`](docs/decisions/) | accepted design decisions |
| [`docs/governance/`](docs/governance/) | plans, objectives, audits |
| [`docs/architecture/`](docs/architecture/) | system design and the universal-game interface |
| [`docs/research/`](docs/research/) | proposals and the policy-improvement register |
| [`docs/operations/`](docs/operations/) | replication, deployment, the cluster, monitoring |
| [`docs/foundation/`](docs/foundation/) | shared assumptions, contracts and registers |
| [`docs/security/`](docs/security/) | security policy and reporting |
| [`CLAUDE.md`](CLAUDE.md) | working notes: current state, standing rules, lessons |

`CLAUDE.md` is written for coding agents, but it is also the quickest way for a person to learn the current state
and why each rule exists. Its full history to 30 November 2026 is kept in
[`legacy/CLAUDE-2026-11-30.md`](legacy/CLAUDE-2026-11-30.md).

---

## Repository layout

```
developmental_ai/     the agent
  core/               the loop that owns everything
  world_model/        WM2, the RSSM (control) and replay
  policy/             PPO actor-critic
  curiosity/ affect/  intrinsic drives and appraisal
  sensors/ spatial/   senses and spatial memory
  environments/       game interfaces
configs/              universal.yaml (the brain) and games/ (one file per game)
tools/                campaign driver, reference-test harness (tools/reftest/), scoring
tests/                standalone unit and contract suites, by group
scripts/              provisioning, deploy, launch
docker/               CI runner and monitoring stacks
docs/                 controlled documents (see above)
assets/               pictures used by this file and the documents
legacy/               retired code and records, kept for reference
roms/                 game files (gitignored; README only)
```

---

## Contributing

See the [contributor and change guide](docs/governance/gov-007-contributor-and-change-guide.md) and the
[security policy](docs/security/sec-001-security-policy.md).

CI runs on GitHub-hosted runners for every push and pull request. Deployment workflows run on a self-hosted runner,
start only by hand or from this repository, and cannot be reached by a fork's pull request. An outside
contributor's pull request waits for approval before any workflow runs.

If you change a reward term, say in the PR what it pays while the agent does nothing. That question has caught more
bugs here than any other.

---

## Citation

```bibtex
@software{moore_skybot,
  author = {Moore, Ryan},
  title  = {SkyBot: growing a human mind from code},
  year   = {2026},
  url    = {https://github.com/RyanMoore-phys/SkyBot}
}
```

The baselines of the largest goal come from this report. Please cite it, not SkyBot, for the indicator properties:

```bibtex
@misc{butlin2023consciousness,
  title         = {Consciousness in Artificial Intelligence: Insights from the Science of Consciousness},
  author        = {Butlin, Patrick and Long, Robert and Elmoznino, Eric and Bengio, Yoshua and Birch, Jonathan and
                   Constant, Axel and Deane, George and Fleming, Stephen M. and Frith, Chris and Ji, Xu and
                   Kanai, Ryota and Klein, Colin and Lindsay, Grace and Michel, Matthias and Mudrik, Liad and
                   Peters, Megan A. K. and Schwitzgebel, Eric and Simon, Jonathan and VanRullen, Rufin},
  year          = {2023},
  eprint        = {2308.08708},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  doi           = {10.48550/arXiv.2308.08708}
}
```

---

## License

MIT; see [`LICENSE`](LICENSE). Games and their dependencies (ViZDoom, Freedoom, MineRL and the Minecraft client)
carry their own terms; this licence covers the code in this repository only.
