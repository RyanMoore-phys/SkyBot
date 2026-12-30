# Human Artificial Intelligence: SkyBot follows the path of human development

> **Document control:** [ADR-015](../README.md#decisions) · Decision · **State:** Accepted (owner, 2026-12-06); the project's mission and defined path · **Custodian:** Repository maintainer · Revision history: Git.

**Decision source.** The owner, 2026-12-06 (verbatim):

> "We can use much of what already exists such as MuJoCo and build ontop of it. We should honestly build worlds on how
> infants learn (not as a recommended from me but as the defined path to human-reasoning and intuiton for this project,
> slowly moving up in complexity until we arrive at games and potentially robots in the future. That is my plan with
> skybot. Literally creating a human from code. Thats what AI should be. Human Artificial intelligence not just AI.
> Please add this thorough the docs and make sure all future ai agents understand this and the project's goal through
> documentation being in order and presented immediately to AI to see."

## Decision

1. **The mission.** SkyBot is **Human Artificial Intelligence**: an attempt to create a human mind from code. Its
   reasoning and intuition are meant to grow the way a human's do, not to be engineered for a benchmark.
2. **The defined path.** SkyBot learns in **worlds built on how infants learn**, moving slowly up in complexity:
   - physical intuition from watching and touching a realistic, low-resolution physical world;
   - control of its own body: reaching, touching, grasping, sitting, crawling, walking;
   - acting on objects: push, pull, stack, use as tools;
   - then games;
   - potentially robots in the future.

   This is not one option among several. It is the path, and every plan is ordered along it
   ([GOV-035](../governance/gov-035-developmental-curriculum.md)).
3. **Build on what exists, verified first.** Physics is MuJoCo (installed and checked 2026-12-06). Infant bodies and
   senses build on published work such as MIMo, adapted to the project's stack. Nothing is adopted before it is
   verified: its licence, its versions, and that it runs here.
4. **Unchanged principles, now read through this mission:**
   - one brain and one learning process for every world, never reset between them;
   - learned, not declared;
   - only what a human body could sense: vision, sound, touch, proprioception, balance, never engine state;
   - checkpoints measure and are never rewards;
   - evidence read bottom-up ([ADR-010](adr-010-learning-evidence-is-read-bottom-up.md));
   - a known-good reference learner beside SkyBot on every rung
     ([GOV-034](../governance/gov-034-reference-anchored-foundation-ladder.md)).
5. **Games move later on the path.** ViZDoom, Minecraft, MiniGrid and Crafter stay as reference benchmarks that verify
   the learner works (GOV-034). They are not where SkyBot's reasoning is meant to come from. Doom and Minecraft as
   destinations come after the developmental stages.
6. **First person ONLY until self-recognition** (owner, 2026-12-06: "yes download MIMo and keep building D0. For more context, I think that the first world SkyBot sees should be first person. It shouldn't and wouldnt understand itself immediately, focus on first person ONLY. You can do third person later, only after we do first person + mirror tests like for determining if live creatures can recognize their own reflection. Understand?"):
   - SkyBot sees its world only through its own eyes, from its own head.
   - No view ever shows SkyBot from outside (a third-person camera, a top-down map with itself in it, a replay of
     itself) until it has passed **first-person self-recognition**: a mirror test and a mark test in its own
     first-person world, as used to ask whether animals recognise their own reflection (GOV-035 stage D4b).
   - SkyBot is not assumed to understand itself; it has to discover its own body, as an infant does.
   - Benchmark runs that verify the learner (GOV-034) use separate, throwaway brains, and may use the benchmark's own
     view. The developmental brain never sees them before D4b.

## Why

An agent that learns forever in any environment is the goal the project already had. A human is the one example of such
a learner. Humans build their reasoning from the bottom: a physical world first, through a body, with curiosity as the
drive and no score. Games skip that foundation and reward shortcuts. The project's own history shows it: most past
"progress" in games was the agent finding a way to be paid for doing nothing (CLAUDE.md section 6).

## Consequences

- **New senses and controls.**
  - Touch, proprioception and balance join vision and sound as first-class inputs.
  - Bodies need continuous joint control as well as discrete choices. SkyBot's continuous PPO path must be verified
    against a reference before a body rung reads (GOV-034).
- **New measures.** Development is judged the way infants are studied:
  - surprise at physically impossible events (violation of expectation);
  - contingency (does it discover what its own movements cause?);
  - motor milestones;
  - retention and plasticity across stages.

  A stage is passed by learning, never by a scripted skill.
- **Compute and patience.** Bodies learn slowly. The ladder discipline (3-seed screens, futility stops, the claim rule,
  no run longer than it needs) applies unchanged.
- **The foundation comes first.** No developmental result can be read until the policy learns and holds a simple choice
  (RES-019, GOV-034 R1). That work continues as stage 0. Stage D0 (physical surprise in the world model) can start in
  parallel, because it does not depend on the policy.

## Amendment 1 (owner, 2026-12-29): consciousness is the project's largest goal

The owner asked that "achieving consciousness for SkyBot" be written down as the largest goal of the project, with baselines taken from Butlin, Long et al. (2023), *Consciousness in Artificial Intelligence: Insights from the Science of Consciousness*
([arXiv:2308.08708](https://doi.org/10.48550/arXiv.2308.08708)).

- **The goal:** SkyBot comes to have the properties that the science of consciousness ties to being conscious, grown along the path above and shown by tests. The 14 properties, SkyBot's standing and the order of work are in [GOV-041](../governance/gov-041-consciousness-indicator-baselines.md).
- **What it is not:** a promise that it will be reached, or a claim that a system with all 14 feels anything. The paper itself sets no pass mark.
- **Unchanged:** the path, the order of its stages and every principle in the decision above. The properties are measured, never rewarded.

## Related records

- [GOV-035](../governance/gov-035-developmental-curriculum.md): the curriculum and its build plan.
- [GOV-034](../governance/gov-034-reference-anchored-foundation-ladder.md): the reference learner and benchmark rungs.
- [GOV-041](../governance/gov-041-consciousness-indicator-baselines.md): the largest goal and its baselines.
- [ADR-010](adr-010-learning-evidence-is-read-bottom-up.md): evidence read bottom-up.
- [ADR-011](adr-011-innate-capacities-and-diagnostic-reward.md): innate capacities.
- [RES-019](../research/res-019-ppo-code-audit-2026-12.md): the current foundation work.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-044](../assurance/ass-044-d0-physical-expectation.md): D0: does SkyBot's world model come to expect physics by watching?
- [ASS-045](../assurance/ass-045-d0b-novelty-control.md): D0b: is D0's surprise physics, or surprise at the never-seen?
- [ADR-016](adr-016-no-llm-written-weights-in-skybot.md): No weights written by a language model in a SkyBot brain
- [ADR-017](adr-017-world-model-rebuild.md): A new world model for SkyBot: objects, abstract prediction, learned from its own experience
- [GOV-037](../governance/gov-037-world-model-rebuild-plan.md): WM2: rebuilding SkyBot's world model after the infant mind
<!-- backlinks:end -->
