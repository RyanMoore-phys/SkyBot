# A new world model for SkyBot: objects, abstract prediction, learned from its own experience

> **Document control:** [ADR-017](../README.md#decisions) · Decision · **State:** Accepted (owner, 2026-12-16) · **Custodian:** Repository maintainer · Revision history: Git.

**Decision source.** The owner, 2026-12-16, after D0b ([ASS-045](../assurance/ass-045-d0b-novelty-control.md)) showed that
SkyBot's surprise at impossible events is mostly surprise at the never-seen (gravity physics-like in 3 of 3 brains,
object permanence in 0 of 3):

> "Lets focus on combining the best aspects of the middle path and large overhaul path ... this will not be behind a
> 'default off switch' this is an actual change we will be working towards because currently SkyBot is not learning well
> at all. Remember, we want to mimic the learning of the human mind as much as possible in every possible aspect."

> "If infants seek out 'learnable surprise' then please include suprise-based drives. No current brain can carry over is
> fine right now (for older brains) once we get a working brain that we can use for experiments then continuously learn
> from that new and improved brain. ... if everything needs to be rebuilt and rechecked then that must be so (in very short
> verification tests), we built too many mechansims ontop of a model that didn't work, those are the consequences. Keep
> the old world model runnable during development as the control but not as a default-on, the new brain or
> implementations is automatically the default but we cannot move based it onto another step without proven equivalence
> or satsifactory results from the new brain for specific changes. I don't want to keep the old brain because it is
> fundamentally flawed in may ways."

## Context

Three findings point at the same cause, the world model's objective (predict and redraw the next frames, compressed
through a categorical sample):

1. **D0b:** surprise follows visual novelty; a hidden ball is not expected to come back (permanence 0 of 3).
2. **The T-maze ([ASS-041](../assurance/ass-041-latent-memory-cue-tmaze.md) 8.2):** a small cue never reaches the world
   model's memory h; it is lost in the sample. The policy LSTM ([GOV-036](../governance/gov-036-working-memory-plan.md))
   works around this on the policy side only.
3. **The policy ([ASS-037](../assurance/ass-037-default-path-audit-and-reference-test.md)):** every policy that read the
   world model's features alone failed to learn; `hybrid` learns because it has its own encoder.

A world model that keeps what covers many pixels and drops what is small, hidden or only important later cannot be the
foundation of a human-like mind ([ADR-015](adr-015-human-artificial-intelligence-developmental-path.md)). This is a
design limit, not a bug found in code.

## Decision

1. **SkyBot gets a new world model ("WM2")**, designed after human development and chosen by evidence, not assumed. The
   plan, every change with its benefits, costs and reasons, and the timeline are in
   [GOV-037](../governance/gov-037-world-model-rebuild-plan.md). Its parts:
   - object slots that persist through occlusion (infant "object files");
   - prediction of the future in an abstract space, several steps ahead;
   - blurry-to-sharp vision;
   - predictions conditioned on its own actions (an efference copy);
   - surprise per object;
   - memory at several timescales;
   - touch and body sense joined to the objects.
2. **The design is chosen on a reference bench first** ([ASS-046](../assurance/ass-046-wm2-reference-bench.md), GOV-037 P1):
   small from-scratch models on SkyBot's own D0 clips show which pieces carry the physics before the full build.
3. **WM2 is the default as soon as it is built** (GOV-037 P2). This overrides, for this program only, the standing rule
   "every new behaviour behind a default-off switch". The old world model (the RSSM) stays runnable as
   `world_model.kind: rssm_v1`, **as the control only, never the default**. It is deleted from the live code after WM2
   passes its claim gate (GOV-037 P4); git keeps it.
4. **No step without evidence.** Each phase of GOV-037 has a gate: a WM2 change moves on only after proven equivalence
   (where it should not change behaviour) or a satisfactory result against the control (where it should).
5. **Everything built on the old world model is re-verified with very short tests or retired** (GOV-037 section 6).
   Mechanisms that are off by default and depend on it are retired unless a phase needs them. Mechanisms that are on are
   re-verified on WM2; a mechanism that fails is rebuilt or removed.
6. **No current brain carries over.** The first WM2 brain to pass GOV-037 P4 becomes the continuing SkyBot brain, and from
   then on it is never reset: it learns continuously through every later stage (ADR-015's "one brain, never reset" starts
   there).
7. **A learning-progress drive is approved**: SkyBot is drawn to what it is getting better at predicting ("learnable
   surprise", as infants are), on WM2's own prediction errors (GOV-037 C-8). This is universal and learned. It does not
   revive the rejected surprise-times-agency drive or any hard-wired cue (CLAUDE.md section 2).
8. **Unchanged:** [ADR-016](adr-016-no-llm-written-weights-in-skybot.md) (no outside-model weights or pretrained features,
   which rules out the usual pretrained-feature slot models); first person only (ADR-015 item 6); one learning process for
   every game; rewards only as a player could get them.

## Consequences

- Earlier results measured on the old world model (D0, D0b, the T-maze probes, the reward screens, the memory claim, the
  fixed-learner checks) stay true of that model. Those that matter are re-run on WM2 as short checks (GOV-037 section 6).
- Compute: WM2 costs more per step; budgets are re-sized from dry runs. Tests are combined into single runs wherever
  possible (GOV-037 section 8).
- It is research: a phase can end in an honest null, and the plan says what follows each outcome.
- **Ordering:** learner reliability (the policy) comes first wherever it would change WM2's results (GOV-037 P0).

## Related

- [GOV-037](../governance/gov-037-world-model-rebuild-plan.md): the plan, the changes and the timeline.
- [ASS-046](../assurance/ass-046-wm2-reference-bench.md): the reference bench (P1).
- [GOV-035](../governance/gov-035-developmental-curriculum.md): the developmental stages WM2 serves.
- [ASS-045](../assurance/ass-045-d0b-novelty-control.md), [ASS-044](../assurance/ass-044-d0-physical-expectation.md): the findings behind it.
- [GOV-036](../governance/gov-036-working-memory-plan.md): the policy's working memory, which stays.
