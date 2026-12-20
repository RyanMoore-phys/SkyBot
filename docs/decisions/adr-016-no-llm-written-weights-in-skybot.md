# No weights written by a language model in a SkyBot brain

> **Document control:** [ADR-016](../README.md#decisions) · Decision · **State:** Accepted (owner, 2026-12-10) · **Custodian:** Repository maintainer · Revision history: Git.

**Decision source.** The owner, 2026-12-10, after discussing a friend's side project in which a large language model
(Claude, Grok, Codex and the like) programs a network's weights directly ("weight-space programming"), giving better
early performance than training from random weights, much like pre-training:

> "we should not include the LLM writing weights unless its for a benchmark test far down the road once we have a working
> design but not for a SkyBot brain. ... please record this docs for future ai agents or editors and explain thoroughly
> why."

## Decision

1. **No SkyBot brain ever starts from, or is edited towards, weights that a language model (or any other outside model)
   wrote, generated or chose.** This covers the world model, the policy, the working memory ([GOV-036](../governance/gov-036-working-memory-plan.md)),
   skills, and every other learned part of the one brain, at any stage. It also covers indirect routes that amount to the
   same thing: distilling an outside model's knowledge into the brain, initialising from an outside model's features, or
   an LLM editing the brain's checkpoint.
2. **The only allowed use is a benchmark test, far down the road, once SkyBot has a working design.** Such a test runs
   on a separate, throwaway benchmark brain ([GOV-034](../governance/gov-034-reference-anchored-foundation-ladder.md) treats
   benchmark brains as separate and disposable), is labelled as such, and is never loaded into, merged with or used to
   seed the SkyBot brain. Running it is the owner's call at that time.
3. **What stays allowed** (it is not "written weights"):
   - **Standard initialisation** (random weights with the usual scaling, such as orthogonal initialisation). It carries
     no knowledge.
   - **Innate structure:** the network's shape and learning rules (convolutional vision, recurrent memory, the policy's
     LSTM). These make learning easier without saying what to learn, as a genome does.
   - **SkyBot's own earlier experience:** what the brain learned in an earlier stage (for example the D0 watching phase,
     [GOV-035](../governance/gov-035-developmental-curriculum.md)) is its own knowledge, so it carries forward. That is the
     permitted form of "pre-training".
   - **Body reflexes** of a future infant body (D2) are a separate question, decided by the owner when D2 is designed;
     this record neither allows nor forbids them.

## Why

The idea has real merit: babies do not start from random weights. Evolution gives them reflexes, a preference for faces
and rhythm generators that later become walking, and better starting points do speed early learning. The decision is not
that instinct is wrong. It is that weights written by a language model are the wrong source of instinct for this project,
for four reasons.

1. **It breaks "learned, not declared"** (CLAUDE.md section 2). Meaning, skill and knowledge must be earned from
   SkyBot's own first-person experience ([ADR-015](adr-015-human-artificial-intelligence-developmental-path.md)). A language
   model's weights carry human knowledge learned from text, which SkyBot never experienced. It is the same kind of
   shortcut as a hard-wired cue ("a red flash means pain"), which the owner already rejected, and harder to see: nobody
   can say exactly what knowledge was put in.
2. **It would make the measurements meaningless.** The developmental stages ask what SkyBot learns from experience,
   for example whether its world model comes to expect physics by watching (D0, [ASS-044](../assurance/ass-044-d0-physical-expectation.md)).
   If the starting weights already held a language model's idea of physics, a pass could no longer be told apart from
   what was put in. The same holds for every rung beside the reference learner.
3. **Faster at first is not better over a lifetime.** The end goal is a brain that learns forever. Published work on
   warm-starting (for example Ash and Adams, 2020) and on loss of plasticity finds that a network started from another
   solution can generalise and adapt worse later than one trained from a fresh start. An early gain can cost exactly the
   lifelong learning SkyBot is for, so a result that is better "for the very first steps" says little about a lifetime.
4. **Evolution passes on rules, not knowledge.** A genome is far too small to spell out a brain's connections (the
   "genomic bottleneck", Zador, 2019). What it passes on is wiring rules, learning rules and body reflexes, mostly free of
   content. A language model writing specific weights is closer to downloading memories than to inheriting instincts. The
   project's form of instinct is therefore its structure, its body and its own early experience (Decision item 3).

## Consequences

- No code path may load outside-model weights into a SkyBot brain, and no plan may propose it. A reviewer who sees one
  cites this record.
- A future benchmark of the method (Decision item 2) needs its own registered protocol: a throwaway brain, the reference
  learner beside it (GOV-034), and questions that matter for a lifetime: does the early gain last past the first steps,
  over how many seeds, against a good standard initialisation (not plain random weights), and what happens when the task
  changes later.
- A stronger head start for SkyBot, if wanted, comes from a longer learned "before birth" phase (watching worlds, D0),
  not from outside weights.

## Related records

- [ADR-015](adr-015-human-artificial-intelligence-developmental-path.md): the mission, first person, one brain.
- [GOV-035](../governance/gov-035-developmental-curriculum.md): the developmental stages this protects.
- [GOV-034](../governance/gov-034-reference-anchored-foundation-ladder.md): benchmark brains are separate and throwaway.
- [GOV-036](../governance/gov-036-working-memory-plan.md): the working memory, an innate structure that is learned, not
  written.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ADR-017](adr-017-world-model-rebuild.md): A new world model for SkyBot: objects, abstract prediction, learned from its own experience
- [GOV-037](../governance/gov-037-world-model-rebuild-plan.md): WM2: rebuilding SkyBot's world model after the infant mind
- [GOV-038](../governance/gov-038-learning-efficiency-plan.md): Learning without a mountain of experience: planning, early infancy, hierarchy, novelty and hidden objects
<!-- backlinks:end -->
