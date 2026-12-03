# Affective memory and learning: what SkyBot has, what is missing, and the system it should become

> **Document control:** [RES-018](../README.md#research) · Research note · **State:** Written 2026-11-11 from a design discussion with the owner; nothing built, staged or run · **Custodian:** Repository maintainer · Revision history: Git.

**Source.** A conversation of 2026-11-11 between the owner and the agent, which started from "why does MEM-1b only matter for short episodes" and became a theory of how SkyBot should feel, remember and ask for help. The owner's rulings are quoted verbatim in [ADR-012](../decisions/adr-012-affective-memory-principles.md) and [ADR-013](../decisions/adr-013-teacher-help-path.md). The target structure is [ARC-011](../architecture/arc-011-affective-learning-architecture.md), the step-by-step plan [GOV-030](../governance/gov-030-affective-learning-implementation-plan.md), the evaluation protocol [ASS-034](../assurance/ass-034-affective-learning-evaluation-protocol.md).

**The core idea, agreed by the owner:** *SkyBot should remember the moments where its expectations broke and its future changed, weighted backwards onto what led there, kept until they stop teaching, and carried across lives.*

**Nothing here changes the standing principles.** Learned, not declared; one universal brain; no engine reads inside the brain; one difference at a time; evidence from `main`; behaviour first (owner, 2026-11-11, GOV-029 D-4: "Behaviour is the most important").

---

## 1. What the system is today

This section describes only what exists in the code and the records, so that section 2 can say what is wrong with it.

### 1.1 How SkyBot learns at all

- **Senses and actions.** Pixels (and sound where a game gives it) in, buttons out, through a per-game interface. The brain is the same in every game ([ARC-004](../architecture/arc-004-universal-games.md)).
- **World model.** A DreamerV3-style RSSM (`world_model/rssm.py`): a deterministic state `h` (a GRU) and a stochastic categorical state `z`, trained on 32-step windows sampled from a replay ring. It predicts the next latent, reconstructs the frame, and predicts reward and continuation.
- **Policy.** PPO (`policy/actor_critic.py`) acting on the world model's latent, with a critic that predicts the discounted sum of the agent's own pay.
- **Pay (intrinsic only; the evaluator's scores never enter).** Episodic novelty (about 85 % of pay), imagination bonus (about 13 %), learning progress (about 1 %) ([RES-015](res-015-ppo-investigation-and-policy-improvement-register.md) section 3.7). Optional drives built behind switches: lifetime familiarity, boredom and surprise explore drives (IMP-39 to 43), predicted remaining life, pain and fear (IMP-44 to 46).
- **Dreams.** A dream actor trained in imagination, behind a trust gate.

### 1.2 What it remembers, and how

| Store | What a unit is | How long | What reads it | Selection |
|---|---|---|---|---|
| Replay ring (`world_model/replay_buffer.py`) | a raw frame row; training uses 32-row windows | about 37 to 45 minutes per stream, overwritten oldest first | world-model training, dream starts, PPO features | uniform; MEM-1 adds a share of the newest rows (by age); MEM-1b admits windows across an episode end |
| Lifelong store (`world_model/lifelong_memory.py`, default off) | compressed frame chunks; a latent archive of posterior codes for evicted chunks | the run | world-model training (25 % of a batch) | reservoir, or uniqueness x surprise with a noise guard |
| Episodic novelty memory (`curiosity/episodic_novelty.py`) | an embedding of one view | one life; with IMP-39 `persistent`, the run | ONLY the novelty bonus: one number per step, "how unlike my remembered views is this" | a ring |
| Weights | everything learned | the run; carried across games with `loop.portable_brain` | everything | gradient descent |
| Working memory (`h`, `z`) | the recurrent state | reset at every episode start (acting, and MEM-1b in training); trained over 32 steps (about 6 s of Doom) | world model, policy | none |

**Checked in code on 2026-11-11:** the persistent episodic memory stores view embeddings, and its only output is the scalar `bonus()`. No memory content is ever retrieved into the world model, the policy or a dream. With `persistent` on, it makes familiar places pay less across lives; it cannot make SkyBot remember what happened there.

### 1.3 What it can tell about its own situation

- **Surprise.** World-model KL between posterior and prior (z-info, measured per segment).
- **Value surprise.** The critic's error on its own returns (not exposed as a signal).
- **Consequence.** IMP-44's predicted remaining life, trained against the game's end-of-life flag; pain as the plain difference of its log; fear as a drop foreseen in imagined futures (built; three-seed read: P-IMP-44a/b not met, 44c, 45, 46 met; [GOV-025](../governance/gov-025-human-like-long-term-memory-plan.md) section 17).
- **Objects.** SAVi slots decoding optical flow and an object-dynamics transformer (OC-1, [GOV-026](../governance/gov-026-object-centric-latent-dynamics-plan.md)); built, run only in probe stages, slots unseeded in training.
- **Episode boundaries.** The game's done flag. Working memory is reset there.
- **Being stuck.** Nothing in the universal brain. (The legacy brain had a VLM "unstuck advisor" and help requests; retired with it.)

### 1.4 How it moves between worlds

A brain can be carried across games losslessly ([ASS-029](../assurance/ass-029-brain-portability-across-environments.md)). There is no curriculum: runs start on Doom maps or tour six gym games in a fixed order. A toured brain ends worse than a fresh one on all six unseen games, because the old games' replay crowds the new one ([ASS-030](../assurance/ass-030-lifelong-memory-protocol.md) Result 5); MEM-1 and MEM-1b recover part of that in gym games and showed nothing detectable live in Doom (Results 8 and 9).

---

## 2. The issues

Each issue is stated with its evidence, grouped by the question it blocks.

### 2.1 Nothing decides what matters

- **I-1 No salience.** Replay is uniform or by age. Nothing marks a moment as important because of what it meant to the agent. The lifelong store's informative retention (uniqueness x surprise) is the nearest thing; it is default off, frame-based, and judges novelty, not consequence.
- **I-2 The unit of memory is the frame.** Frames are specific to one screen; nothing in them is a cause, an effect or a feeling. The owner: "The idea of the memory is far stronger than frames which are not universal to any situation."
- **I-3 Nothing is recalled.** Section 1.2: the only long-lived episodic store answers one question ("have I seen this view?"). "Lives that build on each other" was the aim of IMP-39 to 43 and was not met: persistent memory changed neither pay nor reach ([ASS-027](../assurance/ass-027-learning-ladder-protocol.md) Results, 2026-11-04). This is why.

### 2.2 The signals that would decide it are not trustworthy yet

- **I-4 Surprise is uncalibrated.** The world model is under-dispersed (dispersion 0.164; [ASS-023](../assurance/ass-023-world-model-changes-pilot-and-ab-protocol.md) Result 1): it is overconfident, so a random flicker reads as a broken certainty. Surprise was at chance at telling a new map's events from ordinary frames (AUROC 0.486 on a weak 302-step model; [RES-014](res-014-energy-probes-and-critic-noise.md)). An overconfident model is maximally exposed to the noisy-TV trap.
- **I-5 The critic is unreliable.** Its reported explained variance is self-referential (a critic at -0.285 on fresh returns reported +0.933; RES-014); critic noise in the advantage is the leading hypothesis for why the policy barely learns. The in-the-moment judge the theory needs is the weakest part of the system.
- **I-6 Low error can be faked.** The arms with the least information in the latent had the lowest open-loop error (ASS-023, Result of Amendment 8). A graduation or salience rule on raw error rewards a model that ignores the world.

### 2.3 Boundaries are declared, not experienced

- **I-7 Death is a flag.** The game's done flag resets working memory, trains the continuation head and anchors IMP-44's life value. The agent is told a life ended; it does not have to notice.
- **I-8 Working memory is wiped at every death,** so the next life cannot begin with "I just died, there". The owner: "An agent's working memory must survive death ... Absolutely."
- **I-9 Working memory is trained over 32 steps only** (about 6 s of Doom), so even an unwiped `h` holds a few seconds. Anything longer must come from recall, which does not exist (I-3).

### 2.4 The agent cannot feel, and feeling does not change how it learns

- **I-10 No appraisal.** Surprise, consequence, control and familiarity exist only as separate pay terms or diagnostics. Nothing combines them into "this mattered", and none decides what to keep.
- **I-11 Fixed learning.** Learning rates, sample weights, exploration and attention do not respond to the moment. The owner: "Emotion should 100% change how SkyBot learns in the moment."
- **I-12 Pay is one term.** Episodic novelty is 85 % of pay and a uniform policy earns the same (RES-015 3.7); the learning-progress gate pays fast learning at 0 % ([GOV-024](../governance/gov-024-lifelong-learning-gaps-plan.md) 7.10). The agent is mostly paid for seeing new views, the opposite of retaining what it learned from.

### 2.5 It cannot think about its own failures

- **I-13 Dreams are of ordinary moments.** Dream starts are drawn from replay as it is; the sampler ran in eval mode (argmax) and the trust gate was found latched closed (6 nats against 19 to 25; [GOV-021](../governance/gov-021-learning-loop-repair-plan.md)). No rumination on the failures that taught most.
- **I-14 No helplessness and no remedy.** When nothing it does changes anything, SkyBot keeps acting the same way. Nine guard-becomes-latch incidents (CLAUDE.md 4.1) were, in effect, an agent helpless in a state it could not leave, waiting for a human to notice.

### 2.6 It is not raised; it is dropped in

- **I-15 No curriculum.** A newborn brain starts in Doom: fast real-time 3D, dozens of objects, 16 actions, 9-second lives on some maps. Both prediction errors are large for a long time, and every signal built on them is noise for that time.
- **I-16 Moving on costs what was learned.** Forgetting (CartPole 2.4 to 3.0 x worse after other games, ASS-029 Result 4) and the new game drowned by old replay (ASS-030 Result 5). A curriculum is useless if each stage erases the last.
- **I-17 Objects are not yet part of learning.** Slots have only run in probes; MEM-1b refuses slots and object dynamics (a missing episode-start mask, GOV-029 section 7). Without objects, "that thing hurt me" cannot be represented; only "the screen went bad".

---

## 3. What the final system should look like, and why

### 3.1 Two memory systems

**What.** A broad, light stream for the world model's ordinary physics (the replay as today, every moment trainable), and a deep store of the few moments that mattered, kept as abstract events, recalled, and carried across lives.

**Why.** Brains do roughly this: much is recorded briefly; what is consolidated is biased to moments tagged by arousal. The broad stream keeps the model honest about how often ordinary things happen; the deep store shapes what the agent expects and does. Prioritising emotion is a bias by design (humans overrate vivid rare dangers); for behaviour that bias is usually useful, for everyday physics it is harmful, which is why both stores are needed. The owner: "both world model and policy should be actively utilizing their long-kept memories more than short term memories ... so as long as the model can still learn despite biases but rather be opinionated towards experiences from long term memories."

### 3.2 Emotion as appraisal, built only from SkyBot's own models

**What.** An appraisal of each moment along the owner's three sources plus the ones agreed:

| Channel | Source (owner's terms) | Built from (universal, no engine) |
|---|---|---|
| S sensory surprise | the environment as perceived | world-model error weighted by its own predicted uncertainty (precision) |
| V value surprise | how things are going | the critic's temporal-difference error |
| C consequence | the environment acting on SkyBot | change of the agent's own predicted future (today IMP-44's life value; later without the done flag) |
| K control | SkyBot acting on the environment | how much the agent's own actions change what it predicts and what it then sees |
| N novelty | novelty | object-level familiarity |
| B boredom | time and repetition | repetition with no learning progress |
| R recall | being reminded | the imagined change a recalled memory predicts (anticipation: fear, hope) |
| O others | other SkyBot streams | the same channels read from a peer's frames and actions, never its engine (ADR-006) |

The owner ruled out engine-fed body signals: "being able to be fed health, ammo, being stuck go directly against our main principle of universal." Health on a HUD is pixels and may be learned; being stuck is K.

**Why each.** Appraisal theory (Lazarus, Scherer) treats an emotion as a fast evaluation of novelty, relevance and sign, cause, and the ability to cope. S and V are the two prediction errors a brain has: what I see against what I expected (sensory), and how things go against how I expected them to go (the dopamine-like value error). A spike is strongest when both fire; death fires both. C is "the environment influences me". K is "I influence the environment"; it carries **pride** (I acted and it changed as intended), **frustration** (I act and nothing changes) and **helplessness** (I have stopped expecting anything I do to matter). The owner named helplessness the most important and the most dangerous.

**Good and bad are SkyBot's own.** The owner: "Good and bad ultimately rests on SkyBot's shoulders, we should not be manually guiding. Our choice of environment will do exactly that for us." No channel carries a meaning about any object; which things become frightening or welcome is learned from what they did.

**Built-in capacities.** The channels are computations, not meanings. Each must pass [ADR-011](../decisions/adr-011-innate-capacities-and-diagnostic-reward.md)'s test: the same in every game, no game-specific meaning, no engine state, overrulable, behind a switch. A newborn may need one or two meaning-free salience signals (for example "the whole input changed abruptly") before its models are good enough; the owner: "Perhaps SkyBot does need a few salience signals at birth ... these signals cannot be environment specific."

### 3.3 Surprise that is worth keeping, and the noisy TV

**What.** Surprise is measured against what the model expected to be uncertain about (precision-weighted). A thing that is random by nature becomes a known kind of thing ("static is chaos"), predicted as a distribution, and stops being surprising. A memory is kept for what it **taught**: the drop in error on **causal** predictions when the model trains on it. A surprise that never resolves teaches nothing and is let go.

**Why.** The noisy-TV trap: static is maximally unpredictable and uncontrollable, and humans do not remember it. The owner: "If the agent sees static and can objectify static as a general object, then learning to predict that static causes static or chaos causes [chaos] would be a good thing." Predictive coding gives this naturally: an error counts in proportion to the prediction's confidence. It requires a calibrated model (I-4). "Causal" separates what SkyBot can test (its own actions: interventional evidence, the strongest kind) from what it can only observe (what happens to it); a failed confident causal prediction ("I was sure pressing this opens the door") teaches most.

**Development.** A young model is surprised by everything; as it learns, surprise moves up: pixels, then events, then situations. The owner: "A Young model should be suprised by everything would it stop being suprised when it can successfully predict causal relationships." Where surprise lives at each age is itself a measure of growth.

### 3.4 The memory unit: cause, context, effect, feeling

**What.** An event record holds the context (the objects present and the latent situation), the cause (SkyBot's action or another object's change that preceded it), the effect (what changed, including the agent's predicted future), and the feeling (the appraisal then, and the judgement after). Stored as latent codes and object vectors, **never frames**. When a picture is needed (for a dream), the world model redraws it, as human memory is reconstructive.

**Why.** The owner: "The unit of memory, should not be frames. It should be cause, effect, context (including emotion). Never the frames." Objects make causes nameable ("that thing, in this corridor, did that") and make recall work across worlds that look different. This makes the object model (OC) foundational, and MEM-1b working with it (PR-5) a prerequisite.

### 3.5 Judged after the fact, tagged backwards, kept while it teaches

**What.**
- In the moment, recent moments carry a fading tag. A spike that arrives seconds later captures the tagged moments that led to it (the corner turned before the death), not only itself.
- After the fact, the world model examines candidates carefully (in consolidation, "sleep"): does training on this reduce causal prediction error? Keep and strengthen. Does it stay unpredictable? Fold it into a "chaotic kind of thing" belief and drop the instances.
- Repetition of a similar event that confirms a causal link strengthens it; repetition that teaches nothing fades it (habituation). The fading of surprise must not erase the lesson: a hot stove stops surprising and keeps burning.
- A memory loses its place when its own predictions are repeatedly contradicted (outvoted by its failures) or when it no longer teaches.

**Why.** Synaptic tagging and capture: recent traces are marked and a later neuromodulator surge makes them permanent; the death reaches back. The owner: "A memory is always judged after the fact just like learning ... a repeated vaguely repeated memory should be re-enforcing that that causal relationship ... A memory can and must lose its place at a later date. A memory be judged at the moment sounds like part of the PPO's responsibility, while the world model should be incharge of memories after the fact." Contradiction-driven revision is the escape path every guard needs (CLAUDE.md 4.1): an opinionated memory that cannot be outvoted is a latch.

### 3.6 Recall by objects, used by both learners

**What.** At every moment, the current objects and situation query the deep store by object similarity, including partial matches ("one thing here is like a thing there"), not pixel similarity. Recalled events are given to the policy (what to do, what to avoid) and to the world model (what to expect), and they trigger anticipation (channel R). The owner: "we need to make sure they are actively recalled even in not so similar situations. By similar I mean by object similar not by pixel similar."

**Why.** Being reminded is how past lives shape the present: walking into the corridor where it died should pull up the fear before anything happens. It is also the only way to carry anything longer than the 32-step working memory (I-9).

### 3.7 Boundaries are experiences, and working memory survives them

**What.** No reset of working memory at a death. The boundary is what the agent senses: an unprompted, uncontrollable discontinuity of the screen that its world model did not predict, which triggers confusion and curiosity. Over time event boundaries come from surprise itself (event segmentation), not from a flag. The done flag stays with the evaluator. Training and acting treat boundaries identically.

**Why.** The owner: "Boundaries are extremely informative especially when skybot dies, but it shouldn't be closer to a flag, it should be the sudden nonprompted change of the screen which triggers confusion and curiosity"; "Things out of our control which cannot be predicted are often what we learn from and retain"; "the next life literally beings with I just died, there." A reset at every death is a declared rule and the opposite of lives that build. MEM-1b today is a sampling fix with a reset; its lifelong form is this section.

### 3.8 Rumination

**What.** Dreams are seeded mostly from the deep store, weighted by salience and by relevance to the current moment (object similarity to now), and replay those failures with other actions in imagination.

**Why.** Humans replay failures with alternatives ("if I had turned left"); at its best it is the most efficient learning there is, because the world does not have to kill you twice. The owner: "Learning from the boundary from rumination is vital for efficient learning, biasing the dreaming to be of its most important failures and their relationship to the current moment is very important too."

### 3.9 Emotion changes learning in the moment

**What.** Arousal raises plasticity (a larger learning weight on the moment), narrows attention (slot and fovea allocation), changes exploration (bolder or more careful), and sets how strongly the moment is tagged. Every modulation is bounded and decays; none can freeze learning or action.

**Why.** In humans arousal changes how much and what is learned in the moment. A fear that stops learning, or a helplessness that stops action, is a latch.

### 3.10 Helplessness, and the three ways out

**What.** Helplessness is detected universally: over a stretch of time, nothing SkyBot does changes what it sees or expects (K near zero) and its predicted future is not improving. It switches learning mode instead of repeating:

1. **Stop and think:** stop acting; imagine alternatives with the world model and choose one that predicts change.
2. **Backtrack:** return toward a remembered situation where actions still worked.
3. **Ask for help:** a teacher outside the brain suggests what to try ([ADR-013](../decisions/adr-013-teacher-help-path.md)).

The detector reads the agent's own action effect. That is a **detector**, never a pay term; the owner's ruling against a surprise-times-agency drive (2026-11-04) stands.

**Why.** The owner: "When a human feels helplessness, it stops acting, and starts thinking ... what situations led to these feelings of helplessness, how did I get here, how can I get out, what can I do differently next time." Each remedy produces new information when acting stops producing it: internally (think), from memory (backtrack), from someone who has it (ask).

### 3.11 The teacher

**What** (all owner rulings, ADR-013):
- An **occasional interruption SkyBot must wait on**, with a time-based waiting period.
- **Suggestions and pointing only, never statements**: never a prediction, a fact or a reward. SkyBot tries the suggestion and learns cause and effect from the world's real response.
- **Native form, no language**: a suggestion is a short sequence of SkyBot's own actions executed through its own body (like a parent guiding a hand); pointing is a separate attention channel (like a parent's finger), never painted onto the frame.
- **Limited and tapering**: the waiting period lengthens and the allowance shrinks as SkyBot's own recovery improves.
- **Asking is learned**: at first a reflex fires when helplessness is detected (an infant's cry); then a universal "call" action becomes SkyBot's own choice, with the wait as its cost; the reflex fades.
- **No paid API** for now: the teacher backends are free (scripted, engine-aware per environment, or a local model).
- **No conditioning trap**: being stuck must never become a way to get rewarded or rescued.

**Why.** Children learn first by asking, then by trying first and asking later. Help that tells the answer teaches the statement, not the world; help that suggests what to try leaves the learning to experience. The owner: "Careful not to make this help system into a classical conditioning issue." Three traps follow, each handled in ADR-013: stuck becoming the way to relief, the pointer becoming a cue followed blindly, and calling becoming a ritual.

### 3.12 Raised through a curriculum

**What.** A ladder of worlds from the simplest imaginable (one or two objects, plain frames, two or three actions) upward: few objects with causal relations, then the gym pixel games, the ViZDoom scenarios, Doom maps, Minecraft. One observation format and one action interface throughout; actions are added by growth that leaves the policy unchanged at the moment of growth. A stage is passed when SkyBot predicts its **causal** changes with information in its latent (I-6), not when average error is low, and not by reward. What was learned stays (the memory design above, MEM-1, consolidation).

**Why.** The owner: "starting SkyBot from the most simple environments (frame wise and object wise) imaginable with as minimal actions then slowly and surely working the way up when prediction error reaches a low value", and the signals "cannot be environment specific otherwise adapting to new environments will face the same large prediction errors as earlier." Every signal in this design depends on the two prediction errors; a simple world makes them meaningful early.

---

## 4. How to get there

The full plan, with switches, contracts and gates, is [GOV-030](../governance/gov-030-affective-learning-implementation-plan.md). Its shape:

1. **Foundations first (D-4, behaviour):** the policy-side gaps (GOV-029 PG-1 to PG-3), a trustworthy critic, a calibrated world model, the fixed probe bank, objects in learning (OC-2) and MEM-1b with objects (PR-5), the dream gate repaired.
2. **The ground floor of the curriculum:** the simplest worlds and the graduation instrument, so every later signal is tested where the truth is known.
3. **Measure before acting:** the appraisal channels, event boundaries and the helplessness detector are logged and validated against known truth before anything uses them.
4. **Event memory:** formation, backward tagging, after-the-fact judgement, object recall, revision and forgetting, built and checked offline first.
5. **Use:** memory in world-model rehearsal and in the policy; anticipation; working memory across death; rumination; emotion modulating learning.
6. **Helplessness and help:** stop-and-think and backtrack before the teacher; then the teacher, reflex first, learned asking after, tapering.
7. **A long run up the curriculum** with everything promoted, judged by learning speed on new worlds, retention, plasticity with age and behaviour.

Each step changes one thing behind a default-off switch, with contracts and a falsifier, a dry run whose check asks for the effect, and evidence from `main` ([ASS-034](../assurance/ass-034-affective-learning-evaluation-protocol.md)).

## 5. Limits of this note

- It is theory. No number here is a result of this program; the cited numbers are earlier records.
- The biology is used as a source of ideas, not as a claim about how SkyBot works.
- Several parts depend on foundations that have failed or not run (critic, calibration, slots, dreams). The plan orders them first; if a foundation cannot be repaired, the parts above it are re-planned, not built on sand.

## 6. Related records

[ADR-012](../decisions/adr-012-affective-memory-principles.md), [ADR-013](../decisions/adr-013-teacher-help-path.md), [ARC-011](../architecture/arc-011-affective-learning-architecture.md), [GOV-030](../governance/gov-030-affective-learning-implementation-plan.md), [ASS-034](../assurance/ass-034-affective-learning-evaluation-protocol.md), [ADR-011](../decisions/adr-011-innate-capacities-and-diagnostic-reward.md), [GOV-025](../governance/gov-025-human-like-long-term-memory-plan.md), [GOV-026](../governance/gov-026-object-centric-latent-dynamics-plan.md), [GOV-029](../governance/gov-029-implementation-plan-from-ass-033.md), [RES-015](res-015-ppo-investigation-and-policy-improvement-register.md), [RES-016](res-016-forgetting-and-lifelong-memory.md).

## 7. Correction (2026-11-11, appended)

I-4 cites dispersion 0.164 as the reason surprise is uncalibrated. That figure is the calibration of the world model's LATENT prior (ASS-023 Result 1). A precision-weighted sensory surprise needs calibrated PIXEL predictions, which GOV-019 WP-24 provides (built 2026-11-11, [GOV-030](../governance/gov-030-affective-learning-implementation-plan.md) section 9). Both matter; they are different measurements.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-039](../assurance/ass-039-progress-and-error-review-2026-11.md): Progress and error review, November 2026
<!-- backlinks:end -->
