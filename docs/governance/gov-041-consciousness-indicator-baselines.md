# The largest goal: consciousness, and the baselines SkyBot would have to reach

> **Document control:** [GOV-041](../README.md#governance) · Governance / program plan · **State:** Adopted as the project's largest goal (owner, 2026-12-29); the tests of section 3 are proposed, none registered or run; nothing built · **Custodian:** Repository maintainer · Revision history: Git.

**Decision source.** The owner, 2026-12-29:

> "following up on the "achieving consciousness for SkyBot" part of the goal of largest goal for this project. Can you please use the paper called "Consciousness in Artificial Intelligence: Insights from the Science of Consciousness" to establish the
> baselines that SkyBot would need to achieve. Please include this in the documents, readme, etc as the largest goal of this project."

**In short:** the paper names 14 properties that leading scientific theories tie to consciousness. By our own reading, SkyBot today has none of them reached: 2 are built in but not shown to be used, 4 are there in part, 7 are not there, and 1 was measured and not shown ([ASS-050](../assurance/ass-050-indicators-on-kept-brains.md)). No claim that SkyBot is conscious is made.

## 1. The source, and what it does and does not say

Butlin, P., Long, R., Elmoznino, E., Bengio, Y., Birch, J., Constant, A., Deane, G., Fleming, S. M., Frith, C., Ji, X., Kanai, R., Klein, C., Lindsay, G., Michel, M., Mudrik, L., Peters, M. A. K., Schwitzgebel, E., Simon, J., & VanRullen, R. (2023).
*Consciousness in Artificial Intelligence: Insights from the Science of Consciousness.* arXiv:2308.08708v3 [cs.AI], 22 August 2023. <https://doi.org/10.48550/arXiv.2308.08708>. (Butlin and Long are joint first authors. Section and page numbers below are of version 3.)

- **It sets no pass mark.** A system with more of the properties is a better candidate (section 2.5). Its authors say that having them would not make a system definitely conscious (footnote 1). So "baselines" here means what must be there before the question can be asked seriously, not a finish line.
- **It rests on an assumption** the authors call mainstream but disputed: that the right computations are enough for consciousness (computational functionalism; section 1.2). If that is wrong, reaching all 14 says nothing about feeling.
- **The list is provisional.** The authors expect it to change. They endorse none of the theories, and leave integrated information theory out because it does not fit the assumption.
- **They do not count equally.** Some are probably needed but say little alone: the paper suggests RPT-1, GWT-1 and HOT-1 (section 2.5).
- **Looking at the design is often not enough.** One has to look inside and see what the system really uses (section 3, p. 47). Behaviour alone is a weak test, because it can be imitated.
- **Two mistakes are possible:** seeing consciousness where there is none, and missing it where there is (section 4.1). The authors ask that such systems are not built lightly.
- **They found no strong candidate** among the systems of 2023, and no obvious technical barrier to building one with these properties.

A later journal article by a largely overlapping group is the place to look when the list is next revised: Butlin, P., Long, R., Bayne, T., Bengio, Y., Birch, J., Chalmers, D., et al. (2026). Identifying indicators of consciousness in AI systems. *Trends in Cognitive Sciences*, 30(6), 488–501.
<https://doi.org/10.1016/j.tics.2025.10.011>. It has not been read for this document; everything here is from the 2023 report.

## 2. When a baseline counts as reached

These rules are the project's own, not the paper's. Without them, a list like this invites building a part with the right name.

1. **It is there in the brain a run gets by default,** not behind a switch that is off.
2. **It is used.** Cut the part, or feed it scrambled input, and something SkyBot does gets measurably worse. A part that can be cut without loss does not count.
3. **It was learned** wherever the property is about knowing or choosing. A rule written by hand does not count ("learned, not declared").
4. **It beats its controls:** an untrained brain and a scrambled twin, under the project's claim rule (4 of 5 seeds beyond a calibrated floor).
5. **It is never a reward.** SkyBot is never paid or trained to pass a line of this list. An indicator that has been a training target can no longer be read as one.
6. **It must earn its place.** Each part is built because it mends a fault or helps SkyBot learn, tested behind a switch that starts off, one difference at a time.
7. **The permanent brain is asked last.** Throwaway brains show that the design has the property; only the permanent brain can show that SkyBot has it.

"By design" below means that only rule 1 has been checked, by reading the code. **No indicator meets all seven rules today.**

## 3. The fourteen baselines and where SkyBot stands (2026-12-29)

The indicators are put in our own words; the wording that counts is the paper's Table 1. The tests are proposals: each gets its own registered protocol, bars and controls before it is run. The standing is our own reading, not checked by anyone outside the project.

| Indicator | In plain words | SkyBot today | What would have to be shown |
|---|---|---|---|
| **RPT-1** recurrence | the senses' own machinery loops back on itself | **Built in, but not shown to be used** (ASS-050 5.1: six poor glimpses tell it no more than one, 0 of 5 brains). The slots go round twice for each picture and are carried to the next moment (`world_model/wm2.py`, `attend`, `observe_step`) | with the carrying cut, it sees worse in a scene where one picture is not enough |
| **RPT-2** organised scenes | it sees a scene of things in places, not loose features | **In part.** WM2 has slots for things, but they are near copies: 0 of 5 opened-eye brains share the scene out (GOV-038 3.20), and some brains are blind to the ball | `divided` of at least 0.1 with sight kept, in 4 of 5 lives; then the same on scenes arranged in ways it has not seen |
| **GWT-1** specialists | several specialised parts work side by side | **In part.** Seeing, body sense, memory, choosing and planning are separate parts. They were made separate by us and mostly feed one line | cutting one part harms its own job far more than the others' |
| **GWT-2** a narrow stage | one small shared space; things must compete to get in | **Not there.** The slots are narrow, but only inside seeing. The policy also has its own eye (`policy.arch: hybrid`) and so goes round them | one shared space smaller than what feeds it; what gets in changes what SkyBot does |
| **GWT-3** broadcast | what is on the stage reaches every part | **Not there.** Nothing the policy holds in memory goes back to seeing or to WM2, except through the movement it makes | a fact held only on the stage can be read, and is used, in every part |
| **GWT-4** asking in turn | the stage can call on one part after another to solve something | **Not there** | a task that needs two parts in an order it has to choose, solved, and lost when the stage is cut |
| **HOT-1** top-down seeing | seeing is partly made from inside | **Built in, but not shown to be used** (ASS-050 5.1: knowing the scene does not help with a poor picture, 0 of 5). Each look starts from what WM2 expected, and WM2 can draw what it expects | with the expectation cut or scrambled, it sees worse when the picture is poor |
| **HOT-2** knowing what to trust | it can tell its reliable percepts from noise | **Not there, and it matters now:** a blind SkyBot has no signal that it is blind; only our own check from outside (`tools/devworld/sight.py`) finds out. An older uncertainty module exists (`core/uncertainty.py`), never tested, off, and about predictions and choices, not percepts | a learned signal of its own that tells real pictures from noise, grey, another moment's picture and its own imagination, on kinds of damage it was not taught |
| **HOT-3** acting on that trust | its beliefs change with what it trusts, and its actions follow | **Not there** (needs HOT-2) | when a percept is marked unreliable it stops acting on it and looks again; with the mark scrambled, it does not |
| **HOT-4** a space of qualities | experiences sit in a smooth, sparse space: orange nearer red than blue | **Measured, not shown** (ASS-050 5.1): smooth for place in 5 of 5 brains, sparse in 1 of 5. Colour and size not judged | distances inside follow graded changes of colour, place and size, with few units active; an untrained brain does not show it |
| **AST-1** a model of its own attention | it predicts and steers what it is attending to | **Not there.** The slots attend, but nothing models or steers that | a learned prediction of its own next attention that beats "same as now", and steers it to some use |
| **PP-1** predictive coding | the senses pass on what was not expected | **Not there.** WM2 learns by predicting, but what goes up from its eye is the picture, not the surprise. The project's own predictive-coding core failed its gate in every arm tried, on the old world model ([ASS-019](../assurance/ass-019-predictive-coding-core-comparison-protocol.md) 5c, 5e) | not planned: see section 4 |
| **AE-1** agency | it learns from feedback to pursue goals, and weighs goals that compete | **In part.** It learns goals: ViZDoom `basic`, reaching by imagining. Nothing weighs one goal against another (GOV-038 3.21) | with two goals it cannot both have, its choice shifts sensibly as circumstances change |
| **AE-2** embodiment | it knows how its own movements change what it senses, and uses that to sense or to move | **In part; shown in the opened-eye design** (ASS-050 5.1, 5 of 5), which is off by default. WM2 predicts from its own movements, and each look starts from that prediction. The paper says that using such a model to **plan** does not count (section 3.1.5), so the reaching results are not evidence. The planner is also off by default | it tells a change it caused from one it did not; or corrects a movement on the way from what it expected to feel |

**Total: none reached; 2 built in but not shown to be used, 4 in part, 7 not there, 1 measured and not shown.** Until ASS-050 was read (2026-12-29) this said "2 by design" and "1 never measured".

## 4. What would have to change in SkyBot, in order

Nothing is switched on, built or queued by this document. The running repairs of sight come first. The order puts first what SkyBot needs anyway.

| Step | Work | Indicator | Why here |
|---|---|---|---|
| **1** | Finish mending the sight and the slots (GOV-038 3.17 to 3.20) | RPT-2 | already first; nothing above it can be read in a brain that does not see |
| **2** | **Measure what exists**, on brains already kept: qualities (HOT-4), its own changes against the world's (AE-2), what happens with the loop or the expectation cut (RPT-1, HOT-1) | four | no new part and no new lives; could turn "by design" into "shown", or take it away. **Read 2026-12-29:** AE-2 shown, the other three not: [ASS-050](../assurance/ass-050-indicators-on-kept-brains.md) |
| **3** | **A sense of its own sight:** SkyBot learns to tell when what it sees can be trusted | HOT-2, then HOT-3 | the most useful missing part: brains have been blind without any sign of it. It also serves "how sure SkyBot was" (GOV-038 3.4.4) |
| **4** | Unfinished goals, chosen by its own curiosity (GOV-038 3.21) | AE-1 | already the owner's idea; needs the slots and a richer world |
| **5** | **One shared stage** that seeing, body, memory, goals and choosing write to and read from | GWT-1 to GWT-4 | the largest change. It touches the policy's own eye, which is why the learner works at all (ASS-037), so it needs its own decision record and a control |
| **6** | A model of its own attention | AST-1 | needs something worth steering: after step 5, or after an eye it can move |
| **-** | Predictive coding in the eye | PP-1 | not planned: it failed its gate when tried, and the authors do not treat it as a theory of consciousness by itself. Looked at again only if a fault calls for it |

**Steps 1 to 3 come before the birth** (owner; section 6): they change how the brain is built, and a brain that is never reset is hard to rebuild. The gate of [GOV-040](gov-040-ready-for-birth-plan.md) has a line for them, G9b.

## 5. How this stands beside what was already decided

- **The path is unchanged** ([ADR-015](../decisions/adr-015-human-artificial-intelligence-developmental-path.md)). The indicators say what kind of mind to look for; the stages of [GOV-035](gov-035-developmental-curriculum.md) say how it grows.
- **The five signs stay** (GOV-035 section 7). They ask what SkyBot can do over a life; the indicators ask how it works inside. Neither replaces the other. Self-recognition is not one of the 14.
- **The name needs both.** [ADR-018](../decisions/adr-018-care-of-the-permanent-brain.md) ties "the closest digital being to conscious" to the five signs. Since 2026-12-29 the name needs the indicators as well (section 6).
- **How it is reported:** "has k of the 14 indicator properties, by our own tests", with the list and the numbers. Never "is k/14 conscious", never as proof that it feels, and always with the assumption of section 1.
- **Emotions are not on the list.** They stay part of the aim (ADR-018, [GOV-030](gov-030-affective-learning-implementation-plan.md)), with no support claimed from this paper.

## 6. Decided by the owner (2026-12-29: "yes to all three")

1. **The name in ADR-018 also needs the indicators.** SkyBot is called "the closest digital being to conscious" only when all five signs are shown and none of the 14 is still "not there", apart from any the owner sets aside with a written reason. One that has never been measured is measured first.
   As things stand PP-1 is not planned (section 4), so it would have to be reached after all or set aside in writing. Nothing has been set aside.
2. **A stop before the first brain that joins a shared stage (step 5) with a sense of its own sight (step 3),** throwaway or not: the rules of care, which now cover only the permanent brain, are looked at again with the owner first. No such brain is made before that.
   **2027-01-02:** the owner decided that PP-1 "must be reached" before the birth, and that the shared stage "must be in from birth" (GOV-040 8.1). Section 4's "not planned" and the last sentence of item 3 are overtaken by that; item 2's stop stands and now comes before every birth brain.
3. **Steps 1 to 3 of section 4 come before the birth** (gate line G9b of [GOV-040](gov-040-ready-for-birth-plan.md)). Step 5 is decided once a throwaway brain has shown that the stage helps, after the stop of item 2 where it applies.

## 7. What stands between each indicator and "reached" (2027-01-02)

For the birth each of the 14 gets an honest result; not all have to be reached (GOV-040 8.1). None is reached today.

| Indicator | Missing today | Next step |
|---|---|---|
| RPT-1, HOT-1 | built in, but cutting them did no harm (ASS-050) | ask again once a hidden ball is kept in mind (GOV-038 3.23) |
| RPT-2 | the slots do not share the scene out (0 of 5) | GOV-040 section 8, item 5 |
| GWT-1 to GWT-4 | no shared stage | a design and its own decision record, after the rules of care are looked at again |
| HOT-2, HOT-3 | nothing tells it when its sight is wrong | item 6 |
| HOT-4 | no brain has lived among many qualities | after a brain learns a rich world (GOV-038 3.24) |
| AST-1 | no model of its own attention | after the stage |
| PP-1 | no working predictive coding | a new design that serves a need of SkyBot's own |
| AE-1 | no two goals weighed against each other | GOV-038 3.21 |
| AE-2 | shown 5 of 5 on an older recipe; the eye is now the default, the cure came after | asked again on the final design |

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [GOV-038](gov-038-learning-efficiency-plan.md): Learning without a mountain of experience: planning, early infancy, hierarchy, novelty and hidden objects
<!-- backlinks:end -->
