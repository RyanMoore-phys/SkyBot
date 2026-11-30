# A teacher outside the brain: help that suggests, never states

> **Document control:** [ADR-013](../README.md#decisions) · Decision · **State:** Accepted (owner, 2026-11-11) as a bounded exception for the GOV-030 program; no code yet · **Custodian:** Repository maintainer · Revision history: Git.

**Decision source.** The owner, 2026-11-11 (verbatim): "Yes having an occasional interruption which SkyBot must wait on would defintely be best. Yeah lets keep paid API usage off right now ... If you need to adapt the A/B rules that is fine. Okay try the suggestion path for help, just make to send it in a way that SkyBot can understand natively (no hard coding language in right now ...). Yeah lets make help limited which gradually tappers off as prediction error (or what ever measure you deem best) decreases. Make it a time based waiting period. Asking should itself be learned too ... Your help should be limited to suggesting actions and pointing at things, never stating ... making skybot's own learning choice fire automatically at first when helplessness is detected would be best, then easing into choice. Careful not to make this help system into a classical conditioning issue."

## Context

The project's founding rule is learning from scratch, with no demos, videos or recipes (CLAUDE.md section 1). A teacher brings outside knowledge. The owner has approved help as the first remedy for helplessness in a young brain ([RES-018](../research/res-018-affective-memory-and-learning.md) sections 3.10 and 3.11). This record bounds that exception so that everything SkyBot believes still comes from its own experience.

## Decision

1. **The teacher is outside the brain.** It may know the environment (an engine-aware teacher may read the map), because it is not SkyBot; nothing it knows enters the brain except as what SkyBot then experiences.
2. **Suggest and point; never state.** The teacher gives (a) a short sequence of SkyBot's own actions to try, and (b) a location to attend to. It never gives a prediction, a fact, a label, a value or a reward. No imitation loss: the policy is never trained to copy the teacher.
3. **Native form, no language.**
   - A suggestion is executed through SkyBot's own action interface, like a guided hand. Its transitions are real experience: the world model trains on them as on any other; PPO uses them only with clipped importance weights (the rule of the explore drives: "the drive never raises the reward; it changes what the agent tries").
   - Pointing is a separate spatial input channel, the same in every game, never drawn onto the frame (painting would corrupt the world model's targets). Its meaning is learned or ignored.
4. **An interruption SkyBot must wait on.** When help is requested, SkyBot stops acting for a waiting period measured in time; then the suggestion runs. The wait is the cost of asking.
5. **Limited and tapering, by competence.** The waiting period lengthens and the allowance per hour shrinks as SkyBot's **self-rescue rate** rises (the share of its helpless stretches it leaves on its own within the waiting period), with causal prediction error as the second measure. Help reaches zero; it is never permanent.
6. **Asking is learned, as a child learns it.**
   - **Reflex:** a helplessness detection triggers a call automatically (the infant's cry).
   - **Choice:** a universal "call" action, the same in every game, becomes available. Choosing it requests help; its value is learned from what follows.
   - **Fading:** the reflex's threshold rises with competence until only chosen calls remain.
7. **No conditioning trap.**
   - **Stuck must not become the way to relief.** Help carries no pay; the wait is a real cost (in real time the world goes on); the allowance tapers; repeated helplessness in the same situation lengthens the wait for that situation.
   - **The pointer must not become a cue followed blindly.** Prompt fading: its strength falls with use, and it is sometimes withheld; learning is tested with help off.
   - **Calling must not become a ritual.** A call when not helpless gets a longer wait; every call spends allowance.
8. **No paid API.** Backends, in order: `null` (tests), `placebo` (suggestions and points at random, same schedule; the falsifier), `engine` (a per-environment teacher using evaluator knowledge, free), `local` (a local vision model on owned hardware, free, only during waits). A Claude API backend is designed for but off until the owner enables paid use.
9. **Evidence.** Program evidence of adaptability comes from runs and probes with help off. Taught arms are compared with untaught arms and with the `placebo` teacher on the same schedule ([ASS-034](../assurance/ass-034-affective-learning-evaluation-protocol.md); A/B rule adaptations approved by the owner).

## Alternatives considered

| Alternative | Why not |
|---|---|
| Teacher feeds predicted states (state + action -> predicted state) into the world model | Declares causal facts; a wrong prediction becomes a false belief SkyBot never experienced. |
| Behaviour cloning of teacher actions | Trains the statement "do this", not what the world does. |
| Pointer drawn into the pixels | Pollutes the world model's targets; a painted mark is a game-specific artefact. |
| Help always available on request | Dependence; asking never becomes a judgement. |
| Language instructions | Ruled out now by the owner; SkyBot learns language later. |

## Consequences and limits

- Runs with help are a different experimental condition; they never mix with untaught evidence.
- The engine teacher is per environment by design; the brain stays universal.
- A placebo arm is required, so the effect of a waiting interruption is separated from the effect of the help's content.
- The founding "no demos" rule is amended only to this extent: suggestions to try, executed and learned from as experience, tapering to zero.

## Related records

[RES-018](../research/res-018-affective-memory-and-learning.md), [ADR-012](adr-012-affective-memory-principles.md), [ADR-011](adr-011-innate-capacities-and-diagnostic-reward.md), [ARC-011](../architecture/arc-011-affective-learning-architecture.md), [GOV-030](../governance/gov-030-affective-learning-implementation-plan.md), [ASS-034](../assurance/ass-034-affective-learning-evaluation-protocol.md).
