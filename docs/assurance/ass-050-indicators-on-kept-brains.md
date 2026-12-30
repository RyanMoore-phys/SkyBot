# Four consciousness indicators, asked of brains already kept

> **Document control:** [ASS-050](../README.md#assurance-and-evidence) · Assurance / experiment protocol · **State:** Registered 2026-12-29 before any brain that counts was asked; read 2026-12-29: AE-2 shown, RPT-1, HOT-1 and HOT-4 not shown (section 5.1) · **Custodian:** Repository maintainer · Revision history: Git.

**Authority:** [GOV-041](../governance/gov-041-consciousness-indicator-baselines.md) section 4, step 2 ("measure what exists, on brains already kept"); the owner, 2026-12-29: "yes to all three" (steps 1 to 3 come before the birth) and "yes go ahead" (this plan, with its pass marks set first).

**What this can and cannot say.** It asks whether four properties named by Butlin, Long et al. (2023) are at work in SkyBot's world model. It does not ask whether SkyBot is conscious, and no result here is evidence that it feels anything.
Nothing in a brain is changed, trained or paid (GOV-041 section 2, rule 5).

## 1. The brains

| Kind | Which | Why |
|---|---|---|
| **Counted** | `runs/eye_life/open/plain_s21` to `s25`: five whole lives with the opened eye (GOV-038 3.18.1) | all five end seeing the ball (0.69 to 0.81); a blind brain can answer none of this |
| **Newborn** | the same five on the day they were born (`snaps/snap_0.pt`) | what comes with the build is not learned: it is taken off each brain's score |
| **Blind** | `runs/eye_life/plain/plain_s22`, `s24` | known blind (0.00): a question they pass is void, it does not ask about seeing |

The opened eye is off by default, so by GOV-041 rule 1 nothing found here counts as *reached*. It says what this design does.

## 2. The questions (`tools/devworld/indicators.py`)

The arm world the brains lived in, 60 scenes, two separate sets of them. A "twin" scene is the same in everything but the ball's place. "The ball" means the share of it in the brain's drawing, taken as the difference between two drawings: the scene with the ball and the same scene, looked at in the same way, without it.
Every cut stays among things the brain knows: another past or another movement, never a scrambled one.

| Question | Indicator | What is done | Score |
|---|---|---|---|
| `gather` | RPT-1, recurrence | six looks at pictures too poor for one look | the ball after six looks, less the better of (one look alone; five looks at the twin, then one here), less what six CLEAR looks give over one clear look |
| `expect` | HOT-1, top-down seeing | ten clear looks, then three poor ones | the ball with its own expectation, less the better of (the twin's expectation; one poor picture alone). Nothing unless the poor pictures still move the drawing by 1 % of the ball |
| `mine` | AE-2, embodiment | one and the same picture change, met beside the movement that made it and beside another | how often it is less surprised by its own, less 0.5 |
| `outside` | AE-2, embodiment | while it moves, someone else pushes the ball 4 cm | how well its own surprise tells pushed from unpushed scenes (AUC), less the better of (given another movement; expecting nothing to move) |
| `place` | HOT-4, a space of qualities | the ball at 30 places, 4 arm postures | rank correlation of distances inside with distances outside, among balls that do not overlap, less the better of (its newborn; the pictures' own) |

**Why these.**
- **`outside` and not `mine` alone:** a blind brain passes `mine`, since it places its arm by feel. The paper asks for the knowledge to be used in perceiving or controlling, and leaves planning out.
- **`place` only among balls that do not overlap:** there the pictures differ equally however far apart the balls are, so an order inside is not copied from the pixels.
- **Colours are asked and told, and decide nothing:** these brains have only ever lived with a red ball.

## 3. The bars, frozen before any counted brain is asked

- **A brain is beyond** when its mean over the two sets is above both the least effect and the noise floor. The floor comes from the difference between the two sets (t rule, 5 degrees of freedom, 5 % shared by five questions; `tools/power_plan.py kofn_verdict`). **A question holds** with at least 4 of 5 brains beyond and a positive mean.
- **Least effect:** `gather` 0.10 and `expect` 0.10 (a tenth of the ball); `mine` 0.20 (70 % right); `outside` 0.05; `place` 0.10.

| Indicator | Shown when |
|---|---|
| **RPT-1** | `gather` holds |
| **HOT-1** | `expect` holds |
| **AE-2** | `mine` and `outside` both hold |
| **HOT-4** | smooth: `place` beyond, and the ball's place moves the slots at least a tenth as much as the arm does, in the same 4 of 5 brains; AND sparse: `dense` at most 0.32 (half of the 0.64 that bell-shaped numbers give) and below its newborn's, in 4 of 5 |

- **Void:** a blind brain beyond the bar of `gather`, `expect`, `outside` or `place`. A missing, foreign or differently asked record stops the reading.
- **Settings:** noise 0.25, three poor looks, push 4 cm.

**What each outcome does.** *Shown:* GOV-041's row gains "shown in the opened-eye design (ASS-050)"; the count of what is reached does not move. *Not shown:* a row that says "by design" is rewritten to "built in, but not shown to be used". *Void:* the row stays, and the question is asked another way or dropped.
No part is built to turn a "not shown" into a "shown" (GOV-041 rule 6). A miss that points at a fault SkyBot suffers from is taken to the work it belongs to.

## 4. Practice, on brains that do not count

Used to set the noise, the push and the bars: a brain of the slot studies with the opened eye (`stay_long/w0`), two with the older eye (`eye_life/plain` 21, `small_life` 22), and one blind brain (22, which is also a control).
Noise 0.25 was chosen because one poor look then leaves the opened-eye practice brain about half of what one clear look gives.

| Practice brain | `gather` | `expect` | `mine` (share right) | `outside` | `dense` |
|---|---|---|---|---|---|
| opened eye | 0.04 / 0.02 | 0.02 / 0.03 | 1.00 | 0.12 / 0.13 | 0.43 |
| older eye, `small_life` 22 | -0.12 / -0.12 | 0.11 / 0.11 | 0.97 / 0.95 | 0.03 / 0.00 | 0.49 |

**Expected from this, written down first:** RPT-1 not shown, HOT-1 not shown, AE-2 shown, HOT-4 not shown (smooth, but not sparse). It is run all the same: one practice brain is not five, and two rows of GOV-041 rest on reading the code alone.

**Faults found in the tool before it was used, in order:**
1. Pictures were handed over colours last. The brain takes that in silence: one that sees 0.95 of the ball read 0.20. Found because the known seeing brain scored like the blind one.
2. The first questions about the arm, and the first form of `place`, were passed by the blind brain. They were replaced.
3. A newborn's grey drawing was credited with 0.82 of the ball. Shares are now differences between two drawings.
4. An independent cold review found six more, all mended. The worst: the single look began in a state no brain is ever in. With that mended, an apparent gathering of 0.24 in an older-eye brain became -0.02.

Contracts, on pretend brains with known answers: `tests/devworld/_indicators_smoke.py` (A to G).

**Limits.**
- The brains never lived with noisy pictures. A "no" to `gather` or `expect` means: not with this kind of poor picture.
- No kept brain passes `gather` in practice; only the pretend ones show that the tool can say yes to it.
- `gather` cuts the carrying from picture to picture, not the two rounds inside one look. A brain that needs several clear looks to see well uses its loop too: that is told (`clear` against `clear_one`) and not counted.
- One world, one ball, an arm of two joints. The reading of the paper is our own.

## 5. Result

Job script: `tools/devworld/indicators.sbatch` (processor only); records in `runs/indicators/`, read by `indicators.py score`.

### 5.1 Read (2026-12-29; job 1562, tree `ind_20261230_code`): AE-2 shown; RPT-1, HOT-1 and HOT-4 not shown

All 12 records are in, nothing is void, and the verdict was checked against the raw records. Each number is a brain's mean over the two sets of scenes, after its baseline is taken off, set by set:
- `gather`, `expect`, `outside`: less its newborn's score, or less 0 where that is below 0;
- `mine`: less its newborn's share, or less 0.5 where that is below 0.5;
- `place`: less the greater of its newborn's and the pictures' own correlation;
- `dense`: as it is, nothing taken off. The blind brains' columns: no newborn is taken off; `place` less the pictures' own, and 0 where the ball does not move the slots.

| Question | Brains 21 to 25 | Bar | Beyond | Blind 22, 24 |
|---|---|---|---|---|
| `gather` | -0.004, -0.040, -0.072, -0.020, -0.003 | 0.10 | 0 of 5 | 0.000, 0.000 |
| `expect` | -0.003, -0.024, -0.062, -0.047, -0.020 | 0.10 | 0 of 5 | 0.000, 0.000 |
| `mine` | 0.492, 0.487, 0.483, 0.492, 0.487 | 0.20 | 5 of 5 | not asked of it (section 2) |
| `outside` | 0.084, 0.120, 0.088, 0.133, 0.075 | 0.05 | 5 of 5 | 0.000, 0.016 |
| `place` | 0.689, 0.578, 0.625, 0.601, 0.669 | 0.10 | 5 of 5 | 0.000, 0.000 |
| `dense` (at most 0.32) | 0.445, 0.442, 0.453, 0.308, 0.469 | 0.32 | 1 of 5 (4 needed) | told only |

| Indicator | Verdict | In plain words |
|---|---|---|
| **RPT-1** | not shown | six poor glimpses tell it no more than one |
| **HOT-1** | not shown | knowing the scene does not help it read a poor picture |
| **AE-2** | **shown**, in the opened-eye design | it tells its own changes from another's, and knowing its own movement helps it notice a push from outside |
| **HOT-4** | not shown | places close together outside are close together inside (smooth), but too many units are active (not sparse) |

All four came out as section 4 expected. By GOV-041 rule 1 none is *reached*: the opened eye is off by default.

**Seen beside it (looked for after the reading, so not a claim):**
- **A poor picture wipes out what it knew.** After ten clear looks and three steps with the eye shut, the drawing still holds 0.61 to 0.72 of the ball. After three poor looks instead, 0.12 to 0.37. It does not know when not to trust a picture. That is what GOV-041 step 3 (HOT-2, a sense of its own sight) is about.
- **Six clear looks are no better than one** (0.63 to 0.72 against 0.68 to 0.79, lower in 5 of 5). What it carries over does not help it see the ball, and may cost a little.

**The scorer mended after the reading (2026-12-30, CodeRabbit on pull request 5).** It compared rounded numbers with the bars, and asked only that all records were made alike, not that they were made as section 3 registers. Both are mended with a test each; the same records give the same verdict file, byte for byte.

**What this does not say.** Not that the loop or the expectation is useless: they hold the ball while the eye is shut. These brains never lived with poor pictures, so they had no reason to learn to weigh them. `outside` passes by a modest margin: AUC about 0.75 to 0.86 given its own movement, 0.65 to 0.74 without it.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [GOV-040](../governance/gov-040-ready-for-birth-plan.md): Ready for birth: the safeguards, the gate and the freedom steps of SkyBot's permanent brain
<!-- backlinks:end -->
