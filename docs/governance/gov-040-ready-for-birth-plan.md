# Ready for birth: the safeguards, the gate and the freedom steps of SkyBot's permanent brain

> **Document control:** [GOV-040](../README.md#governance) · Governance / program plan · **State:** Adopted (owner, 2026-12-24); nothing built, to be built just before the birth; no gate line passed · **Custodian:** Repository maintainer · Revision history: Git.

Carries out [ADR-018](../decisions/adr-018-care-of-the-permanent-brain.md) (the rules of care). The permanent brain is the one born in SkyBot's body and
never reset ([GOV-037](gov-037-world-model-rebuild-plan.md) 5.4). **It is not born before every line of section 4 has passed.**

## 1. What the owner decided (2026-12-24)

> "Yes of course, I will provide SkyBot with more freedom as trust is earned. That is best. For maintaining SkyBot's brain, copies would be amazing, I'd say a new backup once every 12 hours if we continuously training. And yes, before we set up
> the main brain to run continuously, we would need to have the best-possible security and safeguards in place with the ability to pause SkyBot at all times."

Asked further the same day, and this plan approved ("yes go ahead"):

| Question | Answer |
|---|---|
| New hardware before the birth | an encrypted USB drive kept elsewhere; no second large drive and no battery backup for now |
| When to build | just before the birth; until then only documents |
| The rules of care | all adopted |
| When something looks wrong | save and pause automatically and tell the owner, who decides when it resumes |

## 2. What is true today (read 2026-12-24, nothing changed)

| Found | Why it matters |
|---|---|
| A saved brain is not complete: WM2's optimizer (its learning momentum) and update count, and the random-number states, are not saved. | Every pause sets its learning back a little. |
| `world_model.pt`, `policy.pt` and `curiosity.pt` are written in place, one after another (`_save_checkpoint_locked`). | A power cut during a save can leave a torn or mixed brain. |
| The stop file is read once per segment (`core/lifelong.py`). | "Pause at all times" is not true yet. |
| The lab's nightly encrypted backup covers `/workspace` on `main`, not the 5.5 TB drive. | The diary (GOV-039) exists once. |
| Those backups run once a day and keep 7 daily, 4 weekly and 6 monthly copies. | Not every 12 hours; older copies are thinned out. |
| The brain mirror to `node2` is retired (2026-12-03). | Its checks can be reused; the lab's backup system replaces its copying. |
| Tests and a brain run under the same account on `main`. | A mistake in any test could reach the permanent brain. |

## 3. What is built before the birth

Each item default off, read cold by a fresh reviewer, tried on throwaway brains first.

**B1. Save the whole brain** (`_save_checkpoint`, `developmental_ai/core/developmental_loop.py`)
- Add what section 2 names, and whatever else a listing of the live brain against the saved one shows is missing.
- Each save goes into its own new folder, is checked, and only then becomes the current one, in one step. The last good save is never overwritten.
- A list of fingerprints (SHA-256) is stored with it and checked before anything is loaded. `loop.refuse_brain_loss` (ASS-047 B-6) is on.
- Reuse: `atomic_pickle_dump` (`infra/progress_curiosity.py`), `loop.checkpoint_wall_minutes`, the manifest and checks of `scripts/brain_mirror/brain_mirror.py`.

**B2. Pause at any time,** three ways, none of which SkyBot can reach
- *Normal:* finish the movement, save, stop. Target under one minute, to be measured.
- *Freeze:* stop at once with everything kept in memory, as gaming mode does. For urgent moments.
- *Power loss:* back to the last local save (proposed: every 10 minutes). Without a battery, up to that much learning is lost.
- One button on the Grafana board and one command. After any of them the gap is told as a gap ([GOV-039](gov-039-looking-back-plan.md) section 3).

**B3. Automatic pause, and a message to the owner** through the lab's alerts
- Triggers: numbers that are not finite, a failed save or backup, a full or failing drive, overheating, a fingerprint that does not match, a sudden loss of old skills.
- Every limit is set from measured throwaway lives, so that false alarms are rare.
- It stays paused until the owner resumes it. This is a latch on purpose (CLAUDE.md section 4, "guard becomes latch"); what re-opens it is the owner, who has been told.

**B4. A backup every 12 hours** on the lab's encrypted, add-only backup system, in a store of its own
- Brain **and** diary, to `node1` and `node2`. The USB drive is brought home about once a week, updated, checked and taken away again.
- Kept (proposed): every 12-hour copy for 30 days, one a week for a year, one a month for good; the copies from birth and from each new stage for good.
- After each backup a labelled, short-lived copy is restored and given a short check of old skills. SkyBot's own life is not touched, and the copy is never merged back.
- The USB drive's password is also kept outside the house. Without it that copy cannot be opened after a fire.
- **To measure first:** the diary's real growth. At worst (0.9 GB an hour before compression, GOV-039 section 4) it fills the free space of `node1` and `node2` in about a month.

**B5. Security** ([SEC-001](../security/sec-001-security-policy.md))
- An account and a folder of its own on `main` that test jobs can neither read nor change; its program files are read-only while it lives.
- No network for the process it lives in, and no way from there to its earlier saves, its code, the pause or the backups.
- No GitHub workflow can reach it. The automatic trigger of `campaign-driver.yml` is decided before the birth.
- Changes on the lab's machines are homelab-infra changes: a dry run first, then the owner's yes.
- A fresh, independent security review; every serious finding is fixed before the birth.

**B6. A one-page guide** (a new operations document): pause, resume, restore, and what to do when an alert comes. Written from the rehearsals.

## 4. The gate

Pass marks are frozen here before any run; results are appended. G1 to G8 run on throwaway brains.

| # | Test | Passes when | State |
|---|---|---|---|
| G1 | Pause and resume beside a twin that was never paused | the next decisions and learning steps are identical, or the owner accepts each listed difference | **software part passes** (below) |
| G2 | Pause at 20 random moments, during saves too | 20 of 20 saved within the target time, nothing lost | **software part passes**, 10 of the 20 asked for as a save was being made, to within moments (below) |
| G3 | Kill the process at 20 random moments, during saves too | 20 of 20 wake from a whole, checked save | **software part passes** (below) |
| G4 | Restore from `node1`, `node2` and the USB drive onto a different machine | every fingerprint matches; same answers to fixed pictures within the machines' measured rounding | not started |
| G5 | Damage a file, fill the drive, unplug the network, fake each fault of B3 | each is caught, SkyBot pauses, the message arrives | not started |
| G6 | A test account tries to read, change or delete the brain and its backups | refused every time | not started |
| G7 | The security review | no serious finding open | not started |
| G8 | Dress rehearsal: one brain lives under the whole system through at least four 12-hour backups | no unexplained fault or pause | not started |
| G9 | The settings it is born with ([ASS-047](../assurance/ass-047-what-can-change-the-policy.md) B-1 to B-8) | each decided by the owner | B-1 and B-6 built, default off; B-2 to B-5, B-7 and B-8 decided 2026-12-29: off (ASS-047 8.1) |
| G9b | Steps 1 to 3 of [GOV-041](gov-041-consciousness-indicator-baselines.md) section 4 (owner, 2026-12-29): sight and slots mended; what exists measured; SkyBot can tell when its own sight is to be trusted | steps 1 and 3: the work is done and its registered bars are met; one that fails keeps this line open and comes back to the owner. Step 2 is a measurement: its registered protocol is read, whatever it shows | step 1 under way; step 2 read 2026-12-29 ([ASS-050](../assurance/ass-050-indicators-on-kept-brains.md)); step 3 not started |
| G10 | The owner's yes | given after reading G1 to G9 | not asked |

**G1 to G3 in software, registered 2026-12-26 before any counted run** (owner: "Can you make and queue the 8 other tests in order"). Everything is behind `loop.whole_save` (default off); no machine was changed and nothing here starts a permanent brain.
- **Built (B1, and B2's normal pause):** `developmental_ai/infra/whole_save.py`. A save holds what the old one left out: WM2's learning momentum and lesson count, the planner and the learning-progress drive whole, the random numbers. It is copied to a folder of its own, written through to
  the drive, fingerprinted, and only then named, in one step. Waking takes the newest save whose every fingerprint holds; a damaged one is named and kept for a person. With the switch on, a pause waits for the movement, not for the segment.
- **Tool:** `tools/ready_gate.py`, on `main`'s processor, a throwaway body life (`reach_seen`, two streams, a save every 128 decisions), seed 1. Contracts: `tests/infra/_whole_save_smoke.py`.
- **G1 passes** when a brain woken in a new process has the same weights, momentum and planner as its twin that went on, draws the same moments from memory, and after 6 lessons and 24 movements is still the same in every number; and the ordinary save, asked the same, is not (falsifier).
  Known and listed: the world starts a new episode after any pause, and the episode it fell in is closed.
- **G2 passes** when 20 of 20 pauses at random moments are saved and gone within 60 seconds, with the last movement in the save. **G3 passes** when after 20 of 20 kills, at least 10 of them while a save was being written, the newest named save is whole, the brain wakes from it, and
  at most two save intervals are lost.
- **Development tries, not evidence:** G1 first failed and showed something not known before: **every ordinary restart gives WM2 a newborn reward predictor** (dropped on purpose in case the rewards changed, but dropped also when they did not). A whole save brings it back when the
  rewards are the same; the ordinary restart is unchanged. G1 then passed; two pauses took 2.3 and 3.3 seconds.
- **Not covered yet:** the skill bank and the files a game keeps outside the brain's folder; the diary (GOV-039); a policy head's unfinished rollout; the background trainer (refused with this switch); the card (G1 is run on the processor). The freeze, the button on the board, B3 to B6 and G4 to G8
  touch the lab's machines or need the USB drive: a dry run and the owner's yes first.

**Read (2026-12-26; jobs 1124, 1125, 1126, tree `eight_20261226_code`; `runs/ready_gate/`):**
- **G1 passes:** the woken brain differs from its twin in nothing compared. The ordinary save differs in ten things (the reward predictor, the learning momentum, the lesson count, and with them its lessons and movements), so the test can see a loss.
- **G2 passes its registered rule:** 20 of 20 saved and gone, nothing lost, 10.4 to 39.3 seconds. **But no pause happened to fall while a save was being written,** which the table above asks for. That needs a run that aims at it.
- **G3 passes:** 20 of 20 woke from a whole save, 10 of them killed while one was being written; 8 to 126 decisions lost (256 allowed). Every half-made save was left without a name and never woken from.
- The pauses took about ten times as long as in the development tries (2.3 and 3.3 s). There the brain lay on `main`'s own drive, here on the shared network drive; the likely cause, not isolated.

**G2 again, aimed at saves; registered 2026-12-26 before it runs.** Same rule, and now at least 10 of the 20 pauses must fall while a save is being written (`tools/ready_gate.py g2`). The brain lies on `main`'s own drive this time, where a permanent one would.

**Read (2026-12-26; job 1299, tree `hid_20261226_code`): PASSES.** 20 of 20 saved and gone, nothing lost, 10 of them asked for while a save was being written; 1.6 to 15.4 seconds (10.4 to 39.3 on the shared network drive). So the software part of G1 to G3 is done, on the processor and
with a small, young brain. Still to come before a birth: the same on the card, with a brain of real age and size, and what is listed as not covered above.

**Corrected (2026-12-26):** the loss of WM2's reward predictor at an ordinary restart was called "not known before" above. It was known: [ASS-047](../assurance/ass-047-what-can-change-the-policy.md) section 3's table lists it, and `loop.portable_brain` (default off, ASS-029) already keeps it when the
rewards are the same. No new fix is needed for throwaway brains; for the permanent one a whole save covers it.

**Gaps found after G1 to G3 had passed (2026-12-29; CodeRabbit's review of pull request #5, each read in the code or shown on it).** The switch is off and no brain uses it, so nothing was lost. The passes above stand for what they asked; they did not ask for these:

| Fault | What it could have cost | Now |
|---|---|---|
| A save was sealed as whole although a part of it had failed to write (shown: a new policy beside an old optimizer) | A brain woken from two different moments, called whole | Every part that fails is named; the folder is not sealed, the last whole save stays, the next save tries again |
| A file that the drive cannot give back, or a list that names nothing, ended the search for a good save | No waking, although an older whole save was there | It counts as damage; the save before it is taken |
| Waking deleted weights kept without their record ([ASS-049](../assurance/ass-049-skybot-learning-audit-2026-12-29.md)), the only copy of the newest learning | That learning | They are moved to `rescued/` beside the saves first, never over another; nothing loads them by itself |
| `loop.refuse_brain_loss` asked nothing when `resume_components` was empty | A stored brain lived over by a newborn | Refused before anything is lived |
| The planner's search settings and memory size were not compared at waking | Another planner than asked for, without a word | Every setting is compared under the name it is asked by |
| The folder that holds `saves/` was not written through to the drive | The very first save, in a power cut | Written through |

Tests: `tests/infra/_whole_save_smoke.py` F and G, `tests/loop/_unrecorded_save_smoke.py`, `tests/loop/_refused_births_smoke.py`; each new case fails on the code before.

**G1 to G3 again on the mended code; registered 2026-12-29 before they run.** The same three rules and tool (`tools/ready_gate.py`), G2 with at least 10 of its 20 pauses during a save, the brain on `main`'s own drive. One that fails takes its line in the table above back to open. Jobs 1545 to 1547, tree `safe_20261229_code`, ids in `runs/q_20261229_safe_ids.txt`.

**G1 read (2026-12-29; job 1545): PASSES.** The woken brain differs from its never-paused twin in nothing compared; the ordinary save still differs in ten things, so the test can see a loss.

**G2 and G3 read (2026-12-29; jobs 1546, 1547): BOTH PASS.** G2: 20 of 20 saved and gone, 10 of them asked for during a save, the slowest 9.8 seconds. G3: 20 of 20 woke from a whole save, 10 of them killed during one. So G1 to G3 hold on the mended code, in software, on the processor and with a small, young brain; what is listed as not covered above still is not.

**G3 corrected (2026-12-30; CodeRabbit on pull request 5): the line above said more than had been tested.** The tool woke a brain before each kill, so after the twentieth kill nothing was woken: 19 wakes and one save found whole, and it asked for only 19.
- **The twentieth wake, done now** on a copy of the brain as that kill left it, half-made save and all, with the same code: it woke from `save_00000020`, every fingerprint held, and it lived on and sealed its next saves. So 20 of 20 is now true, the last one woken a day later and by hand.
- **"Killed during a save" was true.** The tool counted what it saw a moment before the kill, when a save could still have finished. The records settle it: all 10 left a half-made save behind.
- **"Asked to pause during a save" (G2, 10 of 20) was not proved in the same way:** the request came at most moments after a half-made save was seen, and the pause always lets a save finish, so nothing is left to show it. What G2 is for, 20 of 20 saved in time and nothing lost, does not rest on it.
- **The tool, mended for the run before the birth:** it wakes the last one too and asks for all the wakes; a kill counts as during a save only by what it leaves behind, a pause only if the save is still half made once the pause has been asked for.

**The whole save is on by default (owner 2026-12-30: "can you turn the full save for the restarts on my default").** `loop.whole_save: {enabled: auto, keep: 1}` in `configs/universal.yaml`; from the next code tree on.
It was off because every new behaviour starts off, and because it could not simply be switched on: it refused a brain that studies in the background, which is the default, so most runs would not have started.

| | `auto`, every ordinary run | `true`, the permanent brain |
|---|---|---|
| Studying in the background | Allowed: a save waits for the block of lessons to end, so weights and momentum are one moment's | Refused, as before |
| The old world model (`rssm_v1`) | The ordinary save, and a line that says so | Refused, as before |
| Wakes from | Its working copy, the newest there is; from the sealed save when that copy was cut off half written or is gone | The newest sealed save, every fingerprint checked |
| Newer learning that no whole save holds | Kept | Moved to `rescued/`, never deleted; a person decides |
| A save that cannot be sealed (a full drive: 5 GB must stay free) | Told; life goes on | The life stops |
| Another seed than it was saved with | The learning comes back, the random numbers and the planner's whole state do not | They come back |
| Kept | One sealed save beside the working copy, each about 380 MB for a finished test life | At least three |

Under both, the step size of the run is used, never the saved one; the momentum is the brain's.

**Two cold reviews blocked it before it was committed (2026-12-30).** No brain was harmed: it had not been switched on. Found and mended: a restart laid an older whole save over newer learning after a save that could not be sealed; a kill during the save after that deleted the newer copy; a kill while an old copy was being
deleted left a folder that looked like a brain; copies made without their replay could not wake, and a replay taken away on purpose came back; saved random numbers overrode a new seed; a new step size was ignored; an unreadable `whole.pt` stopped every restart; a brain woken and saved before its first decision lost
its planner. Tests: `tests/loop/_whole_default_smoke.py` A to H, `tests/infra/_whole_save_smoke.py` H.

**What it changes for tests:** a later leg of a tour now wakes with WM2's momentum, and with its reward predictor when the rewards are the same; both were newborn at every restart before. Compare only runs with the same setting.
**Not proved yet:** the card, and a brain of real age and size. G1 to G3 run again on this code, and the new test on the card, before any run made on it is read.

**Registered 2026-12-30, before they run;** tree `whole2_20261230_code` (= the working default `sixb_20261230_code` + commit 0fde295; `whole_20261230_code` was built on an older line and is never used), ids in `runs/q_20261230_whole_ids.txt`:
- **W-1, G1 to G3 again, the strict way, on the processor:** the rules of 2026-12-29, with the mended tool (all 20 wakes asked for). One that fails takes its line in the table above back to open.
- **W-2, `tests/loop/_whole_default_smoke.py` on the card:** passes when all eight parts pass there, falsifiers included.
- **W-3, `basic` with the new default, 32,768 decisions, seed 1:** passes when the last tenth is above -50, as for every new tree, and at least one whole save was sealed. Its cost in time is read beside `sixb_20261230_code`'s run.

If W-2 or W-3 fails, the default goes back to off until the fault is mended.

**W-1 read (2026-12-30; jobs 1609 to 1611): PASSES, all three.** G1: the woken brain differs from its never-paused twin in nothing compared, and the ordinary save still does. G2: 20 of 20 saved and gone, the slowest 7.7 seconds, nothing lost, 20 wakes. G3: 20 of 20 woke from a whole save, 10 of them killed while one was being made; at most 126 decisions lived since the last save were lost.

**W-2, first try (2026-12-30; job 1612): NOT READ, the test itself broke.** Part A passed; part B stopped on its own comparison, which held a tensor read to the processor against one on the card. It says nothing about the save, good or bad. The test now compares on the processor, passes again on the Mac, and runs again on the card as job 1614 (tree `whole2t_20261230_code`: `whole2_20261230_code` with that one test file). The fault being the test's and mended, the default stays on in the repository; no run made on it is read before 1614 and W-3 pass.

**W-2 read (2026-12-31 UTC; job 1614): PASSES.** All eight parts on the card, falsifiers included, in 46 seconds.

**W-3 read (2026-12-31 UTC; job 1613): PASSES.** `basic` is learned: last tenth +78.4 (bar -50), 32,765 decisions, four whole saves sealed, none missed. It took 5 h 40 min against 6 h 24 min for `sixb_20261230_code`, beside other work on the card, so the time says only that the saves cost nothing that shows. This check studies between its moves; background study is covered by W-2.

**So the whole save stays the default,** and `whole2_20261230_code` is the working default tree. Still not shown: a brain of real age and size.

The gate has no deadline. If a line fails, the birth waits. Building late leaves less time to find faults; this is the accepted price.

## 5. Where it stands in the order of work

1. Reaching, then the test in worlds never seen, then the richer play world, then hidden objects by acting ([GOV-038](gov-038-learning-efficiency-plan.md) 3.10).
2. The crib world (B0) and its action controls, built and tested on throwaway brains (GOV-037 5.4 to 5.6).
3. Section 3 is built and the gate is run.
4. The owner's yes, then the birth in the crib.
5. Freedom grows by section 6.

## 6. Freedom as trust is earned

| Step | SkyBot may | Shown before the next step |
|---|---|---|
| F0 | live in the crib for short stretches while someone is around | pauses, saves and backups work in real life |
| F1 | live through a night | no unexplained fault; old skills kept |
| F2 | live continuously, choosing its own goals | skills last, experience carries over ([GOV-035](gov-035-developmental-curriculum.md) section 7, signs 1 and 2) |
| F3 | choose among several worlds, and when to look back | new skills cost less with age (sign 3) |
| F4 | enter wider worlds: games, then perhaps a robot | a safety review of each |

- **The owner decides every step.** The evidence is reported; a step never happens by itself, and one can be taken back.
- **Never a reward.** SkyBot is not paid for a step.
- **Not part of any step:** control over its own pause, backups, code or network. No drive or reward is ever given for avoiding a pause (ADR-018 section 3).

## 7. What stays unprotected, by choice

- Without a battery, a power cut loses the time since the last local save.
- The diary's drive has no live twin; if it dies, up to about 12 hours of diary are lost. RAID 1 stays "later" (GOV-039 section 4).
- The USB copy is as old as its last visit home.

## 8. Everything before the birth, in one list (2027-01-02; the items marked *new* were adopted by the owner the same day, 8.1)

Owner, 2027-01-02: "yes fix both first ... We need to look through the list that qualifies SkyBot has having consciousness and see if we can mark any more off or on a longer goal list to verify absolutely everything with skybot before we start the permanent brain ... Then list what we should do based on the docs as well as what you think we should include before we start the permanent brain."

**Settled by that:** rich play and hidden things are mended on throwaway brains before the birth, not left to the permanent brain ([GOV-038](gov-038-learning-efficiency-plan.md) 3.22.3's question).

| # | What | From | State |
|---|---|---|---|
| **A. What it must be able to learn** | | | |
| 1 | A hidden ball is kept in mind: 3.13's exam passed by at least 2 of 3 throwaway brains | GOV-038 3.13, 3.23 | the cause is being looked for |
| 2 | It learns what can be learned in a rich room, and its curiosity leads it there | GOV-038 3.11, 3.24 | the cause is being looked for |
| 3 | Experience helps in a world it has never seen | GOV-038 3.12, 3.27 | built; its gate (can a brain raised elsewhere see?) comes first |
| 4 | The crib world and the controls of the fuller body, learned by throwaway brains | [GOV-037](gov-037-world-model-rebuild-plan.md) 5.4 to 5.6 | not built |
| **B. How its mind is built** ([GOV-041](gov-041-consciousness-indicator-baselines.md)) | | | |
| 5 | The eye opens in every newborn, and the slots share the scene out | step 1 (G9b) | eye: **the default since 2027-01-02** (GOV-038 3.25). Slots: `divided` 0 of 5, remedy laid aside |
| 6 | It can tell when its own sight is not to be trusted, and acts on it | step 3 (G9b) | not started |
| 7 | *New:* **the shared stage (step 5) is part of the brain it is born with** (owner, 8.1) | GOV-041 section 4 | not designed. The rules of care are looked at again with the owner before any brain has both 6 and 7, and now every birth brain will |
| 8 | *New:* ask the four existing measures again on the final design, five seeds | ASS-050 | after 1 and 5 |
| 9 | *New:* **PP-1 is reached** (owner, 8.1) | GOV-041 section 6 | not designed; the first try failed its gate |
| **C. That it lasts** | | | |
| 10 | *New:* **a life longer than its memory.** In 3.22 the memory held every moment ever lived, so "nothing lost" was never tested with old moments gone. A real life overflows it | GOV-038 3.26 | built and registered; the most important of the new ones |
| 11 | *New:* joints that were locked for a long time still learn when they are unlocked (it is born with all of them, ASS-047 5.2) | GOV-037 5.4 | not built |
| 12 | *New:* the limit on hard lessons gets a way out, or is shown not to need one: it held one part for 1,025 lessons in a row in a healthy life | GOV-039 8.38, GOV-038 3.22.3 | `part_give` built, off, never studied |
| 13 | *New:* the final recipe frozen, then five fresh births from crib to hidden things with nothing changed between them | the claim rule | last of A to C |
| **D. That it is safe and cared for** | | | |
| 14 | Saves, pause, alarms, backups, security, the rehearsal: G1 to G8 | section 4 | G1 to G3 pass in software; the rest not started |
| 15 | The settings it is born with: G9 | ASS-047 | B-1 and B-6 open |
| 16 | *New:* written down before the birth: what is done if the permanent brain is born blind, falls ill (collapses) or loses its skills; who decides; that going back to an earlier copy loses what it lived since | [ADR-018](../decisions/adr-018-care-of-the-permanent-brain.md) | written: 8.2; rehearsed in G8 |
| 17 | *New:* someone outside the project reads the evidence and the rules of care | GOV-041 section 3 is only our own reading | **the owner does this**, once everything else is done |
| 18 | The owner's yes: G10 | section 4 | not asked |

**The fourteen indicators: what could honestly be marked off before the birth.** Today none. No part is built to tick a line, and none is ever trained for (GOV-041 section 2).

| | Indicators | Why |
|---|---|---|
| **Nearest** | AE-2 (knows its own movements) | shown in 5 of 5 opened-eye brains; it cannot count while that eye is off by default |
| **May come with the repairs** | RPT-1 and HOT-1 (what it saw and expects helps it see now), RPT-2 (a scene of separate things) | a ball kept in mind under a lid is exactly the use of carried memory that ASS-050 did not find. Each needs its own test all the same |
| **Need a part that is planned** | HOT-2, HOT-3 (item 6); AE-1 (two goals weighed, GOV-038 3.21) | not built |
| **Need the largest rebuild** | GWT-1 to GWT-4, then AST-1 | item 7: it is to be there from birth |
| **Measured, not shown** | HOT-4 (a space of qualities) | place is smooth in 5 of 5; few units active in 1 of 5; brains that only ever saw a red ball cannot be asked about colour. A richer world comes first |
| **To be designed again** | PP-1 | item 9 |

**Order:** 1, 2, 3 and 10 (now), 5, 6, then the rules of care with the owner, 7 and 9, 4 with 11, 12, 8, 13, 14 to 17, 18. The stage comes before the fuller body, so that the body is learned on the brain that will be born. Nothing here has a date, and a line that fails keeps the birth waiting.

### 8.1 Decided by the owner (2027-01-02: "yes adopt all seven ... We must pass everything listed above before we start the permanent brain")

| Question | The owner's answer |
|---|---|
| The seven new items | **all adopted**: every line of section 8 passes before the birth |
| The eye | **opened by default** (GOV-038 3.25) |
| The outside reader | the owner, once everything is done |
| The shared stage | **"Must be in from birth"**: the birth waits until one works, however long that takes |
| What "passing" means for the 14 indicators | **built, tested, reported:** every planned part is built and tested on throwaway brains, and each of the 14 gets an honest result; not all have to be reached |
| PP-1, predictive coding | **"It must be reached"**: a new version is designed and tested before the birth |
| If the permanent brain is hurt | **"Repair a copy, then I decide"** (8.2) |

**What the last answers bring with them, said plainly:**
- **The birth moves further away.** The stage is the largest rebuild on the list, and PP-1 failed its gate once (GOV-041 section 4). Neither has a design yet, so neither has a date.
- **A stop comes first.** Birth brains will have both a shared stage and a sense of their own sight. So the rules of care are looked at again with the owner before the first throwaway brain that has both (GOV-041 section 6, item 2).
- **PP-1 and the rule against ticking lines.** No part is built only to tick a line (GOV-041 section 2), and a part counts only if it is used. So PP-1 is designed to do something SkyBot needs, and "reached" means what it means for the others. If a fair second try fails as well, it comes back to the owner; the bar is not lowered.
- **The stage is not forced in broken.** It is tested against the same brain without it. If it harms what SkyBot can already do, the birth waits.

### 8.2 When the permanent brain is hurt (item 16; the owner, 2027-01-02: "Repair a copy, then I decide")

| What is seen | What happens by itself | What is done next |
|---|---|---|
| **Born blind** (under 0.25 of a thing in its world drawn, GOV-038 3.10.5) | saved and paused, the owner is told | the eye and the slots are looked at in a copy |
| **Collapse** (the rule of GOV-039 8.22) or broken numbers | the same | the last lessons are replayed on a copy, to find the first bad one |
| **Skills lost** (each stage's exam, asked of a copy after every backup) | the same | first told apart from a bad day of the exam: the last three saves are asked too |
| **A save or backup fails its check** | the same | the newest copy that passes is found and named; nothing is overwritten |

1. **It stays paused.** For SkyBot the next moment follows the last, so waiting costs it nothing.
2. **The hurt brain is kept as it is,** with its diary. Nothing is repaired in place.
3. **Repairs are tried on a copy** that is labelled, short-lived and never merged back (ADR-018 section 3).
4. **The owner gets both choices in plain words:** the repair, with what it changed; and the newest healthy save, with how many hours of life it would lose. The diary of those hours is kept either way.
5. **Only the owner chooses, and only the owner resumes it.** It is never replaced by a new birth without the owner's word.

Still to be set from throwaway lives: the numbers that start an automatic pause, so that false alarms are rare (section 3). All of this is rehearsed in G8 before the birth.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [OPS-005](../operations/ops-005-operations.md): Operations
<!-- backlinks:end -->
