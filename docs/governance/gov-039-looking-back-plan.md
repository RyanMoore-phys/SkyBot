# Looking back: how SkyBot learns causes that are further away than its lesson

> **Document control:** [GOV-039](../README.md#governance) · Governance / program plan · **State:** Adopted (owner, 2026-12-23); LB-1 and LB-2 passed (8.9, 8.10); WM2 learns a 16-moment wait with four times the study (8.13), so LB-3 and LB-4 may be prepared · **Custodian:** Repository maintainer · Revision history: Git.

Builds on [GOV-037](gov-037-world-model-rebuild-plan.md) (WM2; this is how its C-7, events and memory, is carried out),
[GOV-038](gov-038-learning-efficiency-plan.md) (goals and planning), [GOV-025](gov-025-human-like-long-term-memory-plan.md)
(replay) and [ASS-030](../assurance/ass-030-lifelong-memory-protocol.md) (the disk store).

## 1. Why

- One lesson is 32 moments: 1.6 s in the arm world (20 decisions a second), about 3.7 s in Doom. A cause further back than that, with
  nothing in between that connects it, sends no learning signal to its effect.
- Lengthening the lesson does not solve it: one hour in the arm world is 72,000 moments, about 500 GB of graphics memory at roughly 7 MB each
  (an estimate); `main` has 8 GB.
- Choosing moments as they happen does not solve it either: surprise marks the EFFECT. The cause looked ordinary at the time.
- Owner, 2026-12-23: "by looking back, like how humans do it"; then "write out the documents for this test and include these tests in the
  implementation plan ... bring these tests to top priority without stopping current tests ... Make sure that what skybot is receiving is truthful".

## 2. The mechanism

| Step | When | What happens |
|---|---|---|
| **Diary** | awake | every moment is kept: picture, movement, what the body felt, how surprised SkyBot was |
| **Open question** | awake | a surprise beyond what is usual THERE, and still there after the last lesson was restudied, is noted |
| **Compare** | asleep | the moment is set beside the most similar moments that ended as expected; what differed BEFOREHAND is a suspect |
| **Check** | asleep | a suspect counts only if remembering it makes the surprise smaller |
| **Stitched lesson** | asleep | 16 moments around the suspect, the TRUE time gap, 16 around the effect: still one lesson of 32 |
| **Try it** | next life | the best guess becomes a goal: bring the suspect about again, and also leave it out |
| **Recall** | awake | the present calls up the memory that matters, so that the link can be used while living |

**Telling noise from a mystery.** (a) SkyBot learns how unpredictable each thing usually is, and only surprise beyond that counts. (b) The same
situation tried again with different outcomes is chance, or a cause it cannot see. (c) A question has a limited number of tries, then is parked
and comes back later: parked, never deleted, so the guard cannot become a latch. Learning speed alone is NOT enough: P-C (GOV-038 3.4.3) showed it
reads how easy a motion is, not whether it is lawful.

**Hidden objects.** When a hidden thing comes back, the diary holds where it went in. Looking back gives SkyBot its own evidence that it was there
all along. Permanence is still not learned today (GOV-038 3.3.1: 1 of 3).

## 3. Truthfulness: rules every part must meet

1. **Only what was lived.** The diary holds SkyBot's own senses and movements, exactly as they were (lossless). Never an imagined, repaired or
   invented moment. Imagination is never written into it.
2. **A gap is always told as a gap.** A stitched lesson states the true elapsed time and never poses as 32 moments in a row.
   **Known defect, to fix before LB-4:** WM2 accepts `elapsed` today and ignores it (`wm2.py`, `compute_loss`), so a stitched lesson would look continuous.
   Fixed 2026-12-23, section 8.3.
3. **Order is kept.** The earlier moment is shown earlier.
4. **A moment without a body reading** (a crashed step) is stored as missing, never as zeros.
5. **Nothing from the evaluator.** Which lamp is lawful, what the true cause was and any told goal are kept outside the diary, for scoring only.
6. **The worlds do not lie.** A law of a test world never changes in secret; a random lamp is truly random.
7. **Control arms** that study the "wrong" memory still show two real moments of that life with their true gap. They run on throwaway brains only.
8. **No reward** for an open question, an answer or a recall (GOV-035 section 2).

## 4. The diary: where it lives and when it goes

- **Built on what exists:** `world_model.lifelong_memory` (default off) already stores the replay losslessly on disk from a background thread.
  New: keep everything (no eviction), store the body sense, the surprise and the time of each moment, one folder a brain, and an index.
- **Place:** `main`'s 5.5 TB drive (4.9 TB free on 2026-12-23), `/mnt/temp_drive/skybot_diary/<brain id>/`. At most about 12 KB a moment before
  compression, about 0.9 GB for an hour of arm-world time. That drive is slow at jumping about, so the index lives on the fast disk.
- **Index:** a small fingerprint for each moment, made from WM2's slots. WM2 keeps learning, so old fingerprints go stale (the posture reader failed
  exactly this way, GOV-038 3.8.1): sleep refreshes them, and the pictures stay the truth.
- **Each brain has its own diary.** It records which brain lived it and is never read by another brain.
- **Deleting** (owner: "delete diaries if they have not been experienced by an active brain"): a diary whose brain is retired goes on a list with its
  size and last use. It is deleted after the owner agrees to that list. The continuing brain's diary is never on it.
- **One copy only, for now** (owner, 2026-12-23: "keep the diary only there for right now, I will buy another drive at a certain point to do a simple
  raid 1 system with 2 drives"). A failed drive loses it. RAID 1 guards against a dead drive, not against a deletion or a bad write.
- **The permanent brain's diary is backed up from its first day** (owner, 2026-12-24): with the brain, every 12 hours, to `node1` and `node2`, and to a USB drive kept elsewhere ([GOV-040](gov-040-ready-for-birth-plan.md) B4). The lab's nightly
  backup does not cover this drive today. Its real growth is measured before the birth. Diaries of throwaway brains stay on the one drive; RAID 1 stays "later".

## 5. The tests, in order

Every test: throwaway brains, development pilot first, exact numbers frozen in this document BEFORE the counted run, 3 seeds, a falsifier in its
suite. "Passes" means 2 of 3 seeds unless it says otherwise.

| Test | Question | Must beat | Passes when |
|---|---|---|---|
| **LB-1** Diary | Is the life kept exactly, and cheaply? | the live record | every sampled moment comes back identical, also after a kill and restart; living is at most 5 % slower; another brain's diary is refused |
| **LB-2** Noise | Does SkyBot ask about the mystery and not the flicker? | picking surprises by size alone | among its open questions the lawful lamp's share is higher than under size alone, and at least 0.75 |
| **LB-3** Finding | Does it find the true cause? | the newest, the most surprising and a random memory | the true cause is among its first 5 suspects in at least half of the cases, and more often than under all three |
| **LB-4** Learning | **Does studying the pair teach the link?** | the same number of lessons stitched to a wrong memory; ordinary lessons | on life never studied, the lamp is foreseen better than under BOTH controls |
| **LB-5** Trying | Does trying it out drop false causes? | the same time only watching | a decoy that merely came along before is dropped, the true cause is kept, in 3 of 3 |
| **LB-6** Sleep | Is it better asleep, between lives? | the same number of lessons while awake | LB-4's gain at least as large, and living no slower |
| **LB-7** Peekaboo | Does it help with hidden things? | the same life without looking back | GOV-037 5.1's permanence gate, tested by moving the screen aside |

- **LB-4 decides the program.** If wrong memories teach as well as right ones, the search is not what helps (IMP-50's shuffled bandit did nearly as
  well as the real one, ASS-040). Then stop and say so; LB-5 to LB-7 are not run.
- **LB-4 has two parts.** 4a: the memory is handed over (does the link get learned at all?). 4b: SkyBot recalls it by itself.
- **Positive control:** a delay inside one lesson. If ordinary lessons cannot learn that one, the world or the model is at fault, and nothing else is read.

### 5.1 The world for LB-2 to LB-6: button and lamps

One small MuJoCo room, first person, 64 x 64, 20 decisions a second. A button; a lamp that lights a fixed time after it is pressed; a second lamp that
lights at random equally often; a decoy that often, but not always, moves shortly before a press. Delays: 16 moments (inside one lesson, the
positive control), 100 (5 s), 600 (30 s) and 2,400 (2 minutes). For LB-2 to LB-4 the button is pressed at random times, so these tests do NOT wait
for reaching. LB-5 and LB-7 do: SkyBot must press the button and move the screen itself.

## 6. Order of work and priority

1. **LB-1 to LB-4 come first of all new building** (owner 2026-12-23), ahead of P-F (hierarchy) and the policy head on the arm.
2. **Reaching goes on beside them** (GOV-038 3.8), because LB-5 and LB-7 need it.
3. **Running jobs are not stopped.** When a test is ready it is submitted, and waiting jobs of lower priority are held behind it (Slurm is
   first-in-first-out). P-E and P-G (998, 999) keep their place: LB-5 uses SkyBot's own choice of goals.
4. Then LB-6, LB-5 and LB-7.

## 7. Risks

| Risk | What is done about it |
|---|---|
| A recalled memory is not used (SkyBot's policy once held a cue and ignored it, ASS-043) | LB-4a before 4b |
| With enough memories something always fits by luck | the "check" step on other moments, then LB-5 |
| Noise fills the list of questions | LB-2; limited tries; parking |
| Stale fingerprints | refreshed asleep; pictures are kept |
| Sleep takes time from living | LB-6 counts the total |

## 8. Records

Results are appended below, never edited into the rules above.

### 8.1 LB-1 built (2026-12-23; development, not evidence)

**Built:** `developmental_ai/world_model/diary.py`, `diary.enabled` (default OFF, `configs/universal.yaml`), `tools/diaries.py` (whose diaries are there;
delete one only with the owner's agreement). A module of its own, not a mode of the disk store of section 4: that store writes zeros where the body was
not read, drops short stretches, keeps no time and deletes files it cannot read (rules 1, 2 and 4). Its lossless page format is reused. No reward is kept.
- A brain now has a name (`brain_id` in `loop_meta.json`), kept only while its world model is kept.
- Suite `tests/world_model/_diary_smoke.py` A-F: exact; SIGKILL and waking; gaps never joined; not felt is not zero; another's life refused; deleting.
- A drive that is too full at the start is refused. First live try: every page was refused by the free-space guard and the run went on; now it does not start.

**Live check** (`tools/devworld/diary_live.py`: the world's own record against the diary; 1,024 moments, CPU, two streams): every picture exact and in
order, every movement right, nothing lost, about 3.6 KB a moment.
- **Found: at the first moment of every episode SkyBot was given the body of the episode BEFORE** (11 of 11, both streams), so its replay paired a new
  picture with an old body. Older than the diary, in every game whose body sense is not empty.
- **Fixed behind `loop.body_at_reset`** (default OFF; on in `reach_imagine.yaml`): 1,024 of 1,024 right. **Making it the default is the owner's call**:
  it changes what every game's world model is trained on.

**LB-1's counted run, frozen before it runs:** `main` (GPU), `reach_imagine`, diary on the 5.5 TB drive, seeds 1-3, 4,096 decisions each.
1. `diary_live.py` says PASS in 3 of 3 (pictures, movements, body; nothing lost).
2. One more life is killed with SIGKILL past its half and woken: everything on disk is exact, at most 64 moments a stream are missing, and the
   second session does not continue the first.
3. The same seeds with the diary off, one after the other on the same machine: the median time of a segment is at most 5 % longer with it on.

**Amended before any counted run (2026-12-23):** (2) the harness cannot wake a killed run, so the two are read on two lives: one killed past its half, and
one brain that lives through two legs (two wakings of one brain: two sessions of one diary). (3) is read as the median time of an EPISODE, which the
world itself writes down. Job script `tools/devworld/lb1_diary.sbatch`; both cases pass in a small CPU dry run (killed: 27 moments a stream missing).

### 8.2 `loop.body_at_reset` is the default (2026-12-23; owner: "yes turn the body-feeling fix on everywhere")

- `configs/universal.yaml`: `true`. Every path that starts a life hands its body over: both stepping bodies, the first reset, a rebuilt client, a healed
  stream; a world that never came up is "not felt". `tests/infra/_body_at_reset_smoke.py` (falsifier: off, the last life's body stays).
- Live check with no setting of its own: 1,024 of 1,024 moments right, 22 lives begun with their own body.
- **What earlier results are affected:** any run whose game has a body sense had one wrong pairing an episode. Not re-run; read them with that in mind.
- **Re-check, registered before it runs (BR-1):** `rw/posctl.sbatch`, ViZDoom `basic`, the new tree, everything at its default, 32,768 decisions, seeds
  1-3. **Passes when at least 2 of 3 learn it** (last tenth above -50; under WM2 before: 17 of 20 fresh seeds). If the last tenths equal the earlier
  tree's to the digit, `basic` has no body sense to correct and nothing changed there.

### 8.3 Skipped time is told, or the lesson is refused (2026-12-23)

`world_model.wm2.gap_token` (default OFF: no weight more, the same loss to the bit). A lesson may say how many moments were skipped before each frame.
- The model is told how long the gap was, in the place where it is otherwise told its movement.
- The first moment after a gap is not scored, nor is a look-ahead over one: nobody could have foreseen it. The movement before a gap is not blamed for it.
- **Switch off, a stitched lesson is refused**, and so is `elapsed`, which was swallowed in silence before. Time running backwards is refused.
- `tests/world_model/_gap_token_smoke.py` A-E pass, on `main`'s card too (recorded and plain walk 3e-07 apart).
- The replay's own lessons never cross an episode's end, so nothing trained so far was given a hidden gap this way.

Queued: LB-1 = job 1005; BR-1 = 1006-1008; both behind P-E (998). (1001-1004 were cancelled before they started: LB-1 waited for 2.6 GB of the card, and a life
with lessons of 8 clips takes about 2.8 GB, as the development life `im_b4` showed by running out of memory.) `rw/lb_guard.sh` keeps the lower-priority jobs held until these have started.

### 8.4 The button-and-lamps room is built (2026-12-23)

`tools/devworld/lamp_room.py`, tests `tests/devworld/_lamp_room_smoke.py` A-F (pass on the Mac, and on `main` with real pictures). Development, no brain yet.
- **The law:** any press of the button, by a stick or by SkyBot's own hand, lights the lawful lamp exactly `delay` moments later (16, 100, 600, 2,400).
  Nothing else lights it. The next press waits until that lamp has gone out, so each lighting has one cause.
- **The random lamp** has its own clock of the same kind: 163 +- 105 moments between lightings against 170 +- 106 (delay 16). It falls on the
  lawful lamp's moment as often as chance: 203 times against 195 expected, 40 fresh seeds.
- **The decoy** is pushed 10 to 19 moments before a press in 307 of 380 presses, and 92 times on its own. It lights nothing.
- Side and colour change with the seed (8 layouts), so no place or colour means "cause".
- One unbroken life, no episodes. `--truth` writes what really happened to a file of its own; the diary never holds it.
- **Seen in the pictures alone** (one life read back from its diary, delay 100, 5,000 moments): one lamp lit exactly 100 moments after a press in 20
  of 20 lightings, the other in 0 of 22; every press and every decoy push was visible.
- Cost: about 100 moments a second on `main` beside other jobs, 0.2 KB a moment.
- The card may draw the same life a few pixels apart, by 1 step of 255. The diary keeps exactly what was seen; the test compares with that.
- **Known limits, for the pilot to watch:** the lamps are small (about 43 of 4,096 pixels change), so WM2 may overlook them: the 16-moment positive
  control is read first. A raised or falling stick can hide part of the lamp behind it.

Next: LB-2 (what is usually surprising, and the list of open questions), pilot first; its numbers are frozen here before the counted run.

### 8.5 LB-2 amended before any run (2026-12-23), and a fault in the room

**The room had a second law nobody announced.** In 8.4 the next press waited until the lamp had gone out, so the lamp truly foretold the press, while
section 5.1 says presses come at random times. The search below found it on known lives. Fixed: presses, the random lamp and the lone decoy
pushes each follow a clock of their own that looks at nothing else. Every lighting still has exactly one cause, `delay` moments earlier; with long
delays several presses can now be waiting for their lamp. The figures in 8.4 for the decoy and for the time between lightings are of the older room;
the test prints the new ones. No brain had studied that room.

**LB-2 as written in section 5 cannot be passed honestly.** Beyond one lesson the two lamps are the same to SkyBot at the moment they light: same look,
same length, same kind of clock. Neither the size of a surprise nor how usual it is there can tell them apart; that takes looking back. So:
- "The noise test" now asks whether **looking back** keeps the mystery and drops the flicker. Learning what is usually surprising stays, for things that
  flicker all the time.
- `tools/devworld/open_questions.py`: surprises that look alike are one kind of thing (SkyBot's own kinds). For each kind it searches the first half of
  the life for what, and how long ago (further back than a lesson), foretells it better than its own rhythm does. It is asked about only if that holds on
  the second half, by more than the same search ever finds when the thing's times are slid round the clock (40 times).
- This moves LB-3's comparing into LB-2. LB-3 keeps its own question: the right single memory for a given moment.
- The pass mark stays: the lawful lamp's share of the open questions at least 0.75, and higher than under size alone. The remaining numbers are frozen
  after the pilot, before the counted run.

On known lives (no brain, `tests/devworld/_open_questions_smoke.py`): the lawful lamp was asked about in 8 of 8, delays 100 and 600, each time with the
button that long ago as the suspect; the random lamp in none. Where nothing causes anything, 1 of 48 things was asked about.

### 8.6 The LB-2 pilot read, and the prediction that cannot see its own memory (2026-12-23)

Development, one brain a delay, the same room lived twice (20,000 moments each), 20,000 study steps of 4 clips. A pilot is not evidence.

**The lamps are seen.** Lighting up surprises SkyBot 280 to 390 times more than a quiet moment, a decoy push 30 times, a press 12 to 16 times.

**First reading: nothing was asked about, through two faults of the asking tool.**
- `happenings` stopped at the first surprise that lay beside a bigger one, where it should have skipped it: 13 and 32 happenings kept, of about 500.
  The known lives of the test never had two so close in that order. Fixed; the test now holds such a pair.
- Where nothing moves, the everyday spread of surprise is nil (0.01 %), so ripples of 1 % counted as standing out. What stands out must now also be at
  least 3 times the everyday surprise. In the pilot nothing lies between 1.1 and about 9 times, so any mark in between gives the same list.

**Read again from the same saved surprises (no new run):**

| Room | Lawful lamp's share of the open questions | Under size alone | Random lamp | Suspect named for the lawful lamp |
|---|---|---|---|---|
| 100 moments (5 s) | 0.98 | 0.73 | 0 | the button, 97 to 112 moments earlier (gain 1.08 a happening, chance at most 0.02 to 0.06) |
| 16 moments (0.8 s) | 0.98 | 0.75 | 0 | the decoy, 34 to 40 earlier (gain 0.053, bar 0.05: barely) |

The tool was corrected on these lives, so they prove nothing about it: the counted run uses fresh seeds and other layouts. The mark of 3 is frozen here.

**The positive control FAILS: the 16-moment wait is not learned.** Cause and effect lie inside one lesson, yet the lawful lamp surprises as much as the
random one (393 against 391 times quiet). It also explains the second row above: the lamp should not have been a mystery there, and the suspect
is a thing that goes with the cause, not the cause. LB-4 stands on this: a stitched lesson can only teach what an ordinary lesson can.

**A gap in WM2's design, found by reading the code.** WM2 keeps two memories: the slots (the things it tracks) and the scene memory `h`. The prediction of
the next moment reads the slots and the action only. `h` never reaches it, and only the reward and continue heads teach `h`. Read from the pilot's
states just before the lamp lights (linear reader, first half of the life to second half): a press 16 moments ago is told from no press at 0.99 from
`h` and 0.82 from the slots (0.5 is a guess). So SkyBot holds the press, best in the place its prediction cannot look. That this is the cause of
the failure is NOT shown.

**Registered before it runs (development): `world_model.wm2.scene_token`**, default off: `h` is one more token the prediction attends to, in the walk, in the
looks ahead and in imagination. Off, WM2 trains the same to the bit as before (three settings). Test: `tests/world_model/_scene_token_smoke.py`.
- Same diary, seed, steps and batch as the pilot's 16-moment brain; the only difference is the switch.
- It helps if the lawful lamp's middle surprise falls to half the random lamp's or less.
- If it does not, the next single change is 4 times the study with the switch off, then on. Lamps are not enlarged: they are seen.
- Whatever it shows, it is one seed. The default stays off until a counted test, and the owner decides.

#### 8.6.1 The scene memory read: the wait is learned (2026-12-23; development, one seed)

| 16-moment room, same diary, seed and study | Lawful lamp, times quiet | Random lamp | Asked about the lawful lamp |
|---|---|---|---|
| `scene_token` off (the pilot) | 393 | 391 | yes (it should not be a mystery there) |
| `scene_token` on | **65** | 383 | no |

Registered bar: half the random lamp's or less; read 0.17: **it helps.** 105 of 129 lightings are foreseen. The other 24 are nearly all those where the random
lamp lit within the 24 moments before: still a surprise in 88 % of such cases, 3 % otherwise. A flash during the wait makes it lose count.

**Independent review before anything counted (cold).** No leak of the answer into the prediction, and off is unchanged. Three findings, all fixed first:
- The repaired `happenings` counted the slope of one long, fading surprise as several. A happening must now be the peak of the whole score around it.
  Read again, the pilot's shares in 8.6 are the same (0.98 and 0.98).
- The test never ran the looks ahead as training scores them off the card. It does now, and a build with the memory one moment late fails it.
- The test of the 3-times mark could not fail. It now shows that without the mark the ripples stand out.

Known limits: in looks ahead the scene memory moves on with a body sense of zeros, as `imagine_step` always did. A brain saved without the switch does not
go on with it: the world model starts afresh, and says so.

### 8.7 LB-2 and the scene memory, counted: registered 2026-12-23 before it runs

`tools/devworld/lb2_noise.sbatch`, tree `lb2_20261223_code`. Fresh brains, seeds 2, 3, 4, rooms 2, 3, 4 (the pilot was room 1), delays 16 and 100. Each brain lives
twice in its room (20,000 moments, new clocks); WM2 studies the first life (20,000 steps of 4 clips) with `scene_token` off and on, and the second life
is walked and asked about. One difference between the arms. Everything in `open_questions.py` is frozen as in that tree.

- **The scene memory is needed and works** when, in the 16-moment room, the lawful lamp's middle surprise is at most half the random lamp's with the switch
  on AND more than half with it off, in 2 of 3 seeds.
- **LB-2 passes** for an arm when, in the 100-moment room, the lawful lamp's share of the open questions is at least 0.75 and higher than under size alone, in 2 of 3
  seeds. Both arms are read and reported; the arm that counts for LB-3 and LB-4 is `on` if the scene memory passes, else `off`.
- **The positive control** (section 5) is the first bullet's `on` arm: if it fails, LB-3 and LB-4 wait.
- Reported beside: is the lawful lamp still asked about in the 16-moment room (it should not be with the switch on)?
- Passing does not turn the switch on by default. That needs the reaching and `basic` checks with it on, and the owner.

A dry run of the script went through every line (1,500 moments, 20 steps; not a result).

### 8.8 LB-1 read (2026-12-23; job 1005): exact and cheap; the waking life crashed on a full graphics card and is still to be read

| Rule (8.1) | Result |
|---|---|
| 1. The life is kept exactly | **PASS 3 of 3:** 4,096 moments a stream, two streams a seed; every picture, movement and body right; nothing lost |
| 2a. Killed without warning past its half | **PASS:** 1,280 moments a stream exact on disk, 1 moment a stream missing (at most 64 allowed) |
| 2b. One brain, two wakings, one diary | **not read:** the life crashed after 20 seconds, before its first page |
| 3. It costs little | **PASS:** episode time +2.1 %, -3.6 %, -0.5 % with the diary on; median -0.5 % (at most +5 %) |

- **The crash is not the diary's:** `CUDA out of memory`. P-E's seed 3 held 3.3 GB of the card, the noise test 1.4 GB, this life 2.7 GB and growing. The
  script waits for 3.4 GB free before a life starts, but a neighbour that started a minute earlier had not grown to its full size yet.
- **A fault in my checker, found by this:** it printed `LB1 PASS` for the crashed life, whose diary holds nothing: with no session to compare, nothing could
  fail. The job still ended in failure because the life's own exit was counted. The seven streams that did pass were compared moment by moment, so they stand.
- **Fixed after this record:** a stream the world showed and the diary does not hold is a FAIL, and the number of wakings expected can be stated
  (`--sessions 2`). `tests/devworld/_diary_live_smoke.py`: an empty diary, a missing stream and a missing waking must each fail.
- **The rerun:** only the life with two wakings (`ONLY=twice`), same seed, settings and rule. LB-1 passes if it passes; the parts above are not repeated.

### 8.9 LB-2 and the scene memory, counted: read (2026-12-24; jobs 1013 and 1020)

Rule: 8.7. Seeds 2 and 3 come from job 1013. The owner shut `main` down on purpose for new memory during its seed 4, so seed 4 was run again from the beginning
as job 1020, same tree and settings. All three are scored together with the script's own scoring code (`runs/lb2_noise_all/`).

| Seed | 16-moment room: lawful lamp's surprise over the random lamp's, switch off / on (bar 0.5 with it on) | 100-moment room: lawful lamp's share of the open questions, off / on (bar 0.75) | The same share under size alone, off / on |
|---|---|---|---|
| 2 | 0.961 / 0.965 | 0.982 / 0.983 | 0.275 / 0.325 |
| 3 | 0.962 / 0.966 | 1.000 / 1.000 | 0.250 / 0.000 |
| 4 | 1.045 / 1.045 | 0.986 / 0.986 | 0.975 / 0.975 |

- **The scene memory: NOT met, 0 of 3.** With `scene_token` on, the lawful lamp surprises as much as the random one, exactly as with it off. The pilot's 0.17 (8.6.1, room 1, one seed)
  did not come back in any fresh brain. The switch stays off.
- **The positive control FAILS**, so by 8.7 **LB-3 and LB-4 wait**: WM2 does not learn a wait of 16 moments even inside a lesson, and a stitched lesson can only teach what an ordinary lesson can.
- **LB-2: passes, 3 of 3, in both arms.** Looking back picks the lamp that has a cause and never the random one. In seed 4 size alone does nearly as well (0.975), so only
  seeds 2 and 3 show that looking back adds something.
- In the 16-moment room the lawful lamp is not asked about in any arm (share 0), although its wait was not learned. Why is not established.
- **Not established:** why the pilot's brain learned the wait and these did not. 8.6 names the next single change: 4 times the study, switch off, then on. Not queued.

### 8.10 LB-1's last part read: LB-1 PASSES (2026-12-24; job 1018)

Rule: 8.8's rerun (`ONLY=twice`, seed 4, two wakings expected, the corrected checker that fails an empty or missing stream).

- **One brain, two wakings, one diary: PASS.** Both sessions sit under the one brain, 1,024 moments a stream in each, two streams: every picture, movement and
  body right, in one unbroken stretch, nothing lost. The life finished normally; the job took about 7 minutes and ran beside a `basic` run.
- **With 8.8's parts LB-1 passes whole:** the life is kept exactly (3 of 3), survives a kill, continues over a second waking, and costs nothing measurable.
- **What it does not show:** that looking back helps SkyBot learn. That is LB-4's question, and LB-3 and LB-4 still wait for the 16-moment wait (8.9).
- The diary stays OFF by default. The life's 4,096 moments take 12 MB on the drive.

**The check made stricter (2026-12-29; CodeRabbit on pull request #5).** `diary_live.py check` did not notice when a normal life went on after its last kept page, so a drive that filled up near the end could pass. In the ten streams of jobs 1005 and 1018 exactly one shown moment follows the last kept one (a life's last picture is not lived), also between two wakings; more is now a failure, except after a kill, where a page may be lost. All five kept diaries were asked again and pass: LB-1 stands.

### 8.11 BR-1 read: PASSES, 3 of 3 (2026-12-24; jobs 1006-1008)

Rule: 8.2. ViZDoom `basic`, tree `body_20261223_code` with every default, 32,768 decisions; learned = last tenth above -50, 2 of 3 needed.

| Seed | First tenth | Last tenth | First average above zero (of 16 equal parts of the run) |
|---|---|---|---|
| 1 | -103.0 | **+78.7** | 7th |
| 2 | -147.2 | **+57.0** | 15th |
| 3 | -98.6 | **+79.4** | 7th |

- **SkyBot still learns `basic` with `loop.body_at_reset` on.** It stays the default.
- **Seed 2 learned late:** the same seed on `fixd_20261221_code` was above zero in the 8th part and ended at +77.9. It is later than every WM2 seed of 4-23 that learned
  (the latest two, 22 and 23, crossed in the 14th). Seeds 1 and 3 are among the early ones, so there is no sign of a general slowdown; three seeds cannot exclude a small one.
- **The registered "nothing changed there" does not hold:** seed 2's numbers differ from the earlier tree's, so this tree does change `basic`. The runs do not say
  whether the body fix or another difference between the trees did it.

### 8.12 Four times the study for the 16-moment wait: registered 2026-12-24 before it runs (owner: "prioritize ... the tests where we give SkyBot 4 times as much study")

`tools/devworld/lb2_wait4.sbatch`, tree `lb2_20261223_code` (8.7's own). The three brains, their two lives in the 16-moment room, the seeds, the lessons and the reading tool are those of 8.7. **One
difference: 80,000 study steps, not 20,000.** The first 20,000 lessons are the very same ones. `scene_token` off, then on (8.6's order). Nothing lives again; the diaries are only read.

- **An arm learns the wait** when the lawful lamp's middle surprise is at most half the random lamp's in at least 2 of 3 brains. 8.9 read 0.961 to 1.045 at 20,000 steps.
- **`off` learns it:** too little study was the cause. The positive control is met without the switch; LB-3 and LB-4 may be prepared with this much study.
- **Only `on` learns it:** the prediction needs the scene memory AND more study. LB-3 and LB-4 then run with it on.
- **Neither:** more study up to this amount is not the remedy. LB-3 and LB-4 go on waiting, and the way the lesson teaches a wait is looked at next.
- Why it is worth trying: at 20,000 steps the loss was still falling (seed 2: 0.057, 0.026, 0.019 at 12,000, 16,000 and 20,000). That does not show that the wait would come.
- The same lives are read a second time, so this answers "does more study teach the wait", not LB-2 again.

### 8.13 Four times the study, `off` arm: MET in the first two brains (read 2026-12-25; jobs 1053, 1054; seed 4 and the `on` arm still to come)

Rule: 8.12. Two of three brains are enough, so `off` is met whatever seed 4 (job 1055, running) shows.

| Seed | Lawful lamp's surprise over the random lamp's: 20,000 steps (8.9) / 80,000 steps (bar 0.5) | What looking back asked about at 80,000 |
|---|---|---|
| 2 | 0.961 / **0.003** | button 0.523, lawful lamp 0.473, decoy 0.005, random lamp 0 |
| 3 | 0.962 / **0.005** | lawful lamp 1.000 |

- **WM2 learns a 16-moment wait inside a lesson, without any new switch.** At 20,000 steps it had simply studied too little. By 8.12 the positive control is met and LB-3 and LB-4 may be prepared with this much study.
- **It is not memorising the life.** A brain that had learned its diary by heart would expect the random lamp too; that lamp surprises it 200 to 330 times as much as the lawful one.
- **The price:** 4 h 39 min a brain, with two to three jobs sharing the card. 40,000 steps were not tried; whether less is enough is open.
- **Seen, not judged:** in seed 2 half of the open questions are about the button. In seed 3 the lawful lamp is still asked about although its wait is now learned. LB-2 is not read again here (8.12).
- `scene_token` stays off. The `on` arm (1056-1058) can no longer decide whether LB-3 waits; it only shows whether the switch adds anything.

### 8.14 The third brain of the `off` arm: learned too, 3 of 3 (read 2026-12-25; job 1055)

Seed 4: the lawful lamp surprises it 0.003 times as much as the random one (bar 0.5; 20,000 steps: 0.961 to 1.045 over the three brains, 8.9). The random lamp surprises it about 300 times as much as the lawful one. All its open questions are about the
lawful lamp, as in seed 3. 3 h 26 min, 3,026 MB of RAM. 8.13's reading is unchanged.

### 8.15 The `on` arm: learned too, 3 of 3, and `scene_token` adds nothing here (read 2026-12-25; jobs 1056-1058)

| Seed | Lawful lamp's surprise over the random lamp's at 80,000 steps: `off` / `on` (bar 0.5) | Open questions about the lawful lamp, `on` |
|---|---|---|
| 2 | 0.003 / 0.020 | 1.000 |
| 3 | 0.005 / 0.062 | 0.983 |
| 4 | 0.003 / 0.002 | 0.990 |

- **Both arms learn the wait in every brain.** The study was what was missing, not the scene memory in the prediction. `on` is further from zero in two of three; no rule was set for comparing the arms, so that is seen, not judged.
- `scene_token` stays off. LB-3 and LB-4 are prepared with 80,000 study steps and the switch off, as 8.13 says. The extra-study test is complete.

### 8.16 LB-3 and LB-4: registered 2026-12-26 before any counted run (owner 2026-12-26: "Can you make and queue the 8 other tests in order")

Tools: `tools/devworld/look_back.py` (`find`, `learn`, `foresee`), `tools/devworld/lb34.sbatch`, contracts `tests/devworld/_look_back_smoke.py`. Throwaway brains, the button-and-lamps room, nothing told to SkyBot that it did not live.

**What a development pilot and a cold review changed first.** Neither is evidence.
- **Pilot of finding,** on 8.7's saved brains (seeds 2, 3, 4; delay 100): the first suspect is the true press in 0.667, 0.657 and 0.681 of the cases, but the newest five moments of its kind hold it in 0.924, 0.836 and 0.884. **At that delay section 5's rule ("among its first 5
  suspects") cannot be told from "whatever came last".** So the first suspect is judged, and the room is the 600-moment one (30 s), where other events come in between.
- **The gap was told too coarsely to be of use:** one moment more or less moved the code by 0.001, and a reader asked for the moment did no better than chance (0.077). It now also carries 16 clock hands; the same reader finds the moment every time (1.0). `wm2.gap_token` stays off by
  default and no saved brain has ever used it.
- **The first design could have been passed by a brain that learned only "a gap, then a lamp".** Half of all stitched lessons are now QUIET ones: a true memory without a press, the same gap, and the lamp rightly stays dark. What counts is the difference, `link`: how much of the lamp is
  foreseen after a memory of the press, less how much after a quiet memory. The review's five broken brains score 0.0, a knowing one 1.0.
- All arms are now born with the same new weights; a lesson is 12 moments of memory and 20 of now, not 16 and 16 (section 2).

**LB-3, finding.** Fresh seeds 5, 6, 7. Each lives twice, 60,000 moments each, in its own room with a wait of 600; WM2 studies the first life for 20,000 steps and `find` reads the second. The relation is learned from the first half of what it noticed and asked about on the second.
- **Passes** when in at least 2 of 3 brains the FIRST suspect is the true press in at least half of the cases, and in at least 0.2 more of them than for each of: the newest candidate, the most surprising one, a random one.
- 20,000 steps and not 80,000: finding needs a brain that notices the button and the lamp, not one that already knows the wait (the pilot's brains had 20,000).

**LB-4, learning.** The same three seeds, a wait of 100 moments: longer than any lesson (32), so no ordinary lesson can show it. Two lives of 20,000 moments. One brain a seed studies the first life for 20,000 steps; four copies then study 20,000 more:
`ordinary` (the same life as before), `right` (half the lessons stitched to the press that caused the lamp, handed over: 4a), `wrong` (the same, but the press of another lamp), `own` (the memory SkyBot finds by itself: 4b). All four are then asked about the second life, never studied.
- **4a passes** when in at least 2 of 3 seeds `right` has a `link` of at least 0.5 and is at least 0.25 above both `wrong` and `ordinary`. **4b** is the same for `own`. 4b decides whether SkyBot can do this alone; 4a whether the lesson works at all.
- `wrong` differs from `right` in its gaps too (they do not match the law), so it tests a matched memory against an unmatched one. `ordinary` has never met a gap; it says what the question itself gives away.
- About 140 pairs a brain are used again and again; the second life is what shows it learned the rule and not the pairs.
- **A gate first:** a pilot on seed 2's saved brain, `right` and `wrong`. Below a `link` of 0.25 in `right`, or less than 0.1 above `wrong`, the counted LB-4 is held and the lesson is looked at again. LB-3 does not wait for it.
- **If 4a fails with a working gate:** by section 5, LB-5 to LB-7 are not built.

### 8.17 LB-3 read: PASSES, 3 of 3 (2026-12-26; jobs 1127, 1131, 1135 and their studies 1128, 1132, 1136). LB-4's pilot opens its gate

Rule: 8.16. The true press is 600 moments (30 s) before the lamp. How often the FIRST suspect is the true press:

| Seed | Cases | Looking back | The newest candidate | The most surprising | A random one |
|---|---|---|---|---|---|
| 5 | 52 | **0.942** | 0.019 | 0.000 | 0.025 |
| 6 | 51 | **0.882** | 0.059 | 0.020 | 0.025 |
| 7 | 55 | **0.945** | 0.000 | 0.018 | 0.023 |

- **From its own surprises alone, SkyBot's record names the cause of something that happened 30 seconds later,** about 19 times as far back as one lesson reaches.
- A case the brain did not notice counts as a miss. "Among the newest five" would have scored 0.615 to 0.909: judging the first suspect, as 8.16 chose, is what tells them apart.
- **Not shown:** that studying the pair teaches WM2 the link (LB-4), or that it works where many things have several causes. The relation is counted by a fixed method over what SkyBot noticed; the noticing is learned, the counting is not.
- **LB-4's pilot** (seed 2, development; jobs 1104, 1105): `link` 0.837 after `right`, 0.105 after `wrong`. By 8.16's gate the counted LB-4 runs.
- **LB-4 looked at before it was complete** (2026-12-27 03:00 UTC; said here because the rule must not move after it; 8.16 stands unchanged). Seed 5: `link` 0.000 `ordinary`, 0.000 `right`, 0.000 `wrong`, 0.000 `own`. Seed 6: -0.001 `ordinary`, **0.840** `right`; `wrong` and `own` running. Seed 7 not done.
  So 4a now rests on seed 7 (and on seed 6's `wrong`), and 4b on seeds 6 and 7 together. Seed 5's `right` brain had its lessons upset partway (error 0.02, then 0.55 at step 8,000); whether that is why it learned nothing is not established.

### 8.18 Upset lessons: registered 2026-12-27 before any run (owner: "please look into their reliability issue")

**What is known.** In LB-4's seed 5 the one-step error rose 15-fold between lessons 4,000 and 8,000 in `right`, and ended 4.5 and 3.3 times its best in `wrong` and `own`; `ordinary` of the same seed stayed calm, and so did all five studies of seeds 6 and 7 read so far. The log holds one lesson in 4,000.
WM2 learns with one step size to the end (Adam, 3e-4), and a lesson's push is limited at 100. In 25 lessons on the processor the pushes were 2.8 in the middle and 21 at most, so that limit may never act. A cause is not established.

**The tool.** `tools/devworld/lesson_watch.py` runs LB-4's own study and writes down every lesson: its errors, its push, how far it moved the brain. It changes nothing, to the last bit (`tests/devworld/_lesson_watch_smoke.py`). An upset = the mean one-step error of 200 lessons at 5 times the best such mean before it.

1. **The same upset, seen lesson by lesson** (the card; seed 5, `right`, the first 8,000 lessons). Valid only if it repeats the first run: 0.0205 / 0.000073 at lesson 4,000 and 0.5453 / 0.001091 at 8,000. Read: does it start at one lesson or creep in; how large was the push there beside the middle one (10 times or more = "one hard push"); did the limit act.
2. **How often, and does it cost the link** (the processor; seeds 5, 6, 7, `right`, the full 20,000 lessons, then `foresee`). Another machine rounds otherwise, so these are three new draws of the same studies. Told: upsets, and `link` beside them.
3. **A remedy** (a tighter limit, or a step size that fades) is chosen from 1 and registered here before it runs, against 2's studies as its control. WM2's defaults do not change without the owner.

**LB-4 is not touched by this:** its verdict is read by 8.16 from its own twelve studies, whatever is found here.

### 8.19 What the upset did: those brains went BLIND to the lamp (2026-12-27; not registered, a look at saved brains, so a lead)

Asked of LB-4's saved brains (`tools/devworld/blind.py lamp`): once the lamp IS lit, how much of its light is in the brain's own drawing? 40 lightings of the second life; 1 = sees it, 0 = blind.

| Seed | The brain all four start from | `ordinary` | `right` | `wrong` | `own` |
|---|---|---|---|---|---|
| 5 | 0.985 | 0.993 | **0.000** | **0.004** | **0.001** |
| 6 | 0.945 | 0.985 | 0.974 | 0.991 | 0.859 |

- **The three upset brains lost a sight they had.** In `wrong` one slot now holds the whole picture. A brain that cannot see the lamp cannot foresee it, so seed 5's `link` of 0 says nothing about looking back, for or against. 8.16's rule counts it as a miss all the same, and stays as it is.
- Seed 6 came through all four studies with its sight.
- A see-it-and-reach life can end blind to its ball as well (GOV-038 3.9.20). Two tests, one fault: **WM2 can lose, or never win, the sight of something small.** What sets it off is asked in 8.18.
- From here on every WM2 study is asked whether it still sees, before its result is read as an answer about learning.

### 8.20 LB-4 read (2026-12-27; jobs 1216-1228): studying the pair TEACHES the link (4a passes, 2 of 3); finding it alone does not yet (4b, 1 of 3)

Rule: 8.16, unchanged. The wait is 100 moments; a lesson shows 32. `link` on a second life, never studied:

| Seed | `ordinary` | `right` (the true cause handed over) | `wrong` | `own` (the cause it finds itself) | True causes among its own pairs |
|---|---|---|---|---|---|
| 5 | 0.000 | 0.000 | 0.000 | 0.000 | 0.42 |
| 6 | -0.001 | **0.840** | 0.133 | -0.000 | 0.32 |
| 7 | -0.001 | **0.803** | 0.118 | **0.645** | 0.68 |

- **4a PASSES:** 2 of 3 (needed 2). A cause further away than any lesson can be learned from a stitched one, and ordinary study learns nothing of it.
- **4b FAILS:** 1 of 3. Seed 7 did it all by itself, for the first time. Seed 6 sees the lamp (0.86) but two in three of its own pairs were untrue; seed 7 had one in three untrue. So the weak part is the guess, after 20,000 lessons and at this wait. Three brains: a lead, not a law.
- **Seed 5's misses are blindness, not looking back** (8.19). They count as misses.
- **LB-5 to LB-7 may be built** (8.16 stops them only if 4a fails). First the sight (8.21), or their brains can be lost the same way.

### 8.21 How a brain goes blind (8.18 part 1, read 2026-12-27; job 1311), and a remedy registered before it runs

- **Part 1 is NOT valid as a replay:** lesson 4,000 reads 0.0185 / 0.000055, not 0.0205 / 0.000073. A study on the card does not repeat exactly; 8.18 and the tool's text were wrong to say so. It is one more draw of the same study, and it was upset too, so what follows is a lead.
- **It takes three lessons.** The push is 0.58 in the middle. At lesson 4,771 it is 6.6, then 17, 51, 60; the drawing's error rises from 0.000024 to 0.0043 and settles at eight times its old value for good. One of those lessons moved the brain by 0.36, against 0.03 before. After it the pushes are small (0.44): it does not try to get back.
- **The limit of 100 acted twice, 40 lessons too late.**
- **The registered counter called this "no upset"** (the mean of 200 lessons rose 4-fold, not 5). The counter was badly set. From here on sight is asked directly (`blind.py lamp`).
- **On the card seed 5's stitched studies were upset 4 times of 4;** seeds 6 and 7, 0 of 6. On the processor all three seeds are calm after 11,000 of 20,000 lessons, seed 5 too. So there are two suspects: the step, and `wm2.record`, which only the card uses.

**Registered (the card, one at a time; seed 5 `right` unless said, the full 20,000 lessons, `lesson_watch.sbatch`):**
1. **A limit of 2 instead of 100,** three draws (2 is near the 99th hundredth of calm pushes: 1.6 to 3.4). **It keeps the sight** if `lamp_seen` is at least 0.8 in all three (without it 0 of 3 saved brains). **It does no harm** if seeds 6 and 7, `right`, with the same limit, still have a `link` of at least 0.5.
2. **Without the recorded walk,** two draws, the limit at 100. If both keep their sight, `wm2.record` is suspected and is checked lesson against lesson before anything else is read. If either goes blind, it is not the cause.
3. Part 2's studies on the processor go on as registered.

If 1 passes, the limit is tried on lives, where the blind ball was found, before any default is proposed. The default is the owner's.

### 8.22 The remedy of 8.21 FAILS, the recorded walk is not the cause, and what the collapse is (read 2026-12-28; jobs 1308-1310, 1312-1318)

| Study (`right`) | seed | upset at lesson | hardest push | `lamp_seen` | `link` |
|---|---|---|---|---|---|
| limit 2, A | 5 | 12,113 | 1e18 | **0.00** | 0.000 |
| limit 2, B | 5 | 6,918 | 3e10 | 0.99 | 0.486 |
| limit 2, C | 5 | 4,715 | 1e16 | 0.99 | 0.710 |
| limit 2 | 6 | none | 16 | 0.97 | 0.914 |
| limit 2 | 7 | short rises | 44 | 0.98 | 0.888 |
| without the recorded walk, A | 5 | 8,931 | 2e5 | **0.00** | 0.000 |
| without the recorded walk, B | 5 | 6,309 | 8e9 | 1.00 | -0.003 |
| processor | 5 | 15,734 | 1e4 | 1.01 | -0.002 |
| processor | 6 | none | 16 | 0.93 | 0.787 |
| processor | 7 | none | 44 | 0.94 | 0.083 |

- **A limit of 2 does not keep the sight:** 2 of 3, where 3 of 3 was the rule. It does no harm (0.914 and 0.888). It may help: seed 5 learned a link in 2 of 3, never with the limit of 100. Two draws, a lead and not a result.
- **`wm2.record` is not the cause:** one brain without it went blind, and the processor, which never uses it, was upset too.
- **Seed 5 was upset in all 7 watched studies** (with 8.21's), at a different lesson each time; seeds 6 and 7 not once like that. So it is in what that brain studies, or in how it was before, not in the machine.
- **It is an exploding push.** A middle lesson pushes 0.5. At the collapse the push jumps to 5 to 27 within one lesson, with at most one hard push in the 2,000 lessons before (in 6 of 7), and later reaches up to 1e18. Likely, not shown: something small grows at every one of the 32 moments of a lesson.
- **Why a limit does not stop it** (reasoning, tested next): WM2's optimiser, Adam, divides a push by the size of the recent ones, so after a long calm even a shortened push becomes a big step. With the limit of 2 one lesson still moved a brain by 0.31 to 0.57, against 0.02 in the middle. What must be held is the step.
- **An upset is not always blindness:** 4 of the 6 upset brains in the table see at the end, two of those without a link. Seed 7 on the processor sees, was calm, and still learned almost no link (0.803 and 0.888 on the card): not explained.

**Next, registered before it runs.** The processor repeats itself exactly, so the collapse can be kept and gone back to. `lesson_watch.py --snap 500` keeps the whole study every 500 lessons, `--from` goes on from there with the very same lessons (tested to the last bit).
1. Seed 5 again on the processor (job 1321) and two draws on the card (1322, 1323).
2. From the last kept study at least 100 lessons before each rise, 1,500 lessons on the processor, once as it is and once with each remedy: **`--cap 3`** (no lesson moves the brain more than 3 times the middle of the last 200), **`--lr 1e-4`**, **`--eps 1e-6`**. A start counts only if the study as it is rises there again (20 lessons in a row above 5 times the middle of the 300 before).
3. **A remedy goes on** if it never rises where the untouched study does, in every start that counts (at least 2). If none does, the walk itself is the next place to look.
4. The one that goes on is studied in full on the card: seed 5 three times, seeds 6 and 7 once. **It holds** if `lamp_seen` is at least 0.8 in all five and `link` at least 0.5 in seeds 6 and 7. Then lives, where the blind ball was found, seed 6 among them, beside lives without it. The default is the owner's.

LB-5 to LB-7 wait for this: their brains would be lost the same way.

**The two card studies, read, and the starts chosen from them** (2026-12-28 07:45 UTC; before any trial was read). Seed 5 was upset again in both (jobs 1322, 1323), so in 9 of 9 watched studies; neither learned the link.

| Study | rise at lesson | hardest push | `lamp_seen` | `link` | start |
|---|---|---|---|---|---|
| A | 19,214 | 4e15 | 0.61 | -0.002 | 19,000 (to the study's end, 20,000) |
| B | 9,855 | 1e4 | 0.98 | -0.000 | 9,500 |
| B, again | 17,627 | 4e4 | | | 17,500 |

Twelve trials on the processor, jobs 1328-1339 (`runs/q_20261228_remedy_ids.txt`): three starts, each untouched and with `--cap 3`, `--lr 1e-4`, `--eps 1e-6`. The processor's own study (1321) adds a fourth start when it ends.

**Read** (2026-12-28 12:30 UTC; all twelve ended). Rises, by the rule above; the hardest push in brackets:

| Start | as it is | `--cap 3` | `--lr 1e-4` | `--eps 1e-6` |
|---|---|---|---|---|
| A 19,000 | **rises at 19,457** (38) | none (7.7) | none (0.5) | none (1.2) |
| B 9,500 | **rises at 10,540** (3e6) | none (2.8) | none (0.9) | none (1.7) |
| B 17,500 (does not count) | none (1.9) | none (5.9) | none (4.0) | none (6.8) |

- **Two starts count, and none of the three remedies rises in either:** all three pass step 3. For one remedy two calm starts are weak (an untouched study was calm in 1 of 3, so by luck alone about 1 in 9); for the three together, 6 of 6 is not luck.
- The rises came 200 to 700 lessons later than on the card: the processor does not repeat the card's study.
- **`--cap 3` goes on alone first,** the choice made on what it does, not on these numbers: it touches only the few lessons that move the brain too far, where the other two change every lesson. If it fails step 4, `--eps 1e-6` is next.

**A fourth start** (2026-12-28 16:00 UTC, before its trials were read): the processor's study with kept states (1321) repeats the earlier one (1308) in every one of its 16,500 lessons, the rise at 15,734 included. Four trials from its lesson 15,500 (`rem_C15500_*`).

**The fourth start, read** (jobs 1349-1352, 17:35 UTC). The untouched trial is the study it came from, lesson for lesson, so it counts:

| Start | as it is | `--cap 3` | `--lr 1e-4` | `--eps 1e-6` |
|---|---|---|---|---|
| processor 15,500 | **rises at 15,734** (1e4) | none (1.5) | none (0.4) | **rises at 16,787** (58) |

- **`--eps 1e-6` fails step 3:** it only put the rise off. `--cap 3` and `--lr 1e-4` are calm in 3 of 3 starts that count.
- **So the second choice is now `--lr 1e-4`,** not `--eps 1e-6` as said above.
- The cap acted in about 50 of these 1,500 lessons (3 %): seldom, though more often than "a few".

**Step 4, registered:** `--cap 3` from birth on the card, seed 5 three times, seeds 6 and 7 once. The bar is step 4's: `lamp_seen` at least 0.8 in all five and `link` at least 0.5 in seeds 6 and 7. Told beside it: rises, how many lessons were shortened, `link` in seed 5.

### Replay history check following §8.22 (2026-12-28)

[ASS-048 §6](../assurance/ass-048-skybot-audit-2026-12-28.md) records the recorder repair. In job 1377, restoring the actual parent pushes through index 15,499 and writing the saved tails reproduced 15,734 untreated and 16,787 for epsilon. No onset was detected for cap or smaller learning rate. This is a file reconstruction check on existing trials. It contributes zero new starts. The push vector covers parent and child. Slice the other metrics at the stored resume index. Use the new tree's lesson script for future studies.

### 8.23 Full stability decision and transfer to lives (registered 2026-12-28)

Owner request, “go ahead with those four recommendations in order, starting with stabilizing the world model.” The five full cap studies in §8.22 were pending at registration. Preserve their seeds, treatment and exact criteria. Check all 20,000 pushes, step lengths and exam outputs per draw. Report collapse onset and seed 5 links separately. Estimate the number shortened by comparing the recorded move to three times the median of up to 200 preceding moves after 50 warm-up lessons. A boundary match at float32 precision is an estimate. A step exceeding the bound beyond rounding tolerance invalidates the treatment. An incomplete record cannot pass.

Only a passing cap screen authorizes the next stage. On a measured failure the next candidate is 1e-4 on the same five starts, not epsilon. On a recording failure repair the record first. The result is a development screen only. Keep WM2 defaults unchanged. The subsequent order is in [GOV-038 §3.14](gov-038-learning-efficiency-plan.md).

**Implementation and queue, 2026-12-28.** [The reader](../../tools/devworld/learning_checks.py) validates each link against the right and quiet predictions and records each trial. Stability job 1406 requires controls 1404 and 1405 and studies 1341, 1343, 1345, 1347 and 1348. Its output is `runs/ordered_20261228/stability.json`. A passing screen requires finite lesson data as well as the registered bars. The old recorder supplied move lengths. New paired lives also record the actual number of shortened steps.

Retained-data job 1403 found 43 cap-bound matches in the 1,500-lesson CPU replay starting at 15,500. It also verified the links on the five earlier limit studies. This verifies the measurement only. No new full treatment result was available at queue verification.

**Order changed, 2026-12-28.** The five cap studies, their criteria and the reader (job 1406) are unchanged. They no longer wait for a learning check, and the sight studies no longer wait for them: lives that ended blind never collapsed, so these are two faults. The reaching lives with the cap were cancelled unlived. Reasons in [GOV-038 §3.15](gov-038-learning-efficiency-plan.md). A cap life is worth living once lives see reliably.

### 8.24 A second cure for the collapse: the lesson flows back through the last round only (registered 2026-12-28 before any of it runs)

Owner, 2026-12-28: "letting a lesson flow back through the last round of sorting", then "yes queue those three trials ... If they pass with good marks, please place them as on".

- **Why.** At every moment WM2's slots sort the picture in two rounds, and a lesson flows back through both, 64 rounds in a row. Slot attention taught through all its rounds is known to grow unstable, with exploding gradients (arXiv 2207.00787); its cure
  is to teach through the last round only. 8.22 suspected something that grows at each of the 32 moments. This may be the cause; the cap only holds what it does.
- **The switch:** `world_model.wm2.last_round`, default off, `tests/world_model/_last_round_smoke.py`. Everything seen and foreseen is the same to the bit; only what a lesson changes differs.
- **The price, known beforehand:** in a newborn, a change in the slots comes back over 32 moments with strength 5 today and almost 0 with the switch. So a lesson hardly teaches the slots to carry something along. Staying calm is not enough: it must learn as well.
- **Thrown away before any run:** a version that handed the lesson straight on to the moment before. In a newborn it came back 640 times as strong as today.

**The three trials** (processor only). The starts that count in 8.22: study A from lesson 19,000 (to 20,000), B from 9,500 and the processor's from 15,500 (1,500 lessons each), with the very same lessons as their untouched twins, which collapse at 19,457, 10,540 and 15,734.
They pass (`learning_checks.py last_round`) when
1. all three stay calm: no collapse by 8.22's rule, judged against the whole history AND against the trial's own pushes alone, and no push of 10 or more (calm remedies had at most 7.7, the untouched ones at least 38);
2. they learn as well: the middle one of the three ratios of one-step error, trial over twin, is at most 1.10, over the same lessons from the 100th to the twin's collapse. How far a lesson moves the brain is told beside it.

A trial is void unless its first lesson gives the same loss as its twin's and its record says that the switch was on. Tried on the kept records first: it opens for `--cap 3`, closes for `--eps 1e-6` (which 8.22 rejected) and for the untouched studies.

**What passing means** (second cold review, before any result): "learns as well" here says only that the brain is no worse in the short run. Over so few lessons a brain that had stopped learning could pass too. Whether it still learns is answered by the full studies' `link` alone.
The same review found two faults in the full studies' reader, mended before any use: it refused a record without a cap, and it did not ask whether the switch had been on.

**Read** (2026-12-29; jobs 1439-1441): **the three trials PASS.** The first losses are the same in all three pairs, and the switch was on.

| Start | The untouched study | With `last_round`: hardest push | One-step error, trial over twin | Movement of the brain, trial over twin |
|---|---|---|---|---|
| A, 19,000 | rises at 19,457, to 38 | 1.4 | 1.02 | 0.93 |
| B, 9,500 | rises at 10,540, to 3 million | 2.0 | 0.89 | 0.72 |
| C, 15,500 | rises at 15,734, to 11,137 | 1.3 | 1.02 | 0.72 |

- It is calmer than the cap was from the same starts (hardest 7.7), and nothing is shortened. This speaks for the cause suspected in 8.22: the way back through both rounds.
- It also moves the brain about a quarter less in two of the three. Part of the calm may come from that.
- The five full studies are queued: jobs 1459-1463, behind a check of the card's recorded walk (1458), reader 1464. The first check (1442) crashed in the TEST: Python freed one recorded model while the next was being recorded. The five studies behind it were cancelled unlived, as meant, the test mended, and all queued again.

**Then, only if they pass, five full studies on the card:** seed 5 three times, seeds 6 and 7 once, the switch on from the first lesson. The bars of 8.22 step 4, and no collapse: `lamp_seen` at least 0.8 in all five, `link` at least 0.5 in seeds 6 and 7. The link is where the price would show.

**On by default (the owner's yes, given in advance for good marks).** For each of the three repairs, `last_round`, the cap (8.22) and `look_harder` (GOV-038 3.15), "good marks" means: its own full studies pass as registered, and afterwards a `basic` learning check on the new
tree (last tenth above +50, as the default's) and one reaching life that is not worse than its kind. If both `last_round` and the cap pass, `last_round` alone goes on if it holds by itself, and the cap stays ready. Short trials alone turn nothing on.

### 8.25 The cap read: it does not hold; and what a collapse is (2026-12-29)

**The five full studies with the cap** (jobs 1341, 1343, 1345, 1347, 1348; reader 1406, `runs/ordered_20261228/stability.json`): **the bars of 8.22 step 4 are NOT met.**

| Study | Collapse | `lamp_seen` (bar 0.8) | `link` (bar 0.5, seeds 6 and 7) |
|---|---|---|---|
| seed 5, A | **at lesson 18,415** | **0.00** | 0.00 |
| seed 5, B | none | 1.00 | 0.91 |
| seed 5, C | none | 0.99 | 0.48 |
| seed 6 | none | 0.98 | 0.89 |
| seed 7 | none | 0.96 | 0.94 |

Four of five are whole, and where nothing broke the link was learned. But a step held to three times the usual does not prevent the fall, it can only slow it. The cap is not built as a switch. 8.22's next in line, a smaller step size (`--lr 1e-4`), waits for the five full studies of 8.24: that repair acts on a likely cause.

**A collapse is the eye falling shut** (looked at afterwards, 40 moments at which the lamp lights; `runs/eye_20261228/lampeye.py`; the same fault as GOV-038 3.17):

| Brains of seed 5 | Size of the eye's output | Share in one direction | Difference from picture to picture that the slots get |
|---|---|---|---|
| before the study; `ordinary`; caps B and C (all see) | 5.5 to 8.1 | 0.52 to 0.75 | 0.12 to 0.24 |
| cap A; LB-4's `right`, `wrong`, `own` (all lost the lamp) | **91 to 427** | **0.94 to 0.99** | 0.0004 to 0.018 |

So the two faults of GOV-038 3.15 end in one state: some eyes never open, and a hard push can throw an open one shut. A brain in this state cannot find its way back by study (GOV-038 3.10.7).

### 8.26 `last_round`, read early: calm, but it does not learn the link (2026-12-29)

Two of 8.24's five full studies are done (jobs 1459, 1460); the other three run on, and reader 1464 gives the full table.

| Study | Collapse | Hardest push | `lamp_seen` (bar 0.8) | `link` (bar 0.5, seeds 6 and 7) |
|---|---|---|---|---|
| seed 5, A | none | 20 | 0.98 | 0.04 |
| seed 6 | none | 16.5 | 0.99 | **0.08** |

- **The bars can no longer be met:** seed 6 needed 0.5. The same seed learned the link without the switch (0.84, LB-4's `right`) and with the cap (0.89).
- This is the price written down in 8.24 before any run: a lesson that flows back through one round hardly teaches the slots to carry something along. The brain stays calm and sees the lamp, and does not connect it with its cause.
- **`last_round` therefore stays off.** The rest of the studies still tell whether the calm holds on other runs and whether seed 7 loses the link too.
- Of the repairs for the collapse, the cap (8.25) and `last_round` have now both failed. Next in line by 8.22 is the smaller step size, `--lr 1e-4`; not queued yet.

**All five read** (2026-12-29; reader 1464, `runs/ordered_20261228/round.json`): `open: false`. No study collapsed, all five see the lamp (0.96 to 1.01), and **none learned the link**: 0.04, 0.01, 0.03 (seed 5), 0.08 (seed 6), 0.01 (seed 7). So the calm is real and so is the price. `last_round` stays off.

### 8.27 The third cure for the collapse: a smaller step (registered 2026-12-29 before any of it runs)

Owner, 2026-12-29: "yes go ahead" to the five full studies with smaller steps, 8.22's next in line.

- **The change:** `--lr 1e-4` in place of 3e-4, from the first lesson, and nothing else. Seed 5 three times, seeds 6 and 7 once, on the card: `lesson_watch/lrA_s5`, `lrB_s5`, `lrC_s5`, `lr_s6`, `lr_s7`. Tree `round_20261228c_code`, whose recorder made the studies above.
- **It passes** with the bars of 8.22 step 4 and no collapse: `lamp_seen` at least 0.8 in all five, `link` at least 0.5 in seeds 6 and 7. Reader: `learning_checks.py small_step`, which refuses a study whose steps were not all 1e-4.
- **The price to watch:** a third of the step may learn a third as fast. If it stays calm and sees but misses the link, it may only have been too slow in 20,000 lessons; that is then said, and is a miss all the same.
- **Passing turns nothing on by itself.** Every WM2 brain would learn with the smaller step, so the `basic` check and a reaching life of 8.24 come first. The owner's yes in advance named three repairs, and this is not one of them: the default is asked for.

**8.27, how it is read (clarified 2026-12-29 before any study had ended; the bars are unchanged; [ASS-049](../assurance/ass-049-skybot-learning-audit-2026-12-29.md)).** The reader runs from tree `eyelife3_20261229_code` (`report_small` in `runs/q_20261229_eyelife3_ids.txt`; first 1493, then 1507) and reports even if a study is cut off. A study whose numbers break down fails the test; a study that is missing or was not studied at this step leaves it open. `verdict` says what was found; `advance` is a separate field.

**Read** (2026-12-29; jobs 1475-1479, reader 1521; the table was worked out a second time from the raw records, same numbers): **it PASSES.** Every one of the 20,000 lessons in each was studied at 1e-4.

| Study | Collapse | Hardest push | Pushes above 10 | `lamp_seen` (bar 0.8) | `link` (bar 0.5, seeds 6 and 7) |
|---|---|---|---|---|---|
| seed 5, A | none | 15 | 1 | 1.00 | 0.93 |
| seed 5, B | none | 5 | 0 | 1.00 | 0.56 |
| seed 5, C | none | 152 | 2 | 1.00 | 0.83 |
| seed 6 | none | 4 | 0 | 0.98 | **0.81** |
| seed 7 | none | 14 | 2 | 0.97 | **0.58** |

- **The first of the three cures that keeps the sight and the link.** The cap lost one brain (8.25); `last_round` lost the link in all five (8.26).
- **Seed 5 is the strong part.** At 3e-4 it was upset in 9 of 9 watched studies without a cure (8.22) and learned the link in 2 of them, both with the limit of 2. Now: calm in 3 of 3, and the link in 3 of 3.
- **It was not too slow.** At the end the drawing error and the error of what is foreseen are those of the calm studies at 3e-4 (0.19 to 0.20 against 0.18 to 0.21 ten-thousandths, seed 5).
- **What is weaker:** seed 7's link is 0.58, where 3e-4 gave 0.80 to 0.94. One draw, near the bar.
- **Still a hard push now and then:** 152 once in study C. It passed by itself. The step makes a collapse rarer; five studies cannot show that it never comes.
- **Nothing is turned on.**

### 8.28 The smaller step outside the lamp room (registered 2026-12-29 before any of it runs)

8.27 asks for a `basic` check and a reaching life before the owner is asked about the default. One life is a noisy measure of reaching (GOV-038 3.9.6), and this default would touch every WM2 brain, so it is five lives beside their twins.

1. **`basic`** (`posctl.sbatch` with `LR=0.0001`, tree `eyelife3_20261229_code`, 32,768 decisions, seed 1): last tenth above +50. The default itself misses that in 3 of 20 seeds, when the policy settles on a mediocre way (GOV-037 5.6). So if seed 1 misses, seeds 2 and 3 are run and both must pass.
2. **Five lives** at 1e-4, seeds 21 to 25, as in GOV-038 3.18 and with the eye that test chooses. Their twins at 3e-4 are the lives of 3.18 themselves: nothing is lived twice. They are queued when 3.18 has been read. Reader: `learning_checks.py small_life`.
   - **As good:** no life with it collapses; the mean distance is at most 0.02 m above the twins'; at most one brain fewer ends seeing.
   - **The risk to watch:** in lives the eye opened at lessons 8,000 to 10,000. A third of the step may open it later, or too late for a life of 20,352 lessons.
3. **Then the owner is asked.** If `basic` or the lives fail, the default stays at 3e-4.

**The eye is chosen, before any of the five runs (2026-12-29): the opened one** (GOV-038 3.18.1: 5 of 5 end seeing, reaches as well). Asked beside the bars, deciding nothing: do the slots divide the picture more, or less, than in the twins (`slot_owner.py`)? With the opened eye they are nearer to copies of one another, and whether a gentler step changes that is not known.

**Cold review of the reader and the life script, before any of the five ran (2026-12-29).** It found no way for a failed bar to pass. Four faults, all mended; the bars do not change.
- The reader did not check that a life and its twin differ in nothing but the step: five lives from other code, with other switches on, read "as good". It now compares all that each life wrote down about how WM2 was made and taught. The lives run on the twins' own tree, `eyelife3_20261229_code`; the script and the reader come from `eyelife4_20261229_code`.
- An ignored step size would have shown only in the report. The life itself now fails if WM2 did not learn at the step it was asked, and the first life's record is looked at early.
- A test whose sight bar had already failed read "undecided" when a distance was missing. It now reads "not as good".
- The risk named above was not reported. `first_seen` now tells, for both arms, the first of the brains kept every 1,000 lessons that sees. It decides nothing.

**1 read (2026-12-29; job 1522): `basic` PASSES at 1e-4,** last tenth +75.8 (bar +50; the control's own seeds reach +73 to +79). By tenths: -151, -158, -159, -157, -144, -13, +68, +75, +76, +75.
- **Weak point of the record:** the run threw its brain away and with it the number that says at which step WM2 was born. What there is: the job's own overlay, the same setting shown to act in WM2 by the reader's cold review, and a run that leaves the usual one (two earlier trees, identical to each other for 400 episodes) at episode 16. `posctl.sbatch` now keeps that record. The five lives are checked from their own.
- **2 has begun:** lives 1524 and 1525 run since 19:55 UTC.

**2 read (2026-12-30; jobs 1524-1528, reader 1529; distances, sight and step size worked out a second time from the raw records, same numbers): NOT as good. WM2's step stays at 3e-4.** No life collapsed and all five see, but every one reaches worse than its twin: 0.16 m farther on average, against the 0.02 m allowed.

| Seed | Distance at 3e-4 (m) | Distance at 1e-4 (m) | Within 0.10 m, of 120 | Sees from lesson (3e-4 / 1e-4) | Sight at the end | `divided` (3e-4 / 1e-4) |
|---|---|---|---|---|---|---|
| 21 | 0.056 | 0.204 | 109 / 21 | 8,000 / 11,000 | 0.79 / 0.88 | -0.01 / 0.04 |
| 22 | 0.051 | 0.212 | 111 / 20 | 12,000 / 14,000 | 0.69 / 0.71 | -0.12 / 0.00 |
| 23 | 0.079 | 0.314 | 86 / 19 | 9,000 / 17,000 | 0.81 / 0.85 | -0.05 / **0.31** |
| 24 | 0.070 | 0.183 | 101 / 18 | 9,000 / 16,000 | 0.69 / 0.78 | -0.14 / -0.02 |
| 25 | 0.058 | 0.209 | 103 / 25 | 7,000 / 16,000 | 0.72 / 0.76 | 0.00 / -0.15 |

- **The risk named beforehand came true: it learns too slowly for a life of 20,352 lessons.** The eye opens 2,000 to 9,000 lessons later. At the end the drawing error is 0.0018 to 0.0021 against 0.0011 to 0.0013, about what the twins had at lesson 10,000 (0.0016 to 0.0018).
- **Why the hand misses is likely, not shown:** the touch reader learned on a WM2 that saw the ball only in the last 3,000 to 9,000 lessons. Whether a longer life at 1e-4 catches up was not asked, and would cost every life more time.
- **8.27 stands:** in the lamp room the smaller step is still the only cure that passed. It is a cure for that study, not a default.
- **Beside the bars** (`slot_owner.py`, tree `stay3_20261230_code`, `runs/small_life_read/slots`): with the smaller step the slots are less alike in 5 of 5 pairs (distance between them 0.39 to 0.84 against 0.00 to 0.33), and seed 23 is **the first opened-eye life whose slots share the scene out**: ball in two slots, arm in the other three. It is also the one that reaches worst. One of five, and these brains are less far in their learning, so this does not say that the step is the reason.
- **No default is asked for.** The collapse needs another answer that keeps the usual step. First: does it still come in the lamp room when the eye is born open? A collapse is the eye falling shut (GOV-038 3.17), and none of the ten lives of 3.18 and this test with the opened eye had one.

### 8.29 The lamp room, born with the opened eye (registered 2026-12-30 before any of it runs)

Owner, 2026-12-30: "yes queue both, let me know when they finish". A collapse is the eye falling shut (8.25). `wm2.open_eye` gives what the eye says one loudness, whatever its size, so it may take that fault away, at the usual step.

- **Born with it.** The studies of 8.21 to 8.27 began from LB-4's brains, which had studied 20,000 lessons with the usual eye. Here WM2 is born with the opened eye, studies the same first life (20,000 lessons, `open_questions.py study --open-eye`), and then goes through the same `right` study (20,000 lessons). Lives, diary, windows, batch and step (3e-4) are LB-4's own.
- **Five brains:** seed 5 born and studied three times, seeds 6 and 7 once. Seed 5 was upset in 9 of 9 watched studies.
- **It passes** if, in both studies of all five, no lesson's numbers break and nothing collapses, and at the end `lamp_seen` is at least 0.8 in all five and `link` at least 0.5 in seeds 6 and 7 (8.22 step 4). Told beside: `lamp_seen` after the birth, `link` in seed 5, the hardest push and how many were above 10 (the rule for a collapse asks for 20 hard pushes in a row and can miss a shorter upset, GOV-038 3.20.3).
- **One control, deciding nothing:** seed 5 born once more with the usual eye, then the same study. All nine upsets came from one starting brain. If this second one is upset too, the room is hard for the usual eye and a pass says more; if it is calm, part of a pass may only be another birth. One brain cannot settle that, and will not be said to.
- **It passes:** the opened eye has its full studies, its `basic` (GOV-038 3.18.1) and its lives. The owner is then asked about the default, with what is known of its cost, slots that are nearer to copies.
- **It fails:** the opened eye stays off as a cure for the collapse; which bar was missed says what comes next.
- **Code:** `tools/devworld/lamp_eye.sbatch`, `lesson_watch.py --birth`, reader `learning_checks.py lamp_eye`, tests `tests/devworld/_lamp_eye_smoke.py`; tree `lampeye_20261230_code`; ids `runs/q_20261230_lampeye_ids.txt`.
- **Cold review of the readers, before any study had ended (2026-12-30).** The studies were found to differ from LB-4's in the eye and the recorder alone. Five faults of the readers, all mended with a test each; no bar changed: an infinite number counted as seeing; a result exactly on a bar could be refused by the machine's rounding; `stay_long` could miss a collapse at the very first lesson (GOV-038 3.20.3 read again with the mended reader: same verdict); the second study was not checked to be the `right` one; `stay_after` did not tell the lessons between. The readers run from tree `lampeye2_20261230_code`, the studies from `lampeye_20261230_code`.
- **A practice run of 20 lessons before that** stopped at the second study: the parent tree carried an older `look_back.py` than its recorder needs. Mended before anything was queued.

#### 8.29.1 Read (2026-12-30; jobs 1553-1558, reader 1560): it FAILS. The opened eye does not cure the collapse

All six pairs of studies are whole, and the collapses were checked in the raw records (`runs/lamp_eye/read.json`).

| Brain | Birth: collapse at lesson | `lamp_seen` after birth | `right`: collapse at lesson | `lamp_seen` at the end | `link` |
|---|---|---|---|---|---|
| seed 5, first | none | 0.98 | 3,008 | 0.01 | 0.00 |
| seed 5, second | 12,743 | 0.94 | 4,239 | 1.00 | 0.00 |
| seed 5, third | 16,581 | 0.00 | none | 0.97 | 0.64 |
| seed 6 | none | 0.97 | none | 0.98 | 0.94 |
| seed 7 | none | 0.93 | none | 0.98 | 0.85 |
| *control: seed 5, usual eye* | 19,067 | 0.02 | 10,613 | 0.00 | 0.00 |

- **The bars:** calm in 2 of 5 (5 needed); seeing at the end in 4 of 5 (5 needed); `link` in seeds 6 and 7 is met. The hardest pushes again reach 1e9 to 1e18.
- **The opened eye stays off as a cure for the collapse, and its default does not come up.** The advance yes asks for good full studies (8.24), and these are not. What it did for sight in whole lives stands (GOV-038 3.18.1).
- **The upsets do not come from one starting brain.** Four births from seed 5, with either eye, all came to grief in one study or the other; seeds 6 and 7 never did. What the four share is seed 5's life (its diary and the order of its lessons) and its seed. Which of these does it is not known.
- **Seen beside it, not a claim:** with the opened eye, sight came back after three of four collapses (seed 5's second brain twice, its third by the end of the second study); with the usual eye after none of two. Too few to say it helps recovery.

### 8.30 The usual step while young, a smaller one after (registered 2026-12-30 before any of it runs)

Owner, 2026-12-30: "yes queue it, let me know when it finishes". The smaller step cured the lamp room (8.27) and failed whole lives, because a young brain learned too slowly (8.28). So: 3e-4 for a brain's first 10,000 lessons, 1e-4 for every one after.

- **What is known already and not asked again.** 8.27's brains were born at the usual step and slowed for their second study alone: 5 of 5 calm, seeing and, in seeds 6 and 7, linked. What is new here is the change in the middle of the FIRST study. With the opened eye, two of seed 5's three births collapsed there, at lessons 12,743 and 16,581, and the usual-eye control at 19,067 (8.29.1).
- **Why 10,000.** It lies before the earliest of those. Nothing finer is claimed for the number.
- **Five brains,** seed 5 three times, seeds 6 and 7 once, all with the opened eye: 8.29's lives, lessons, windows and code, and one difference, the step. **The untouched brains beside them are 8.29's own;** nothing is studied twice.
- **It passes** with the bars of 8.29: in both studies of all five no lesson's numbers break and nothing collapses; `lamp_seen` at least 0.8 in all five at the end; `link` at least 0.5 in seeds 6 and 7.
- **And one bar more: does a slowed brain still learn what is new?** `link` at least 0.5 in at least two of seed 5's three as well. The first study never teaches the link; the second does, all of it at the smaller step. The link is also asked after the birth (`foresee_birth.json`), to show that it was not there before; told, deciding nothing.
- **Told beside:** births without a collapse (8.29: 3 of 5; seed 5 alone, 1 of 3), the hardest push, and how far a lesson moves WM2 just before and just after the change.
- **What it cannot show.** The link is a new relation in a room the brain already knows. Whether a slowed brain still learns a new WORLD is not asked. And five calm brains do not show that a collapse never comes.
- **Clarified 2026-12-30, before any study had ended, after a cold review; the bars are unchanged.**
  - 8.27's brains had the usual eye. So two things are new here, not one: the change inside the first study, and a second study at 1e-4 with the opened eye.
  - A study on the card does not repeat exactly (8.21): 8.29's brains are fresh draws of the same births, not twins.
  - Every collapse fails the test, but not every one says the same: one in the birth before lesson 10,000 says nothing about the change, which had not come yet; one after it says that the smaller step does not hold a young brain; one in `right` says that it does not hold a slowed brain with the opened eye. The reader names which (`fell`).
  - The link after the birth is a weak check: that brain has never met the mark for skipped time, so none is expected anyway.
  - The reader could lose a collapse if the told-only record beside it was missing. Mended, with a test; it runs from tree `lampslow2_20261230_code`, the studies from `lampslow_20261230_code`.
- **It passes:** nothing is turned on. Next come `basic` and five whole lives with the same change beside their twins (GOV-038 3.18), where the smaller step failed. The danger there is known: in those twins the eye opened at lessons 7,000 to 12,000, so slowing at 10,000 may be early for some.
- **It fails:** a collapse in the birth after lesson 10,000 says the smaller step does not hold a young brain either; a missing link says that calm was bought with learning.
- **If it is ever to be a default, it needs a way back.** A step that only ever falls with age is a one-way door, against "learns forever": it would have to rise again when the world is new, by a sign the brain itself gives. This test only asks whether the idea holds at all.
- **Code:** `lesson_watch.py --slow-after 10000 --slow-lr 1e-4`, `lamp_eye.sbatch` with `SLOW=10000`, reader `learning_checks.py lamp_slow`, tests `_lesson_watch_smoke.py` B and `_lamp_eye_smoke.py` F; tree `lampslow_20261230_code`; ids `runs/q_20261230_lampslow_ids.txt`; records `runs/lamp_slow`.

### 8.31 Where a collapse starts, and is it seed 5? (registered 2026-12-30 before any of it runs)

Owner, 2026-12-30: "Please follow with your recommeded. Can you explain why the collapse issue is even happening in the first place? What systems cause or contribute to the collapse? Are there any fixes that we haven't tried? Perhaps there is an issue with seed 5?"

Every repair so far held something down: the push (8.22), the move (8.25), the way back (8.26), the step (8.27, 8.30). None asked which part makes the push grow. The kept studies of 8.22 allow it: three of seed 5, saved every 500 lessons, and on the processor a study repeats to the last bit.

**What the code says, before looking (suspicions, not findings).** A lesson runs back through 32 moments, at each through two rounds of sorting (`attend`) and one prediction (`step`). Nothing holds the size of the eye's output or of the slots: both are read through a normalising layer, but never brought back to a size themselves. A push of 1e18 after 32 moments is a growth of about 3.7 at every moment. The limit of 100 stands some 200 times above the middle push, and Adam divides by the recent pushes, so neither stops the first hard lessons.

**Part 1, a look inside (a lead, no pass mark).** `tools/devworld/collapse_where.py`, the processor.
- `replay`: the three rises of 8.22 that count, from the kept states C 15,500 (rise 15,734), A 19,000 (19,457) and B 9,500 (10,540), to 20 lessons or more past the rise. **Valid** only if every push equals the push first recorded (`rem_*_asis`). Read: which part's push rises first, and how the push grows from moment to moment on its way back, before the rise and in it.
- `gain`: a push of size 1 put on the last moment's slots, followed back to the first, with the same 16 lessons for every brain. Asked of the kept states of all three studies (does it creep up beforehand, or come from nowhere?) and of the brains of seeds 5, 6 and 7, each in its own life and in the others'.

**Part 2, life or brain (the card, after 8.30's studies).** Seed 5's `right` was upset in 9 of 9 watched studies without a cure, seeds 6 and 7 not once like that. "Seed 5" is a life, a brain that grew up in it, and an order of lessons. The studies: seed 5's life and order with seed 6's brain, twice; seed 6's life and order with seed 5's brain, twice; the usual step, eye and limit, 20,000 lessons, all else as LB-4's `right`.
- **It is the life** (or its order; not told apart) if both studies in life 5 collapse and neither in life 6. **It is the brain** if neither in life 5 collapses and both in life 6 do. Anything else: undecided, and said so. `collapsed` of `lesson_watch.py` decides.
- Two draws an arm are few. They are read beside 9 of 9 and none, not alone.

**What may follow.** A repair is chosen from part 1 and registered before it runs. No default changes.

**Code:** `collapse_where.py`, `collapse.sbatch`, test `_collapse_where_smoke.py`; tree `collapse_20261230_code`; records `runs/collapse`; ids `runs/q_20261230_collapse_ids.txt`.

#### 8.31.1 Part 1, the first replay read (2026-12-30; job 1576): what explodes is WHICH slot wins which part of the picture

The replay from C 15,500 equals the first record in all 260 lessons, the rise at 15,734 included, so it is valid. The other two replays run on. A lead from one collapse, not a law.

- **The mechanism.** At every moment the five slots compete for the picture. Where two are nearly even, a hair's breadth in what a slot held hands a part over whole. Going back through one such moment multiplies a push by 100 to 220 (the middle moment: 1 to 3). At those moments several slots change nearly all they hold.
- **It is that path and no other.** The very same lessons, pushed back once more with one path cut each time; the hardness of the push:

| Lesson | as it is | cut: who gets what (`query`) | cut: the gate | cut: the prediction's change | cut: the first round |
|---|---|---|---|---|---|
| 15,726 (calm) | 0.32 | 0.32 | 0.32 | 0.32 | 0.32 |
| 15,732 | 21.1 | **0.73** | 8.4 | 1.2 | 0.72 |
| 15,734 | 51.1 | **1.72** | 34.7 | 40.4 | 1.59 |
| 15,735 | 32.1 | **3.49** | 43.2 | 55.9 | 3.42 |
| 15,743 (after the fall) | 48.3 | 48.2 | 48.3 | 51.0 | 47.7 |

  Cutting what a slot carries on (`upd`, `mlp_s`) tames it as well, for a push needs both to grow; but that is SkyBot's memory. Ten lessons after the fall the push comes from elsewhere: that is the damage, not the cause.
- **It feeds itself.** Moments that multiply a push by more than 10, of all moments in 48 lessons of life 5: none in the kept state 235 lessons before; 0.5 % at lesson 15,724; 1.3 % at 15,729, 3.4 % at 15,730, 7.2 % at 15,732.
- **Why no limit saw it.** At 15,728 the sorting was pushed 27 times its middle, the whole brain 3 times. Every limit so far looked at the whole.
- **It does not creep up over thousands of lessons.** The kept states 234, 457 and 1,040 lessons before the three rises have no such moment among 1,488, nor have fourteen of the fifteen calm brains asked of seeds 5, 6 and 7 (`capB_s5`, studied under the cap: 0.3 %). The mean growth of a push a moment does rise as a brain learns to carry things (0.48 at the start, 0.8 to 0.9 later), but seed 6's is higher (0.93) than seed 5's before its rises, and seed 6 was calm. It is the same whichever life the brain is asked about.

### 8.32 A sixth cure: no way back through who gets what (registered 2026-12-30 before any of it runs)

Owner, 2026-12-30: "Please follow with your recommeded ... Are there any fixes that we haven't tried?"

- **The change:** `wm2.calm_sort` (default off). A slot still asks for its part of the picture with what it held, and what to ask for is still learned; but no lesson flows back through that question into the moments before. Seen and foreseen: the same to the bit. What a slot carries on is taught through all 32 moments as before. That is the difference from `last_round` (8.26), which cut the carrying too and lost the link: of a push of 5 a newborn keeps 4.8 after 32 moments, against nothing under `last_round`.
- **Known neighbours:** training slot attention through its rounds is reported to grow unstable (arXiv 2207.00787), and the usual cure is to cut the rounds, which is `last_round`. This narrower cut is ours and may fail.
- **The price that can be foreseen:** a slot is no longer taught to hold what will win it the right part LATER. If the link, or the sharing out of the picture, needs that, it is lost, and the full studies show it.
- **Step 1, trials on the processor:** the three starts that count (A 19,000, B 9,500, C 15,500), the bars of 8.24 step 1: no collapse, no push of 10 or more, foresight at most 1.10 times worse in the middle of the three. The untouched trials stand. Reader `learning_checks.py calm_sort`; a miss cancels step 2.
- **Step 2, five full studies on the card:** seed 5 three times, seeds 6 and 7 once, 20,000 lessons `right` at the usual step. **It passes** with the bars of 8.22 step 4 and no collapse: `lamp_seen` at least 0.8 in all five, `link` at least 0.5 in seeds 6 and 7. Told beside: `link` in seed 5 (without a cure 0 of 9 with the limit of 100), hardest push. Reader `calm_study`.
- **A pass turns nothing on.** Births, `basic` and five whole lives come first, then the owner is asked.
- **Order:** step 2 goes before 8.31's part 2.
- **Code:** tree `calm_20261230_code`; tests `_calm_sort_smoke.py`, `_learning_checks_smoke.py` E and H; ids `runs/q_20261230_calm_ids.txt`.

#### 8.31.2 The second replay read, and 8.31.1 corrected (2026-12-30; job 1577 and a cold review)

The replay from A 19,000 equals the first record in all 480 lessons, the rise at 19,457 included. It does NOT simply repeat C.

| Lesson | as it is | cut: who gets what (`query`) | cut: the first round |
|---|---|---|---|
| 19,447 | 1.24 | 1.23 | 1.23 |
| 19,453 | 0.76 | 0.76 | 0.75 |
| 19,455 | 2.11 | **0.76** | 0.76 |
| 19,458 | 2.30 | 2.11 | 2.12 |
| 19,459 | 6.76 | **2.41** | 2.40 |
| 19,460 | 10.3 | 10.2 | 9.9 |
| 19,462 | 37.7 | 37.6 | 36.4 |

- **The same in both:** the first strange lesson is a push into the eye and the sorting that the whole hardly shows. In A it is 19,436, 21 lessons before the rise: eye 216 times its middle, sorting 69, the whole 3.6. In C it is 15,728 (eye 18, sorting 27, the whole 3.0), then 15,732.
- **Different in A:** from 19,440 on the errors in drawing and foreseeing are mostly 1.5 to 5 times their middle, and the pushes at 19,447 and 19,453 owe nothing to who gets what. The eye's output has grown from 7 to 14 by 19,459. So who gets what carries SOME of A's hard lessons, and most of the later ones come another way.
- **Not known:** what carried 19,436. That lesson was not kept. A short replay keeps it (`replayA2`, from A 19,000 to 19,460, lessons 19,434 to 19,445). If `query` tames it, the two collapses begin the same way; if not, 8.31.1's mechanism is C's alone.
- **Such a lesson is not enough by itself:** in C, 15,670 (sorting 14, eye 13) was followed by nothing.

**Corrections to 8.31.1.** (1) "It is that path and no other" is wrong. Cutting the first round, which is what `last_round` does, tames C's lessons just as well, as its own table shows, and cutting the prediction's change tames 15,732. The case for `calm_sort` is that it keeps what a slot carries, not that it is the only cut that works. (2) "What explodes is WHICH slot wins" holds for C's rise, not for collapses in general. (3) `replay` took its `looks` after the lesson's step, so they mixed the new weights with the old slots; they are now taken before it. The eye's growth told above comes from the old way; it runs over many lessons and does not hang on one step. (4) The cuts and the most a single moment can multiply a push came from working scripts; both are now in `collapse_where.py` (`cuts`, `stretch`), tested, and `cuts` gives 15,732 again to every digit told.

### 8.32.1 Amended before any full study ran (2026-12-30)

- **The card's check failed (job 1593) and stopped the five studies, as it should.** The fault was the test's: in a newborn the switch moves the push by 0.0006, below the test's bar of 0.001 for telling on from off. It now asks with questions 30 times as sharp (0.04).
- **Step 2's bar is raised:** seeds 6 and 7 are calm without a cure, so a pass could have come from brains that never needed one. **`link` at least 0.5 in at least two of seed 5's three studies is now required**, not only told. The smaller step (8.27) did it in 3 of 3.
- **The reader refuses a study with a second treatment** (a cap, another limit, step or floor, another switch).
- **What is cut, exactly:** the way back through the question a slot asks, into everything the slot held before it: the moments before, and the first of a moment's two rounds.
- **Expect less than 8.32 hoped:** by 8.31.2 the switch removes one way a lesson explodes. Step 1's bars and its three trials, already running, are unchanged; A's trial tells most.
- **Code:** tree `calm2_20261230_code`; ids `runs/q_20261230_calm2_ids.txt`.

#### 8.31.3 All three replays read: they begin the same way, and go on differently (2026-12-30, before 8.32's trials were scored; jobs 1577, 1578, 1600)

`replayA2` and the replay from B 9,500 equal their first records in every lesson (460 and 1,060). So all three are valid.

| Collapse | Lesson | Eye / sorting / the whole, times their middle | as it is | cut: who gets what (`query`) | cut: the first round |
|---|---|---|---|---|---|
| A | 19,436, the first strange one | 216 / 69 / 3.6 | 1.18 | **0.19** | 0.17 |
| B | 10,537 | 122 / 51 / 4.8 | 2.77 | **0.95** | 0.94 |
| B | 10,540, the rise | 565 / 109 / 19.8 | 11.4 | **0.86** | 0.76 |
| B | 10,541 | 416 / 36 / 11.7 | 6.7 | 7.2 | 7.0 |
| B | 10,543 | 136 / 80 / 74.5 | 42.9 | 42.9 | 42.9 |
| C | 15,732 (8.31.1) | 487 / 504 / 62.9 | 21.1 | **0.73** | 0.72 |

- **By the rule written down in 8.31.2, the collapses begin the same way:** the first strange lesson of A goes away when no push flows back through who gets what. So do the early ones of B and C.
- **What follows does not.** From one to a few lessons later the pushes come another way, and no cut inside the sorting helps. By then the brain has been changed.
- **So a cure must act on the first strange lessons, and a limit on the whole brain does not see them:** 3.0 to 4.8 times the middle for the whole, 18 to 216 for the eye.
- **Not every strange lesson is followed by a collapse:** B had them at 9,739 and 9,747 (sorting 40 and 46), some 800 lessons before its rise. B's lesson 10,526 (eye 207, the whole 10.6) was not kept, so what carried it is not known.
- **This says where a lesson's push comes from, not that cutting it prevents a collapse.** Only 8.32's trials can show that.

### 8.32.2 Step 1 read: PASSES, three of three (2026-12-30; jobs 1589 to 1591, reader 1601)

| Start | Untouched study: rise, hardest push | With `calm_sort`: hardest push | Foresight error against the untouched, before its rise (bar for the middle one: 1.10) |
|---|---|---|---|
| A 19,000 | 19,457, 37.7 | 1.7 | 1.00 |
| B 9,500 | 10,540, 3,100,000 | 2.3 | 0.94 |
| C 15,500 | 15,734, 11,000 | 1.5 | 1.09 |

- **No collapse, on the very lessons where the untouched studies collapse.** Read again from the raw records: the same.
- **What it does not show:** `last_round` passed this step too (8.24: hardest pushes 1.2 to 2.0 on the same starts), and then lost the link in every full study (8.26). Calm was never the hard part. Step 2 asks for the link, in seed 5 too (8.32.1).
- C is close to the bar by itself. A short trial cannot tell a slower learner from chance; step 2 can.
- The card's check of the switch passes (job 1602). Step 2 began by itself: jobs 1603 to 1607, reader 1608.

### 8.30.1 The usual step while young, a smaller one after: read, FAILS (2026-12-30; jobs 1569 to 1573, reader 1575)

| Brain | Birth | Second study | Lamp seen at the end (bar 0.8) | Link (bar 0.5) | Hardest push of the second study |
|---|---|---|---|---|---|
| seed 5, A | calm | calm | 0.99 | 0.66 | 23 |
| seed 5, B | calm | calm | 0.99 | 0.60 | 23 |
| seed 5, C | calm | calm | 0.99 | 0.83 | 22 |
| seed 6 | calm | calm | 0.99 | **0.00** | 59,844 |
| seed 7 | calm | calm | 0.96 | **0.08** | 33 |

- **It fails on the link, in seeds 6 and 7.** Read again from the raw records: the same. Nothing is turned on, and `basic` and the five lives of its plan are not run.
- **What it did well:** 5 of 5 births calm (8.29: 3 of 5; seed 5 alone 3 of 3 against 1 of 3), all see, and seed 5 learns the link in 3 of 3.
- **So calm was not simply bought with learning.** Seed 5 learned the link at the smaller step; seeds 6 and 7, linked at the usual step with the same eye (8.29.1), did not. One study each cannot tell the smaller step from chance there.
- **"Calm" in seed 6 is by the rule, not in full:** one lesson of its second study (12,874) pushed 59,844, and its errors stayed somewhat higher for a while. The rule asks for 20 hard lessons in a row. Whether that lesson cost seed 6 its link is not known; seed 7 had none like it and missed too.
- **Not gone on with.** A brake that comes with age works against learning for life, and 8.31.3 now shows where the explosions begin; `calm_sort` (8.32) acts there and leaves the step alone.

### 8.32.3 Step 2 read: FAILS, by one short upset (2026-12-30; jobs 1603 to 1607, reader 1608)

| Study | Collapse (none allowed) | Hardest push after the first 100 lessons | Lamp seen (bar 0.8) | Link (bar 0.5; seed 5: two of three) |
|---|---|---|---|---|
| seed 5, A | none | 4.3 | 0.997 | 0.96 |
| seed 5, B | **lesson 9,348** | 83 | 0.994 | 0.70 |
| seed 5, C | none | 3.1 | 0.999 | **0.37** |
| seed 6 | none | 2.7 | 0.976 | 0.89 |
| seed 7 | none | 14.6 | 0.982 | 0.86 |

- **It fails, because the rule allows no collapse.** Every other bar is met: sight in 5 of 5, the link in seeds 6 and 7 and in two of seed 5's three. The rule was written before the studies ran and is not bent. Nothing is turned on; the births, `basic` and five lives of its plan are not run. Read again from the raw records: the same.
- **What the upset was.** The push rose from its usual size to 218 times that within six lessons (9,345 to 9,350); drawing got up to 223 times worse. The push was back near its usual size after about 40 lessons, drawing after about 150. The brain ended seeing the lamp and holding the link.
- **Two smaller ones, which the rule does not count:** B again at lessons 15,828 to 15,840 (8 pushes above 10, the hardest 16) and seed 7 at 15,709 to 15,716 (4 above 10, the hardest 14.6).
- **Beside seed 5 without a cure** (`plainA`, `plainB`, `snapA`, `snapB` on the card, `cpu` on the processor): 5 of 5 collapse by the same rule, hardest pushes 1e4 to 4e15. Here one of three, at 83. Three studies cannot say how much rarer upsets have become, only that `calm_sort` does not end them.
- **Seed 5's C misses the link** and had no upset: calm alone does not bring it.
- **As 8.31.3 warned:** the pushes also come another way, which this cut leaves open. What carried lesson 9,345 is not known: the study ran on the card, and no state was kept before it.
- **What the records say of the next cure, a limit for each part of the brain** (the four replays of 8.31, each part's push against the middle of its own last 100 lessons). The sorting first passes 5 times its middle 72 (A), 803 (B) and 125 (C) lessons before the whole brain does. In the first half of each record (30 to 430 lessons, so a rough number) a limit at 5 would touch no part in more than 7 lessons of 100, but for the scene memory and the heads in B, which had an upset there (10 and 8). It would have acted in time; whether acting prevents a collapse, and what it costs in learning, only a trial can show.

#### 8.31.4 Part 2 read: IT IS THE BRAIN (2026-12-31 UTC; jobs 1585 to 1588)

| Life and order of lessons | Brain | Collapse | Hardest push after the first 100 lessons | Lamp seen at the end |
|---|---|---|---|---|
| seed 5 | seed 6 | none | 2.8 | 1.00 |
| seed 5 | seed 6 | none | 3.8 | 1.01 |
| seed 6 | seed 5 | lesson 6,777 | 2.4e11 | **0.00** |
| seed 6 | seed 5 | lesson 6,152 | 257 | **0.00** |

- **By 8.31's rule it is the brain:** neither study in life 5 collapses, both in life 6 do. The trouble goes where seed 5's brain goes. Two draws an arm, read beside 9 of 9 for seed 5 in its own life and none for seeds 6 and 7.
- **What "the brain" is here:** the state seed 5 was in before this study, that is its starting weights AND what its first study had made of them. The two are not told apart.
- **A mild collapse can blind too.** The last one never pushed harder than 257 and still ended blind; `calmB`'s, at 83, did not (8.32.3). So the size of the push does not say what is lost.
- **What it means for the cure:** nothing is wrong with the lessons, so nothing is to be gained by choosing them. Some brains are born, or grow, more easily upset than others: one of the three used here. A cure must hold for such a brain, and seed 5 is the right one to test it on. How often such brains come is not known from three.
- **Before the birth of the permanent brain** this matters twice: a collapse must be prevented whatever the draw, and `gain` (8.31.1) found no sign that tells such a brain beforehand.

### 8.33 A seventh cure: a limit for each part of the brain (registered 2026-12-30 before any of it runs)

- **The change:** `wm2.part_limit: 5` (default 0 = off). No part of the brain (the eleven of 8.31) is pushed more than 5 times the middle of its own last 100 pushes. The push is shortened, its direction inside the part kept, no lesson dropped; the limit of 100 on the whole brain stays.
- **Why:** the first strange lessons push the whole brain only 3 to 5 times its middle, but the eye 18 to 216 times (8.31.3). On the replays the sorting first passes 5 times its middle 72 to 803 lessons before the whole brain does (8.32.3).
- **No latch:** what is remembered is the push before the limit, so a part whose pushes really have grown is free after about 50 lessons, or some more where its pushes vary much. The other side: an explosion that lasts longer than that opens it too.
- **The price that can be foreseen:** a part is also held in lessons that are only surprising, up to some 7 to 10 in 100 for some parts in the replays. The lamp room pays no reward, so these studies cannot show what it costs where rewards are rare; `basic` must.
- **Alone, not with `calm_sort`:** the limit looks at how hard a part is pushed, whatever way the push came, so it covers the path `calm_sort` cuts and the others. Together, a miss could not be laid at either door. If this one keeps the link but is still upset, both together is the next question.
- **Step 1, trials on the processor:** the three starts that count (A 19,000, B 9,500, C 15,500). It passes with no collapse in any (20 lessons in a row above 5 times the middle) and foresight at most 1.10 times worse in the middle one of the three. **One bar of 8.24 is left out, decided before any run:** "no push of 10 or more". A push is told as it was before the limit, and one hard push that was held is the limit at work; the hardest is told. The kept states hold no pushes of the parts, so the limit acts from the 101st lesson on: in C that is some 130 lessons before its first strange one (15,728). Reader `learning_checks.py part_limit`; a miss cancels step 2.
- **Step 1 is a weak test:** `last_round` and `calm_sort` both passed it and then failed their full studies. It can stop a bad cure early; it cannot show a good one.
- **Step 2, five full studies on the card:** seed 5 three times (`partA`, `partB`, `partC`), seeds 6 and 7 once, 20,000 lessons `right` at the usual step. **It passes** with no collapse, `lamp_seen` at least 0.8 in all five, and `link` at least 0.5 in seeds 6 and 7 and in at least two of seed 5's three. Told beside: the hardest push, and in what share of its lessons each part was held. Reader `part_study`.
- **The reader refuses** a study with a second treatment, one whose count of held lessons is not what its written pushes call for, and a set in which the limit never acted.
- **A pass turns nothing on.** Births, `basic` and five whole lives come first, then the owner is asked.
- **Before step 2:** `_part_limit_smoke.py` passes on the card, part H included.
- **A cold review before any run** found no fault in the learning. Mended: the line that tells how often parts were held counted lessons from before a waking; three tests could not fail; a study in which one calm brain never needed the limit would have stopped the reader.
- **Code:** tree `part_20261230_code`, built on the working default's line; tests `_part_limit_smoke.py`, `_lesson_watch_smoke.py` F, `_collapse_where_smoke.py` B, `_learning_checks_smoke.py` E and H; ids `runs/q_20261230_part_ids.txt`.

#### 8.33.1 The card check failed on its own test, and stopped the five studies (2026-12-31 UTC; job 1619)

Part H asked that EVERY part be held in a newborn's second lesson. "Told" was not pushed at all in its first, so its middle was nought and it was rightly left alone; the ten others were held at exactly 5 times their middle. The review had asked for a sharper test, and the sharpened one had been tried on the Mac only, where part H did not run. It now gives every part a middle, and runs on the processor too but for the recorded walk. The five studies (1620 to 1624) had not begun; they are queued again on `part2_20261230_code`, which is `part_20261230_code` with that one test file, behind the same trials.

### 8.33.2 Step 1 read: PASSES, three of three (2026-12-31 UTC; jobs 1615 to 1617, reader 1618)

| Start | Untouched study: rise, hardest push | With `part_limit: 5`: hardest push, as it was before the limit | Foresight error against the untouched, before its rise (bar for the middle one: 1.10) |
|---|---|---|---|
| A 19,000 | 19,457, 37.7 | 1.1 | 0.98 |
| B 9,500 | 10,540, 3,100,000 | **1,313**, one lesson (10,794) | 0.94 |
| C 15,500 | 15,734, 11,000 | 1.4 | 1.03 |

- **No collapse, on the lessons where the untouched studies collapse;** after the rise it draws and foresees as well as before it. Read again from the raw records: the same.
- **By 8.24's bar of "no push of 10 or more" B would have failed.** That bar was left out before any run (8.33), for this case. The one lesson was held, and the next ones are as usual: pushes of 0.3 to 1.6, drawing unchanged. At most 1.4 of the 1,313 was let through; the limit of 100 on the whole brain would have let through 100. It pushed the eye 579, the sorting 312 to 742 and the prediction 500, without a sign in the lesson's errors.
- **What it held:** "told" 5 to 13 lessons in 100, the start of the slots 3 to 9, scene and heads 2 to 8, the eye 2 to 4, every other part under 2. More than a collapse's lessons alone: it also shortens lessons that only surprise. What that costs in learning, step 2 must show.
- **Still a weak test,** as 8.33 says. The card's check passes (job 1626); step 2 began by itself: jobs 1627 to 1631, reader 1632.

### 8.33.3 Step 2 read: FAILS (2026-12-31 UTC; jobs 1627 to 1631, reader 1632)

| Study | Collapse (none allowed) | Hardest push after the first 100 lessons, before the limit | Lamp seen (bar 0.8) | Link (bar 0.5; seed 5: two of three) |
|---|---|---|---|---|
| seed 5, A | none | 69 | 1.00 | 0.65 |
| seed 5, B | **lesson 12,452** | 4.9e10 | **0.01** | **0.00** |
| seed 5, C | **lesson 8,149** | 7.6e6 | 1.00 | 0.85 |
| seed 6 | none | 5.2 | 0.98 | 0.78 |
| seed 7 | none | 6.0 | 0.97 | 0.72 |

- **It fails:** two of seed 5's three collapse, one ends blind. Nothing is turned on. Read again from the raw records: the same.
- **The limit did what it says, and that was not enough.** Where the lesson pushed 2,190 to 4e9 times the usual, at most 6 to 21 times was let through in the first 30 lessons. But such lessons came by the dozen, one after another, each pointing somewhere of its own. The brain moved about ten times its usual way (0.26 to 0.29 against 0.02 to 0.03 in a lesson) and was spoiled.
- **The size of a push is not the illness.** The limit of 2 (8.22), the cap on the move (8.25) and now the limit for each part all hold a size, and all fail on seed 5. An exploded push has lost its direction as well; made smaller it still leads astray.
- **It shows before the first explosion.** In B drawing was 1.4 to 4 times worse than usual for at least 24 lessons before, with hardly a part above 5 times its middle. In C the eye and the sorting were pushed 9 to 49 times their middle from 24 lessons before.
- **What it cost where there was no upset: nothing seen.** Seeds 6 and 7 keep the link (one study each).

### 8.34 The two together (registered 2026-12-31 UTC before any of it runs)

8.33 said: if this one keeps the link but is still upset, both together is the next question. It is.

- **The change:** `wm2.part_limit: 5` and `wm2.calm_sort` in one study. `calm_sort` alone was upset in one of seed 5's three, mildly (8.32.3), for some 7 lessons that pushed more than 10; the limit alone holds a few hard lessons well (8.33.2: 1,313 held, nothing followed) and many not at all (8.33.3). Whether the one leaves few enough for the other is the question.
- **No short trials:** each of the two passed them alone, so they could tell nothing.
- **Five full studies on the card,** as 8.33 step 2, with its bars: no collapse, `lamp_seen` at least 0.8 in all five, `link` at least 0.5 in seeds 6 and 7 and in two of seed 5's three. Reader `both_study`; it refuses a study with only one of the two, or with a third.
- **A pass is weak by itself:** `calm_sort` alone was calm in two of three, so three calm ones could be luck. A pass is followed by three more of seed 5, all calm, before births, `basic` and five lives; then the owner is asked.
- **A miss ends the line of holding pushes.** Then the question is what lets the brain get where lessons explode: nothing in WM2 holds the size of the eye's output or of the slots (8.31).
- **Code:** tree `both_20261231_code` (`part2_20261230_code` with the reader and its test); ids `runs/q_20261231_both_ids.txt`.

### 8.34.1 The two together, read: FAILS as registered, by one mild upset (2026-12-31 UTC; jobs 1633 to 1637, reader 1638)

| Study | Collapse by 8.22's rule (none allowed) | Hardest push after the first 100 lessons | Lamp seen (bar 0.8) | Link (bar 0.5) |
|---|---|---|---|---|
| seed 5, A | none | 3.4 | 0.99 | 0.89 |
| seed 5, B | **lesson 14,287** | 5.0 | 0.98 | 0.93 |
| seed 5, C | none | 3.3 | 1.01 | 0.92 |
| seed 6 | none | 3.4 | 0.98 | 0.94 |
| seed 7 | none | 8.0 | 0.99 | 0.85 |

- **The verdict is "fails" and stays so.** The bar was no collapse, and B's pushes stood above 5 times their middle for 20 lessons in a row. Nothing is turned on.
- **What happened in B is not what the rule was made to find.** For some 60 lessons it pushed 5 to 10 times its usual, never above 5.0, and its loss was 1.2 to 1.8 times the usual. Then it was as before. In `partB_s5` the push reached 4.9e10, the loss about 50 times the usual, and the brain ended blind.
- **No lesson in any of the five pushed 10 or more.** With `calm_sort` alone the hardest was 83, with the limit alone 4.9e10.
- **All five see and all five keep the link** (0.85 to 0.94). Seed 5 linked in 3 of 3; no earlier remedy's five studies had a lowest link this high (0.37 for `calm_sort`, 0.00 for the limit, 0.56 for the smaller step).
- **What this does not show:** that the two together cure it. Three studies of seed 5 are few, and this reading of B was made after seeing it.
- **8.34 said that a miss ends the line of holding pushes.** That stands unless the owner decides otherwise. If it is taken up again: new studies only, with a bar on harm written down first and tried on the old records, never these five read again.

### 8.35 Drift during continued learning (2026-12-31 UTC, before submission)

Owner request, "go ahead with those five recommendations in order, starting with fixing the gradient protection." These are separate interventions on throwaway copies. Keep 8.34 running with its original reader and decision. This authorizes a diagnostic of the history rule even if 8.34 misses. No further gradient campaign follows a miss automatically.

**Finding.** In partB_s5 (8.33.3), reconstruct each part's threshold from its last 100 raw norms, take the norm of the eleven minima, then cap at 100. All eleven counts agree with the stored counts. Median estimated gradient delivered to Adam was 0.535 over offsets −300 through −31 from 12,452, 4.11 over 0–29 and 18.42 over 60–99. It hit 100 on 20 of the first 100 steps. Freezing the thresholds at onset would give 5.39 at 12,504 on the recorded inputs. This arithmetic cannot predict a retrained trajectory. The original history choice was intentional (8.33). It can amplify an ongoing failure, and cannot explain its onset or failures with the limit off.

#### Implementation and testing plan

1. **Trusted history.** Add optional WM2 trusted history with part_limit 5. Once the 100 observations are present, keep a held column unchanged until it returns inside its limit. Other columns advance. Keep raw observations for audit, the global limit, Adam and the nonfinite refusal. Check a sustained burst, an independent quiet column, restart, recovery and the old rule. A permanently higher legitimate scale can get stuck. Record holds and test prediction cost.
2. **Monitor.** Replay unchanged with fixed ordinary clips from session 1. Measure image reconstruction and next-frame MSE before study and after every step. Split the probe in two. Only the first half can trigger an intervention. The second measures transfer within this diary and can overlap training. It is neither an independent test life nor proof of lamp recognition. Require exact reproduction of stored CPU control traces. Test sensitivity with deliberate degradation.
3. **Adam.** On the first doubling of fixed reconstruction error relative to entry, clear only first moments after that step. Keep adaptive variance, step and parameters. A difference after that point tests persistence, not initiation.
4. **Slots.** Bound the length of each attention correction to the entry 99th percentile on the first probe half. Keep its direction. Count training corrections held. This tests the recurrent path. Encoder normalization remains separate because open_eye already failed 8.29.
5. **Reversible study.** Try a lesson from the last accepted state. Restore parameters, buffers, Adam and update count if reconstruction more than doubles against entry or becomes nonfinite. Consume that lesson once. The diary, sampler and random stream continue. Count refusals and retained steps. Refusing everything cannot pass.

#### Decision rules

Use the 8.33 CPU starts A19000, B9500 and C15500 through 20000, 11000 and 17000 respectively. Same seed 5, right pairs, quiet examples, two threads and original Adam. Compare trusted with saved part and untouched, each later intervention with untouched. Never stack the arms. Run a short real-path check first, then the ordered replays with a reader. Stop on broken provenance, failed dry checks or a mismatching reference. Independent mechanisms may proceed after a scientific miss. No policy learns here (R-1 exemption).

Report raw collapse by 8.22, hardest push, median one-step error ratio over [start+100, untouched rise), peak and final probe errors relative to entry and effect counts. A candidate needs actual intervention, finite traces, no collapse on any start, median foresight ratio ≤1.10, final second-half reconstruction and prediction ≤2 times entry on every start and at least 90% accepted steps. A quiet trigger or identical recorded pushes throughout all three trials against the comparator is inconclusive. For trusted history the comparator is the old part limit. A pass remains a diagnostic on three starts of one brain. Require separate 8.33 full studies for a surviving proposal, including lamp and link, then birth, positive control, lives and owner review before any default change. No permanent brain, reward or policy change.

#### 8.35.1 Source check and protocol clarification before any replay (2026-12-31 UTC)

Independent review found that the first script confused replay device and capture device. Slurm inspection 1657 reported A 19000 1, B 9500 1 and cpu 15500 0 for saved CUDA RNG counts. The first guard would reject A and B. The first dry check covered only C. The first reader could also accept an unrelated slot trajectory or an early divergence before an Adam reset or refusal. No replay from this revision was released.

For the corrected run verify all three sources, restore CPU and NumPy generators as in lesson_watch, and check the same pre-intervention probe and slot threshold in every arm. Match the untouched trace up to and including the triggering step for reset and restoration, or throughout if inactive. Verify retained scores against attempts and the previous accepted state. “Doubles” in both cases means at least twice entry. A nonfinite raw gradient is also an alarm. A nonfinite trace fails the scientific screen even if restoration succeeds.

#### 8.35.2 Preflight and dry results (2026-12-31 UTC)

Jobs 1639 and 1658 passed. Dry run 1659 on `drift2_20261231_code` matched the three stored first steps at each of A, B and C, reproduced the historical collapses and rejected altered control records. No nonfinite retained probe. The slot limit held 8, 9 and 8 corrections on C. The other arms had no events in three lessons, as expected for a 100-step history and no alarm. Their effects were forced in synthetic checks. No effectiveness verdict. Trusted history jobs 1660–1662 started. See ASS-013 §57 for the corrected queue through reader 1675.

#### 8.35.3 A second read of the plan, before any result (2026-12-31 UTC)

From the pushes already recorded, both rules worked out on the same lessons. This is arithmetic on old records: a brain studied under the other rule would have gone its own way.

| Lessons after the collapse began | B (`partB_s5`): let through, old rule / trusted (times the usual) | B: loss (times the usual) | C (`partC_s5`): let through, old / trusted | C: loss |
|---|---|---|---|---|
| 0 to 9 | 6.4 / 4.2 | 3.4 | 5.3 / 4.7 | 3.4 |
| 20 to 29 | 8.8 / 5.1 | 6.0 | 7.2 / 4.7 | 5.5 |
| 30 to 39 | 18.2 / 13.5 | 51 | 10.7 / 4.8 | 10.4 |
| 50 to 59 | **187 / 15** | 55 | 4.6 / 3.9 | 4.0 |

- **The fault in the history is real,** and 8.33.3 told only half of it: the limit held the first lessons and then opened by itself. In B it came late: the loss was 51 times the usual before the two rules parted widely.
- **The trusted trials (1660 to 1662) can hardly tell anything.** On these three starts the old rule was already calm (8.33.2), and the two rules differ by less than 10 % in every one of the 4,000 recorded lessons. A pass is no evidence for the trusted history; only a failure would be news. It needs a full study of seed 5.
- **A pass on these three starts is weak for every arm.** Five remedies passed them: the cap, the smaller step, `last_round`, `calm_sort`, `part_limit`. Four then failed their full studies; the smaller step passed those and failed its lives. A miss stops an idea; a pass only allows a full study.
- **`undo` goes back one lesson only.** The signs came some 24 lessons before the collapse (8.33.3), so the last accepted brain may already be spoiled. A miss says nothing against going back further.
- **`moment`** clears a memory of about ten lessons, once, after the harm shows: a question about the cause, hardly a cure.
- **Most to learn from:** `monitor` (does the drawing of fixed pictures worsen before the pushes explode?) and `slots` (the first remedy here that holds a size inside the seeing and not a push).

The plan, its bars and its jobs stay as they are.

#### 8.35.4 Read: only the trusted history passes, as a screen (2026-12-31 UTC)

Jobs 1660 to 1674, reader 1675 (`runs/drift2_20261231/summary.json`). Read again from the fifteen raw records with a separate script: the same collapses, peaks and refusals. No error in any log. "Drawing" is the error on the fixed pictures against the start of the replay (1 = as good as then). Lessons are counted from the untouched study's collapse.

| Arm | A (19,000) | B (9,500) | C (15,500) | Screen |
|---|---|---|---|---|
| `monitor` (untouched) | collapses; drawing worst 86, last hundred 1.1 | collapses; 1,229, then 18 | collapses; 220, then 4.0 | the control |
| `trusted` | calm, hardest push 1.8, drawing never above 1.4 | calm, 2.4, 1.4 | calm, 7.5, 1.3 | **passes** |
| `moment` | cleared 8 lessons before: collapses | cleared 793 before: calm | cleared 3 before: collapses | fails |
| `slots` | collapses 451 lessons later; drawing stays 17 times worse | calm | calm, but foresight 1.20 (bar 1.10 on the middle one) | fails |
| `undo` | 537 of 1,000 lessons refused | 363 of 1,500 refused | 1,259 of 1,500 refused; the rule fires | fails |

- **`trusted` passes, and 8.35.3 stands:** the old rule was calm on these starts too, so this shows it does no harm there, not that it cures. It allows a full study, nothing more.
- **There is no slow drift in the drawing.** Sixty lessons before the collapse the untouched brains draw as well as at the start (1.00, 0.78, 0.95). The drawing first leaves its usual range about 21, 16 and 4 lessons before, together with the pushes, not ahead of them. A warning from the drawing comes 4 to 20 lessons early at best. Something that is not drawn could still drift; that was not measured.
- **The momentum of Adam does not carry the collapse.** Cleared just before it, the collapse comes anyway (2 of 2). In B the trigger fired on an earlier small upset that the untouched brain got over by itself, so B's calm is another path, not a repair.
- **Going back one lesson is too late.** After the first refusal 97 % (A) and 99 % (C) of all later lessons were refused too: by then nearly every ordinary lesson spoils that brain, so no single poisoned lesson is to blame. Part of this is the bar itself: a brain kept just under twice its first error is easily refused again. Going back further is untested.
- **Bounding the slots' corrections** delays A and does not save it.

**The combined fix's one upset (8.34.1), under both histories.** Arithmetic on the recorded pushes of `bothB_s5`, in times the usual let-through push:

| Lessons | Raw push, highest | Let through, old history | Let through, trusted |
|---|---|---|---|
| 14,270 to 14,279 | 7.4 | 4.5 | 4.0 |
| 14,290 to 14,299 | 9.8 | 5.8 | 4.0 |
| 14,300 to 14,309 | 7.6 | 6.4 | 4.0 |
| 14,320 to 14,329 | 2.7 | 2.7 | 2.7 |

The limit loosened by itself in just this upset; in the other four studies the two rules part by more than 10 % in 0 to 9 of 20,000 lessons. Whether holding it would have kept the raw pushes under the rule cannot be known from old records.

**Proposed, the owner's call, nothing queued:** new full studies of `calm_sort` + `part_limit: 5` + the trusted history, judged by a rule about real harm that is written down first and tried on the old collapses. No default changes.

### 8.36 The two cures with the trusted history, judged by harm (registered 2026-12-31 UTC before any of it runs)

Owner 2026-12-31: "yes queue those six, let me know when they finish". This takes up the line that 8.34 had ended with a miss: new studies only; 8.34.1's verdict stays "fails".

- **The change:** `wm2.calm_sort`, `wm2.part_limit: 5` and `wm2.trusted_parts` in one study. The last is the one difference from 8.34.
- **Six full studies on the card,** 20,000 lessons, LB-4's `right` pairs, the usual step: three new draws of seed 5 (`safeD`, `safeE`, `safeF`) and three brains never tried (seeds 8, 9 and 10). A study on the card does not repeat, so the three of seed 5 are new draws.
- **The new brains** first live LB-4's two lives and have their usual first study, without any cure and with every lesson written down (`tools/devworld/new_brain.sbatch`). One that is blind to the lamp after that (below 0.8) is told and passed over, and the next seed takes its place: a blind brain's study could say nothing (GOV-038 3.10.5).

**The bar on harm** (`learning_checks.py harm`, stage `safe_study`). A study is harmed if any of these holds:
1. its drawing gets 5 times worse and stays so: the middle error of 20 lessons in a row against the middle of the 300 before them;
2. ten or more lessons push 10 or more, before the limit, after the first 100 lessons;
3. a loss or a push is no number.

**Pass:** none of the six harmed, all six see the lamp (at least 0.8), at least five of six link (at least 0.5). The old rule (8.22) is told beside it and decides nothing.

**Tried on the old records first.** All 53 kept full studies of this kind (`right`, untouched or with one of the earlier cures):

| Studies | Harmed by the new bar |
|---|---|
| Untouched, seed 5 (`plainA`, `plainB`, `snapA`, `snapB`, `cpu`) | 5 of 5 |
| Collapsed by the old rule | 15 of 16; the one left out is `bothB_s5`, the mild upset |
| Not collapsed by the old rule | 7 of 37 are harmed: the new bar is the stricter one there |

Every earlier cure keeps its verdict: the cap, `calm_sort` alone, the part limit alone and the two-step size have a harmed study among their five; `last_round` loses the link; the smaller step passes, as in 8.27.

**Said openly:** the bar was chosen with the old records on the table, those of 8.34 among them. By it all five of 8.34 would be unharmed (the nearest, `both_s7`, at 4.0 of 5). That is why only new studies count.

**What it can and cannot show.**
- Seed 5 untouched was harmed in 5 of 5, so three unharmed ones are not likely to be luck.
- The new brains have no untouched twin in this study: calm ones show that the cure does no harm to other brains, not that it cured them. Their births tell how often an untouched brain is upset.
- A held push is not remembered. A part that must push harder for good reasons could stay held for ever; the reader tells how often each part was held, and lost links would show it.

**After a pass:** births, `basic` and five lives with the three on (8.24), then the owner is asked; nothing is turned on by this alone. **After a miss:** no further study of pushes; the question goes to what makes seed 5's brain fragile.

**Code:** tree `safe_20261231_code` (`drift2_20261231_code` with the recorder's `--trusted-parts`, the reader and `new_brain.sbatch`); ids `runs/q_20261231_safe_ids.txt`; result `runs/ordered_20261228/safe.json`.

### 8.36.1 Read: PASSES as registered; the limit can stay shut for a long time (2026-12-31 UTC; jobs 1677 to 1685, reader 1686)

The short test (1676, 400 lessons) had all three switches on and its held lessons counted right. The newborns of seeds 8, 9 and 10 all see the lamp (0.99, 0.94, 0.91), so none was passed over.

| Study | Drawing at its worst (harmed at 5) | Hardest push after the first 100 lessons | Lamp seen (bar 0.8) | Link (bar 0.5) |
|---|---|---|---|---|
| seed 5, D | 1.58 | 3.5 | 1.00 | 0.96 |
| seed 5, E | 1.45 | 3.4 | 1.00 | 0.93 |
| seed 5, F | 1.59 | 9.7 | 1.00 | 0.97 |
| seed 8 | 1.98 | 3.5 | 0.99 | 0.91 |
| seed 9 | 1.53 | 5.2 | 0.98 | 0.93 |
| seed 10 | 1.48 | 4.8 | 0.98 | **0.36** |

- **The verdict: none harmed, six of six see, five of six link.** The old rule (8.22) finds no collapse in any of them either. Every column but the two exams was worked out again from the raw records by separate code, and agrees.
- **It is the first cure to pass its full studies at the usual step.** The smaller step passed too (8.27), but learned too slowly in lives (8.28).
- **It passes with nothing to spare on the link.** Seed 10 stayed calm, sees the lamp and learned the link only in part (0.36). Why is not established; it has no untouched twin.
- **The new brains' ordinary births were calm as well.** So seeds 8 to 10 show no harm from the cure, not that it cured them, as said beforehand.

**Found beside it: a hold can last very long.** 8.36 warned of a part that stays held. In seed 5's D, `heads` (what foretells reward and the end of an episode) was held for 4,721 lessons in a row, 14,229 to 18,950, pushing 2.6 times its limit. In the other studies the longest unbroken holds were 347 to 1,071 lessons, always `heads` or `scene`.
- **Why:** a held push is not remembered, so while a part is held its limit cannot move. Only a smaller push of its own opens it again. That is the "guard becomes latch" of CLAUDE.md section 4: the guard has no way out that it can reach by itself.
- **Here it did no harm that these studies can show:** all these holds ended by themselves, the drawing stayed as it was, and D links as well as any. But the lamp room pays nothing, so it asks almost nothing of `heads`.
- **Where it could matter:** a brain that enters a new world has good reasons to push harder for a long time. A held part still learns, but how much slower is not measured.
- **So, before the five lives:** either a way out is built (default off, its own check), or `basic` and a change of world are shown to be learned as well with the limit as it is. `basic` tells the first half: there, reward is foretold in earnest.

**Next, as registered:** births, `basic` and five lives with the three on, then the owner is asked. Nothing is turned on by this. The recorder does not yet take the three switches in a birth (`--birth` refuses them), so that comes first.

### 8.37 The cure from birth, and in the basic game (registered 2026-12-31 UTC before any of it is read)

Owner 2026-12-31, on 8.36.1's proposal: "yes go ahead, let me know when the basic game finishes". The three switches of 8.36, `wm2.calm_sort`, `wm2.part_limit: 5` and `wm2.trusted_parts`, and nothing else.

**`basic`** (`posctl.sbatch SAFE=1`, tree `safe_20261231_code`, seed 1, 32,768 decisions, one run as in 8.28 and GOV-038 3.18.1).
- **Bar:** last tenth above +50 (8.24); the default's own runs end at +73 to +79. The job's own word PASS asks only for -50, so the number is read against +50 by hand. Told beside it: held lessons for each part.
- **Why it matters here:** the lamp room pays nothing, so it asked almost nothing of `heads`, the part that was held longest (8.36.1). This game pays.
- **The short try** (job 1687, 984 decisions, never a result): the brain's own record says the three were on, and in 496 lessons the limit held `heads` 18 times, `scene` 11, the others 0 to 5. It fails its score, as every run of that length does.

**Five brains born with the three** (`lamp_eye.sbatch SAFE=1`, `EYE=usual`): a first study of 20,000 lessons, then LB-4's `right` study, both with the three on. Seed 5 three times, seeds 6 and 7 once; lives, windows, batch and step are LB-4's own. Reader `learning_checks.py lamp_safe`.

It passes if
1. **birth:** the drawing's worst stays below 5 times (8.36's measure), no number breaks, and the newborn sees the lamp (0.8). A newborn's lessons all push hard (calm ones on record push 10 or more in 20 to 661 lessons even after the first 5,000), so its pushes are told and not judged;
2. **the study after it:** 8.36's whole bar on harm, and it sees the lamp at the end;
3. **the link:** at least 0.5 in four of the five.

Tried on the 14 births on record, none with the three: the drawing stayed at 2.04 or below in ten and went to 10, 14, 29 and 156 in four, so 5 lies between two groups. Three of these four are the ones 8.22's rule called collapsed. The bar was set with these records seen.

**What it can show.** Of 8.29's four births of seed 5, usual step throughout, three were harmed in the birth. Three unharmed ones would speak for the cure; but those three births had other eyes (two opened, one usual), and an untouched twin is not run beside these.

**After a pass of both:** five lives with the three on. **After a miss of either:** nothing is turned on; if a part was held for long in what missed, 8.38's way out is the next thing to try, else the question of 8.36 (what makes seed 5's brain fragile).

#### 8.37.1 The five births, read (2027-01-01 UTC): they MISS, by one short upset in one study

Jobs 1690-1694, reader 1695, `runs/lamp_safe/read.json`; tree `cure_20261231_code`. Recounted from the raw records by a second script: every number agrees, and the held pushes match the brain's own count for all eleven parts in all ten records. `basic` (job 1688) is read on its own in 8.37.2.

| Brain | Birth: drawing's worst | Birth: sees | Study after: drawing's worst | Study after: sees | Link | Longest hold (`heads`), birth / study |
|---|---|---|---|---|---|---|
| seed 5, A | 1.25 | 0.94 | 1.45 | 1.00 | 0.91 | 1,370 / 739 |
| **seed 5, B** | 1.30 | 0.98 | **17.06** | 1.00 | 0.90 | 1,199 / 6,377 |
| seed 5, C | 1.31 | 0.96 | 1.43 | 0.99 | 0.83 | 5,648 / 9,015 |
| seed 6 | 2.31 | 0.98 | 1.71 | 0.98 | 0.81 | 905 / 8,654 |
| seed 7 | 2.70 | 0.92 | 2.72 | 0.97 | 0.72 | 687 / 993 |

- **Births: met, 5 of 5.** Nothing above 2.70 (bar 5). Without the three, 4 of 14 births went above 5, and three of 8.29's four of seed 5 were harmed (of those three harmed ones two had the opened eye, so the eye is a second difference).
- **Link: met, 5 of 5** (0.72 to 0.91; four were needed).
- **Studies after: NOT met, 4 of 5.** Seed 5's B went to 17.06 times at lesson 19,756 of 20,000.
- **Verdict as registered: fails.** Nothing is turned on.

**What the upset was.** It began in one lesson, 19,738, in seven parts at once (the eye, the sorting, the start, the predictor), lasted some 60 lessons and was over by about 19,800; the last 180 lessons draw as well as before it. The hardest push of the whole brain in it was 4.6. The brain ends seeing (1.00) and linked (0.90). So the three did not prevent an upset; whether they kept it short is not shown, for no twin without them was run.

**Said after the fact, and it changes no verdict:** the drawing had become about six times better at about lesson 16,000, so 17 times is measured from a very low floor. At its worst the error was about 2.5 times what it was at lesson 15,000, and about half of what the same brain had at lesson 14,000 of its birth. The bar counts a short upset that heals like one that blinds.

**The long holds are real, and they did not cause this.** `heads` (the predictors of reward and of the end of an episode) was held to the very last lesson in three studies, for 6,377, 9,015 and 8,654 lessons, so the limit does shut for good there. But two of those three were calm; `heads` pushed no harder when the upset began; and a push of `heads` is tiny (about 0.008). It is held because its usual push rose some eight to thirteen times above the small ones it is remembered by, and stayed there.

**8.38's way out, tried on these records:** the longest hold falls from 9,015 to 269, and the lessons in which `heads` is held from 11-80 % to 6-11 %. In the upset it would have held nearly the same parts in the same lessons. So it mends the latch and gives no reason to expect that it prevents such an upset. 8.37 named it as the next thing to try if a part was held long in what missed; on this evidence it is not run as a cure for the collapse.

**Cost:** 3.1 GB of memory; 95 minutes for 20,000 lessons with four jobs on the card, 66 with three.

#### 8.37.2 The basic game, read (2027-01-01 UTC): PASSES, +77.6

Job 1688, `runs/posctl_safe_safe_20261231_code_s1`, tree `safe_20261231_code`, seed 1, 32,767 decisions. Last tenth of the 6,228 episodes **+77.64**, recounted by hand from `returns.jsonl`, against the registered bar of +50 (the default's own run on `whole2_20261230_code`: +78.4). The brain's own record says the three were on, at the usual step and with the usual eye.

- **Held, of 16,368 lessons:** `scene` 4,428 (27 %), `heads` 3,618 (22 %), `start` 1,214 (7 %), `eye` 151, `told` 128, each of the others 47 or fewer. `heads` learns the reward, and this game pays; being held in about one lesson in five did not stop the game from being learned. How long its unbroken holds were is not written down in this harness.
- **When it learned:** above zero in the fifth tenth of its decisions, where the default's run was in the seventh. One seed each, so this says nothing about speed.
- **Cost:** 6 h 8 min, most of it beside two or three births; 4.9 GB of memory.

**8.37 as a whole: `basic` passes, the births miss (8.37.1).** Both were needed. Nothing is turned on; the next step is the owner's.

### 8.38 A way out for the trusted limit: `wm2.part_give` (built 2026-12-31 UTC, default off, no study run with it)

**The fault** (8.36.1): while a part is held its limit cannot move, so a part with good reasons to push harder could stay held for ever.

**The switch.** With `part_give: 1.1` a held push is remembered as 1.1 times the middle of that part's remembered pushes, however hard it was. A push that stays high is let through in the end. 0 = off, exactly as before. It needs `trusted_parts`.

**Tried on pushes already written down** (what each rule WOULD have done; a brain under another rule would have pushed otherwise afterwards):

| Rule | Longest unbroken hold, seed 5's D | The same, over the six studies of 8.36 | How far any part's limit climbs from the collapse to the end of `partB_s5`, the study that ended blind |
|---|---|---|---|
| trusted, no way out | 4,721 | 347 to 4,721 | 32 times |
| give 1.05 | 455 | 114 to 455 | not worked out |
| **give 1.1** | **275** | **69 to 298** | **44 times** |
| give 1.2 | 38 | 38 to 136 | 44 times |
| the first rule (8.33) | 23 | 23 to 46 | 169,000 times |

1.1 was chosen from such records. In that collapse the hardest pushes were more than a million million times the usual, so 44 times the limit still holds nearly all of them.

**What it cannot do:** hold for ever, by design. An unbroken row of held pushes makes the limit 1.1 times as wide after 60 lessons, 1.3 times after 200, about ten times after 1,300. An explosion that never pauses would be let through in the end.

**Its tests** (`_part_limit_smoke` K): a push that stays 2.6 times the limit is let through after some 550 lessons, without the switch never; 60 endless pushes in a row move the limit from 5 to 5.5; off, it is the same to the bit; saved and woken with its brain.

**Three trials were registered here and withdrawn before any ran** (cold review, 2026-12-31). They would have used the three states kept just before a collapse. The first rule passed those same trials (8.33.2) and then collapsed in its full studies (8.33.3), so a way out that lets a collapse through would very likely have passed too: a dead control.

**What would tell something,** once 8.37 is read: whether a part held for long learns worse. The place for that is a change of world, where pushes grow for good reasons, with the way out beside the limit without it, and an untouched twin. It is designed only if a part is held for long in 8.37, or the owner asks for it.

### 8.39 The cure is the default (owner, 2027-01-01)

Owner, after both results of 8.37 were reported: "can you make the earlier fix a default on considering it actually worked?" Done in `configs/universal.yaml`: `wm2.calm_sort`, `wm2.part_limit: 5` and `wm2.trusted_parts` are on in every composed run from the next tree on.

**Said plainly, so that nobody reads more into it:** 8.37 was NOT met as registered. Its rule turns nothing on; the owner decided otherwise, knowing of the births' miss.

| For it | Against it, or not known |
|---|---|
| Six fresh studies pass (8.36.1) | Five births miss: one upset of some 60 lessons, healed (8.37.1) |
| `basic` passes, +77.6 (8.37.2) | No whole life (seeing and reaching) has been lived with it |
| 0 of 5 births harmed, against 4 of 14 without it | The limit can stay shut for thousands of lessons; no harm seen so far |

- **The way back:** the same line with `calm_sort: false, part_limit: 0, trusted_parts: false`. It changes no weights' shapes, so a brain saved with or without it wakes under either; a brain saved without it is taught WITH it from then on.
- **Comparisons:** a run from a new tree and one from before differ by these three as well. `posctl.sbatch`: unset = the tree's default, `SAFE=0` = without the cure, in a folder of its own (`.._raw_..`). Its `LR=` and `OPEN=` now carry the cure too.
- **Not changed:** tools that build WM2 by themselves (`lesson_watch.py`, `open_questions.py`, the bench) still start without it, and ask for it by name. Their old studies stay comparable.
- **Test:** `tests/infra/_composed_defaults_smoke.py` asks for the three in every game and body world, also beside a job's own settings, and in the brain that is really built, with and without.
- **Checked on the Mac** (2027-01-01): of the 91 suites that read the composed settings or build WM2, 90 pass. The other, `_body_planner_smoke.py pay`, fails to the same digits on the code before this change; it is the Mac-only failure of ASS-013 section 9 (2026-12-29), a gap of 0.25 from chance where 0.2 is allowed.
- **Still to do when `main` is back:** a new working tree, and a short run of it that must repeat job 1687 (the short try with the three switched on by hand) episode for episode. Until then `whole2_20261230_code` stays the working tree.
- **The five whole lives** are still the open question, now about a default: they would show whether it should stay.

### 8.40 Five whole lives as SkyBot is born today (registered 2027-01-01 before any of it runs)

Owner, 2027-01-01: "yes queue the five full lives, main is back on". A test of the default of 8.39: does it cost a whole life anything?

**What it can and cannot show, found before queueing.** All 15 whole lives on record (GOV-038 3.18, 8.28) were looked at again: in none did the drawing ever get 2 times worse, and no brain that saw ended blind. Lives of this kind do not collapse, with or without the cure. So these five can show HARM from the cure, and cannot show that it helps. What speaks for its help is the lamp room (8.36, 8.37).

**The lives.** The reaching life of GOV-038 3.18 (10,240 decisions, 20,352 lessons, the brain kept and asked every 1,000), seeds 21 to 25, usual eye, usual step, on a new tree, `cure2_20270101_code`. Nothing switches the cure on but the tree's own default; a life not born with it fails (`reach_seen_young.sbatch SAFE=1`). Their twins are `eye_life/plain`, already lived. Output `runs/safe_life`, reader `learning_checks.py safe_life`.

**Three checks beside them**
1. **The default is what was tested:** a short `basic` on the new tree, nothing switched by hand, must repeat job 1687 (the three switched on by hand) episode for episode, and must differ from the same short run without the cure. The lives wait for it.
2. **The twins are fair:** they lived on older code (`eyelife3_20261229_code`), before the six switches came off. The short life is lived on the processor, where a life repeats: the old code twice, the new code without the cure, the new code as it is. The first three must be equal to the last bit in all 624 lessons and every score, and the fourth must differ (`same_life`). If they are not equal, five fresh twins are lived on the new tree and these old ones are not used.
3. **A dry life** on the card (seed 20) runs to its end, exams included.

**The reading**
- **Harm:** a brain that saw at any of its looks ends below 0.5, or its sight is no number; or two fewer end seeing than of the twins (3 of 5 did); or the hand ends more than 0.06 m farther on the mean. Then the owner is asked to take the default back.
- **No harm seen:** none of these, and at most 0.02 m farther on the mean (the bar of 3.18 and 8.28).
- **Unclear:** in between, or a distance is missing. Then five more seeds are lived, both ways, on one tree, and nothing is said before.
- **Told, deciding nothing:** upsets that heal (the drawing's worst, the rule of 8.22), when sight first came, the longest hold, each part's share of held lessons, the distance over the pairs where both see.

**How sure this is.** The twins' distances spread widely (0.074 to 0.239 m; the two blind ones are the far ones). Dealt again from themselves, a cure that changes nothing would end more than 0.02 m farther about 1 time in 4 to 1 in 3, and more than 0.06 m about 1 in 14 to 1 in 30. That is why there is a middle. The harm 8.28 found was 0.16 m. Five lives cannot rule out a small cost.

#### 8.40.1 Checks read, and an amendment (2027-01-01, before any of the five lives was scored)

- **Check 1 PASSES** (jobs 1696, 1697): the new tree's short `basic`, nothing switched by hand, repeats job 1687 in all 54 episodes, and differs from the run without the cure. `cure2_20270101_code` carries the cure as tested. (Its own "FAIL" line means nothing: 984 decisions are far too few to learn.)
- **Check 3 PASSES** (job 1698): the dry life ran to its end, exams included.
- **Check 2 CANNOT PASS, and the fault is the check's.** The short life does not repeat on the processor, as 8.40 took for granted: the old code beside itself already parts in 2 of 16 shared episodes (the hand ends 0.0016 m apart in one), by about as much as old beside new. The cause is not established. The four lives (1704 to 1707) were stopped unfinished: no result of theirs could have proved equal code.
- **A cold review of the reader found two more faults in `same_life`:** it asked for a field the body world never writes, so it would have crashed and left the five lives "inconclusive"; and it compared lines in the order two streams happened to write them. On the Mac the reviewer also found old and new code parting once dreams begin, which was not checked further here. `same_life` is removed.

**Amendment.** The branch 8.40 wrote for this is taken: **five fresh twins**, seeds 21 to 25, on the lives' own tree with the cure off (`SAFE=0`), jobs 1710 to 1714, output `runs/safe_life_twins`. The old twins of 3.18 are not used. The reader now also refuses a pair that did not live on `cure2_20270101_code`, and tells when a twin lost its sight. No bar is changed.

**How sure this is, corrected.** 8.40 gave odds for the distance only. If 3 in 5 such brains come to see, as on record, a harmless cure leaves one or none of five seeing 8.7 % of the time. With fresh twins drawn too, "two fewer see" or the distance bar calls a harmless cure "harm" roughly 1 time in 6 (the reviewer's figure). "Lost sight" has no margin either (twin 25 ended at 0.55, the bar is 0.5). So a "harm" from one bar, narrowly, is told as such, with the twins' own losses beside it.

#### 8.40.2 Read: NO HARM SEEN (2027-01-01; jobs 1699 to 1703, 1710 to 1714, reader 1715; recounted from the raw records, agrees)

| Seed | Sees at the end, without / with | First saw (lesson), without / with | Hand to ball (m), without / with |
|---|---|---|---|
| 21 | 0.86 / 0.80 | 11,000 / 10,000 | 0.099 / 0.081 |
| 22 | 0.00 / 0.00 | never / never | 0.226 / 0.278 |
| 23 | 0.00 / 0.81 | never / 15,000 | 0.164 / 0.080 |
| 24 | 0.41 / 0.60 | 20,000 / 17,000 | 0.095 / 0.068 |
| 25 | 0.74 / 0.77 | 16,000 / 15,000 | 0.099 / 0.154 |

- **Every registered bar is met.** No brain with the cure lost its sight; 4 of 5 end seeing against 2 of 5; the hand ends 0.004 m nearer on the mean (bar: at most 0.02 m farther). **The default of 8.39 stands.**
- **It is not shown to help a life.** Four against two is well within luck with five brains, and the older lives without the cure gave 3 of 5. No life in either arm was upset (drawing at worst 1.6 times), so the cure had nothing to cure here.
- **The distance is noisy:** the pairs differ by -0.084 to +0.055 m. Over the two pairs where both see (21, 25) the cure's hand ends 0.018 m farther, and seed 25 with it sees well (0.77) but reaches badly (0.154 m). A cost of a few centimetres is not ruled out.
- **Holds were short:** at most 260 lessons in a row (`scene`, seed 25), and no part was held for more than 5 % of a life. The thousands in a row of 8.36 and 8.37 did not happen in a life.
- **Still open, and not the cure's to mend:** seed 22 never saw, with it or without it. Without the opened eye, about half of these brains end blind.
- `cure2_20270101_code` is the working default tree.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-013](../assurance/ass-013-unattended-test-campaign.md): Unattended test campaign
<!-- backlinks:end -->
