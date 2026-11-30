---
name: change-preflight
description: Checks to run on any code, config, test or tool change BEFORE it is staged on `main` or reported done — the failure modes that produced bad changes on 2026-11-08 (foreign lines shipped, an over-long config hunk, an empty script, a quota that rounds to zero at the live batch shape, checks that read pruned files or demand more precision than their counter has). Use whenever a change will be shipped to the campaign, and before calling any new switch or check "done".
---

# Change pre-flight (owner, 2026-11-09: "Is there any skills we can add to the repo to reduce the output of bad changes?")

Run this BEFORE `stage-campaign-revision`. Each rule below is a defect that reached `main` or nearly did (ASS-013 sections 26 to 32). A local pass is necessary, not sufficient; evidence still comes from `main`.

## 1. Build the ship folder from the PARENT, never from the working tree
- The working tree carries other programs' unstaged work (GOV-026 and others). For every shared file, fetch the parent snapshot's copy from `main` and apply ONLY this change's hunks (cut each hunk between its own first and last line, never up to "the next section's marker").
- Then run the lint, with the markers of every other open program and a line budget per file:
  ```
  python3 tools/stage_lint.py --parent PARENT_COPY --ship SHIP \
      --foreign object_dynamics --foreign GOV-026 --foreign 'OC-1\b' \
      --budget developmental_ai/core/developmental_loop.py=20 --budget configs/universal.yaml=5
  ```
  It fails on: empty files, `__pycache__`/`._*`, syntax errors, duplicate YAML keys, foreign markers in ADDED lines, files over budget, and keywords the loop passes to `WorldModel(` that the shipped `rssm.py` does not take. Read its `-removed +added` line for every file; a number you did not expect is a defect until explained.
- Never ship a file a hook refused to write: guard every ship step with `test -s FILE &&`.
- When a hook may refuse an edit, edit ONE file one hunk at a time, never several edits to the same file in one parallel batch: on 2026-11-09 a hook refused the first of three edits to `tools/eval_run.sh`, the other two applied, and the script would have used an undefined variable under `set -u`. After any refusal, grep the file for every hunk before going on.

## 2. Test at the LIVE shape, not the harness shape
- The live trainer splits a world-model batch of 8 over 8 streams: ONE window per stream per call. Any per-stream quota (`int(batch * fraction)`) must be tested at batch 1 (MEM-1 read `asked=0` live for 27,648 calls while every harness test passed at batch 4).
- Other live shapes to test at: a FULL ring (~9,400 rows a stream; margins and seams only act then), a stale start cache (up to 64 writes), a background sampler thread, 8 streams, real-time Doom's ~5 decisions a second.

## 3. Every switch gets an EFFECT counter, and every check asks for the effect
- A dry-run check must read the switch's own counter line and require the effect (rows drawn, windows refused, splices cut), never only "the switch is configured" or "a log line exists".
- Test the check against a PRUNED run layout (`runs/<arm>_s<seed>/results/<phase>/*.gz` plus `.pruned`, no `devai/`) and against the log lines THIS trainer path actually prints (GOV-026's check asked for a line the lifelong path never prints).

## 4. Thresholds come from the instrument's precision
- Before writing "exactly zero" or "bit-identical", ask what the counter can resolve: an approximate counter, a race, bf16 or CUDA nondeterminism. Prefer a ratio against an unguarded / A/A reference measured in the same run ("at most 1 % of the control's share"). The tail guard's "zero splices" rule held a 22 h A/B on 1 window in 57,431.
- Every counter gets an exactness contract against ground truth (row-by-row ids, a known synthetic case) before it gates anything (the first splice counter read 849 against 427).

## 5. Falsify, don't confirm
- Every new contract file has a falsifier: the same check must FAIL on the old behaviour or a broken variant. If you cannot make it fail, it tests nothing.
- Witness tests of known defects stay, with their numbers, until the fix that turns them red updates them in the same edit.

## 6. Order and blast radius
- A dry run and its check go AHEAD of every long stage that depends on them in the plan (list order is run order), so a defect costs minutes, not a day.
- Redefine only stages that have not started; mark superseded ones `blocked` with a reason; never edit an activated snapshot or driver.
- No real job on `main` beside a real-time stage: suites only, `nice -n 19`.

## 7. An independent read before staging anything that changes learning
- For changes to the loop, the replay, the world model or a scoring tool, ask a fresh reviewer (the `results-auditor` agent for scoring; a general code-review agent for code) to read the diff COLD, without your conclusion. Fix or record every finding before staging.

## 8. Record the failure before the fix
- When anything fails, write its cause into ASS-013 (and the program's document) BEFORE fixing it, with the evidence line. Count your own defects honestly; the count is how this skill improves.
