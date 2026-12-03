---
name: stage-campaign-revision
description: Stage and activate a new revision of the test campaign on `main` (new immutable code snapshot, new driver directory, new stages) the way every revision since 2026-10-30 was done. Use when the owner asks to queue, schedule or re-run tests on main, or to ship a fix to queued stages.
---

# Staging a campaign revision on `main`

The procedure behind ASS-013 sections 11 to 19. Every step leaves a record; nothing already on `main` is edited in place.

## Rules that apply throughout
- Only on the owner's instruction (quote it in the record). No commits, branches or deploys unless asked (CLAUDE.md section 3).
- **Never edit an existing snapshot or driver directory.** Make `<prefix>_code_vN` and `driver_<prefix>N` as copies.
- **One difference per stage.** Diff the new snapshot against its parent on `main`; only this work's files may differ.
- `COPYFILE_DISABLE=1` for every `tar` from the Mac; then check the snapshot has 0 `._*` files.
- **No per-task time limits.** `est_hours` is a planning estimate only (ASS-013 section 20.3; contract F of `tests/campaign/_campaign_driver_release_smoke.py`). Use a measured duration when one exists.
- **Dashboard components** for every new stage (contract N of `tests/campaign/_campaign_board_smoke.py`): `est_hours` > 0, an id prefix that `tools/campaign_board.py` `CATEGORIES` maps (else add it), a name `task_type` recognises, a `title`; long multi-job stages should write a wave-format `progress.txt` so the calendar can forecast them.
- A failure is recorded with its cause before it is fixed. A local pass is a pre-flight, not evidence.
- **Copy the ACTIVE driver, never a sibling.** Read the override's `ExecStart` and copy that driver directory. Revision 14 copied the GOV-024 driver while the GOV-026 driver was active, and five queued `obj_20261107_*` stages silently left the plan while their state still read `pending` (ASS-013 section 25). After staging, check that the new plan still lists every stage that was pending before.
- **Ship only this revision's lines.** A shared file in the local tree may carry another revision's unstaged changes: diff each file against the parent snapshot's copy on `main`, and where it holds foreign hunks apply only this revision's hunks to the parent's copy.
- **Older suites may be flat in the snapshot.** Find each suite's path in the parent snapshot (`find tests -name ...`) before naming it in a stage.
- **A check stage must read what the campaign's prune keeps** (`results/<phase>/*.gz`); `devai/` is gone by the time a check runs (ASS-013 section 25).
- **The "names do not exist yet" guard must really stop the script.** Under `set -e`, `test ! -e $NEW && test ! -e $DRV` does NOT exit when the first test fails (bash ignores a failure in a non-final command of an `&&` list), so a second run would copy the parent INTO the existing snapshot. Write `if [ -e "$NEW" ] || [ -e "$DRV" ]; then echo "exists"; exit 1; fi`. Never re-run a staging script to read its output; read the log (ASS-013 section 26).
- **Build every shared file as the parent's copy plus this revision's hunk; never ship the whole local file.** Then diff the result against the parent in BOTH directions (`grep -c '^<'` and `'^>'`) and read every added line. Revision 17 checked only removed lines, shipped two unstaged GOV-026 lines in `developmental_loop.py`, and its dry run crashed at start-up (ASS-013 section 27). For the loop, also check that every keyword it passes to `WorldModel(` is in the snapshot's signature.
- **A hunk ends at its own last line, never at the next section's marker** (revision 18 nearly shipped 136 foreign config lines that way, which would have duplicated keys). Parse every shipped YAML with a duplicate-key loader.
- **A check that reads a log line must be tested against a kept, pruned run of the real trainer path** (`results/<phase>/*.gz`, `.pruned`). GOV-026's check asked for a line that path never prints (ASS-013 section 28).
- **No real experiment job on `main` beside a running real-time stage** (Doom arms): suites only. The end-to-end job runs on the Mac (ASS-013 sections 25 and 26).

## Steps
0. **Run the `change-preflight` skill first** (`tools/stage_lint.py` on the ship folder against the parent's copies; live-shape tests; effect checks on a pruned layout). A lint FAIL stops staging.
1. **Build locally**, behind default-off switches if it changes behaviour. Add the stages in the program module the driver imports (e.g. `tools/portability_program.py`, `tools/policy_bench_program.py`).
2. **Local pre-flight** (CPU, repo venv, `PYTHONPATH=.`): the new and touched suites, `tests/campaign/_campaign_smoke.py`, `_campaign_board_smoke.py`, `_campaign_driver_release_smoke.py`. Record each run in ASS-013 section 9.
3. **Ship** only the changed files as a tgz to the campaign root.
4. **Stage on `main` with a script** (keep it as `<prefix>_stage_vN.sh` in the root): assert the new names do not exist; `cp -a` parent snapshot -> new snapshot; untar the files; `cp -a` the active driver -> new driver; copy the program module into the driver; **repoint `scripts/campaign_start.sh`** to the new driver (it carries the driver's own path; forgetting this silently runs the old driver); `cmp` the driver's `campaign.py` with the snapshot's; write the manifest twice with `tools/rssm_snapshot_manifest.py --revision N --parent ../<parent>` and `SNAPSHOT_HASH`; `diff -rq` against the parent; print the driver's `plan` for the affected stages.
5. **Pre-flight on `main`** (include one real, smallest-possible run of each new long stage's job and check its output CHANGED: a 7c wave passed every suite and still trained nothing, ASS-029 Result 5) in `/workspace/experiments/<prefix>_preflight_tree_vN` at `nice -n 19`, never in the snapshot itself. `/tmp` on `main` is a small tmpfs.
6. **Activate** (the owner's instruction covers it, or ask): copy the current override `/etc/systemd/system/skybot-campaign.service.d/wmfix-driver.conf` to `<root>/<rev>_previous_driver.conf`; write the new `ExecStart`; `sudo -n systemctl daemon-reload`; `sudo -n systemctl restart skybot-campaign`. `KillMode=process`: the running stage keeps running and is ATTACHed.
7. **Read back:** the running stage has the same PID and attempt; the new stages read `pending`; push the board once (`flock -w 120 /tmp/campaign_board.lock bash <root>/observer/campaign_board_push.sh`) and check the calendar places them.
8. **Record:** ASS-013 (the revision's section and register rows), a receipt in `experiments/<program>/queue_receipt_vN.json`, the result protocol's pre-registered predictions BEFORE the stage runs, and the CLAUDE.md section 0 bullet naming the active driver. Then `python3 tools/doc_backlinks.py` and `python3 tools/check_docs.py`.

## To go back
Restore the saved override, `daemon-reload`, restart. Stage records stay.
