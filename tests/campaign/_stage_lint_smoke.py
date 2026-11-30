"""Contracts for tools/stage_lint.py (owner, 2026-11-09: "Is there any skills we can add to the repo to reduce the output of bad
changes?"; ASS-013 section 32). Each contract replays a real defect of 2026-11-08 against a synthetic parent tree.

    PYTHONPATH=. python tests/campaign/_stage_lint_smoke.py

A. A clean ship (one hunk, under budget, parsable, no junk) passes and reports -removed +added per file.
B. Revision 17: the loop shipped with two unstaged GOV-026 lines -> `foreign`, and `wmkwargs` (rssm.py does not take the keyword).
C. Revision 18: a config hunk that ran on into the next block duplicated keys -> `dupkey` and `budget`.
D. Revision 20: an empty staging script -> `empty`.
E. __pycache__ and ._* files in the ship folder -> `junk`; a .py that does not parse -> `syntax`.
F. The command line exits 1 on any error and 0 on a clean ship.
"""
import os
import json
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import stage_lint as SL  # noqa: E402

LOOP = "developmental_ai/core/developmental_loop.py"
RSSM = "developmental_ai/world_model/rssm.py"
CFG = "configs/universal.yaml"
FAILS = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def put(root, rel, text):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w").write(text)


PARENT_LOOP = "def build(wm_cfg):\n    return WorldModel(\n        obs_dim=4,\n        seq=wm_cfg.get('seq'),\n    )\n"
PARENT_RSSM = "class WorldModel:\n    def __init__(self, obs_dim, seq=None):\n        pass\n"
PARENT_CFG = "world_model:\n  new_data_share:\n    enabled: false\n  cross_episode_windows: false\nslots:\n  enabled: false\n"


def parent_tree(t):
    p = os.path.join(t, "parent")
    put(p, LOOP, PARENT_LOOP)
    put(p, RSSM, PARENT_RSSM)
    put(p, CFG, PARENT_CFG)
    return p


def main():
    with tempfile.TemporaryDirectory() as t:
        p = parent_tree(t)

        print("[stage-lint] A: a clean ship passes")
        s = os.path.join(t, "a")
        put(s, LOOP, PARENT_LOOP + "\n# GOV-025 telemetry\ndef telemetry():\n    print('replay/x')\n")
        put(s, CFG, PARENT_CFG.replace("    enabled: false\n  cross", "    enabled: false\n  replay_tail_guard: null\n  cross"))
        errors, report = SL.lint(p, s, SL.DEFAULT_FOREIGN, {LOOP: 10, CFG: 1})
        check(not errors and any(r.startswith(LOOP + ": -0 +4") for r in report) and any(r.startswith(CFG + ": -0 +1") for r in report),
              f"A no errors; report {report}")

        print("[stage-lint] B: revision 17 (foreign GOV-026 lines; an unknown WorldModel keyword)")
        s = os.path.join(t, "b")
        put(s, LOOP, PARENT_LOOP.replace("        seq=wm_cfg.get('seq'),\n",
                                         "        seq=wm_cfg.get('seq'),\n        # GOV-026 OC-1: object-centric dynamics\n"
                                         "        object_dynamics=wm_cfg.get('object_dynamics'),\n"))
        errors, _ = SL.lint(p, s, SL.DEFAULT_FOREIGN)
        kinds = {e.split(":")[0] for e in errors}
        check({"foreign", "wmkwargs"} <= kinds, f"B errors {errors}")
        errors, _ = SL.lint(p, s, SL.DEFAULT_FOREIGN, allow={LOOP})
        check([e.split(":")[0] for e in errors] == ["wmkwargs"], f"B --allow exempts the foreign check only: {errors}")

        print("[stage-lint] C: revision 18 (a hunk that ran on: duplicate keys, over budget)")
        s = os.path.join(t, "c")
        put(s, CFG, PARENT_CFG.replace("  cross_episode_windows: false\n",
                                       "  replay_seam_margin: null\n  cross_episode_windows: false\n  cross_episode_windows: false\n"))
        errors, _ = SL.lint(p, s, SL.DEFAULT_FOREIGN, {CFG: 1})
        kinds = {e.split(":")[0] for e in errors}
        check({"dupkey", "budget"} <= kinds, f"C errors {errors}")
        check(not SL.dup_keys("a:\n  x: 1\nb:\n  x: 2\n"), "C the same key under different parents is not a duplicate")

        print("[stage-lint] D: revision 20 (an empty staging script)")
        s = os.path.join(t, "d")
        put(s, "stage.sh", "")
        errors, _ = SL.lint(p, s)
        check(any(e.startswith("empty: stage.sh") for e in errors), f"D errors {errors}")

        print("[stage-lint] E: junk files and a syntax error")
        s = os.path.join(t, "e")
        put(s, "tools/__pycache__/x.cpython-313.pyc", "x")
        put(s, "tools/._x.py", "x")
        put(s, "tools/bad.py", "def f(:\n")
        errors, _ = SL.lint(p, s)
        kinds = [e.split(":")[0] for e in errors]
        check(kinds.count("junk") >= 2 and "syntax" in kinds, f"E errors {errors}")

        print("[stage-lint] F: exit codes")
        check(SL.main(["--parent", p, "--ship", os.path.join(t, "a")]) == 0, "F clean ship exits 0")
        check(SL.main(["--parent", p, "--ship", os.path.join(t, "b")]) == 1, "F a bad ship exits 1")

    # ---------------------------------------------------------------- G  GOV-029 PR-2 (added 2026-11-10, NOT RUN when written)
    with tempfile.TemporaryDirectory() as t:
        act = ["gap_20261107_lpd", "obj_20261107_tests", "obj_20261107_dryrun", "mem_20261107_wave"]
        new = ["gap_20261107_lpd", "mem_20261107_wave", "mem_20261107b_tests"]           # revision 14's mistake
        check(SL.dropped_stages(act, new) == ["obj_20261107_tests", "obj_20261107_dryrun"],
              "G the revision-14 case (obj stages dropped) is found")
        check(SL.dropped_stages(act, new + ["obj_20261107_tests", "obj_20261107_dryrun"]) == [],
              "G falsifier: the same driver with the obj stages kept passes")
        check(SL.dropped_stages(act, new, ["obj_20261107_tests", "obj_20261107_dryrun"]) == [],
              "G a drop named superseded passes")
        pa, pn = os.path.join(t, "active.json"), os.path.join(t, "new.txt")
        json.dump({"stages": [{"id": i} for i in act]}, open(pa, "w"))
        open(pn, "w").write("\n".join(new) + "\n# a comment\n")
        check(SL.main(["stages", "--active", pa, "--new", pn]) == 1, "G the CLI refuses the revision-14 case (exit 1)")
        check(SL.main(["stages", "--active", pa, "--new", pn, "--superseded", "obj_20261107_tests",
                       "--superseded", "obj_20261107_dryrun"]) == 0, "G the CLI passes when each drop is named")

    if FAILS:
        print(f"[stage-lint] {len(FAILS)} FAILED")
        sys.exit(1)
    print("[stage-lint] ALL PASS")


if __name__ == "__main__":
    main()
