"""Contracts for tools/stage_lint.py (owner, 2026-11-09: "Is there any skills we can add to the repo to reduce the output of bad
changes?"; ASS-013 section 32). Each contract replays a real defect of 2026-11-08 against a synthetic parent tree.

    PYTHONPATH=. python tests/campaign/_stage_lint_smoke.py

A. A clean ship (one hunk, under budget, parsable, no junk) passes and reports -removed +added per file.
B. Revision 17: the loop shipped with two unstaged GOV-026 lines -> `foreign`, and `wmkwargs` (rssm.py does not take the keyword).
C. Revision 18: a config hunk that ran on into the next block duplicated keys -> `dupkey` and `budget`.
D. Revision 20: an empty staging script -> `empty`.
E. __pycache__ and ._* files in the ship folder -> `junk`; a .py that does not parse -> `syntax`.
F. The command line exits 1 on any error and 0 on a clean ship.
G. GOV-029 PR-2: a driver that drops a stage of the active one.

Added 2026-11-30 (ASS-039 R-3; each with a falsifier that must PASS the corrected form):
H. quota: MEM-1's `int(batch * share)` is refused; the stochastic-rounding fix and `# lint: quota-ok` pass.
I. pruned: a check that opens `stage.log` with no .gz handling is refused; the same check reading the .gz copy passes.
   `math.log(` is not a log file (false positive fixed 2026-11-30); a real `.log` read beside it is still refused.
J. keys: also, `out["k"] = v` is a write, not a read (false positive fixed 2026-11-30); `x["k"] == v` is still a read.
J. keys: revision 33b's check reading `pain_paid` (never returned) is refused; reading `pain_sum` (returned) passes.
K. nochange: a NEW report without tools/measure_guard.py is refused; with it, and an edited old report, pass.
L. aa: revision 35's twin on its control's seeds is refused (lib and CLI); seed + 1000 passes. measure_guard flags an unmoved leg.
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

    # ---------------------------------------------------------------- H..L  ASS-039 R-3 (added 2026-11-30)
    with tempfile.TemporaryDirectory() as t:
        p = parent_tree(t)
        put(p, "developmental_ai/core/life_value.py",
            "def summary(self):\n    return {'pain_sum': self.p, 'deaths': self.d}\n")
        put(p, "tools/old_report.py", "print('old')\n")
        kinds = lambda errs: [e.split(":")[0] for e in errs]

        print("[stage-lint] H: quota (MEM-1 live: int(1 * 0.5) = 0)")
        s = os.path.join(t, "h")
        put(s, "developmental_ai/world_model/replay_buffer.py", "def q(batch, share):\n    return int(batch * share)\n")
        check("quota" in kinds(SL.lint(p, s)[0]), "H int(batch * share) is refused")
        s = os.path.join(t, "h2")
        put(s, "developmental_ai/world_model/replay_buffer.py",
            "def q(batch, share, rng):\n    x = batch * share\n    return int(x) + (rng.random() < x - int(x))\n"
            "def r(n, frac):\n    return int(n * frac)  # lint: quota-ok (n >= 1000 always)\n")
        check("quota" not in kinds(SL.lint(p, s)[0]), "H falsifier: stochastic rounding and a marked line pass")
        s = os.path.join(t, "h3")
        put(s, "tests/x/_q_smoke.py", "n = int(batch * share)\n")
        check("quota" not in kinds(SL.lint(p, s)[0]), "H a test file is not linted for quotas")

        print("[stage-lint] I: pruned (a check that reads stage.log only)")
        s = os.path.join(t, "i")
        put(s, "tools/x_check.py", "def read(d):\n    return open(d + '/stage.log').read()\n")
        check("pruned" in kinds(SL.lint(p, s)[0]), "I a plain log read is refused")
        s = os.path.join(t, "i2")
        put(s, "tools/x_check.py", "import gzip\ndef read(d):\n    return gzip.open(d + '/stage.log.gz', 'rt').read()\n")
        check("pruned" not in kinds(SL.lint(p, s)[0]), "I falsifier: reading the .gz copy passes")
        s = os.path.join(t, "i3")
        put(s, "tools/x_check.py", "import math\ndef lr(a, b):\n    return math.log(a / b)\n")
        check("pruned" not in kinds(SL.lint(p, s)[0]), "I a logarithm (math.log) is not a log read (2026-11-30 false positive)")
        s = os.path.join(t, "i4")
        put(s, "tools/x_check.py", "import math\ndef read(d):\n    return math.log(2), open(d + '/run.log').read()\n")
        check("pruned" in kinds(SL.lint(p, s)[0]), "I falsifier: a real .log read beside math.log is still refused")

        print("[stage-lint] J: keys (revision 33b: pain_paid never returned)")
        s = os.path.join(t, "j")
        put(s, "tools/lf_dryrun_check.py", "def ok(summ):\n    return summ.get('pain_paid', 0) > 0\n")
        errs = SL.lint(p, s)[0]
        check(any(e.startswith("keys:") and "pain_paid" in e for e in errs), f"J pain_paid is refused: {errs}")
        s = os.path.join(t, "j2")
        put(s, "tools/lf_dryrun_check.py", "def ok(summ):\n    return summ.get('pain_sum', 0) > 0\n")
        check("keys" not in kinds(SL.lint(p, s)[0]), "J falsifier: pain_sum (the producer returns it) passes")
        s = os.path.join(t, "j3")
        put(s, "tools/lf_dryrun_check.py", "def rep(summ):\n    out = {}\n    out['my_own_key'] = 1\n    return out\n")
        check("keys" not in kinds(SL.lint(p, s)[0]), "J a key the check WRITES (out[k] = v) is not a read (2026-11-30)")
        s = os.path.join(t, "j4")
        put(s, "tools/lf_dryrun_check.py", "def ok(summ):\n    return summ['pain_paid'] == 1\n")
        check(any(e.startswith("keys:") and "pain_paid" in e for e in SL.lint(p, s)[0]), "J falsifier: x[k] == v is still a read")
        bare = os.path.join(t, "bare")
        put(bare, "tools/old_report.py", "print('old')\n")
        errs, rep = SL.lint(bare, os.path.join(t, "j"))
        check("keys" not in kinds(errs) and any("keys not checked" in r for r in rep),
              "J a partial parent reports the check as skipped, not passed")

        print("[stage-lint] K: nochange (a new report must guard against an unmoved measure)")
        s = os.path.join(t, "k")
        put(s, "tools/new_report.py", "print('report')\n")
        check("nochange" in kinds(SL.lint(p, s)[0]), "K a new report without the guard is refused")
        s = os.path.join(t, "k2")
        put(s, "tools/new_report.py", "from measure_guard import unchanged_legs\nprint(unchanged_legs([], 'a', 'b'))\n")
        put(s, "tools/old_report.py", "print('old, edited')\n")
        check("nochange" not in kinds(SL.lint(p, s)[0]), "K falsifier: with the guard, and an edited old report, pass")

        print("[stage-lint] L: aa (revision 35: twin on the control's seeds)")
        check(SL.aa_seed_overlap({"emo": [1, 2, 3], "emo_aa": [1, 2, 3]}) != [], "L twin on the control's seeds is refused")
        check(SL.aa_seed_overlap({"emo": [1, 2, 3], "emo_aa": [1001, 1002, 1003]}) == [], "L falsifier: seed + 1000 passes")
        check(SL.aa_seed_overlap({"x_aa": [1]}) != [], "L a twin with no control is refused")
        pa = os.path.join(t, "arms.json")
        json.dump({"base": [1, 2], "aa_base": [2, 3]}, open(pa, "w"))
        check(SL.main(["aa", "--arms", pa]) == 1, "L the CLI exits 1 on an overlap")
        json.dump({"base": [1, 2], "aa_base": [1001, 1002]}, open(pa, "w"))
        check(SL.main(["aa", "--arms", pa]) == 0, "L the CLI exits 0 when seeds differ")
        import measure_guard as MG
        legs = [{"id": "cart", "b": 0.10, "a": 0.10}, {"id": "lake", "b": 0.06, "a": 0.01}, {"id": "taxi", "b": 0.2}]
        check(MG.unchanged_legs(legs, "b", "a") == ["cart", "taxi"], "L measure_guard flags the unmoved and the missing leg")
        try:
            MG.assert_moved("fresh", 0.5, 0.5)
            check(False, "L assert_moved raises on no change")
        except MG.MeasureDidNotMove:
            check(True, "L assert_moved raises on no change")

    if FAILS:
        print(f"[stage-lint] {len(FAILS)} FAILED")
        sys.exit(1)
    print("[stage-lint] ALL PASS")


if __name__ == "__main__":
    main()
