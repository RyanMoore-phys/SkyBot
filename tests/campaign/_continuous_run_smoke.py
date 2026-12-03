"""Contracts for the continuous run (GOV-027; owner, 2026-11-09: "please pursue option 1, one long continuous run with lots of
checkpoints set up (never rewards to literally check things as they are happening"): tools/continuous_run.py,
tools/continuous_report.py, tools/promote_rule.py and the `cont_*` phase of tools/eval_run.sh.

A fake phase command stands in for tools/eval_run.sh: it builds a brain (weights plus a replay folder) on `source`, refuses a
continuation without one, and writes the log lines the real trainer writes.

    PYTHONPATH=. python tests/campaign/_continuous_run_smoke.py

A. Two days with a probe after each: phases source, cont_d02; probes target probe_d01/_d02; weight snapshots WITHOUT the
   replay; the final snapshot WITH it; each probe copy deleted afterwards and never given the main run's logs.
B. Restart: a second process with the same state runs only what is left.
C. Crash rule: a failed day is retried once as a continuation; a second failure stops the run (exit 3) and says so; a failed
   probe is recorded and the run goes on.
D. The report: per-day rows, probes, and checkpoints that fire on the first day their condition holds (C1 first exit, C7 a probe
   that learns), and stay "not yet" otherwise.
E. The promotion rule: the pair, MEM-1 alone, a claim without its cost, the tail instrument, a missing report (all off, the
   tail only measuring); the overlay has no duplicate key.
F. tools/eval_run.sh: `cont_*` runs as `source` on the same root and refuses without a brain.
"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import continuous_report as CR  # noqa: E402
import continuous_run as RUN  # noqa: E402
import promote_rule as PR  # noqa: E402
import stage_lint as SL  # noqa: E402

FAILS = []

FAKE = r'''
import json, os, sys
phase, rid, seed, overlay, games, minutes = sys.argv[1:7]
exp = os.environ["EVAL_EXP"]
root = os.path.join(exp, "runs", rid); m = os.path.join(root, "devai"); res = os.path.join(root, "results", phase)
calls = os.path.join(exp, "calls.txt")
open(calls, "a").write(f"{phase} {rid}\n")
fail = os.path.join(exp, "fail_" + phase.split("_r")[0])          # a retry (cont_d02_r1) counts against the same day
if os.path.exists(fail):
    n = int(open(fail).read() or 0)
    if n > 0:
        open(fail, "w").write(str(n - 1)); sys.exit(3)
reboot = os.path.join(exp, "reboot_" + phase.split("_r")[0])      # GOV-029 OP-2: the phase dies across a host restart
if os.path.exists(reboot):
    n = int(open(reboot).read() or 0)
    if n > 0:
        open(reboot, "w").write(str(n - 1))
        bf = os.path.join(exp, "boot_id"); open(bf, "a").write("x"); sys.exit(3)
if phase.startswith("cont_") and not os.path.isdir(os.path.join(m, "brain_universal")):
    sys.exit(2)
if phase == "source":
    os.makedirs(os.path.join(m, "brain_universal", "replay_buffer"), exist_ok=True)
    os.makedirs(os.path.join(m, "runlogs"), exist_ok=True)
open(os.path.join(m, "brain_universal", "world_model.pt"), "w").write(phase)
open(os.path.join(m, "brain_universal", "replay_buffer", "stream_0.npz"), "w").write("x" * 1000)
pre = len(os.listdir(os.path.join(m, "runlogs")))
open(os.path.join(exp, f"prelogs_{rid}_{phase}"), "w").write(str(pre))
open(os.path.join(m, "runlogs", "minecraft_skybot_run.log"), "a").write("main log\n")
os.makedirs(res, exist_ok=True)
day = 1 if phase == "source" else int(phase[6:8]) if phase.startswith("cont_d") else 0
probe = rid.startswith("probe")
fr = [0.04, 0.03, 0.01, 0.01, 0.01] if probe else [0.02, 0.02, 0.02 / day, 0.02 / day, 0.02 / day]
lines = [f"  infra/autoscale: HOLD x | fresh={f} train=0.01 act_ms=200.0" for f in fr]
exits = 1 if (not probe and day >= 2) else 0
lines.append("INFO x: doom stream 0: {'map': 'MAP02', 'hits_total': %d, 'damage_total': 50.0, 'deaths': 10, 'exits': %d}" % (5 * max(day, 1), exits))
for i in range(6):
    lines.append("INFO x: doom life: {'stream': 0, 'life': %d, 'life_s': %f, 'new_cells': %d, 'exit_walk_min': %f}" % (i, 40.0 * max(day, 1), 1 if i > 3 else 0, 30.0 - 6 * max(day - 1, 0)))
lines.append("  replay/tail_guard: calls=10 windows=1000 stale_spliced=0 guarded=5 on=1")
open(os.path.join(res, "minecraft_skybot_run.log"), "w").write("\n".join(lines) + "\n")
rec = {"sections": {"curiosity": {"evaluated": 100, "passed_sig": 1}, "ledger_signed": {"episodic": 0.8, "novelty": 0.15 if day >= 2 else 0.02}}}
open(os.path.join(res, "learning.jsonl"), "w").write(json.dumps(rec) + "\n")
json.dump({"phase": phase, "minutes": float(minutes)}, open(os.path.join(root, f"phase_{phase}.json"), "w"))
'''


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def args(stage, fake, days=2, **kw):
    a = ["--stage", stage, "--code", ROOT, "--venv", sys.prefix, "--overlay", "-", "--days", str(days), "--day-minutes", "60",
         "--probe-minutes", "30", "--phase-cmd", f"{sys.executable} {fake}"]
    for k, v in kw.items():
        a += [f"--{k.replace('_', '-')}", str(v)]
    return a


def calls(stage):
    p = os.path.join(stage, "calls.txt")
    return open(p).read().split("\n")[:-1] if os.path.exists(p) else []


def main():
    with tempfile.TemporaryDirectory() as t:
        fake = os.path.join(t, "fake_phase.py")
        open(fake, "w").write(FAKE)

        print("[continuous] A: two days, a probe after each")
        s = os.path.join(t, "a")
        rc = RUN.main(args(s, fake))
        st = json.load(open(os.path.join(s, "continuous_state.json")))
        cl = calls(s)
        check(rc == 0 and st["days_done"] == [1, 2] and cl == ["source main", "target probe_d01", "cont_d02 main", "target probe_d02"],
              f"A rc {rc}, days {st['days_done']}, calls {cl}")
        snap = os.path.join(s, "snapshots")
        check(os.path.exists(os.path.join(snap, "day_01", "world_model.pt")) and not os.path.exists(os.path.join(snap, "day_01", "replay_buffer"))
              and os.path.exists(os.path.join(snap, "final", "replay_buffer", "stream_0.npz")),
              "A weight snapshots carry no replay; the final snapshot carries it")
        check(all(not os.path.exists(os.path.join(s, "runs", f"probe_d0{d}", "devai")) and os.path.exists(os.path.join(s, "runs", f"probe_d0{d}", ".pruned"))
                  for d in (1, 2)), "A each probe copy deleted and marked pruned")
        check(open(os.path.join(s, "prelogs_probe_d01_target")).read() == "0", "A the probe started with none of the main run's logs")
        prog = open(os.path.join(s, "wave", "progress.txt")).read()
        check("START continuous: 4 jobs" in prog and "DONE results=2 missing=0" in prog, "A the wave progress file for the board")

        print("[continuous] B: a restart runs only what is left")
        before = len(calls(s))
        rc = RUN.main(args(s, fake))
        check(rc == 0 and len(calls(s)) == before, f"B nothing re-run after completion ({len(calls(s)) - before} new calls)")
        s3 = os.path.join(t, "b")
        RUN.main(args(s3, fake, days=1))
        rc = RUN.main(args(s3, fake, days=2))
        check(calls(s3) == ["source main", "target probe_d01", "cont_d02 main", "target probe_d02"], f"B extension continues: {calls(s3)}")

        print("[continuous] C: the crash rule")
        s4 = os.path.join(t, "c")
        os.makedirs(s4)
        open(os.path.join(s4, "fail_cont_d02"), "w").write("1")
        rc = RUN.main(args(s4, fake))
        check(rc == 0 and "cont_d02_r1 main" in calls(s4), f"C one failure retried as a continuation: {calls(s4)}")
        s5 = os.path.join(t, "c2")
        os.makedirs(s5)
        open(os.path.join(s5, "fail_cont_d02"), "w").write("2")
        rc = RUN.main(args(s5, fake, days=3))
        st5 = json.load(open(os.path.join(s5, "continuous_state.json")))
        check(rc == 3 and st5["days_done"] == [1] and any("stopping the run" in e for e in st5["events"]), f"C two failures stop: rc {rc}")
        s6 = os.path.join(t, "c3")
        os.makedirs(s6)
        open(os.path.join(s6, "fail_target"), "w").write("1")
        rc = RUN.main(args(s6, fake))
        st6 = json.load(open(os.path.join(s6, "continuous_state.json")))
        check(rc == 0 and st6["probes"]["1"]["rc"] == 3 and st6["days_done"] == [1, 2], "C a failed probe is recorded and the run goes on")

        print("[continuous] D: the report and its checkpoints")
        rep = json.load(open(os.path.join(s, "progression.json")))
        cp = rep["checkpoints"]
        check(cp["C1 first exit"] == 2, f"D C1 first exit on day 2: {cp['C1 first exit']}")
        check(cp["C7 learns new maps (probe error falls >= 2 x within the probe)"] == 1, "D C7 the first probe learned its new map")
        check(cp["C6 the model tracks (newest-experience error <= 0.5 x day 1)"] == 2 and cp["C9 curiosity speaks (learning progress >= 10 % of income)"] == 2,
              f"D C6 and C9 on day 2: {cp}")
        check(cp["C8 learns them faster (probe late error <= 0.5 x the first probe's)"] is None, "D C8 not yet (the probes are equal)")
        check(cp["I1 integrity holds (no crash; splices <= 0.1 %)"] == "yes" and "## Training days" in open(os.path.join(s, "progression.md")).read(),
              "D integrity read; the markdown report written")
        check(CR.main(["--stage", s, "--out", os.path.join(t, "chk"), "--check", "2"]) == 0, "D the dry-run check passes a complete run")
        check(CR.main(["--stage", s6, "--out", os.path.join(t, "chk6"), "--check", "2"]) == 1, "D ... and fails one with a failed probe")
        pf = os.path.join(t, "push.txt")
        open(pf, "w").write("# the CPU node\nnode:/tmp/x\n")
        s7 = os.path.join(t, "push")
        RUN.main(args(s7, fake, days=1) + ["--push-file", pf])
        ev = json.load(open(os.path.join(s7, "continuous_state.json")))["events"]
        check(any("pushed to the CPU node" in e for e in ev), "D the push target is read from an untracked file (best effort)")

        print("[continuous] E: the promotion rule")
        def sc(ml1=False, ml5=False, c1=True, c2=True, sm1=False, sm3=True, sm4=True, tg2=True, tg3=True):
            return ({"P-ML-1": {"claim": ml1}, "P-ML-5": {"claim": ml5},
                     "P-ML-3": {"mem1_nds50": {"met": c1}, "mem1_pair": {"met": c2}}},
                    {"P-SM-1": {"claim": sm1}, "P-SM-3": {"met": sm3}, "P-SM-4": {"met": sm4}, "P-TG-2": {"met": tg2}, "P-TG-3": {"met": tg3}})
        d, _ = PR.decide(*sc(ml5=True))
        check(d == {"pair": True, "mem1": True, "margin": False, "tail": True}, f"E the pair claims: {d}")
        d, _ = PR.decide(*sc(ml1=True, c2=False))
        check(d["mem1"] and not d["pair"], f"E MEM-1 alone: {d}")
        d, _ = PR.decide(*sc(ml1=True, c1=False, sm1=True, sm3=False))
        check(not d["mem1"] and not d["margin"], f"E a claim without its cost stays off: {d}")
        d, _ = PR.decide(None, None)
        check(d == {"mem1": False, "pair": False, "margin": False, "tail": False}, f"E missing reports: all off: {d}")
        ov = PR.overlay(d)
        check("replay_tail_guard: false" in ov and "new_data_share" not in ov and not SL.dup_keys(ov), "E the all-off overlay only measures")
        ov = PR.overlay({"mem1": True, "pair": True, "margin": True, "tail": True})
        check(not SL.dup_keys(ov) and "cross_episode_windows: true" in ov and "replay_seam_margin: 256" in ov, "E the all-on overlay parses")
        out = os.path.join(t, "promo")
        rc = PR.main(["--mem1", os.path.join(t, "nope.json"), "--seam", os.path.join(t, "nope2.json"), "--out", out])
        dec = json.load(open(os.path.join(out, "decision.json")))
        check(rc == 0 and "no report" in dec["why"]["mem1_report"], "E a missing report is said, and nothing turns on")

    print("[continuous] F: tools/eval_run.sh's continuation phase")
    sh = open(os.path.join(ROOT, "tools", "eval_run.sh")).read()
    i_def, i_use = sh.index("RUNPHASE=$PHASE"), sh.index("SKYBOT_EVAL_PHASE=$RUNPHASE")
    check(i_def < i_use and 'cont_*) RUNPHASE=source' in sh and 'without a trained root' in sh, "F cont_* runs as source and needs a brain")
    check(subprocess.call(["bash", "-n", os.path.join(ROOT, "tools", "eval_run.sh")]) == 0, "F the script parses")

    print("[continuous] R: GOV-029 OP-2 retry rule v2 (added 2026-11-10, NOT RUN when written)")
    with tempfile.TemporaryDirectory() as t:
        fake = os.path.join(t, "fake_phase.py")
        open(fake, "w").write(FAKE)

        def stage(name, **files):
            d = os.path.join(t, name)
            os.makedirs(d)
            open(os.path.join(d, "boot_id"), "w").write("boot-a")
            for k, v in files.items():
                open(os.path.join(d, k), "w").write(v)
            return d

        def v2(d, days=3, **kw):
            return RUN.main(args(d, fake, days=days, retry_rule="v2", boot_id_file=os.path.join(d, "boot_id"), **kw))

        s1 = stage("r1", reboot_cont_d02="2")
        rc = v2(s1)
        st = json.load(open(os.path.join(s1, "continuous_state.json")))
        check(rc == 0 and st["days_done"] == [1, 2, 3] and len(st["restarts"]) == 2 and not st["crashes"].get("2"),
              f"R1 two host restarts on one day are not counted; the run completes: rc {rc}, restarts {len(st.get('restarts', []))}")
        cl = calls(s1)
        check(len(set(c for c in cl if c.endswith(" main"))) == len([c for c in cl if c.endswith(" main")]),
              f"R2 every relaunch has its own phase name: {cl}")
        s2 = stage("r2", reboot_cont_d02="2")
        rc = RUN.main(args(s2, fake, days=3))
        check(rc == 3, f"R3 falsifier: rule v1 stops on the same two restarts (rc {rc})")
        s3 = stage("r3", fail_cont_d02="2")
        rc = v2(s3)
        st3 = json.load(open(os.path.join(s3, "continuous_state.json")))
        check(rc == 3 and st3["days_done"] == [1] and st3["crashes"]["2"] == 2 and os.path.exists(os.path.join(s3, "ALERT"))
              and "ALERT" in open(os.path.join(s3, "wave", "progress.txt")).read(),
              f"R4 two code crashes on one day stop, with an ALERT file and progress line: rc {rc}")
        s4 = stage("r4", fail_cont_d02="1")
        rc = v2(s4)
        check(rc == 0 and "cont_d02_r1 main" in calls(s4), f"R5 one code crash is retried as a continuation: {calls(s4)}")
        s5 = stage("r5")
        json.dump({"started": "x", "days_done": [], "probes": {}, "attempts": {"1": 1}, "events": [],
                   "current": {"day": 1, "name": "source", "boot": "boot-old", "start": "x"}},
                  open(os.path.join(s5, "continuous_state.json"), "w"))
        rc = v2(s5, days=1)
        st5 = json.load(open(os.path.join(s5, "continuous_state.json")))
        check(rc == 0 and len(st5["restarts"]) == 1 and not st5["crashes"] and "current" not in st5,
              "R6 an attempt left open by a restart (written BEFORE the phase) is found at start-up and not counted")
        s6 = stage("r6")
        json.dump({"started": "x", "days_done": [], "probes": {}, "attempts": {"1": 1}, "events": [],
                   "current": {"day": 1, "name": "source", "boot": "boot-a", "start": "x"}},
                  open(os.path.join(s6, "continuous_state.json"), "w"))
        v2(s6, days=1)
        st6 = json.load(open(os.path.join(s6, "continuous_state.json")))
        check(st6["crashes"].get("1") == 1, "R7 an open attempt on the SAME boot counts as a crash (a restart never excuses a crash)")
        s7 = stage("r7", reboot_cont_d02="5")
        rc = v2(s7, retry_budget=3)
        check(rc == 3 and os.path.exists(os.path.join(s7, "ALERT")), f"R8 the per-run budget bounds endless restarts: rc {rc}")

    if FAILS:
        print(f"[continuous] {len(FAILS)} FAILED")
        sys.exit(1)
    print("[continuous] ALL PASS")


if __name__ == "__main__":
    main()
