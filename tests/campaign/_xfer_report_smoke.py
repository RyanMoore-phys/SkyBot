"""Contracts for tools/xfer_report.py and rule v2 of tools/promote_rule.py (GOV-028; owner, 2026-11-09: "I am testing whether or
not MEM-1 helps the learning transition from simple env to a more complicated one", "find a way to fix the replay skipping",
"Turn both MEM-1 changes on for the 7 day run"). Synthetic run logs with known answers; nothing real is read.

    PYTHONPATH=. python tests/campaign/_xfer_report_smoke.py

A. ALIGNED BY SEGMENT (the MEM-1 live audit's finding): an arm whose target phase ran 17 segments and one that ran 18 are read at
   the SAME indices (early = own readings 1-4, late = 6-8); a run with 7 is not scored.
A2. R-1 (revision 23b): the previous phase's log, rotated into the target folder, is never read; a relaunch inside the phase is.
B. A planted early effect (the MEM arm 35 % lower on readings 1-4 in every seed, equal afterwards) is a claim on P-XF-1 and not
   on P-XF-2; with no planted effect neither claims, and the A/A twin scored as an arm is reported.
C. The replay fix's instrument: newer windows trained, the guard on and refusing, spliced share <= 1e-4. Falsifiers: a share of
   2e-4, a guard that is off, no newer windows: each fails.
D. The brain moved whole only when the loader's RESUMED line names the world model, replay, full policy, curiosity and dream actor.
E. `check`: a dry run passes only with every switch's effect; MEM-1 drawing nothing holds it; the source phase must have played
   the three scenarios (its run_config); `--decision` derives the needs from a promote_rule decision.
F. The seam2 kind: the fix's spliced share must be at most 1 % of the control's in the same seed.
G. promote_rule v2: the pair is on whatever the reports say; the fix needs its instrument, cost and safety; without a report the
   fix is off and the guard only measures.
"""
import gzip
import json
import math
import os
import random
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import xfer_report as X  # noqa: E402
import promote_rule as PR  # noqa: E402

FAILS = []
FULL = "['world_model', 'glue_layer', 'knowledge_graph', 'replay_buffer', 'familiarity', 'policy_full', 'curiosity_full', 'dream_actor_full']"


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def write_phase(d, fresh, *, nds=None, xep=None, seam=None, tail=None, resumed=FULL, games=None, gz=True, full_line=True,
                extra=()):
    os.makedirs(d, exist_ok=True)
    L = []
    if resumed is not None:
        if "policy_full" in resumed and full_line:
            L.append("00:00:01 INFO developmental_ai.core.developmental_loop: resume: policy FULL restored (reward fingerprint x unchanged)")
        L.append(f"00:00:01 INFO developmental_ai.core.developmental_loop: RESUMED {resumed} from ./brain_universal/logs/checkpoints")
    for f in fresh:
        L.append(f"  infra/autoscale: HOLD (tiny x 8): x | fresh={f:.6f} train=0.005 gap=1.0 z=20 rr=18 vram=0.4 act_ms=216.0")
    if nds:
        L.append("  replay/new_data_share: calls=%d asked=%d drawn=%d pool=%d drawn_over_asked=1.000" % nds)
    if xep:
        L.append("  replay/cross_episode: calls=%d windows=%d crossing=%d starts=%d" % xep)
    if seam:
        L.append("  replay/seam_margin: calls=%d windows=%d newer_than_default=%d" % seam)
    if tail:
        L.append("  replay/tail_guard: calls=%d windows=%d stale_spliced=%d guarded=%d on=%d" % tail)
    L += list(extra)
    body = "\n".join(L) + "\n"
    if gz:
        with gzip.open(os.path.join(d, "minecraft_skybot_run.log.gz"), "wt") as f:
            f.write(body)
    else:
        open(os.path.join(d, "minecraft_skybot_run.log"), "w").write(body)
    if games is not None:
        open(os.path.join(d, "run_config.yaml"), "w").write("universal:\n  games: [" + ", ".join(games) + "]\n")


GOOD_SEAM = (100, 10000, 4000)
GOOD_TAIL = (100, 10000, 0, 500, 1)
GOOD_NDS = (1000, 500, 500, 99999)
GOOD_XEP = (1000, 1000, 120, 130)


def build(root, arms, seeds=(1, 2, 3, 4, 5), n=9, effect_early=0.0, effect_late=0.0, short=None):
    rng = random.Random(3)
    for s in seeds:
        level = 0.007 * (1 + 0.1 * rng.gauss(0, 1))
        for arm in arms:
            noise = 1 + 0.03 * rng.gauss(0, 1)
            k = n if not short or short.get((arm, s)) is None else short[(arm, s)]
            curve = []
            for i in range(k):
                f = level * noise * (1.6 - 0.6 * i / 9)
                if arm.endswith("_mem") and i < 4:
                    f *= (1 - effect_early)
                if arm.endswith("_mem") and i >= 5:
                    f *= (1 - effect_late)
                curve.append(f)
            base = os.path.join(root, "runs", f"{arm}_s{s}", "results")
            mem = arm.endswith("_mem")
            write_phase(os.path.join(base, "target"), curve, nds=GOOD_NDS if mem else None, xep=GOOD_XEP if mem else None,
                        seam=GOOD_SEAM, tail=GOOD_TAIL)
            write_phase(os.path.join(base, "source"), [0.02 * (1 - 0.04 * i) for i in range(9)], resumed=None,
                        games=list(X.SCENARIOS), seam=GOOD_SEAM, tail=GOOD_TAIL, nds=GOOD_NDS if mem else None,
                        xep=GOOD_XEP if mem else None)


def main():
    arms = ("xfer_base", "xfer_base_aa", "xfer_mem")
    print("[xfer-report] A: readings aligned by segment index")
    with tempfile.TemporaryDirectory() as td:
        build(td, arms, short={("xfer_mem", 1): 8, ("xfer_mem", 2): 7})
        data = X.load(td)
        r17 = data["xfer_mem"][1]
        check(len(r17["fresh"]) == 8 and abs(r17["late"] - sum(r17["fresh"][5:8]) / 3) < 1e-12,
              "A an 8-reading run is read at readings 6-8")
        r18 = data["xfer_base"][1]
        check(abs(r18["late"] - sum(r18["fresh"][5:8]) / 3) < 1e-12, "A a 9-reading run is read at the SAME 6-8 (not its last 3)")
        g = math.exp(sum(math.log(x) for x in r18["fresh"][:4]) / 4)
        check(abs(r18["early"] - g) < 1e-12, "A early = geometric mean of readings 1-4")
        check(2 not in data["xfer_mem"], "A a 7-reading run is incomplete and not scored")

    print("[xfer-report] A2: R-1, the previous phase's rotated log in the target folder is never read")
    with tempfile.TemporaryDirectory() as td:
        run = os.path.join(td, "runs", "xfer_mem_s1")
        tgt = os.path.join(run, "results", "target")
        os.makedirs(tgt)
        json.dump({"phase": "target", "start_hms": "23:52:10", "minutes": 30.0}, open(os.path.join(run, "phase_target.json"), "w"))

        def logf(path, t0, fresh):
            with gzip.open(path, "wt") as f:
                f.write(f"{t0} INFO x: launch\n")
                for v in fresh:
                    f.write(f"  infra/autoscale: HOLD | fresh={v:.6f} act_ms=210.0\n")
        logf(os.path.join(tgt, "minecraft_skybot_run.log.1.gz"), "23:18:56", [0.05] * 9)       # the SOURCE phase, rotated
        logf(os.path.join(tgt, "minecraft_skybot_run.log.gz"), "23:52:15", [0.007] * 9)        # the target's own (crosses midnight)
        r = X.read_phase(tgt)
        check(r["fresh"] == [0.007] * 9, f"A2 only the own 9 readings are read ({len(r['fresh'])}, first {r['fresh'][:1]})")
        old = __import__("mem1_live_report").read_phase(tgt)
        check(len(old["fresh"]) == 18, f"A2 falsifier: the old reader takes both logs ({len(old['fresh'])} readings)")
        logf(os.path.join(tgt, "minecraft_skybot_run.log.gz"), "00:10:02", [0.007] * 5)        # a relaunch after midnight
        logf(os.path.join(tgt, "minecraft_skybot_run.log.2.gz"), "23:18:56", [0.05] * 9)
        logf(os.path.join(tgt, "minecraft_skybot_run.log.1.gz"), "23:52:15", [0.007] * 4)
        r = X.read_phase(tgt)
        check(len(r["fresh"]) == 9 and max(r["fresh"]) < 0.01, f"A2 a mid-phase relaunch: both own files, not the source ({len(r['fresh'])})")

    print("[xfer-report] B: a planted early effect is found; no effect is not")
    with tempfile.TemporaryDirectory() as td:
        build(td, arms, effect_early=0.35)
        sc = X.score_xfer(X.load(td))
        check(sc["P-XF-1"]["claim"] and not sc["P-XF-2"]["claim"], f"B planted 35 % early: P-XF-1 {sc['P-XF-1']['claim']} "
              f"(beyond {sc['P-XF-1'].get('beyond')}), P-XF-2 {sc['P-XF-2']['claim']}")
        check(sc["P-XF-8"]["met"], "B the written expectation (early claim, no late claim) scores as met")
        check(sc["P-XF-3"]["met"] and sc["P-XF-4"]["met"] and sc["P-XF-5"]["met"] and sc["P-XF-6"]["met"] and sc["source_games_ok"],
              "B instruments, the fix, the whole-brain move, cost and the scenario provenance all pass on good logs")
        check(sc["P-XF-7"]["met"], "B the simple world was learned (source error falls)")
        check(set(sc["P-XF-1"]["aa_as_arm"]) == {1, 2, 3, 4, 5}, "B the A/A twin scored as an arm is reported")
    with tempfile.TemporaryDirectory() as td:
        build(td, arms)
        sc = X.score_xfer(X.load(td))
        check(not sc["P-XF-1"]["claim"] and not sc["P-XF-2"]["claim"], "B no planted effect: no claim on either")

    print("[xfer-report] C: the replay fix's instrument")
    ok = {"seam": {"newer_than_default": 5}, "tail": {"on": 1, "guarded": 9, "stale_spliced": 1, "windows": 20000}}
    check(X.fix_ok(ok), "C good: share 5e-5, guard on and refusing, newer windows trained")
    check(not X.fix_ok(dict(ok, tail=dict(ok["tail"], stale_spliced=4))), "C a share of 2e-4 fails")
    check(X.fix_ok(dict(ok, tail=dict(ok["tail"], stale_spliced=1, windows=5000))), "C one stray splice in a short run passes")
    check(not X.fix_ok(dict(ok, tail=dict(ok["tail"], stale_spliced=2, windows=5000))), "C two in 5,000 windows fail")
    check(not X.fix_ok(dict(ok, tail=dict(ok["tail"], on=0))), "C a guard that is off fails")
    check(not X.fix_ok(dict(ok, seam={"newer_than_default": 0})), "C no newer windows fails")

    print("[xfer-report] D: the brain moved whole")
    with tempfile.TemporaryDirectory() as td:
        build(td, arms)
        write_phase(os.path.join(td, "runs", "xfer_mem_s3", "results", "target"), [0.007] * 9, nds=GOOD_NDS, xep=GOOD_XEP,
                    seam=GOOD_SEAM, tail=GOOD_TAIL, resumed="['world_model', 'replay_buffer']")
        sc = X.score_xfer(X.load(td))
        check(not sc["P-XF-5"]["met"] and sc["P-XF-5"]["per_run"]["xfer_mem"][3]["policy_full"] is False,
              "D a run that restored no policy fails the whole-brain move")
        write_phase(os.path.join(td, "runs", "xfer_mem_s3", "results", "target"), [0.007] * 9, nds=GOOD_NDS, xep=GOOD_XEP,
                    seam=GOOD_SEAM, tail=GOOD_TAIL, full_line=False)
        sc = X.score_xfer(X.load(td))
        check(not sc["P-XF-5"]["met"] and sc["P-XF-5"]["per_run"]["xfer_mem"][3]["policy_full"] is False,
              "D R-4: RESUMED lists policy_full but no 'policy FULL restored' line (a features-only fallback) fails")

    print("[xfer-report] E: check")
    with tempfile.TemporaryDirectory() as td:
        build(td, ("xfer_mem",), seeds=(1,), n=6)
        g = os.path.join(td, "runs", "xfer_mem_s*", "results", "*")
        check(X.check(g, ["readings", "nds", "xep", "fix", "scenarios", "moved"]) == 0, "E a good dry run passes")
        write_phase(os.path.join(td, "runs", "xfer_mem_s1", "results", "target"), [0.007] * 6, nds=(10, 5, 0, 9), xep=GOOD_XEP,
                    seam=GOOD_SEAM, tail=GOOD_TAIL)
        check(X.check(g, ["readings", "nds", "xep", "fix", "scenarios", "moved"]) == 1, "E MEM-1 drawing nothing holds it")
        write_phase(os.path.join(td, "runs", "xfer_mem_s1", "results", "target"), [0.007] * 6, nds=GOOD_NDS, xep=GOOD_XEP,
                    seam=GOOD_SEAM, tail=GOOD_TAIL)
        write_phase(os.path.join(td, "runs", "xfer_mem_s1", "results", "source"), [0.02] * 6, resumed=None, games=["doom"],
                    seam=GOOD_SEAM, tail=GOOD_TAIL, nds=GOOD_NDS, xep=GOOD_XEP)
        check(X.check(g, ["readings", "nds", "xep", "fix", "scenarios", "moved"]) == 1, "E a source phase that played Doom holds it")
        dec = os.path.join(td, "decision.json")
        json.dump({"switches": {"mem1": True, "pair": True, "fix": True, "tail": True}}, open(dec, "w"))
        check(X.needs_from_decision(dec) == ["readings", "nds", "xep", "fix"], "E --decision: needs follow the switches turned on")
        json.dump({"switches": {"mem1": True, "pair": True, "fix": False, "tail": False}}, open(dec, "w"))
        check(X.needs_from_decision(dec) == ["readings", "nds", "xep", "tailseen"], "E --decision: the fix off -> the guard measures")

    print("[xfer-report] F: seam2, the fix against the control's splice share")
    with tempfile.TemporaryDirectory() as td:
        for s in (1, 2, 3, 4, 5):
            for arm, tail in (("seam_base", (100, 10000, 80, 0, 0)), ("seam_base_aa", (100, 10000, 75, 0, 0)),
                              ("seam_fix", (100, 10000, 0, 400, 1)), ("seam_tail", (100, 10000, 0, 400, 1))):
                write_phase(os.path.join(td, "runs", f"{arm}_s{s}", "results", "target"), [0.007] * 9,
                            seam=GOOD_SEAM if arm == "seam_fix" else None, tail=tail)
        sc = X.score_seam2(X.load(td))
        check(sc["P-SF-2"]["met"] and sc["P-SF-3"]["met"] and sc["P-SF-4"]["met"] and sc["P-TG-2"]["met"],
              "F the fix's and the guard's instruments pass against a control that splices 0.8 %")
        write_phase(os.path.join(td, "runs", "seam_fix_s1", "results", "target"), [0.007] * 9, seam=GOOD_SEAM,
                    tail=(100, 10000, 1, 400, 1))
        write_phase(os.path.join(td, "runs", "seam_fix_s2", "results", "target"), [0.007] * 9, seam=GOOD_SEAM,
                    tail=(100, 10000, 1, 400, 1))
        sc = X.score_seam2(X.load(td))
        check(not sc["P-SF-2"]["met"], "F a fix splicing 1 % of the control's share in 2 of 5 seeds fails its instrument")

    print("[xfer-report] G: promote_rule v2")
    d, _ = PR.decide_v2({"P-SF-2": {"met": False}, "P-SF-3": {"met": False}, "P-SF-4": {"met": False}})
    check(d["mem1"] and d["pair"] and not d["fix"] and not d["tail"], f"G the pair is on whatever the reports say: {d}")
    d, _ = PR.decide_v2({"P-SF-2": {"met": True}, "P-SF-3": {"met": True}, "P-SF-4": {"met": True}})
    ov = PR.overlay(d)
    check(d["fix"] and "replay_seam_margin: 256" in ov and "replay_tail_guard: true" in ov and "cross_episode_windows: true" in ov
          and "fraction: 0.5" in ov, "G the fix on: margin 256, guard on, MEM-1 and MEM-1b in the overlay")
    d, _ = PR.decide_v2({"P-SF-2": {"met": False}, "P-SF-3": {"met": True}, "P-SF-4": {"met": True}, "P-TG-2": {"met": True},
                         "P-TG-3": {"met": True}})
    ov = PR.overlay(d)
    check(not d["fix"] and d["tail"] and "replay_seam_margin" not in ov and "replay_tail_guard: true" in ov,
          "G the fix's instrument failing leaves the default margin and the guard by its own rule")
    d, _ = PR.decide_v2(None)
    check(d["pair"] and not d["fix"] and "replay_tail_guard: false" in PR.overlay(d), "G no report: the pair on, the fix off, measuring")
    d1, _ = PR.decide({"P-ML-5": {"claim": False}, "P-ML-1": {"claim": False}, "P-ML-3": {}}, None)
    check(not d1["mem1"] and "fix" not in d1, "G rule v1 is unchanged (no claim -> MEM-1 off)")

    # ---------------------------------------------------------------- H  GOV-029 IP-1 / IP-2 / PR-3 (added 2026-11-10, NOT RUN)
    def both(v, roll=None):
        return f"  infra/fresh_both: reset={v:.6f} roll={(roll if roll is not None else v):.6f} z_reset=1.0 z_roll=1.2 starts=1 windows=8"
    with tempfile.TemporaryDirectory() as td:
        build(td, X.XFER_ARMS)                                   # old logs: no both-ways line, no reserve counter
        old = X.load(td)
        early_before = {a: {s: r["early"] for s, r in rs.items()} for a, rs in old.items()}
        X.apply_primary(old, "reset")
        ins = X.instrument(old, "reset")
        check(all(r["primary_used"] == "single" for rs in old.values() for r in rs.values())
              and {a: {s: r["early"] for s, r in rs.items()} for a, rs in old.items()} == early_before,
              "H1 an old log asked for the reset reading falls back to the single one, unchanged, and is flagged")
        check(ins["confounded_a01"] and ins["cross_episode_arms"] == ["xfer_mem"] and not ins["reserve_counter_seen"],
              "H2 arms differing in cross-episode with only the single reading are marked confounded (A-01)")
    with tempfile.TemporaryDirectory() as td:
        ph = os.path.join(td, "runs", "xfer_mem_s1", "results", "target")
        vals = [0.01 * (1 - 0.05 * i) for i in range(9)]
        lines = [both(v, roll=0.8 * v) for v in vals] + ["  infra/fresh_both: unavailable",
                 "  replay/heldout_reserve: calls=10 windows=80 fresh_overlap=3 in_reserve=5 refused=7 rows=-1 on=0"]
        write_phase(ph, [0.8 * v for v in vals], nds=GOOD_NDS, xep=GOOD_XEP, seam=GOOD_SEAM, tail=GOOD_TAIL, extra=lines)
        r = X.read_phase(ph)
        check(len(r["fresh_reset"]) == 9 and len(r["fresh_roll"]) == 9 and r["held"]["in_reserve"] == 5,
              "H3 both-ways readings and the reserve counter are read; an 'unavailable' line adds nothing")
        d = X.apply_primary({"xfer_mem": {1: dict(r, early=None, late=None)}}, "reset")
        rr = d["xfer_mem"][1]
        check(rr["primary_used"] == "reset" and abs(rr["late"] - sum(vals[5:8]) / 3) < 1e-9,
              "H4 the reset primary is scored from its own series")
        check(abs(rr["late"] - X.window(r["fresh"], X.LATE)) > 1e-6,
              "H5 falsifier: the single reading differs from the reset one on the same run (the confound is visible)")
        check(not X.instrument(d, "reset")["confounded_a01"], "H6 with the reset primary present the run is not marked confounded")
        got, _ = X._phase_needs(ph, ["both", "leak", "reserve"])
        check(got["both"] and got["leak"] and not got["reserve"],
              "H7 PR-3: both readings and the leak counter pass; reserve off with leaks FAILS the reserve check")
        ph2 = os.path.join(td, "runs", "xfer_base_s1", "results", "target")
        write_phase(ph2, vals, seam=GOOD_SEAM, tail=GOOD_TAIL,
                    extra=["  replay/heldout_reserve: calls=10 windows=80000 fresh_overlap=0 in_reserve=1 refused=900 rows=64 on=1"])
        got2, _ = X._phase_needs(ph2, ["both", "leak", "reserve"])
        check(not got2["both"] and got2["leak"] and got2["reserve"],
              "H8 PR-3: a missing both-ways reading FAILS the check; reserve on with one stray window passes")
        try:
            X._phase_needs(ph2, ["no_such_need"])
            check(False, "H9 an unknown need name raises")
        except KeyError:
            check(True, "H9 an unknown need name raises")
    check(X.needs_from_decision.__doc__ is not None and "both" in X.NEEDS and "reserve" in X.NEEDS,
          "H10 the new needs are registered")

    if FAILS:
        print(f"[xfer-report] {len(FAILS)} FAILED")
        sys.exit(1)
    print("[xfer-report] ALL PASS")


if __name__ == "__main__":
    main()
