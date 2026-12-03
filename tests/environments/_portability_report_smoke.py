"""Portability report contracts (tools/portability_report.py; ASS-029 Result 4, ASS-030 Result 1).

The first report on `main` (2026-11-05, port_20261104_report) printed the harness's mean retention,
(start - end) / (start - learned) averaged over games. Read on the real results it was unusable:
  - dynamics retention 5.88 for acrobot on a gain of 0.21, and -83.9 for cliffwalking on a gain of 0.30: a game that barely
    improved sets a seed's whole mean;
  - `retention_by_game` included each tour's LAST game, whose end is its learned value, so mountaincar read exactly 1.0 in
    every forgetting arm;
  - nothing showed that short-episode games trained 12 to 32 x more than the others (the episodic body ran one
    world-model block per episode: frozenlake 133,120 frames per leg against acrobot's 4,096).

Contracts:
  A. Retention is scored only for a game whose own leg improved it by >= MIN_GAIN of its start; the tiny-gain game that
     made the old mean explode is left out, and the count of scored games says so.
  B. The last game of a tour is never scored, by retention or by end / learned.
  C. end / learned is computed per game from the same numbers (2.0 = twice as bad as right after its own leg).
  D. The training budget table shows frames per leg by game and their max / min spread.
  E. The full report runs on a tiny synthetic wave and writes the robust table for the forgetting arms.
  F. Untrained legs (ASS-029 Result 5: every `_v2` leg read 1.1385 -> 1.1385): a leg whose held-out error did not move at
     all is counted, and the arm is marked INVALID in the data and the markdown; a leg that moved is not.
  H. Plasticity by position (GOV-024 item 5): readings recorded after each leg are summarised per tour position with the
     leg's own gain; legs without readings (every result before 2026-11-06) are skipped, and the markdown shows the table.
  I. Review fixes (2026-11-06): an untrained leg is left out of the own-gain median (it would read as "no gain", i.e. as
     a loss of plasticity), and a shrink_perturb arm whose remedy never fired in any leg is INVALID.
  J. Memory (2026-11-06, the OOM investigation): a wave job's progress line carries its peak RSS before the seconds (the
     board's forecast still parses it); admission waits while memory is short and another job runs, and never waits when
     no other job runs (the escape) or where /proc/meminfo is absent.
  K. The GOV-024 pk wave (D4, owner 2026-11-07): 24 jobs = {off, l2_init, shrink_perturb, memory} x {fwd, rev} x seeds 1-3, the
     fwd order ends on FrozenLake, every shrink_perturb arm fires within a leg (every < 100 world-model steps; a leg trains
     about 120), the memory arm keeps every frame with no remedy, and `--plasticity DIR` reports the arms under their own heading with each position's end error.
  G. The harness side of the same fix (tools/brain_portability.py): `trained()` is false for an unchanged error; `settle_wm()`
     waits while the background trainer still holds a queued or running block and returns once it is done, at once without
     a trainer, and False (measuring anyway) on a stuck one; the waves pin the cadence and the synchronous trainer.

Run: PYTHONPATH=. python tests/environments/_portability_report_smoke.py
"""
import json
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import portability_report as PR  # noqa: E402
import portability_wave as PW  # noqa: E402

N = [0]


def ok(msg):
    N[0] += 1
    print(f"  {N[0]}. ok    {msg}")


def leg(g, frames, secs=100.0, learning=True):
    return {"game": g, "wm_frames_trained": frames, "seconds": secs, "learning": learning, "curve": [1.0, 0.5]}


def tour(per_game, order, frames):
    return {"legs": [leg(g, frames.get(g, 4096)) for g in order],
            "forgetting": {"per_game": per_game, "mean_retention": 99.0},
            "forgetting_dyn": {"per_game": per_game, "mean_retention": 99.0}}


PER = {"a": {"start": 1.0, "learned": 0.5, "end": 0.6},        # gain 0.5: retention 0.8, end/learned 1.2
       "b": {"start": 1.0, "learned": 0.98, "end": 0.0},       # gain 2 %: the old formula gives 51; must not be scored
       "c": {"start": 2.0, "learned": 1.0, "end": 2.0},        # gain 1.0: retention 0.0, end/learned 2.0
       "z": {"start": 1.0, "learned": 0.5, "end": 0.5}}        # the last game: never scored
ORDER = ["a", "b", "c", "z"]


def main():
    tmp = tempfile.mkdtemp(prefix="port_report_smoke_")
    try:
        print("A-C. robust forgetting")
        r = PR.robust_forgetting([tour(PER, ORDER, {})])
        assert r["retention_by_game"] == {"a": 0.8, "c": 0.0}, r
        assert r["scored"] == "2/3" and "b" not in r["retention_by_game"], r
        ok("a 2 % gain is not scored (the old formula would read 51); 2 of 3 games scored")
        assert "z" not in r["retention_by_game"] and "z" not in r["end_over_learned_by_game"]
        ok("the tour's last game is never scored")
        assert r["end_over_learned_by_game"] == {"a": 1.2, "b": 0.0, "c": 2.0}, r
        ok("end / learned per game: 1.2, 0.0, 2.0")

        print("D. training budget")
        b = PR.budget([tour(PER, ORDER, {"b": 131072})])
        assert b["wm_frames_per_leg"]["b"] == 131072 and b["frames_max_over_min"] == 32.0, b
        ok("frames per leg by game; a 32 x spread is reported")

        print("E. full report on a synthetic forgetting wave")
        for arm in ("ring", "lm_all"):
            for s in (1, 2):
                d = os.path.join(tmp, "forget", arm, f"tour_s{s}")
                os.makedirs(d)
                json.dump(tour(PER, ORDER, {}), open(os.path.join(d, "result.json"), "w"))
        out = os.path.join(tmp, "rep")
        assert PR.main(["--forget", os.path.join(tmp, "forget"), "--out", out]) == 0
        rep = json.load(open(out + ".json"))
        assert rep["forget"]["ring"]["robust_recon"]["scored"] == "4/6"
        assert rep["forget"]["ring"]["mean_retention_recon"] == [99.0, 99.0]       # the harness's own number is kept as computed
        assert "Robust forgetting measures" in open(out + ".md").read()
        ok("both arms read; the robust table is written; the harness's own mean is kept, not replaced")
        print("F. untrained legs")
        frozen = {"legs": [dict(leg("a", 256), curve=[1.1385, 1.1385]), dict(leg("b", 256), curve=[0.2688, 0.2688])]}
        moved = {"legs": [leg("a", 4096), leg("b", 4096)]}
        assert PR.untrained([frozen]) == {"untrained_legs": "2/2", "valid": False}
        assert PR.untrained([moved]) == {"untrained_legs": "0/2", "valid": True}
        assert PR.untrained([{"legs": [dict(leg("a", 0), trained=False, curve=[1.0, 0.9])]}])["valid"] is False   # the harness's own flag
        d = os.path.join(tmp, "forget2", "ring", "tour_s1")
        os.makedirs(d)
        json.dump(dict(tour(PER, ORDER, {}), legs=frozen["legs"]), open(os.path.join(d, "result.json"), "w"))
        assert PR.main(["--forget", os.path.join(tmp, "forget2"), "--out", out]) == 0
        assert json.load(open(out + ".json"))["forget"]["ring"]["valid"] is False and "INVALID" in open(out + ".md").read()
        ok("an unchanged leg is untrained (also when the harness flags it); its arm is INVALID in the data and the markdown")
        print("G. harness: trained() and settle_wm()")
        import queue
        import threading
        import time
        import types
        import brain_portability as BP
        assert BP.trained([1.1385, 1.1385]) is False and BP.trained([1.1385, 1.1]) is True and BP.trained([1.0]) is False
        assert BP.settle_wm(types.SimpleNamespace(_wm_trainer_thread=None)) is True
        q, busy = queue.Queue(), threading.Event()
        q.put(1)
        fake = types.SimpleNamespace(_wm_trainer_thread=object(), _wm_ticket=q, _wm_busy=busy)

        def trainer():
            time.sleep(0.3)
            q.get()
            busy.set()
            time.sleep(0.3)
            busy.clear()
        threading.Thread(target=trainer, daemon=True).start()
        t0 = time.time()
        assert BP.settle_wm(fake, wait_s=10) is True and time.time() - t0 >= 0.5
        stuck = types.SimpleNamespace(_wm_trainer_thread=object(), _wm_ticket=queue.Queue(), _wm_busy=threading.Event())
        stuck._wm_busy.set()
        assert BP.settle_wm(stuck, wait_s=0.3) is False
        import portability_wave as PW
        assert PW.BASE.get("PORT_ASYNC_WM") == "0" and int(PW.BASE.get("PORT_WM_EVERY", 0)) > 0
        assert int(PW.BASE["PORT_SEG"]) * int(PW.BASE["PORT_SEGS"]) >= 4 * int(PW.BASE["PORT_WM_EVERY"])   # several blocks a leg
        ok("trained() catches an unchanged error; settle_wm() waits out a queued and running block, returns at once without a "
           "trainer and False on a stuck one; the waves train synchronously, at least 4 blocks per leg")
        print("H. plasticity by position")
        def pleg(g, dorm, sr, c0, c1):
            return dict(leg(g, 4096), curve=[c0, c1], plasticity={"before": {}, "after": {"dormant_frac": dorm, "srank": sr,
                                                                                         "weight_rms": 0.2, "rel_dist_from_anchor": 0.1}})
        ts = [{"legs": [pleg("a", 0.0, 20, 1.0, 0.5), pleg("b", 0.2, 10, 1.0, 0.9)]},
              {"legs": [pleg("a", 0.0, 22, 1.0, 0.4), pleg("b", 0.4, 8, 1.0, 0.95)]}]
        pl = PR.plasticity(ts)
        assert pl[0]["own_gain_ratio"] == 0.45 and pl[1]["dormant_frac"] == 0.3 and pl[1]["srank"] == 9.0, pl
        assert PR.plasticity([tour(PER, ORDER, {})]) == {}, "legs without readings must give an empty summary"
        for s_ in (1, 2):
            dd = os.path.join(tmp, "forget3", "ring", f"tour_s{s_}")
            os.makedirs(dd)
            json.dump(dict(tour(PER, ORDER, {}), legs=ts[s_ - 1]["legs"]), open(os.path.join(dd, "result.json"), "w"))
        assert PR.main(["--forget", os.path.join(tmp, "forget3"), "--out", out]) == 0
        assert "Plasticity by position" in open(out + ".md").read()
        ok("plasticity by position: medians per position with own gain; nothing when unrecorded; table in the markdown")
        print("I. review fixes")
        frozen_leg = dict(pleg("a", 0.0, 20, 1.0, 1.0), trained=False)
        assert "own_gain_ratio" not in PR.plasticity([{"legs": [frozen_leg]}]).get(0, {}), "an untrained leg must not count"
        sp = {"mode": "shrink_perturb", "every": 1000}
        for s_, ev in ((1, 0), (2, 0)):
            dd = os.path.join(tmp, "forget4", "sp", f"tour_s{s_}")
            os.makedirs(dd)
            legs_ = [dict(l, pk=sp, pk_events=ev) for l in ts[s_ - 1]["legs"]]
            json.dump(dict(tour(PER, ORDER, {}), legs=legs_), open(os.path.join(dd, "result.json"), "w"))
        assert PR.main(["--forget", os.path.join(tmp, "forget4"), "--out", out]) == 0
        rep_ = json.load(open(out + ".json"))["forget"]["sp"]
        assert rep_["valid"] is False and rep_["remedy"]["fired"] is False, rep_
        assert PR.remedy_fired([{"legs": [dict(l, pk=sp, pk_events=3) for l in ts[0]["legs"]]}])["fired"] is True
        ok("untrained legs leave the own-gain median; a remedy that never fired makes its arm INVALID")
        print("J. wave memory")
        rc_, peak_ = PW.run_child([sys.executable, "-c", "x = bytearray(80 * 1024 * 1024)"])
        assert rc_ == 0 and peak_ is not None and peak_ >= 80, (rc_, peak_)
        PW._RUNNING[0] = 0
        slept = []
        assert PW.admit(4000, avail=lambda: 100, sleep=slept.append) == 0 and PW._RUNNING[0] == 1     # nothing running: escape
        PW._RUNNING[0] = 1
        avails = iter([100, 100, 5000])
        w = PW.admit(4000, poll=1.0, avail=lambda: next(avails), sleep=slept.append)
        assert w == 2.0 and PW._RUNNING[0] == 2, (w, PW._RUNNING)
        PW._RUNNING[0] = 1
        assert PW.admit(4000, avail=lambda: None, sleep=slept.append) == 0                          # no /proc/meminfo
        PW._RUNNING[0] = 0
        sys.path.insert(0, os.path.join(ROOT, "tools"))
        import campaign_board as CB
        d5 = os.path.join(tmp, "wave5")
        os.makedirs(d5)
        with open(os.path.join(d5, "progress.txt"), "w") as f:
            f.write("2026-11-06T08:00:00Z START replicate: 4 jobs, 3 at a time\n"
                    "2026-11-06T08:30:00Z a rc=0 result=yes maxrss=3712MB 1800s\n"
                    "2026-11-06T09:00:00Z b rc=0 result=yes maxrss=3650MB waited=30s 1700s\n")
        import datetime as _dt
        sp = CB.stage_progress(d5, _dt.datetime(2026, 11, 6, 9, 0, tzinfo=_dt.timezone.utc))
        assert sp and sp.get("done") == 2 and sp.get("total") == 4, sp
        ok("peak RSS recorded per job and still parsed by the board; admission waits only while another job runs and memory is short")
        print("K. the pk wave")
        js = PW.jobs("plasticity")
        arms = sorted({j[0].split("/")[0] for j in js})
        assert len(js) == 24 and arms == sorted(f"{a}_{t}" for a in ("off", "l2_init", "shrink_perturb", "memory") for t in ("fwd", "rev")), arms
        fwd = [j for j in js if j[0].startswith("off_fwd/")][0][1]
        assert fwd[fwd.index("--order") + 1].split(",")[-1] == "frozenlake", fwd
        for j in js:
            pk = json.loads(j[2].get("PORT_PK", "null") or "null")
            if j[0].startswith("shrink_perturb"):
                assert pk["mode"] == "shrink_perturb" and pk["every"] < 100, pk
            elif j[0].startswith("off"):
                assert pk is None and "PORT_LM" not in j[2], j
            elif j[0].startswith("memory"):
                lm = json.loads(j[2]["PORT_LM"])
                assert pk is None and lm["max_gb"] >= 1.0 and lm["retention"] == "reservoir", lm
            assert j[2].get("PORT_PORTABLE") == "1" and "--matrix" in j[1], j
        for arm in ("off_fwd", "l2_init_fwd"):
            for s_ in (1, 2):
                dd = os.path.join(tmp, "pk", arm, f"tour_s{s_}")
                os.makedirs(dd)
                json.dump(dict(tour(PER, ORDER, {}), legs=ts[s_ - 1]["legs"]), open(os.path.join(dd, "result.json"), "w"))
        assert PR.main(["--plasticity", os.path.join(tmp, "pk"), "--out", out]) == 0
        txt = open(out + ".md").read()
        rp = json.load(open(out + ".json"))["plasticity_wave"]
        assert "Plasticity remedies (GOV-024 pk wave)" in txt and "Forgetting arms" not in txt, txt[:400]
        assert rp["off_fwd"]["end_error_by_position"] == {"0": ["a", 0.45], "1": ["b", 0.925]}, rp["off_fwd"]["end_error_by_position"]
        ok("pk wave: 24 jobs (memory arm included), fwd ends on FrozenLake, shrink_perturb fires within a leg; --plasticity reports its arms and end errors")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("[_portability_report_smoke] ALL PASS")


if __name__ == "__main__":
    main()
