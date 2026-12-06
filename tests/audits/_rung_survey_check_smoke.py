"""Contracts for the reward-rung survey reader (tools/reftest/rung_survey_check.py; ASS-038 section 4.11; owner 2026-12-05:
"yes go ahead with both, M-1b first"). Each contract names its falsifier.

  A  A map whose paid arm beats base in 3 of 3 seeds, rises in 3 of 3 and has a gap >= 3 pooled SDs PASSES, and
     `next` names it. Falsifier: paid above base in only 2 of 3 seeds fails the map and is counted as 2.
     NOTE (cold review 2026-12-05 asked for a fixture where only the 3-of-3 rule fails): none exists. With 3 seeds, a
     gap d3 <= 0 forces sd(gaps) >= 0.866 x mean gap, and sd(gaps) <= 2 x the pooled SD, so gap_in_sd <= 2.31 < 3.
     The 3-of-3 rule is implied by the 3-SD bar; contract A' checks that bound on the reader's own numbers.
  B  The 3-SD bar: planted gaps of known size give gap_in_sd = mean(gap) / sqrt((var(paid) + var(base)) / 2) exactly.
     Falsifier: the same gaps with wider spread (gap_in_sd below 3) fail the map although paid wins 3 of 3.
  C  Learning: a paid arm whose last tenth is BELOW its first in 2 of 3 seeds fails the map; one rising in EXACTLY 2 of
     3, every other condition met, passes (the boundary: a reader requiring 3 of 3 fails this).
  D  Completeness: a tour with the wrong step count, or returns from one stream only, is incomplete (exit 1, named in
     `incomplete`, no `maps` reading). Falsifier: the complete set reads exit 0.
  E  Signs: paid_vs_base_better is paid minus base (positive when paid is higher).
  F  Malformed runs (empty legs, a null return) are named incomplete, not a crash; zero spread with a positive gap
     passes the SD bar (gap_in_sd inf), zero spread with no gap does not.
  G  Held-out episodes (ASS-013 section 47): a leading block of stream-0 episodes 1..k followed later by a stream-0
     restart at episode 1 is dropped, with training's stream 1 allowed to log before training's stream 0. Falsifier: no
     restart (stream 0 keeps counting) drops nothing.
  H  Floor mode (ASS-038 4.12): with planted twins the A/A SD and floor equal power_plan.kofn_verdict's (t, df 4,
     family 10) on the paired differences; `can_carry_screen` follows floor < survey mean gap both ways; the instrument
     check fails when base seed 1 moves by 0.01; a new run whose log has an `exit` end fails death_counter_ok; a new run
     with no `end` field is named in death_counter_missing.
  I  Neutral mode: identical episodes and updates (a NaN field equal, train_s and t ignored) with `end` only in the new
     log, both on CPU, trained episodes on both streams, pass. Falsifiers: a changed return, a changed policy_loss, an
     `end` in the old log, a CUDA device line, and held-out episodes only each fail.

Run:
    PYTHONPATH=. ./venv/bin/python tests/audits/_rung_survey_check_smoke.py
"""
import contextlib
import io
import json
import os
import statistics as st
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "reftest"))
import rung_survey_check as RS  # noqa: E402

FAILS = []


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def plant(root, arm, scen, seed, first, last, n=40, steps=None, streams=(0, 1), segs=64):
    d = os.path.join(root, f"rs_{arm}_{scen}_s{seed}")
    os.makedirs(os.path.join(d, "tour"), exist_ok=True)
    with open(os.path.join(d, "tour", "result.json"), "w") as f:
        json.dump({"pass": True, "order": [f"ref_{scen}"], "seed": seed, "streams": 2, "seg": 256, "segs": segs,
                   "legs": [{"steps": steps if steps is not None else 2 * segs * 256}]}, f)
    with open(os.path.join(d, "returns.jsonl"), "w") as f:
        for e in range(n):
            v = first if e < n // 10 else (last if e >= n - n // 10 else (first + last) / 2)
            f.write(json.dumps({"stream": streams[e % len(streams)], "episode": e, "return": v, "len": 50,
                                "steps": e * 100}) + "\n")


def build(root, tc, dl):
    """tc / dl: {arm: [(first, last) per seed]}."""
    for scen, spec in (("take_cover", tc), ("defend_the_line", dl)):
        for arm in ("paid", "base"):
            for s, (fi, la) in enumerate(spec[arm], start=1):
                plant(root, arm, scen, s, fi, la)


def run(root):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = RS.main(root, "survey")
    return rc, json.loads(buf.getvalue())


GOOD = {"paid": [(1, 10), (1, 11), (1, 12)], "base": [(1, 2), (1, 3), (1, 4)]}
WEAK = {"paid": [(1, 5), (1, 3), (1, 7)], "base": [(1, 4), (1, 1), (1, 2)]}


def main():
    # A, B, E
    r = tempfile.mkdtemp()
    build(r, GOOD, WEAK)
    rc, out = run(r)
    tc = out["maps"]["take_cover"]
    want_sd = ((st.variance([10, 11, 12]) + st.variance([2, 3, 4])) / 2) ** 0.5
    check("A", rc == 0 and tc["passes"] and out["passing_maps"] == ["take_cover"]
          and out["next"] == "A/A floor wave on take_cover",
          f"good map passes ({tc['passes']}), next: {out.get('next')}")
    check("B", abs(tc["gap_in_sd"] - 8 / want_sd) < 1e-9 and abs(tc["pooled_within_arm_sd"] - want_sd) < 1e-9,
          f"gap_in_sd {tc['gap_in_sd']:.3f} (want {8 / want_sd:.3f})")
    dl = out["maps"]["defend_the_line"]
    check("B-falsifier", dl["paid_above_base"] == 3 and dl["gap_in_sd"] < 3 and not dl["passes"],
          f"paid wins 3 of 3 but gap {dl['gap_in_sd']:.2f} SDs < 3: fails")
    check("E", tc["paid_vs_base_better"] == [8.0, 8.0, 8.0], f"paid minus base {tc['paid_vs_base_better']}")
    # A falsifier
    r2 = tempfile.mkdtemp()
    # base seed 3 at 61 sits above paid seed 3 (60); the other seeds win by 100
    build(r2, {"paid": [(1, 100), (1, 101), (1, 60)], "base": [(1, 0), (1, 1), (1, 61)]}, WEAK)
    _, o2 = run(r2)
    m2 = o2["maps"]["take_cover"]
    check("A-falsifier", m2["paid_above_base"] == 2 and m2["paid_last_above_first"] == 3 and not m2["passes"]
          and o2["next"].startswith("neither"),
          f"paid above base 2 of 3 (counted {m2['paid_above_base']}): map fails, next is the pixel rung")
    import random
    rng, worst = random.Random(7), 0.0
    for _ in range(20000):
        p_ = [rng.uniform(-50, 50) for _ in range(3)]
        b_ = [rng.uniform(-50, 50) for _ in range(3)]
        if p_[2] <= b_[2]:
            g = RS.read_map({"paid": [{"score_last": x, "score_first": 0} for x in p_],
                             "base": [{"score_last": x, "score_first": 0} for x in b_]})["gap_in_sd"]
            worst = max(worst, g or 0.0)
    check("A'", worst <= 2.31, f"any seed lost: gap_in_sd never above {worst:.3f} (bound 2.31 < 3) over 20,000 draws")
    # C
    r3 = tempfile.mkdtemp()
    build(r3, {"paid": [(20, 10), (20, 11), (1, 12)], "base": [(1, 2), (1, 3), (1, 4)]}, WEAK)
    _, o3 = run(r3)
    m3 = o3["maps"]["take_cover"]
    check("C", m3["paid_last_above_first"] == 1 and not m3["passes"],
          f"paid falls in 2 of 3 seeds: rises {m3['paid_last_above_first']}, passes {m3['passes']}")
    r3b = tempfile.mkdtemp()
    build(r3b, {"paid": [(20, 10), (1, 11), (1, 12)], "base": [(1, 2), (1, 3), (1, 4)]}, WEAK)
    _, o3b = run(r3b)
    m3b = o3b["maps"]["take_cover"]
    check("C-boundary", m3b["paid_last_above_first"] == 2 and m3b["passes"],
          f"paid rises in exactly 2 of 3: passes ({m3b['passes']})")
    # D
    r4 = tempfile.mkdtemp()
    build(r4, GOOD, WEAK)
    plant(r4, "base", "take_cover", 2, 1, 3, steps=1000)
    plant(r4, "paid", "defend_the_line", 3, 1, 7, streams=(0,))
    rc4, o4 = run(r4)
    check("D", rc4 == 1 and sorted(o4["incomplete"]) == ["base_take_cover_s2", "paid_defend_the_line_s3"]
          and "maps" not in o4, f"incomplete runs named {o4['incomplete']}; falsifier (complete set) rc {rc}")
    # F
    r5 = tempfile.mkdtemp()
    build(r5, GOOD, WEAK)
    d = os.path.join(r5, "rs_paid_take_cover_s1")
    res = json.load(open(os.path.join(d, "tour", "result.json")))
    res["legs"] = []
    json.dump(res, open(os.path.join(d, "tour", "result.json"), "w"))
    with open(os.path.join(r5, "rs_base_defend_the_line_s1", "returns.jsonl"), "a") as f:
        f.write(json.dumps({"stream": 0, "episode": 99, "return": None, "len": 5, "steps": 1}) + "\n")
    rc5, o5 = run(r5)
    flat = RS.read_map({"paid": [{"score_last": 5, "score_first": 1}] * 3, "base": [{"score_last": 2, "score_first": 1}] * 3})
    tie = RS.read_map({"paid": [{"score_last": 2, "score_first": 1}] * 3, "base": [{"score_last": 2, "score_first": 1}] * 3})
    check("F", rc5 == 1 and sorted(o5["incomplete"]) == ["base_defend_the_line_s1", "paid_take_cover_s1"]
          and flat["passes"] and flat["gap_in_sd"] == float("inf") and not tie["passes"],
          f"malformed named {o5['incomplete']}; zero spread: gap>0 passes {flat['passes']}, no gap passes {tie['passes']}")
    # G
    hd = [{"stream": 0, "episode": e, "return": 99.0, "len": 9} for e in (1, 2, 3)]
    tr = [{"stream": 1, "episode": 1, "return": 1.0, "len": 5}, {"stream": 0, "episode": 1, "return": 2.0, "len": 5},
          {"stream": 0, "episode": 2, "return": 3.0, "len": 5}]
    kept, dropped = RS.trained_rows(hd + tr)
    cont = hd + [{"stream": 1, "episode": 1, "return": 1.0, "len": 5}, {"stream": 0, "episode": 4, "return": 2.0, "len": 5}]
    kept2, dropped2 = RS.trained_rows(cont)
    check("G", dropped == 3 and kept == tr and dropped2 == 0 and kept2 == cont,
          f"held-out block dropped ({dropped}); falsifier, no restart: dropped {dropped2}")
    # H
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from power_plan import kofn_verdict

    def plant_floor(root, base_last, twin_last, paid_last, end="died", no_end=()):
        for pre, arm, seed, last in ([("rs", "base", s_, base_last[s_ - 1]) for s_ in range(1, 6)]
                                     + [("rsaa", "base", s_ + 1000, twin_last[s_ - 1]) for s_ in range(1, 6)]
                                     + [("rs", "paid", s_, paid_last[s_ - 1]) for s_ in range(1, 4)]):
            d = os.path.join(root, f"{pre}_{arm}_defend_the_line_s{seed}")
            os.makedirs(os.path.join(d, "tour"), exist_ok=True)
            json.dump({"pass": True, "order": ["ref_defend_the_line"], "seed": seed, "streams": 2, "seg": 256,
                       "segs": 64, "legs": [{"steps": 2 * 64 * 256}]}, open(os.path.join(d, "tour", "result.json"), "w"))
            new = not (pre == "rs" and seed <= 3)
            with open(os.path.join(d, "returns.jsonl"), "w") as f:
                for e in range(40):
                    sc, ln = last if e >= 36 else (1.0, 100.0)
                    row = {"stream": e % 2, "episode": e // 2 + 1, "return": sc, "len": ln, "steps": e * 100}
                    if new and (pre, seed) not in no_end:
                        row["end"] = end if (e == 7 and end != "died") else "died"
                    f.write(json.dumps(row) + "\n")

    BASE = [(8.875, 147.208), (10.478, 148.739), (10.913, 158.0), (9.0, 150.0), (11.0, 152.0)]
    TWIN = [(9.5, 150.0), (10.0, 146.0), (11.5, 160.0), (8.0, 149.0), (11.2, 151.0)]
    PAID = [(15.5, 190.0), (15.25, 189.0), (12.9, 170.0)]

    def floor_run(root):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc_ = RS.main(root, "floor")
        return rc_, json.loads(buf.getvalue())

    r6 = tempfile.mkdtemp()
    plant_floor(r6, BASE, TWIN, PAID)
    rc6, o6 = floor_run(r6)
    aa = [t[0] - b[0] for t, b in zip(TWIN, BASE)]
    v = kofn_verdict(aa, st.stdev(aa), alpha=0.05, family=10, floor_rule="t", aa_df=4)
    gap = st.mean([p[0] - b[0] for p, b in zip(PAID, BASE[:3])])
    check("H", rc6 == 0 and o6["instrument_ok"] and o6["death_counter_ok"]
          and abs(o6["score"]["aa_sd"] - round(st.stdev(aa), 3)) < 1e-9
          and abs(o6["score"]["floor"] - round(v["floor"], 3)) < 1e-9
          and o6["can_carry_screen"] == (v["floor"] < gap),
          f"floor {o6['score']['floor']} (kofn {v['floor']:.3f}) vs gap {gap:.3f}: carries {o6['can_carry_screen']}")
    r7 = tempfile.mkdtemp()                # a wide A/A: the floor is above the gap, so it cannot carry a screen
    plant_floor(r7, BASE, [(14.0, 150.0), (6.0, 146.0), (16.5, 160.0), (4.0, 149.0), (15.0, 151.0)], PAID)
    _, o7 = floor_run(r7)
    r8 = tempfile.mkdtemp()
    plant_floor(r8, [(8.885, 147.208)] + BASE[1:], TWIN, PAID)
    rc8, o8 = floor_run(r8)
    r9 = tempfile.mkdtemp()
    plant_floor(r9, BASE, TWIN, PAID, end="exit")
    rc9, o9 = floor_run(r9)
    r9b = tempfile.mkdtemp()
    plant_floor(r9b, BASE, TWIN, PAID, end="life_end")
    rc9b, o9b = floor_run(r9b)
    r9c = tempfile.mkdtemp()
    plant_floor(r9c, BASE, TWIN, PAID, no_end=(("rsaa", 1002),))
    rc9c, o9c = floor_run(r9c)
    check("H-falsifiers", (not o7["can_carry_screen"]) and o7["score"]["floor"] > o7["score"]["survey_mean_gap"]
          and rc8 == 1 and o8["instrument_mismatch"] == [1]
          and rc9 == 1 and not o9["death_counter_ok"] and not o9["death_counter_missing"]
          and rc9b == 1 and not o9b["death_counter_ok"]
          and rc9c == 1 and not o9c["death_counter_ok"] and o9c["death_counter_missing"] == ["rsaa_base_s1002"],
          f"wide A/A carries {o7['can_carry_screen']}; base s1 +0.01 mismatch {o8['instrument_mismatch']}; "
          f"one exit end ok {o9['death_counter_ok']}; one life_end ok {o9b['death_counter_ok']}; "
          f"missing field named {o9c['death_counter_missing']}")
    # I
    def plant_nc(root, i, ret2=2.0, loss=0.5, old_end=False, device="cpu", heldout_only=False):
        """The producers' shapes: returns rows as ref_gym_adapter writes them (held-out stream-0 episodes 1..3 first),
        probe rows as ladder/probe.py writes them (train_s the only wall-clock field; strings for None; a NaN)."""
        d = os.path.join(root, f"rsnc{i}_base_defend_the_line_s1")
        os.makedirs(os.path.join(d, "tour"), exist_ok=True)
        rows = [(0, 1, 2.0), (0, 2, 8.0), (0, 3, 6.0)]
        if not heldout_only:
            rows += [(1, 1, 1.0), (0, 1, ret2), (1, 2, 3.0)]
        with open(os.path.join(d, "returns.jsonl"), "w") as f:
            for st_, ep_, rr in rows:
                row = {"t": 1000.0 + ep_ + i, "stream": st_, "episode": ep_, "return": rr, "len": 5, "steps": 5}
                if i == 1 or old_end:
                    row["end"] = "died"
                f.write(json.dumps(row) + "\n")
        with open(os.path.join(d, "probe.jsonl"), "w") as f:
            f.write(json.dumps({"arch": "hybrid", "policy_loss": loss, "train_s": 1.0 + i, "kl_trip_update": "None",
                                "args": ["n_epochs=10", "last_value={0: 0.13}"], "explained_variance": float("nan"),
                                "act_hist": [1, 2, 3]}) + "\n")
        with open(os.path.join(d, "tour", "run.log"), "w") as f:
            f.write(f"INFO:developmental_ai.core.developmental_loop:Using device: {device}\n")

    def nc_run(root):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc_ = RS.main(root, "neutral")
        return rc_, json.loads(buf.getvalue())
    r10, r11 = tempfile.mkdtemp(), tempfile.mkdtemp()
    plant_nc(r10, 0); plant_nc(r10, 1)
    plant_nc(r11, 0); plant_nc(r11, 1, ret2=2.5)
    rc10, o10 = nc_run(r10)
    rc11, o11 = nc_run(r11)
    fals = {}
    for name, kw0, kw1 in (("loss", {}, {"loss": 0.51}), ("old_end", {"old_end": True}, {}),
                           ("gpu", {}, {"device": "cuda"}), ("heldout_only", {"heldout_only": True}, {"heldout_only": True})):
        rr = tempfile.mkdtemp()
        plant_nc(rr, 0, **kw0); plant_nc(rr, 1, **kw1)
        fals[name] = nc_run(rr)[1]["neutral"]
    check("I", rc10 == 0 and o10["neutral"] and rc11 == 1 and not o11["episodes_equal"] and not any(fals.values()),
          f"identical runs (NaN field, train_s differing) neutral {o10['neutral']}; falsifiers neutral: "
          f"return changed {o11['neutral']}, {fals}")
    # J
    def plant_screen(root, paid_last, twin_last=None, paid_end="died"):
        rows = ([("rs", "base", s_, b) for s_, b in enumerate(REAL_BASE, 1)]
                + [("rsaa", "base", s_ + 1000, t) for s_, t in enumerate(twin_last or REAL_TWIN, 1)]
                + [("rs", "paid", s_, p_) for s_, p_ in enumerate(paid_last, 1)])
        for pre, arm, seed, last in rows:
            d = os.path.join(root, f"{pre}_{arm}_defend_the_line_s{seed}")
            os.makedirs(os.path.join(d, "tour"), exist_ok=True)
            json.dump({"pass": True, "order": ["ref_defend_the_line"], "seed": seed, "streams": 2, "seg": 256,
                       "segs": 64, "legs": [{"steps": 2 * 64 * 256}]}, open(os.path.join(d, "tour", "result.json"), "w"))
            new = not (pre == "rs" and seed <= 3)
            with open(os.path.join(d, "returns.jsonl"), "w") as f:
                for e in range(40):
                    sc, ln = last if e >= 36 else (1.0, 100.0)
                    row = {"stream": e % 2, "episode": e // 2 + 1, "return": sc, "len": ln, "steps": e * 100}
                    if new:
                        row["end"] = paid_end if (arm == "paid" and e == 7) else "died"
                    f.write(json.dumps(row) + "\n")

    def screen_run(root):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc_ = RS.main(root, "screen")
        return rc_, json.loads(buf.getvalue())

    # the retained runs' last tenths (floor.json, 2026-12-06): the recomputed floor must be the registered 3.292
    REAL_BASE = [(8.875, 147.208), (10.478, 148.739), (10.913, 158.0), (9.13, 143.087), (8.261, 146.435)]
    REAL_TWIN = [(7.68, 141.12), (5.909, 111.545), (12.455, 174.091), (7.826, 138.783), (9.478, 153.739)]
    PAID3 = [(15.5, 193.85), (15.25, 189.65), (12.905, 170.857)]
    rj = tempfile.mkdtemp(); plant_screen(rj, PAID3 + [(14.0, 190.0), (13.0, 185.0)])
    rcj, oj = screen_run(rj)
    dj = [p_[0] - b[0] for p_, b in zip(PAID3 + [(14.0, 0), (13.0, 0)], REAL_BASE)]
    aaj = [t[0] - b[0] for t, b in zip(REAL_TWIN, REAL_BASE)]
    vj = kofn_verdict(dj, st.stdev(aaj), alpha=0.05, family=10, floor_rule="t", aa_df=4)
    check("J", rcj == 0 and oj["claim"] and vj["claim"] and oj["score"]["beyond"] == vj["beyond"] == 4
          and oj["instrument_ok"] and oj["death_counter_ok"],
          f"paid 4,5 = 14, 13: claim {oj['claim']} ({oj['score']['beyond']} of 5 beyond {oj['score']['floor']})")
    fj = {}
    for name, kw in (("weak", {"paid_last": PAID3 + [(10.0, 150.0), (9.0, 150.0)]}),
                     ("exit", {"paid_last": PAID3 + [(14.0, 190.0), (13.0, 185.0)], "paid_end": "exit"}),
                     ("paid_inst", {"paid_last": [(15.6, 193.85)] + PAID3[1:] + [(14.0, 190.0), (13.0, 185.0)]}),
                     ("floor_inst", {"paid_last": PAID3 + [(14.0, 190.0), (13.0, 185.0)],
                                     "twin_last": [(7.0, 141.12)] + REAL_TWIN[1:]})):
        rr = tempfile.mkdtemp(); plant_screen(rr, **kw)
        fj[name] = screen_run(rr)
    check("J-falsifiers", fj["weak"][0] == 0 and not fj["weak"][1]["claim"]
          and fj["exit"][0] == 1 and not fj["exit"][1]["claim"] and not fj["exit"][1]["death_counter_ok"]
          and fj["paid_inst"][0] == 1 and fj["paid_inst"][1]["instrument_mismatch"] == ["paid_s1"]
          and fj["floor_inst"][0] == 1 and "floor" in fj["floor_inst"][1]["instrument_mismatch"]
          and not fj["floor_inst"][1]["claim"],
          f"weak paid 4,5 claim {fj['weak'][1]['claim']}; exit end ok {fj['exit'][1]['death_counter_ok']}; "
          f"paid s1 +0.1 {fj['paid_inst'][1]['instrument_mismatch']}; twin moved {fj['floor_inst'][1]['instrument_mismatch']}")
    print(f"[rung-survey-check] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
