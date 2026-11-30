"""Contracts for tools/appraisal_events.py (GOV-030 Phase 2 steps 2.3 and 2.4: AF-08 event segmentation, AF-09 helplessness).
Synthetic dumps with KNOWN answers; ASS-034 Amendment 7.

  A  SEGMENTATION FINDS PLANTED EVENTS: S jumps at each true event -> recall and precision near 1, both beyond the circular-shift
     chance band. FALSIFIER: the same dump with S pure noise -> recall inside the chance band.
  B  HELPLESSNESS FINDS FROZEN CONTROL: K drops during stuck spells -> precision beyond chance and most spells flagged.
     FALSIFIER: K unchanged during spells -> precision not beyond chance.
  C  CAUSAL: changing every value AFTER step t leaves every boundary and flag at or before t unchanged (the rule can run live).
  D  NO ENGINE FIELDS: the detector reads only the dump's channels K, N and C (the owner's ruling: universal, learned signals).
  E  NO DUMP FAILS: a missing dump exits 1.

Run:
    PYTHONPATH=. python tests/affect/_appraisal_events_smoke.py
"""
import inspect
import json
import os
import re
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import numpy as np  # noqa: E402
import appraisal_events as E  # noqa: E402

FAILS = []


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def seg_dump(path, signal, seed=0, T=3000, streams=2):
    rng = np.random.default_rng(seed)
    with open(path, "w") as fh:
        for s in range(streams):
            ev = np.where(rng.random(T) < 0.02, "door_open", "")
            for t in range(T):
                S = (8.0 if (signal and ev[t]) else 1.0) + 0.3 * rng.standard_normal()
                fh.write(json.dumps({"t": t, "s": s, "g": "door", "ev": str(ev[t]), "S": S, "K": 1.0, "C": 0.0, "N": 0.1}) + "\n")


def stuck_dump(path, signal, seed=0, T=4000, streams=2):
    rng = np.random.default_rng(seed)
    with open(path, "w") as fh:
        for s in range(streams):
            left = 0
            for t in range(T):
                ev = ""
                if left > 0:
                    left -= 1
                    ev = "stuck_off" if left == 0 else "stuck"
                elif rng.random() < 0.02:
                    left, ev = 20, "stuck_on"
                frozen = ev in ("stuck_on", "stuck")
                K = (0.5 if (signal and frozen) else 5.0) + 0.5 * rng.standard_normal()
                N = (0.05 if (signal and frozen) else 0.1) + 0.01 * rng.standard_normal()
                fh.write(json.dumps({"t": t, "s": s, "g": "stuck", "ev": ev, "S": 1.0, "K": K, "C": 0.0, "N": N}) + "\n")


def main() -> int:
    print("[appraisal-events] GOV-030 AF-08 AF-09")
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "d.jsonl")
        seg_dump(p, True)
        r = E.segment(E.load(p), n_null=60)["door"]
        seg_dump(p, False)
        r0 = E.segment(E.load(p), n_null=60)["door"]
        check("A", r["recall"] > 0.9 and r["precision"] > 0.9 and r["recall_beyond_chance"] and r["precision_beyond_chance"]
              and not r0["recall_beyond_chance"],
              f"planted: recall {r['recall']:.2f} precision {r['precision']:.2f}; noise: recall {r0['recall']:.3f} band {r0['null_recall_95']}")
        stuck_dump(p, True)
        h = E.helpless(E.load(p), n_null=60)["stuck"]
        stuck_dump(p, False)
        h0 = E.helpless(E.load(p), n_null=60)["stuck"]
        check("B", h["precision_beyond_chance"] and h["spells_flagged"] > 0.8 and not h0["precision_beyond_chance"],
              f"planted: precision {h['precision']:.2f} (base {h['base_rate']:.2f}) spells {h['spells_flagged']:.2f}; "
              f"no signal: precision {h0['precision']} band {h0['null_precision_95']}")
        stuck_dump(p, True)
        s = E._streams(E.load(p))["stuck"][0]
        t0 = 2000
        f1, b1 = E._flags(s), E._causal_z(s["S"])
        s2 = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in s.items()}
        for c in ("S", "K", "C", "N"):
            s2[c][t0 + 1:] = 99.0
        f2, b2 = E._flags(s2), E._causal_z(s2["S"])
        same = np.array_equal(f1[:t0 + 1], f2[:t0 + 1]) and np.allclose(b1[:t0 + 1], b2[:t0 + 1], equal_nan=True)
        check("C", same, f"flags and boundaries up to t={t0} unchanged after the future is rewritten: {same}")
        src = inspect.getsource(E._flags)
        keys = set(re.findall(r's\["(\w+)"\]', src))
        check("D", keys == {"K", "N", "C"}, f"the detector reads {sorted(keys)}")
        check("E", E.main(["helpless", "--dump", os.path.join(td, "x"), "--out", td]) == 1, "a missing dump exits 1")
        # F: gate2 scores Amendment 7 as written: 3 of 4 worlds is met, 2 of 4 is not; a false alarm above the stuck rate fails
        # P-AF09-2; missing reports exit 1.
        good = {w: {"recall_beyond_chance": True, "precision_beyond_chance": w != "gift"} for w in E.TRUTH_EVENT_WORLDS}
        bad = {w: {"recall_beyond_chance": True, "precision_beyond_chance": w in ("door", "gift")} for w in E.TRUTH_EVENT_WORLDS}
        hel = {"stuck": {"precision": .6, "precision_beyond_chance": True, "spells_flagged": .7, "flag_rate": .2},
               "door": {"flag_rate": .05}, "gift": {"flag_rate": .3}}
        g1 = E.gate2({"scores": {"P-AF07-3": {"met": True}}}, {"worlds": good}, {"worlds": hel})
        g0 = E.gate2({}, {"worlds": bad}, {"worlds": hel})
        check("F", g1["P-AF08-1"] is True and g0["P-AF08-1"] is False and g1["P-AF09-1"] is True and g1["P-AF09-2"] is False
              and E.main(["gate2", "--out", td]) == 1,
              f"3/4 -> {g1['P-AF08-1']}, 2/4 -> {g0['P-AF08-1']}; detector {g1['P-AF09-1']}; false alarms {g1['P-AF09-2']}")
        # G (AF-10): records written by the LIVE tagger on a dump agree with the offline rule and find the planted events;
        # FALSIFIER: records at random steps disagree and are not beyond chance.
        sys.path.insert(0, ROOT)
        from developmental_ai.affect.events import EventTagger
        seg_dump(p, True)
        data = E.load(p)
        tg = EventTagger(2, base=E.BASE)
        recs = []
        for sid, rows in data["door"].items():
            for r in rows:
                x = tg.observe(int(sid), int(r["t"]), [0.0], 0, {c: r.get(c) for c in ("S", "K", "C", "N")}, "door")
                if x is not None:
                    recs.append(dict(x, truth={"ev": r["ev"]}))
        g = E.records(data, recs, n_null=60)["door"]
        rng = np.random.default_rng(1)
        fake = [{"stream": int(sid), "step": int(t), "game": "door", "effect": {"consequence": None}}
                for sid in data["door"] for t in rng.choice(3000, 60, replace=False)]
        g0 = E.records(data, fake, n_null=60)["door"]
        check("G", g["agreement"] > 0.95 and g["precision_beyond_chance"] and g0["agreement"] < 0.2 and not g0["precision_beyond_chance"],
              f"live tagger: agreement {g['agreement']:.3f}, precision {g['precision']:.2f}; random records: agreement "
              f"{g0['agreement']:.3f}, precision {g0['precision']:.3f} band {g0['null_precision_95']}")
        # H: the COMMAND LINE writes its JSON report on a full-sized dump with readings (the revision 28 pre-flight on `main`
        # crashed here: numpy booleans are not JSON; contracts A to G called the functions and never saw it, 2026-11-16).
        rp = os.path.join(td, "r.jsonl")
        with open(rp, "w") as fh:
            for x in recs:
                fh.write(json.dumps(x) + "\n")
        stuck_dump(os.path.join(td, "s.jsonl"), True)
        rcs = [E.main(["segment", "--dump", p, "--out", os.path.join(td, "o1")]),
               E.main(["helpless", "--dump", os.path.join(td, "s.jsonl"), "--out", os.path.join(td, "o2")]),
               E.main(["records", "--dump", p, "--records", rp, "--out", os.path.join(td, "o3")])]
        loaded = all(json.load(open(os.path.join(td, d, f)))["worlds"] for d, f in (("o1", "segment.json"), ("o2", "helpless.json"),
                                                                                    ("o3", "records.json")))
        check("H", rcs == [0, 0, 0] and loaded, f"segment, helpless, records exit {rcs}; reports load back: {loaded}")
    print(f"[appraisal-events] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
