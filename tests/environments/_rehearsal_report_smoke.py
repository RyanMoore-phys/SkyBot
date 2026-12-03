"""Contracts for tools/rehearsal_report.py (GOV-032 FL-3b; ASS-036 Amendment 2). Synthetic wave folders with KNOWN answers.
  A  VALIDITY: a seed with no event record in any leg is invalid in every arm; a rehearsal seed that drew no anchored window is
     invalid; an untrained leg is invalid.
  B  THE CLAIM RULE: a rehearsal arm far better on retention than the control on every seed claims P-FL3b-1; an arm equal to the
     control does not (the falsifier).
  C  An empty or all-invalid wave exits 1 (REPORT FAIL), never a silent pass.
Run:
    PYTHONPATH=. python tests/environments/_rehearsal_report_smoke.py
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import rehearsal_report as R  # noqa: E402

FAILS = []


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def tour(keep=1.0, noise=0.0, events=3, drawn=None, untrained=False):
    ev = {"added": events}
    er = None if drawn is None else {"drawn": drawn, "noted": events}
    legs = [{"game": "a", "curve": [1.0, 0.1], "trained": True, "events": ev, "event_rehearsal": er},
            {"game": "b", "curve": [1.0, 0.2 + noise], "trained": not untrained, "events": ev, "event_rehearsal": er},
            {"game": "a", "curve": [0.4, 0.05], "trained": True, "events": ev, "event_rehearsal": er,
             "matrix": {"a": 0.05, "b": 0.8 * keep + noise}}]
    return {"legs": legs}


def write(wave, arm, seed, r):
    d = os.path.join(wave, arm, f"tour_s{seed}")
    os.makedirs(d, exist_ok=True)
    json.dump(r, open(os.path.join(d, "result.json"), "w"))


def main() -> int:
    print("[rehearsal-report] GOV-032 FL-3b")
    with tempfile.TemporaryDirectory() as td:
        w = os.path.join(td, "w")
        for s in range(1, 6):
            write(w, "control", s, tour(noise=0.001 * s))
            write(w, "control_aa", s, tour(noise=0.001 * (6 - s)))
            write(w, "rehearse", s, tour(keep=0.25, drawn=40))
        write(w, "control", 6, tour(events=0))
        write(w, "rehearse", 6, tour(keep=0.25, drawn=0))
        write(w, "rehearse", 7, tour(keep=0.25, drawn=40, untrained=True))
        rep = R.build(w)
        inv = rep["invalid"]
        check("A", inv.get("control", {}).get(6) == "no event record in any leg"
              and inv.get("rehearse", {}).get(6) == "rehearsal drew no anchored window" and 7 in inv.get("rehearse", {}),
              f"invalid {inv}")
        check("B1", rep["predictions"]["P-FL3b-1 retain (claim)"] is True and rep["predictions"][
            "P-FL3b-3 rehearsal drew anchored windows in every valid seed"] is True, f"predictions {rep['predictions']}")
        w2 = os.path.join(td, "w2")
        for s in range(1, 6):
            write(w2, "control", s, tour(noise=0.001 * s))
            write(w2, "control_aa", s, tour(noise=0.001 * (6 - s)))
            write(w2, "rehearse", s, tour(noise=0.001 * s, drawn=40))
        check("B2", R.build(w2)["predictions"]["P-FL3b-1 retain (claim)"] is False, "an arm equal to the control does not claim")
        w3 = os.path.join(td, "w3")
        write(w3, "control", 1, tour(events=0))
        rc = R.main(["--wave", w3, "--out", os.path.join(td, "o3")])
        rc2 = R.main(["--wave", os.path.join(td, "none"), "--out", os.path.join(td, "o4")])
        check("C", rc == 1 and rc2 == 1, f"all-invalid wave rc {rc}, missing wave rc {rc2}")
    print("[rehearsal-report] " + ("ALL PASS" if not FAILS else f"FAILED {FAILS}"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
