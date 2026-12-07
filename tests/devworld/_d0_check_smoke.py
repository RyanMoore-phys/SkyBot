"""Contracts for D0's reader (tools/devworld/d0_check.py; ASS-044; owner 2026-12-06: "keep building D0").

  A  Score rule: seeds with trained rates 0.80 / 0.70 / 0.60 over untrained 0.50 pass 2 of 3 (0.70 is AT the bar and
     passes; lift 0.20 exactly passes) -> expects physics; rates 0.80 / 0.65 / 0.60 -> 1 of 3, not met.
  B  Lift: a trained rate of 0.90 over an untrained 0.75 (lift 0.15) does not pass even though the rate is high.
  C  Validity, each failing on its own: 99 pairs; a trained probe that did not restore the world model; a pre-onset gap
     of 0.05 (instrument); a missing untrained file. Each leaves the reading incomplete (exit 1, no verdict).
  D  Dry: a valid planted d0dry run is the effect (exit 0); the same with 99 pairs is not (exit 1).

Run:
    PYTHONPATH=. ./venv/bin/python tests/devworld/_d0_check_smoke.py
"""
import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "devworld"))
import d0_check as C  # noqa: E402

FAILS = []
EVENTS = ("permanence", "solidity", "support", "continuity", "gravity", "all")


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def probe_json(rate, pairs=100, restored=("world_model", "policy"), pre=0.001):
    return {"pairs": pairs, "restored": list(restored),
            "summary": {ev: {"voe_rate": rate, "mean_gap": rate - 0.5, "pre_onset_gap": pre, "pixel_voe_rate": 0.5}
                        for ev in EVENTS}}


def plant(root, name, trained, untrained, skip_untrained=False, **kw):
    d = Path(root) / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "voe_probe.json").write_text(json.dumps(probe_json(trained, **kw)))
    if not skip_untrained:
        (d / "voe_probe_untrained.json").write_text(json.dumps(probe_json(untrained)))


def run(fn, root):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = fn(root)
    return rc, json.loads(buf.getvalue())


def main():
    r1 = tempfile.mkdtemp()
    for s, t in zip((1, 2, 3), (0.80, 0.70, 0.60)):
        plant(r1, f"d0_watch_s{s}", t, 0.50)
    rc1, o1 = run(C.score, r1)
    r2 = tempfile.mkdtemp()
    for s, t in zip((1, 2, 3), (0.80, 0.65, 0.60)):
        plant(r2, f"d0_watch_s{s}", t, 0.50)
    rc2, o2 = run(C.score, r2)
    check("A", rc1 == 0 and o1["expects_physics"] and o1["passing_seeds"] == 2 and rc2 == 0 and not o2["expects_physics"],
          f"0.80/0.70/0.60 over 0.50: {o1['passing_seeds']} pass, expects {o1['expects_physics']}; "
          f"0.80/0.65/0.60: {o2['passing_seeds']} pass")

    r3 = tempfile.mkdtemp()
    for s in (1, 2, 3):
        plant(r3, f"d0_watch_s{s}", 0.90, 0.75)
    rc3, o3 = run(C.score, r3)
    check("B", rc3 == 0 and o3["passing_seeds"] == 0 and not o3["expects_physics"],
          f"rate 0.90 over untrained 0.75 (lift 0.15): {o3['passing_seeds']} pass")

    res = {}
    for name, kw in (("pairs_99", {"pairs": 99}), ("no_wm", {"restored": ("policy",)}), ("pre_0.05", {"pre": 0.05}),
                     ("no_untrained", {"skip_untrained": True})):
        rr = tempfile.mkdtemp()
        for s in (1, 2, 3):
            plant(rr, f"d0_watch_s{s}", 0.9, 0.5, **(kw if s == 2 else {}))
        res[name] = run(C.score, rr)
    check("C", all(v[0] == 1 and not v[1]["complete"] and not v[1]["expects_physics"] for v in res.values()),
          f"each invalid seed leaves the reading incomplete: {[(k, v[0]) for k, v in res.items()]}")

    r4, r5 = tempfile.mkdtemp(), tempfile.mkdtemp()
    plant(r4, "d0dry_watch_s1", 0.5, 0.5)
    plant(r5, "d0dry_watch_s1", 0.5, 0.5, pairs=99)
    rc4, o4 = run(C.dry, r4)
    rc5, o5 = run(C.dry, r5)
    check("D", rc4 == 0 and o4["effect"] and rc5 == 1 and not o5["effect"],
          f"valid dry run effect {o4['effect']}; 99 pairs {o5['effect']}")
    print(f"[d0-check] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
