"""Contracts for tools/devworld/d0b_check.py (ASS-045, the D0 content-matched control), on synthetic probe outputs shaped
as tools/devworld/voe_probe.py writes them.

  A  P 0.95, U 0.5, A 0.5 in 3 of 3 seeds: EXPECTS PHYSICS BEYOND NOVELTY
  B  FALSIFIER: P 0.95 but the A/A rate is also 0.9 (the probe itself favours one slot): no seed expects physics
  C  P 0.5 in 2 of 3 (D0's surprise was novelty): NOVELTY EXPLAINS D0
  D  P 0.65 everywhere: INCONCLUSIVE
  E  a probe of D0's own clip set (not d0b), a probe with 59 pairs, or a trained probe that did not restore the world
     model: incomplete, exit 1
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "devworld"))
import d0b_check as C  # noqa: E402


def probe(rate, untrained=False, clips="/x/d0b_clips_20261215.npz", pairs=60, restored=("world_model",)):
    ev = {e: {"voe_rate": rate, "mean_gap": rate - 0.5} for e in ("gravity", "permanence", "support")}
    ev["all"] = {"voe_rate": rate, "mean_gap": rate - 0.5}
    return {"pairs": pairs, "untrained": untrained, "clips": clips, "restored": list(restored), "summary": ev}


def build(root: Path, rates):
    for s, (p, u, a) in enumerate(rates, 1):
        d = root / f"d0_watch_s{s}"
        d.mkdir(parents=True)
        (d / "voe_probe_d0b.json").write_text(json.dumps(probe(p)))
        (d / "voe_probe_untrained_d0b.json").write_text(json.dumps(probe(u, untrained=True, restored=())))
        (d / "voe_probe_d0baa.json").write_text(json.dumps(probe(a, clips="/x/d0baa_clips_20261215.npz")))


def run(root: Path):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = C.main([str(root)])
    return rc, json.loads(buf.getvalue())


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        r = Path(tmp) / "a"
        build(r, [(0.95, 0.5, 0.5)] * 3)
        rc, o = run(r)
        assert rc == 0 and o["verdict"] == "EXPECTS PHYSICS BEYOND NOVELTY" and o["physics_seeds"] == 3, o
        print("[A] physics beyond novelty: PASS")

        r = Path(tmp) / "b"
        build(r, [(0.95, 0.5, 0.9)] * 3)
        rc, o = run(r)
        assert rc == 0 and o["physics_seeds"] == 0 and o["verdict"] == "INCONCLUSIVE", o
        print("[B] falsifier: a biased probe (A/A 0.9) gives no physics seed: PASS")

        r = Path(tmp) / "c"
        build(r, [(0.5, 0.5, 0.5), (0.55, 0.5, 0.5), (0.95, 0.5, 0.5)])
        rc, o = run(r)
        assert o["verdict"] == "NOVELTY EXPLAINS D0" and o["novelty_seeds"] == 2, o
        print("[C] novelty explains D0: PASS")

        r = Path(tmp) / "d"
        build(r, [(0.65, 0.5, 0.5)] * 3)
        assert run(r)[1]["verdict"] == "INCONCLUSIVE"
        print("[D] in between: INCONCLUSIVE: PASS")

        for name, bad in (("voe_probe_d0b.json", probe(0.95, clips="/x/d0_clips_20261206.npz")),
                          ("voe_probe_d0b.json", probe(0.95, pairs=59)),
                          ("voe_probe_d0baa.json", probe(0.5, clips="/x/d0baa_clips_20261215.npz", restored=()))):
            r = Path(tmp) / f"e_{name}_{bad['pairs']}_{len(bad['restored'])}_{bad['clips'][-12:]}"
            build(r, [(0.95, 0.5, 0.5)] * 3)
            (r / "d0_watch_s2" / name).write_text(json.dumps(bad))
            rc, o = run(r)
            assert rc == 1 and not o["complete"], (name, o)
        print("[E] wrong clip set, missing pairs, unrestored brain: incomplete: PASS")
    print("[d0b-check] ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
