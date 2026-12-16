"""Contracts for the WM2 bench reader (tools/devworld/wm_bench_check.py; ASS-046 sections 3-4). Synthetic bench.json files.

A  a seed with P(all) 0.80, P(permanence) 0.75 over U 0.50 and a held hidden ball is a physics and holding seed
B  falsifiers: permanence 0.60, or a gain over U of only 0.15, or hidden colour at chance, each fail
C  instrument checks void a seed (raw pixels miss the visible colour or read the hidden one; slots in use 1; latent
   spread collapsed); an incomplete run too; a model that cannot read a visible colour is a finding, not a void
D  a design passes with physics in 2 of 3 valid seeds, not 1 of 3; and 2 of 2 valid seeds pass, 1 of 1 does not
E  the decision rule: slotlat preferred; another design wins only by >= 0.10 mean P(permanence); none passing -> P1b
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "devworld"))
import wm_bench_check as C  # noqa: E402


def ro(step, p_all, p_perm, col, spd, vis=0.95, slots=4):
    return {"step": step, "d0b_primary": {"permanence": p_perm, "support": p_all, "gravity": p_all, "all": p_all},
            "probe": {"hidden": {"colour_acc": col, "speed_r2": spd, "x_r": 0.5},
                      "visible": {"colour_acc": vis, "speed_r2": 0.9, "x_r": 0.9}}, "slots_in_use": slots}


def rec(model, final, steps=15000, done=True, spread=0.5, raw_vis=0.97, raw_hid=0.26):
    r0 = ro(0, 0.5, 0.5, 0.25, 0.0)
    r0["probe_pixels"] = {"visible": {"colour_acc": raw_vis}, "hidden": {"colour_acc": raw_hid}}
    return {"model": model, "steps": steps, "done": done, "train_log": [{"emb_std": spread}],
            "readouts": [r0, ro(100, 0.55, 0.3, 0.3, 0.05), final]}


def main() -> int:
    good = ro(15000, 0.80, 0.75, 0.70, 0.50)
    v = C.seed_verdict(rec("slotlat", good))
    assert v["valid"] and v["physics"] and v["holding"], v
    print("[A] physics and holding seed")

    for bad in (ro(15000, 0.80, 0.60, 0.70, 0.50), ro(15000, 0.65, 0.75, 0.70, 0.50)):
        assert not C.seed_verdict(rec("slotlat", bad))["physics"]
    r = rec("slotlat", good)
    r["readouts"][0]["d0b_primary"]["all"] = 0.65
    assert not C.seed_verdict(r)["physics"], "gain over U 0.15 must fail"
    assert not C.seed_verdict(rec("slotlat", ro(15000, 0.8, 0.75, 0.30, 0.50)))["holding"]
    print("[B] falsifiers fail")

    assert not C.seed_verdict(rec("slots", good, raw_vis=0.85))["valid"]
    assert not C.seed_verdict(rec("slots", good, raw_hid=0.6))["valid"], "a leaking hidden measure must void the seed"
    assert C.seed_verdict(rec("pixel", ro(15000, 0.8, 0.75, 0.7, 0.5, vis=0.2)))["valid"], "the model's own visible read is not a gate"
    assert not C.seed_verdict(rec("slots", ro(15000, 0.8, 0.75, 0.7, 0.5, slots=1)))["valid"]
    assert not C.seed_verdict(rec("latent", good, spread=0.05))["valid"]
    assert not C.seed_verdict(rec("latent", good, done=False))["valid"]
    assert C.seed_verdict(rec("pixel", good))["valid"]
    print("[C] instrument checks and incomplete runs void a seed")

    P, F = {"valid": True, "physics": True, "holding": True, "P": {"permanence": 0.8}}, \
        {"valid": True, "physics": False, "holding": False, "P": {"permanence": 0.4}}
    X = {"valid": False}
    assert C.design_verdict({1: P, 2: P, 3: F})["passes"]
    assert not C.design_verdict({1: P, 2: F, 3: F})["passes"]
    assert C.design_verdict({1: P, 2: P, 3: X})["passes"]
    assert not C.design_verdict({1: P, 2: X, 3: X})["passes"]
    print("[D] 2 of 3 valid seeds")

    d = lambda p, m: {"passes": p, "mean_P_permanence": m}
    assert C.decide({"slotlat": d(True, 0.8), "slots": d(True, 0.85), "latent": d(False, 0.5), "pixel": d(False, 0.2)})["build"] == "slotlat"
    assert C.decide({"slotlat": d(True, 0.75), "slots": d(True, 0.86), "latent": d(False, 0.5), "pixel": d(False, 0.2)})["build"] == "slots"
    assert C.decide({"slotlat": d(False, 0.5), "slots": d(False, 0.5), "latent": d(True, 0.9), "pixel": d(False, 0.2)})["build"] == "latent"
    none = C.decide({k: d(False, 0.3) for k in C.DESIGNS})
    assert none["build"] is None and "P1b" in none["note"], none
    with tempfile.TemporaryDirectory() as tmp:
        for s in (1, 2, 3):
            os.makedirs(os.path.join(tmp, f"wmb_slotlat_s{s}"))
            with open(os.path.join(tmp, f"wmb_slotlat_s{s}", "bench.json"), "w") as fh:
                json.dump(rec("slotlat", good), fh)
        out = C.read(tmp, "wmb")
        assert out["designs"]["slotlat"]["passes"] and out["decision"]["build"] == "slotlat", out["decision"]
    print("[E] decision rule (and read() end to end)")
    print("[_wm_bench_check_smoke] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
