"""Contracts for P-C, novelty versus violation by habituation rate (tools/devworld/wm_bench_habituate.py; GOV-038 3.4.1,
amended after two independent reviews before any read: 3.4.1, 3.4.2). CPU, synthetic, except G (MuJoCo, when it can render here).

A  habituate() returns a changed COPY; the original is bit-identical; 0 steps changes nothing; the same seed REPEATS
   EXACTLY whatever numpy's global state (review finding 4; FALSIFIER: another seed differs); checkpoints are reported
   and reading at them does not change the end weights
B  habituating to a clip family lowers the model's surprise on a held-out clip of that family; FALSIFIER: 0 steps -> 0
I  BASELINE-ONLY FALSIFIER (reviews 3.4.1 2, 3.4.2 2): two lawful clips that differ in starting surprise AND in their
   family's reachable floor, decaying at the same rate, give D = 0 with each family's own floor; FALSIFIERS: one shared
   floor and the old ratio `drop` give D != 0; a clip already at its floor counts as absorbed (no pair dropped)
C  the rule in counts (3.4.2): 14 of 20 with exactly 4 above the untrained model PASSES; FALSIFIERS: 13, untrained
   within 3, mean D under the A/A floor, either family not habituated in-sample, models over different pairs all fail
D  object-space surprise: 0 when the prediction equals the inferred slots; an empty slot counts for nothing
E  summarise(): registered runs only; P-C needs support AND gravity; an unmeasurable permanence does NOT sink it
   (finding 5)
H  merge: parts combine per run; a (run, event) read twice and parts with other settings are refused; a missing
   registered event fails the exit code; no overwrite
F  the command line reads a just-trained run end to end with the familiar set and writes every field
G  render (MuJoCo): both families, onsets, the renderer check on BOTH variants
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, "..", "..", "tools", "devworld")
sys.path.insert(0, TOOLS)
sys.path.insert(0, HERE)
import wm_bench as W  # noqa: E402
import wm_bench_habituate as H  # noqa: E402
from _wm_bench_smoke import tiny_data  # noqa: E402


def square_clips(n, T=12, seed=0):
    """A bright square moving right across a dark field: one simple, learnable family."""
    rng = np.random.default_rng(seed)
    fr = np.zeros((n, T, 64, 64, 3), np.uint8)
    for i in range(n):
        y, x0, v = rng.integers(10, 40), rng.integers(0, 10), rng.integers(2, 4)
        for t in range(T):
            x = min(x0 + v * t, 52)
            fr[i, t, y:y + 12, x:x + 12] = 230
    return fr


def stats(n_pos=14, readable=20, mean_D=0.10, aa_floor=0.02, ins_tw=0.5, ins_im=0.5):
    return {"n_pos": n_pos, "readable": readable, "mean_D": mean_D, "aa_floor": aa_floor,
            "insample_drop_twin": ins_tw, "insample_drop_imp": ins_im}


def un(n_pos=10, readable=20, mean_D=0.0):
    return stats(n_pos=n_pos, readable=readable, mean_D=mean_D)


def weights(m):
    return torch.cat([p.detach().flatten() for p in m.parameters()])


def main() -> int:
    torch.manual_seed(0)
    torch.set_num_threads(2)
    m = W.build("slots")
    before = {k: v.clone() for k, v in m.state_dict().items()}
    fam = square_clips(6)
    c = H.habituate(m, fam, "cpu", steps=2, seed=1, K=4, batch=2, window=10)
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items()), "original changed"
    assert any(not torch.equal(before[k], v) for k, v in c.state_dict().items()), "copy did not change"
    z = H.habituate(m, fam, "cpu", steps=0, seed=1)
    assert all(torch.equal(before[k], v) for k, v in z.state_dict().items())
    np.random.seed(123)
    c2 = H.habituate(m, fam, "cpu", steps=2, seed=1, K=4, batch=2, window=10)
    assert torch.equal(weights(c), weights(c2)), "same seed did not repeat"
    c3 = H.habituate(m, fam, "cpu", steps=2, seed=2, K=4, batch=2, window=10)
    assert not torch.equal(weights(c), weights(c3)), "falsifier: another seed should differ"
    seen = []
    c4 = H.habituate(m, fam, "cpu", steps=3, seed=1, K=4, batch=2, window=10, checks=(1, 3),
                     on_check=lambda s, mm: (seen.append(s), H.surprise(mm, fam[:2], "cpu", 7)))
    c5 = H.habituate(m, fam, "cpu", steps=3, seed=1, K=4, batch=2, window=10)
    assert seen == [1, 3] and torch.equal(weights(c4), weights(c5)), seen
    print("[A] habituate: a changed copy; original bit-identical; repeats exactly; readings do not move the end weights")

    held = square_clips(4, seed=99)
    on = np.full(4, 2)
    s0 = H.window_means(H.surprise(m, held, "cpu", 1)["primary"], on)
    hab = H.habituate(m, fam, "cpu", steps=25, seed=1, K=4, lr=2e-3, batch=4, window=10)
    s1 = H.window_means(H.surprise(hab, held, "cpu", 1)["primary"], on)
    d = H.drop(s0, s1)
    assert float(np.mean(d)) > 0.0, (s0, s1)
    s_same = H.window_means(H.surprise(z, held, "cpu", 1)["primary"], on)
    assert np.all(H.drop(s0, s_same) == 0.0)
    print(f"[B] habituation lowers the family's held-out surprise (mean drop {float(np.mean(d)):.3f}); 0 steps -> 0")

    rate = 0.02
    f_tw, f_im = 0.03, 0.004                         # each family's own floor, unlike each other and unlike D0's f
    before_tw, before_im = np.full(20, 0.10), np.full(20, 0.02)          # the twin starts 5x higher, same law
    curve = lambda b, fl: [fl + (b - fl) * np.exp(-rate * s) for s in H.CHECKS]
    curves = {("novel", "a"): curve(before_tw, f_tw), ("novel", "b"): curve(before_tw, f_tw),
              ("impossible", "a"): curve(before_im, f_im), ("impossible", "b"): curve(before_im, f_im)}
    st = H.pair_stats(before_tw, before_im, curves, f_tw, f_im)
    assert st["readable"] == 20 and abs(st["mean_D"]) < 1e-9 and st["n_pos"] == 0, st
    shared = H.pair_stats(before_tw, before_im, curves, 0.01, 0.01)     # FALSIFIER: one floor for both families
    assert abs(shared["mean_D"]) > 0.02, shared
    old_D = np.mean([H.drop(before_tw, a) - H.drop(before_im, b)
                     for a, b in zip(curve(before_tw, f_tw), curve(before_im, f_im))])
    assert abs(old_D) > 0.05, old_D
    assert H.removed(np.array([0.0105]), np.array([0.5]), 0.01)[0] == 1.0      # already at its floor: absorbed
    assert H.removed(np.array([0.02]), np.array([0.0]), 0.01)[0] == 2.0        # clipped
    st2 = H.pair_stats(np.full(20, 0.0105), before_im, {k: (v if k[0] == "impossible" else [np.full(20, 0.0105)] * 4)
                                                       for k, v in curves.items()}, 0.01, f_im)
    assert st2["absorbed_twin"] == 20 and st2["readable"] == 20 and st2["n_pos"] == 20, st2
    print(f"[I] family floors: same law, 5x start, different floors -> D = {st['mean_D']}; FALSIFIERS: one shared floor "
          f"gives {shared['mean_D']}, the old ratio {old_D:.3f}; a twin already at its floor counts as absorbed (pairs kept)")

    ok = H.event_verdict(stats(), un(10))
    assert ok == {"valid": True, "violation": True}, ok
    assert H.event_verdict(stats(n_pos=15), un(11))["violation"]                     # exactly 4 above: passes
    for tr, u in ((stats(n_pos=13), un(5)), (stats(), un(11)), (stats(mean_D=0.03), un(10, mean_D=0.02))):
        assert not H.event_verdict(tr, u)["violation"], (tr, u)
    assert H.event_verdict(stats(ins_im=0.1), un(10)) == {"valid": False, "violation": False}
    assert H.event_verdict(stats(ins_tw=0.1), un(10)) == {"valid": False, "violation": False}
    assert not H.event_verdict(stats(), un(10, readable=19))["violation"]            # models must cover the same pairs
    print("[C] rule in counts: 14 of 20 and 4 above untrained pass (exact edges); 13, untrained close, under the A/A "
          "floor, no in-sample habituation on either family fail")

    class Stub:
        def parameters(self):
            yield torch.zeros(1)

        def step(self, s):
            return s
    stt = np.zeros((1, 3, 2, 4), np.float32)
    mass = np.ones((1, 3, 2), np.float32) * 0.5
    assert np.all(H.object_surprise(Stub(), stt, mass) == 0.0)
    st2 = stt.copy()
    st2[0, 2, 1] = 3.0
    m0 = mass.copy()
    m0[0, :, 1] = 0.0
    assert np.all(H.object_surprise(Stub(), st2, m0) == 0.0)
    o = H.object_surprise(Stub(), st2, mass)
    assert o[0, 2] > 0 and o[0, 1] == 0.0 and o[0, 0] == 0.0, o
    print("[D] object surprise: 0 when predicted; an empty slot counts for nothing (falsifier: with a share it counts)")

    good = {"primary": {"valid": True, "violation": True}, "object": {"valid": True, "violation": False}}
    bad = {"primary": {"valid": True, "violation": False}, "object": {"valid": True, "violation": False}}
    invalid = {"primary": {"valid": False, "violation": False}, "object": {"valid": False, "violation": False}}
    evs = ("support", "gravity", "solidity", "permanence")
    run = lambda sup, gra, perm=bad: {"valid": True, "events": {"support": {"verdict": sup}, "gravity": {"verdict": gra},
                                                                "solidity": {"verdict": bad},
                                                                "permanence": {"verdict": perm}}}
    runs = {"a": run(good, good, invalid), "b": run(good, good, invalid), "c": run(bad, bad), "x": run(good, good)}
    s = H.summarise(runs, evs, {"a", "b", "c"})
    assert s["P_C_measure_works"] and s["by_event"]["support"]["primary"] == {"runs": 3, "valid": 3, "violation": 2}
    assert not s["measurable"]["permanence"] and s["measurable"]["solidity"] and not s["reads_as_violation"]["solidity"]
    assert not H.summarise({k: run(good, bad) for k in "abc"}, evs, set("abc"))["P_C_measure_works"]
    assert not H.summarise(runs, evs, {"c", "x"})["P_C_measure_works"]
    print("[E] summarise: registered runs only; needs support AND gravity; an unmeasurable permanence does not sink it")

    with tempfile.TemporaryDirectory() as td:
        def part(name, ev, verdict, steps=200, tag=""):
            p = os.path.join(td, f"pc_{name}_{ev}{tag}.json")
            json.dump({"steps": steps, "checks": [25, 50, 100, 200], "batch": 8, "window": 20, "hab": "h.npz",
                       "hab_sha256": "0" * 64, "device": "cpu", "runs": {name: {"valid": True, "seed": 4,
                                                        "events": {ev: {"verdict": verdict}}}}}, open(p, "w"))
            return p
        ps = [part(n, ev, good) for n in ("a", "b") for ev in ("support", "gravity")] + [part("a", "solidity", bad)]
        mres = H.merge(ps, ["a", "b"], ("support", "gravity", "solidity"))
        assert set(mres["runs"]["a"]["events"]) == {"support", "gravity", "solidity"}, mres["runs"]["a"]
        assert mres["missing"] == ["b:solidity"] and mres["runs"]["a"]["seed"] == 4
        assert mres["summary"]["by_event"]["support"]["primary"]["violation"] == 2
        for extra in (part("a", "support", good, tag="_again"), part("b", "solidity", good, steps=100)):
            try:
                H.merge(ps + [extra], ["a", "b"], ("support", "gravity", "solidity"))
                raise AssertionError(f"merge accepted {extra}")
            except SystemExit:
                pass
        out = os.path.join(td, "m.json")
        cmd = [sys.executable, os.path.join(TOOLS, "wm_bench_habituate.py"), "merge", *ps, "--registered", "a,b",
               "--events", "support,gravity,solidity", "--out", out]
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 4 and json.load(open(out))["missing"] == ["b:solidity"], (r.returncode, r.stderr[-500:])
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode != 0 and "refuse" in (r.stderr + r.stdout)
    print("[H] merge: combines per run; a double read and other settings refused; missing fails the exit; no overwrite")

    rng = np.random.default_rng(0)
    data = tiny_data(rng)
    with tempfile.TemporaryDirectory() as td:
        clips, novel, pos = (os.path.join(td, f) for f in ("c.npz", "n.npz", "p.npz"))
        np.savez(clips, **{k: data[k] for k in ("train_frames", "train_event", "probe_possible", "probe_impossible",
                                                 "probe_event", "probe_onset")})
        np.savez(novel, probe_possible=data["novel_possible"], probe_impossible=data["novel_impossible"],
                 probe_event=data["novel_event"], probe_onset=data["novel_onset"])
        np.savez(pos, **{f"{sp}_{k}": data[f"{sp}_{k}"] for sp in ("train", "probe") for k in ("x", "col", "vx")})
        rdir = os.path.join(td, "wmbc_slots_s1")
        ns = types.SimpleNamespace(model="slots", seed=1, clips=clips, novel=novel, pos=pos, steps=2, evals="0",
                                   batch=2, window=20, K=8, lr=3e-4, cpu=True, stream=None, target="colour", out=rdir)
        assert W.train(ns) == 0
        n, T = 3, 40
        tw = rng.integers(0, 255, (n, T, 64, 64, 3), dtype=np.uint8)
        im = tw.copy()
        im[:, 5:, 20:40, 20:40] = 255 - im[:, 5:, 20:40, 20:40]
        pf = os.path.join(td, "pairs.npz")
        np.savez(pf, probe_possible=tw, probe_impossible=im, probe_event=np.array(["support"] * n),
                 probe_onset=np.full(n, 5))
        hf = os.path.join(td, "hab.npz")
        np.savez(hf, support_novel=tw[:2], support_impossible=im[:2], meta=np.array(json.dumps({"n": 2})))
        out = os.path.join(td, "pc.json")
        cmd = [sys.executable, os.path.join(TOOLS, "wm_bench_habituate.py"), "read", td, "--runs", "wmbc_slots_s1",
               "--hab", hf, "--pairs", pf, "--familiar", clips, "--steps", "2", "--cpu"]
        r = subprocess.run(cmd + ["--events", "support", "--out", out], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-3000:]
        res = json.load(open(out))
        assert res["checks"] == [2] and not os.path.exists(out + ".part")
        ev = res["runs"]["wmbc_slots_s1"]["events"]["support"]
        for ch in ("primary", "object"):
            for side in ("trained", "untrained"):
                assert set(ev[side][ch]) >= {"familiar_f", "insample_drop_twin", "insample_drop_imp", "plain_share",
                                             "habituated_share", "readable", "n_pos", "mean_D", "aa_floor",
                                             "r_D_vs_log_excess_ratio", "floor_twin", "floor_imp", "absorbed_twin"}, ev[side][ch]
            assert set(ev["verdict"][ch]) == {"valid", "violation"}
        r = subprocess.run(cmd + ["--events", "support", "--out", out], capture_output=True, text=True)
        assert r.returncode != 0
        r = subprocess.run(cmd + ["--events", "solidity", "--out", os.path.join(td, "o2.json")], capture_output=True,
                           text=True)
        assert r.returncode != 0 and "no probe pairs" in (r.stderr + r.stdout)
        print("[F] command line: end-to-end read with the familiar set, every field; refuses missing pairs, overwriting")

        try:
            import voe_scenes as V
            V.make_clip("support", "novel", H.HAB_SEED0)
            can_render, why = True, ""
        except Exception as e:                                  # no GL here: the render job checks itself on main
            can_render, why = False, repr(e)[:120]
        if can_render:
            ho = os.path.join(td, "h.npz")
            chk = {"solidity": {v: (V.make_clip("solidity", v, 900000)["frames"], 900000)
                                for v in ("novel", "impossible")}}
            meta = H.render(ho, 1, events=("solidity",), check=chk)
            zz = np.load(ho)
            assert zz["solidity_novel"].shape == (1, 40, 64, 64, 3) and zz["solidity_impossible"].shape[0] == 1
            assert int(zz["solidity_novel_onset"][0]) > 0 and meta["hab_seed0"] == H.HAB_SEED0
            assert set(meta["renderer_check"]) == {"solidity_novel", "solidity_impossible"}, meta
            assert all(c["max_level"] <= 2 for c in meta["renderer_check"].values()), meta
            print(f"[G] render: both families, onsets, renderer check on both variants {meta['renderer_check']}")
        else:
            print(f"[G] SKIPPED here (cannot render: {why}); the render job on main records its own check")
    print("[wm-bench-habituate] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
