"""Contracts for the WM2 reference bench (tools/devworld/wm_bench.py; GOV-037 P1, ASS-046). CPU, synthetic data, no MuJoCo.

A  every design builds, takes a training step with a finite loss, and its effect counter is present
B  one readout on a tiny synthetic clip set returns every registered measure (VoE, D0b, hidden probe) for every design
C  occluded(): a ball fully behind a screen is hidden; at the screen's edge or in the open it is not; in_open(): in view
   and clear of every screen
D  voe_rates(): the share of pairs whose impossible clip is more surprising in the window, per event and overall
E  hidden_probe(): reads a hidden ball's colour and speed from a state that holds them, NOT from pure noise (falsifier)
F  the presence gate: a slot whose evidence share is far below the gate scale keeps its prediction; far above, it updates
G  slot_space_err() (ASS-046 7.1 fix): bounded (<= 4) and finite on huge predictions against near-constant targets, where
   the first loss (divided by the target variance, floor 1e-4) exceeds 1e6 (falsifier)
H  --stream (ASS-046 section 8): training windows come from the stream, not the D0 training clips (all-zero stream ->
   all-zero training input; without it the input is the D0 clips); a stream of the wrong clip shape is refused
I  --target motion (ASS-046 section 9, GOV-037 C-3b): the default `colour` leaves the slot designs' loss and readout
   unchanged (same seed, same numbers); `motion` makes the target the frame change (a still clip is 0.5 everywhere, a
   moving square changes only where it moved), changes the slot designs' loss (falsifier: it must differ from `colour`
   on moving input), is refused for `pixel` and `latent`, and train() records it in bench.json
"""
from __future__ import annotations

import os
import sys
import tempfile
import types

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "devworld"))
import wm_bench as W  # noqa: E402
import torch  # noqa: E402


def tiny_data(rng):
    T = 40
    fr = lambda n: rng.integers(0, 255, (n, T, 64, 64, 3), dtype=np.uint8)
    ev = np.array(["permanence", "continuity", "gravity", "support"])
    data = {"train_frames": fr(4), "train_event": ev, "probe_possible": fr(5), "probe_impossible": fr(5),
            "probe_event": np.array(list(W.EVENTS)), "probe_onset": np.array([20, 15, 1, 18, 1]),
            "novel_possible": fr(3), "novel_impossible": fr(3), "novel_event": np.array(list(W.NOVEL_EVENTS)),
            "novel_onset": np.array([20, 1, 1])}
    data["train_x"] = np.tile(np.linspace(-1.2, 1.0, T, dtype=np.float32), (4, 1))
    data["probe_x"] = np.tile(np.linspace(-1.2, 1.0, T, dtype=np.float32), (5, 1))
    data.update(train_col=np.array([0, 1, 2, 3]), probe_col=np.array([0, 1, 2, 3, 0]),
                train_vx=np.array([1.0, 1.2, 0, 0], np.float32), probe_vx=np.array([1.1, 0, 0, 1.25, 0], np.float32))
    data["train_hidden_idx"] = np.array([0, 1])
    return data


def main() -> int:
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    np.random.seed(0)
    data = tiny_data(rng)
    x = torch.as_tensor(data["train_frames"][:2, :20]).float().div(255).movedim(-1, -3)

    counters = {"pixel": "kl", "latent": "emb_std", "slots": "slots_used", "slotlat": "w_rec"}
    for kind in W.MODELS:
        m = W.build(kind)
        loss, info = m.run(x, train=True, K=8, frac=0.5)
        assert torch.isfinite(loss), (kind, loss)
        loss.backward()
        assert counters[kind] in info, (kind, info)
    print("[A] every design trains one step; effect counters present")

    for kind in W.MODELS:
        r = W.readout(W.build(kind), data, "cpu", 0)
        assert set(r["voe_primary"]) == set(W.EVENTS) | {"all"}, r["voe_primary"]
        assert set(r["d0b_primary"]) == set(W.NOVEL_EVENTS) | {"all"}, r["d0b_primary"]
        assert {"colour_acc", "speed_r2", "x_r"} <= set(r["probe"]["hidden"]), r["probe"]
        assert r["probe"]["visible"] is not None, r["probe"]
        assert "probe_pixels" not in r, "the raw-pixel reference is read only at step 0"
    r0 = W.readout(W.build("pixel"), data, "cpu", 0, step=0)
    assert r0["probe_pixels"]["visible"] is not None and W.raw_states(data["train_frames"]).shape == (4, 40, 1, 768)
    print("[B] readout returns VoE, D0b and the hidden probe for every design")

    hid = W.occluded("permanence", np.array([0.0, 0.2, -0.5, 0.12]))
    assert hid.tolist() == [True, False, False, True], hid
    hid = W.occluded("continuity", np.array([-0.45, 0.0, 0.45]))
    assert hid.tolist() == [True, False, True], hid
    assert not W.occluded("gravity", np.array([0.0])).any()
    op = W.in_open("permanence", np.array([-1.2, -0.8, -0.3, 0.0, 0.5]))
    assert op.tolist() == [False, True, False, False, True], op
    print("[C] occluded(): behind the screen only")

    sp = np.zeros((4, 40))
    si = np.zeros((4, 40))
    si[0, 20:30] = 1.0
    si[1, 20:30] = -1.0
    si[2, 5:15] = 1.0
    r = W.voe_rates(sp, si, np.array([20, 20, 5, 30]), np.array(["a", "a", "b", "b"]))
    assert r == {"a": 0.5, "b": 0.5, "all": 0.5}, r
    print("[D] voe_rates(): per event and overall")

    n, T = 16, 40
    ev = np.array(["permanence", "continuity"] * (n // 2))
    xs = np.stack([np.linspace(-1.2 + 0.05 * (i % 3), 1.0, T) for i in range(n)]).astype(np.float32)
    col, vx = rng.integers(0, 4, n), rng.uniform(1.0, 1.3, n).astype(np.float32)
    feat = np.concatenate([np.repeat(np.eye(4)[col][:, None], T, 1), np.repeat(vx[:, None, None], T, 1),
                           xs[..., None]], -1).astype(np.float32)
    good = feat[:, :, None]                                                                    # [n,T,1 item,6]
    noise = rng.normal(size=good.shape).astype(np.float32)
    lab = lambda idx: {"x": xs[idx], "col": col[idx], "vx": vx[idx]}
    tr, te = np.arange(12), np.arange(12, 16)
    pg = W.hidden_probe(good[tr], lab(tr), ev[tr], good[te], lab(te), ev[te], "cpu", 0)["hidden"]
    pn = W.hidden_probe(noise[tr], lab(tr), ev[tr], noise[te], lab(te), ev[te], "cpu", 0)["hidden"]
    assert pg["colour_acc"] > 0.9 and pg["speed_r2"] > 0.8, pg
    assert pn["colour_acc"] < 0.6 and pn["speed_r2"] < 0.3, pn
    print(f"[E] hidden_probe(): hidden ball read from a state that holds it {pg}; not from noise {pn} (falsifier)")

    m = W.build("slots")
    f = m.features(x[:1, 0])
    init = torch.randn(1, 5, 64)
    with torch.no_grad():
        m.tau.fill_(np.log(1e6))
        kept, _ = m.attend(f, init)
        m.tau.fill_(np.log(1e-6))
        moved, _ = m.attend(f, init)
    assert (kept - init).abs().max() < 1e-4, float((kept - init).abs().max())
    assert (moved - init).abs().max() > 1e-2, float((moved - init).abs().max())
    print("[F] presence gate: no evidence keeps the prediction; evidence updates it")

    tgt = torch.ones(4, 5, 64) + 1e-5 * torch.randn(4, 5, 64)
    big = 1e6 * torch.randn(4, 5, 64)
    new = float(W.slot_space_err(big, tgt))
    old = float(((big - tgt) ** 2).mean() / (tgt.var(dim=(0, 1)).mean() + 1e-4))
    assert np.isfinite(new) and new <= 4.0 + 1e-3, new
    assert old > 1e6, old
    a_, b_ = torch.randn(2, 5, 64), torch.randn(2, 5, 64)
    assert abs(float(W.slot_space_err(7 * a_, 7 * b_)) - float(W.slot_space_err(a_, b_))) < 1e-3
    print(f"[G] slot_space_err(): bounded {new:.3f} where the first loss gave {old:.3g} (falsifier); scale-free")

    with tempfile.TemporaryDirectory() as td:
        clips, novel, pos = (os.path.join(td, n) for n in ("c.npz", "n.npz", "p.npz"))
        np.savez(clips, **{k: data[k] for k in ("train_frames", "train_event", "probe_possible", "probe_impossible",
                                                 "probe_event", "probe_onset")})
        np.savez(novel, probe_possible=data["novel_possible"], probe_impossible=data["novel_impossible"],
                 probe_event=data["novel_event"], probe_onset=data["novel_onset"])
        np.savez(pos, **{f"{sp}_{k}": data[f"{sp}_{k}"] for sp in ("train", "probe") for k in ("x", "col", "vx")})
        zero = os.path.join(td, "zero.npy")
        np.save(zero, np.zeros((6, 40, 64, 64, 3), np.uint8))
        bad = os.path.join(td, "bad.npy")
        np.save(bad, np.zeros((6, 40, 32, 32, 3), np.uint8))
        seen, real_build = [], W.build

        def spy_build(kind, **kw):
            m = real_build(kind, **kw)
            run = m.run

            def spy_run(self, x, **kw):
                if kw.get("train"):
                    seen.append(float(x.abs().sum()))
                return run(x, **kw)
            m.run = types.MethodType(spy_run, m)
            return m
        W.build = spy_build
        try:
            def go(name, stream):
                ns = types.SimpleNamespace(model="latent", seed=1, clips=clips, novel=novel, pos=pos, steps=3, evals="0",
                                           batch=2, window=20, K=8, lr=3e-4, cpu=True, stream=stream, target="colour",
                                           out=os.path.join(td, name))
                return W.train(ns)
            seen.clear()
            assert go("s", zero) == 0 and seen and max(seen) == 0.0, seen
            with open(os.path.join(td, "s", "bench.json")) as fh:
                assert __import__("json").load(fh)["stream"]["clips"] == 6
            seen.clear()
            assert go("d", None) == 0 and min(seen) > 0.0, seen
            try:
                go("b", bad)
                raise AssertionError("a wrong-shape stream was accepted")
            except SystemExit:
                pass
        finally:
            W.build = real_build
    print("[H] --stream: training reads the stream (all-zero input) and not the D0 clips; wrong shape refused")

    # I: the motion target
    still = torch.rand(1, 1, 3, 32, 32).expand(2, 6, 3, 32, 32)
    assert torch.equal(W.pixel_targets(still, "colour"), still)
    assert torch.allclose(W.pixel_targets(still, "motion"), torch.full_like(still, 0.5)), "a still clip has no change"
    mv = torch.zeros(1, 3, 3, 32, 32)
    mv[0, 0, :, 4:8, 4:8] = 1.0
    mv[0, 1, :, 4:8, 6:10] = 1.0
    mv[0, 2] = mv[0, 1]
    tg = W.pixel_targets(mv, "motion")
    ch = (tg[0, 1] - 0.5).abs().sum(0) > 0
    assert ch[4:8, 4:6].all() and ch[4:8, 8:10].all() and not ch[4:8, 6:8].any() and ch.sum() == 16, "change where it moved"
    assert torch.allclose(tg[0, 2], torch.full_like(tg[0, 2], 0.5)) and torch.allclose(tg[0, 0], torch.full_like(tg[0, 0], 0.5))
    xm = torch.as_tensor(data["train_frames"][:2, :20]).float().div(255).movedim(-1, -3)
    for kind in ("slots", "slotlat"):
        torch.manual_seed(3); np.random.seed(3)
        a_ = W.build(kind)
        la, _ = a_.run(xm, train=True, K=8, frac=0.5)
        torch.manual_seed(3); np.random.seed(3)
        b_ = W.build(kind, target="colour")
        lb, _ = b_.run(xm, train=True, K=8, frac=0.5)
        assert float(la) == float(lb), (kind, float(la), float(lb))
        torch.manual_seed(3); np.random.seed(3)
        c_ = W.build(kind, target="motion")
        lc, _ = c_.run(xm, train=True, K=8, frac=0.5)
        assert torch.isfinite(lc) and float(lc) != float(la), (kind, float(lc), float(la))
        ra, rc = a_.run(xm, train=False), c_.run(xm, train=False)
        assert not torch.allclose(ra["primary"], rc["primary"]), "the motion surprise reads the change, not the colour"
    for kind in ("pixel", "latent"):
        try:
            W.build(kind, target="motion")
            raise AssertionError(f"{kind} accepted --target motion")
        except ValueError:
            pass
    with tempfile.TemporaryDirectory() as td:
        clips, novel, pos = (os.path.join(td, n) for n in ("c.npz", "n.npz", "p.npz"))
        np.savez(clips, **{k: data[k] for k in ("train_frames", "train_event", "probe_possible", "probe_impossible",
                                                 "probe_event", "probe_onset")})
        np.savez(novel, probe_possible=data["novel_possible"], probe_impossible=data["novel_impossible"],
                 probe_event=data["novel_event"], probe_onset=data["novel_onset"])
        np.savez(pos, **{f"{sp}_{k}": data[f"{sp}_{k}"] for sp in ("train", "probe") for k in ("x", "col", "vx")})
        ns = types.SimpleNamespace(model="slots", seed=1, clips=clips, novel=novel, pos=pos, steps=2, evals="0",
                                   batch=2, window=20, K=8, lr=3e-4, cpu=True, stream=None, target="motion",
                                   out=os.path.join(td, "m"))
        assert W.train(ns) == 0
        with open(os.path.join(td, "m", "bench.json")) as fh:
            assert __import__("json").load(fh)["target"] == "motion"
    print("[I] --target motion: colour default unchanged; motion = frame change; loss differs; refused off slots; recorded")
    print("[_wm_bench_smoke] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
