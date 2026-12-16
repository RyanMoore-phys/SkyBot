"""Contracts for the WM2 reference bench (tools/devworld/wm_bench.py; GOV-037 P1, ASS-046). CPU, synthetic data, no MuJoCo.

A  every design builds, takes a training step with a finite loss, and its effect counter is present
B  one readout on a tiny synthetic clip set returns every registered measure (VoE, D0b, hidden probe) for every design
C  occluded(): a ball fully behind a screen is hidden; at the screen's edge or in the open it is not
D  voe_rates(): the share of pairs whose impossible clip is more surprising in the window, per event and overall
E  hidden_probe(): reads x from a state that carries it (R^2 > 0.9) and NOT from a state of pure noise (falsifier, < 0.3)
F  the presence gate: a slot whose evidence share is far below the gate scale keeps its prediction; far above, it updates
"""
from __future__ import annotations

import os
import sys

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
        assert {"visible", "hidden", "hidden_permanence", "hidden_continuity"} <= set(r["probe"]), r["probe"]
    print("[B] readout returns VoE, D0b and the hidden probe for every design")

    hid = W.occluded("permanence", np.array([0.0, 0.2, -0.5, 0.12]))
    assert hid.tolist() == [True, False, False, True], hid
    hid = W.occluded("continuity", np.array([-0.45, 0.0, 0.45]))
    assert hid.tolist() == [True, False, True], hid
    assert not W.occluded("gravity", np.array([0.0])).any()
    print("[C] occluded(): behind the screen only")

    sp = np.zeros((4, 40))
    si = np.zeros((4, 40))
    si[0, 20:30] = 1.0
    si[1, 20:30] = -1.0
    si[2, 5:15] = 1.0
    r = W.voe_rates(sp, si, np.array([20, 20, 5, 30]), np.array(["a", "a", "b", "b"]))
    assert r == {"a": 0.5, "b": 0.5, "all": 0.5}, r
    print("[D] voe_rates(): per event and overall")

    n, T = 6, 40
    xs = np.tile(np.linspace(-1.2, 1.0, T, dtype=np.float32), (n, 1)) + rng.normal(0, 0.02, (n, T)).astype(np.float32)
    good = np.stack([xs, rng.normal(size=(n, T)).astype(np.float32)], -1)[:, :, None]       # [n,T,1,2], item 1
    noise = rng.normal(size=(n, T, 1, 2)).astype(np.float32)
    ev = np.array(["permanence"] * 3 + ["continuity"] * 3)
    pg = W.hidden_probe(good[:4], xs[:4], ev[[0, 1, 3, 4]], good[[2, 5]], xs[[2, 5]], ev[[2, 5]], "cpu", 0)
    pn = W.hidden_probe(noise[:4], xs[:4], ev[[0, 1, 3, 4]], noise[[2, 5]], xs[[2, 5]], ev[[2, 5]], "cpu", 0)
    assert pg["visible"] > 0.9 and pn["visible"] < 0.3, (pg, pn)
    print(f"[E] hidden_probe(): carries x {pg['visible']}, noise {pn['visible']} (falsifier)")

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
    print("[_wm_bench_smoke] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
