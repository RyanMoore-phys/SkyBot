"""`curiosity.wm_progress`, the learnable-surprise drive on WM2's own error (ASS-047 B-1; GOV-037 C-8), and its wiring.

  A. off by default: no drive object, the base drive is returned untouched, the reward fingerprint is unchanged; on, it changes
  B. two copies that know equally much earn exactly 0 (no training yet, and an untrained copy of itself)
  C. antisymmetric: swapping the two copies flips the sign, so chance differences cancel. FALSIFIER: the same pay cut at zero
     turns the same chance differences into a wage
  D. a row whose previous frame belongs to another world, and the frames after it, earn 0; the other rows still earn
  E. snapshots follow the training counter: none without training, `lag` to 2 x `lag` behind with it, and a restarted
     counter starts clean. No latch
  F. refused without WM2, and on bad settings
  G. both live stepping bodies call it, before the base scale (source check)

Run: PYTHONPATH=. python tests/curiosity/_wm_progress_smoke.py
"""
import sys
import types

sys.path.insert(0, ".")

import numpy as np
import torch

from developmental_ai.curiosity.wm_progress import WMProgress, from_config
from developmental_ai.world_model.wm2 import WM2WorldModel

torch.set_num_threads(4)
A, N, S = 3, 4, 64


def wm(seed, **kw):
    torch.manual_seed(seed)
    m = WM2WorldModel(obs_dim=3 * S * S, action_dim=A, image_size=S, **kw)
    with torch.no_grad():                                         # an untrained WM2 predicts "nothing changes": make copies differ
        m.rssm.dyn_out.weight.normal_(0, 0.3)
    return m


def play(m, drive, frames, valid_at=None):
    """The live order: WM2's surprise from its previous state, then the drive."""
    core, a = m.rssm, torch.zeros(N, A)
    drive.reset()
    with torch.no_grad():
        st, _ = core.observe_step(core.initial_state(N, "cpu"), a, m.embed(frames[0]))
        drive.pay(m, torch.zeros(N), a, frames[0], torch.zeros(N, dtype=torch.bool))
        out = []
        for t in range(1, len(frames)):
            v = torch.ones(N, dtype=torch.bool) if valid_at is None else valid_at(t)
            out.append(drive.pay(m, m.get_prediction_error(st, a, frames[t]), a, frames[t], v))
            st, _ = core.observe_step(st, a, m.embed(frames[t]))
    return torch.stack(out)


def main():
    from developmental_ai.core.developmental_loop import DevelopmentalAI as D
    g = torch.Generator().manual_seed(0)
    frames = [torch.rand(N, 3 * S * S, generator=g) for _ in range(16)]

    # A
    assert from_config({}, "wm2") is None and from_config({"wm_progress": {"enabled": False}}, "rssm_v1") is None
    s = types.SimpleNamespace(_wmp=None)
    base = torch.rand(N)
    assert D._wm_progress_reward(s, base, None, None, None) is base, "off must return the same tensor"

    def fp(cur):
        f = types.SimpleNamespace(config={"curiosity": cur}, action_dim=2, meta_action_dim=2, _FP_POLICY_KEYS=D._FP_POLICY_KEYS)
        return D._reward_fingerprint(f)[0]
    assert fp({"w": 1}) == fp({"w": 1, "wm_progress": {"enabled": False, "lag": 5}}) != fp({"w": 1, "wm_progress": {"enabled": True}})
    print("  A. off = the same tensor and the same reward fingerprint; on changes the fingerprint")

    # B
    m = wm(0)
    d = WMProgress(lag=10, warmup=2)
    d.sync(m.rssm, 0)
    assert float(play(m, d, frames).abs().max()) == 0.0
    d.sync(m.rssm, 10)                                            # a snapshot, but WM2 has not changed
    assert d._old is not d._mid and d.stats["swaps"] == 1
    p = play(m, d, frames)
    assert float(p.abs().max()) == 0.0, f"equal knowledge must earn 0, got {float(p.abs().max())}"
    print("  B. equal knowledge earns exactly 0")

    # C
    m2 = wm(1)
    ab, ba = WMProgress(lag=1, warmup=6, dead_zone=0.0), WMProgress(lag=1, warmup=6, dead_zone=0.0)
    ab._old, ab._mid, ab._mid_at = WMProgress._freeze(m2.rssm), WMProgress._freeze(m.rssm), 0
    ba._old, ba._mid, ba._mid_at = WMProgress._freeze(m.rssm), WMProgress._freeze(m2.rssm), 0
    x, y = play(m, ab, frames)[6:], play(m2, ba, frames)[6:]
    assert float((x + y).abs().max()) < 1e-4 and float(x.abs().max()) > 1e-3, (float((x + y).abs().max()), float(x.abs().max()))
    both, wage = float((x + y).mean()), float((x.clamp(min=0) + y.clamp(min=0)).mean())
    assert abs(both) < 1e-5 < 1e-3 < wage, (both, wage)
    print(f"  C. swapping the copies flips the sign (sum {both:+.1e}); FALSIFIER cut at zero, chance pays {wage:.4f} a step")

    # D
    def valid(t):
        v = torch.ones(N, dtype=torch.bool)
        v[1] = t != 9
        return v
    d = WMProgress(lag=1, warmup=3, dead_zone=0.0)
    d._old, d._mid, d._mid_at = WMProgress._freeze(m2.rssm), WMProgress._freeze(m.rssm), 0
    p = play(m, d, frames, valid)                                 # p[t-1] is the pay at frame t
    assert bool((p[8:11, 1] == 0).all()) and bool((p[8:11, 0] != 0).all()) and bool((p[11:, 1] != 0).all()), p[:, 1]
    print("  D. a new world pays 0 at the splice and until the older copy has watched it; the other streams are untouched")

    # I (2026-12-29): with wm2.scene_token the prediction reads what was felt. A copy that knows the same earns 0 only if it felt the same
    s = wm(3, proprio_dim=4, deterministic_size=16, scene_token=True)
    with torch.no_grad():
        for q in s.rssm.scene_tok.parameters():
            q.normal_(0, 1.0)
    feel, pays = [torch.randn(N, 4) for _ in frames], {}
    for told in (True, False):
        d = WMProgress(lag=1, warmup=1, dead_zone=0.0)
        d._old, d._mid, d._mid_at = WMProgress._freeze(s.rssm), WMProgress._freeze(m2.rssm), 0
        a, out = torch.zeros(N, A), []
        with torch.no_grad():
            st, _ = s.rssm.observe_step(s.rssm.initial_state(N, "cpu"), a, s.embed(frames[0], feel[0]))
            d.pay(s, torch.zeros(N), a, frames[0], None, feel[0] if told else None)
            for t in range(1, 8):
                out.append(d.pay(s, s.get_prediction_error(st, a, frames[t]), a, frames[t], None, feel[t] if told else None))
                st, _ = s.rssm.observe_step(st, a, s.embed(frames[t], feel[t]))
        pays[told] = float(torch.stack(out).abs().max())
    assert pays[True] < 1e-5 < 1e-4 < pays[False], pays
    print(f"  I. the older copy feels what WM2 feels: equal knowledge earns {pays[True]:.1e}; FALSIFIER feeling nothing, {pays[False]:.1e}")

    # E
    d = WMProgress(lag=10)
    for u in range(0, 10):
        d.sync(m.rssm, u)
    assert d.stats["swaps"] == 0
    d.sync(m.rssm, 10); first = d._mid
    d.sync(m.rssm, 19); assert d._mid is first
    d.sync(m.rssm, 20); assert d._old is first and d.stats["swaps"] == 2
    d.sync(m.rssm, 0); assert d._old is d._mid and d._mid_at == 0, "a new process restarts the counter"
    assert not any(q.requires_grad for q in d._old.parameters())
    t = wm(2)
    b = torch.rand(2, 12, 3 * S * S)
    t.train_step(b, torch.zeros(2, 12, A), torch.zeros(2, 12), torch.ones(2, 12))
    assert t.updates == 1, "WM2 counts its own optimizer steps"
    print("  E. snapshots follow WM2's own training counter; a restarted counter starts clean")

    # F
    for bad in (lambda: from_config({"wm_progress": {"enabled": True}}, "rssm_v1"), lambda: WMProgress(lag=0),
                lambda: WMProgress(dead_zone=1.0), lambda: from_config({"wm_progress": {"enabled": True, "typo": 1}}, "wm2")):
        try:
            bad()
        except (ValueError, TypeError):
            continue
        raise AssertionError("a bad setting was accepted")
    print("  F. refused under the RSSM and on bad settings")

    # H (ASS-047 5.1, 2026-12-22: the relative form paid 0.19 for a mastered picture)
    pays = {}
    for unit in ("typical", "relative"):
        d = WMProgress(lag=1, warmup=1, dead_zone=0.0, unit=unit)
        d._old, d._mid, d._mid_at = WMProgress._freeze(m2.rssm), WMProgress._freeze(m.rssm), 0
        play(m, d, frames)                                        # an ordinary world sets the typical size
        d._state = None
        tiny = lambda e: torch.full((N,), e)
        real = d._old.observe_step
        d._old.observe_step = lambda s, a, o: (real(s, a, o)[0], {"surprise": tiny(2e-3 * scale)})
        scale = max(d._err_sum / max(1, d._err_n), 1e-9)
        z = torch.zeros(N, A)
        for t in range(3):
            out = d.pay(m, tiny(1e-3 * scale), z, frames[t].reshape(N, -1))
        pays[unit] = float(out.mean())
    assert 0 < pays["typical"] < 0.01 < 0.3 < pays["relative"], pays
    print(f"  H. halving a tiny error pays {pays['typical']:.4f}; FALSIFIER the relative form pays {pays['relative']:.2f}")

    # G
    src = open("developmental_ai/core/developmental_loop.py").read()
    call = "intrinsic = self._wm_progress_reward(intrinsic, _fr, _ex_tensor, next_obs_t, step_infos)\n            # ICM BASE SCALE"
    assert src.count(call) == 2, "both stepping bodies must call it, before the base scale"
    print("  G. wired in both stepping bodies")
    print("[wm-progress-smoke] ALL PASS")


if __name__ == "__main__":
    main()
