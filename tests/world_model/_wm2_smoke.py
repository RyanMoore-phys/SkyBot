"""Contracts for WM2 (developmental_ai/world_model/wm2.py; GOV-037 5.3 step 1). CPU, synthetic, minutes.

A  adapter shapes at the LIVE frame size (128 x 128 RGB rows): initial_state, embed, observe_step, get_latent
   (latent_dim = deterministic_size + K x 64), imagine_step, imagine_trajectory, decoder (flat 128 x 128), reward head
B  the bench `slots` machinery is carried over exactly: a bench SlotModel's state_dict loads into the core (only the
   added action/scene parameters are missing; nothing unexpected) and features / attend / step / decode then give the
   bench's outputs bit for bit (action token off)
C  deep copy (the async trainer's copy) and a state_dict round trip reproduce the outputs exactly
D  it learns: on a toy clip set (a square moving at a fixed speed) the training loss falls by at least half in 40 steps,
   and the trained model's one-step surprise on a held-out clip is below the untrained one's
E  FALSIFIER of the action token: once the dynamics are not the zero start, the prediction depends on the action with
   the token on, and not at all with it off
F  the surprise observe_step reports equals get_prediction_error for the same transition (one definition, C-5)
G  is_first resets a row's state inside a sequence: that row's states equal an unroll started fresh at that frame
H  world_model.kind: unset reads rssm_v1, an unknown kind is refused; the wm2 overrides switch the RSSM-only keys off
   and report each change, and (FALSIFIER) change NOTHING under rssm_v1
I  only the first proprio_dim body columns are read: changing a later column (an image field) changes nothing
J  a reset that writes ZEROS (the lifelong death_reset) restarts from the learned start slots: the slots stay distinct
   (FALSIFIER: identical zero slots stay identical copies), a zeroed row behaves exactly as initial_state, and `init`
   receives gradient in training
K  the RF-0 terminal step, carry-across-death and cross-episode windows are refused when switched on, allowed off
L  P-D hidden-object memory (GOV-038): occlusion_p 0 (the default) trains exactly as before (same loss, same weights after
   a step, same seed); with occlusion_p 1 every training sequence has a gap of occlusion_len frames in which the slots
   equal their prediction (FALSIFIER: with the frame seen they differ), the gap lies inside the window, and evaluation
   (eval mode) never withholds a frame
M  ASS-013 section 51 (CodeRabbit on PR #4): (1) growth.build_from_arch rebuilds a WM2 from its own arch record (strict
   state_dict load) and refuses resizing it; an RSSM-kind record still builds the RSSM; (2) keep_other_kind moves a world
   model of ANOTHER kind (and its record) aside, never deletes, picks a suffix where NEITHER name exists, reads the kind
   from the weights when the record is missing or unreadable, keeps a record left without weights, and (FALSIFIER) moves
   nothing when the kind matches or the folder is empty; (3) both fleet resets clear the WM2 frame cache; the save calls
   keep_other_kind, then writes the record, then the weights (source check: a loop is too heavy to build here)
O  wm2.lean (GOV-037 5.7): pictures drawn again instead of kept: the same loss and weights to the last bit, far fewer numbers kept
"""
from __future__ import annotations

import copy
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "devworld"))
from developmental_ai.world_model.wm2 import WM2WorldModel  # noqa: E402

S, A, P = 128, 6, 4
OBS = 3 * S * S


def clips(n, T, rng, speed=4):
    """A bright square moving right at `speed` px a frame on a dark field, flat CHW [0, 1] rows."""
    out = np.zeros((n, T, 3, S, S), np.float32)
    for i in range(n):
        x0, y0 = rng.integers(0, 40), rng.integers(20, 90)
        for t in range(T):
            x = (x0 + speed * t) % (S - 24)
            out[i, t, :, y0:y0 + 24, x:x + 24] = 0.9
    return torch.from_numpy(out.reshape(n, T, -1))


def F_avg(rows):
    """Flat 128 x 128 rows -> the 64 x 64 encoder input, as the adapter makes it."""
    return torch.nn.functional.avg_pool2d(rows.reshape(-1, 3, S, S), S // 64)


def one_hot(n, T, rng):
    a = torch.zeros(n, T, A)
    a[torch.arange(n)[:, None], torch.arange(T)[None], torch.from_numpy(rng.integers(0, A, (n, T)))] = 1.0
    return a


def main() -> int:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    wm = WM2WorldModel(obs_dim=OBS, action_dim=A, image_size=S, proprio_dim=P)
    L = wm.rssm.latent_dim
    assert L == 256 + 5 * 64, L
    N = 3
    obs = clips(N, 1, rng)[:, 0]
    st = wm.rssm.initial_state(N, "cpu")
    e = wm.embed(obs, torch.zeros(N, P))
    assert e.shape == (N, 64 * 64 + 3 * 32 * 32 + P), e.shape
    st2, info = wm.rssm.observe_step(st, torch.zeros(N, A), e)
    assert st2["h"].shape == (N, 256) and st2["z"].shape == (N, 320) and info["surprise"].shape == (N,)
    lat = wm.rssm.get_latent(st2)
    assert lat.shape == (N, L)
    im = wm.rssm.imagine_step(st2, torch.zeros(N, A))
    assert im["h"].shape == (N, 256) and im["z"].shape == (N, 320)
    tr = wm.imagine_trajectory(st2, lambda la: torch.zeros(la.shape[0], A), horizon=4)
    assert tr["latents"].shape == (N, 4, L) and tr["rewards"].shape == (N, 4, 1) and tr["continues"].shape == (N, 4, 1)
    assert wm.decoder(lat).shape == (N, OBS) and wm.predict_reward(lat).shape == (N,)
    assert wm.encoder.vec_dim == 64 * 64 + 3 * 32 * 32 and wm.encoder(obs).shape == (N, wm.encoder.vec_dim)
    print(f"[A] shapes at 128 x 128: latent {L}, embed {e.shape[1]}, decoder {OBS}: PASS")

    import wm_bench as W
    torch.manual_seed(1)
    bench = W.build("slots")
    core = WM2WorldModel(obs_dim=3 * 64 * 64, action_dim=A, image_size=64, action_token=False).rssm
    res = core.load_state_dict(bench.state_dict(), strict=False)
    added = {"act_tok.weight", "act_tok.bias", "scene_in.weight", "scene_in.bias", "scene.weight_ih", "scene.weight_hh",
             "scene.bias_ih", "scene.bias_hh", "scene_norm.weight", "scene_norm.bias"}
    assert set(res.missing_keys) == added and not res.unexpected_keys, res
    x = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        fb, fw = bench.features(x), core.features(x)
        assert torch.equal(fb, fw)
        init = bench.init.expand(2, -1, -1)
        (sb, mb), (sw, mw) = bench.attend(fb, init), core.attend(fw, init)
        assert torch.equal(sb, sw) and torch.equal(mb, mw)
        assert torch.equal(bench.step(sb), core.step(sw)) and torch.equal(bench.decode(sb), core.decode(sw))
    print("[B] bench slots machinery carried over bit for bit (only the added parameters are new): PASS")

    wm.eval()
    with torch.no_grad():
        c = copy.deepcopy(wm)
        a1, _ = wm.rssm.observe_step(st, torch.zeros(N, A), wm.embed(obs, None))
        a2, _ = c.rssm.observe_step(st, torch.zeros(N, A), c.embed(obs, None))
        assert all(torch.equal(a1[k], a2[k]) for k in a1)
        d = WM2WorldModel(obs_dim=OBS, action_dim=A, image_size=S, proprio_dim=P)
        d.load_state_dict(wm.state_dict())
        d.eval()
        a3, _ = d.rssm.observe_step(st, torch.zeros(N, A), d.embed(obs, None))
        assert all(torch.equal(a1[k], a3[k]) for k in a1)
    wm.train()
    print("[C] deep copy and state_dict round trip reproduce the outputs exactly: PASS")

    torch.manual_seed(2)
    m = WM2WorldModel(obs_dim=OBS, action_dim=A, image_size=S, learning_rate=1e-3)
    fresh = copy.deepcopy(m)
    B, T = 4, 10
    data = clips(16, T, rng)
    acts = one_hot(16, T, rng)
    losses = []
    for i in range(40):
        idx = torch.from_numpy(rng.integers(0, 16, B))
        losses.append(m.train_step(data[idx], acts[idx], torch.zeros(B, T), torch.ones(B, T))["total"])
    first, last = np.mean(losses[:5]), np.mean(losses[-5:])
    assert last <= 0.5 * first, (first, last)
    held = clips(2, T, np.random.default_rng(99))
    ha = one_hot(2, T, rng)

    def sur(model):
        model.eval()
        with torch.no_grad():
            s = model.rssm.initial_state(2, "cpu")
            out = []
            for t in range(T):
                s, inf = model.rssm.observe_step(s, ha[:, t - 1] if t else torch.zeros(2, A), model.embed(held[:, t]))
                out.append(float(inf["surprise"].mean()))
        model.train()
        return np.mean(out[2:])
    assert sur(m) < sur(fresh), (sur(m), sur(fresh))
    print(f"[D] learns: loss {first:.2f} -> {last:.2f}; held-out surprise {sur(fresh):.4f} -> {sur(m):.4f}: PASS")

    for on in (True, False):
        torch.manual_seed(3)
        k = WM2WorldModel(obs_dim=OBS, action_dim=A, image_size=S, action_token=on).rssm
        torch.nn.init.normal_(k.dyn_out.weight, std=0.5)
        sl = torch.randn(2, k.K, k.D)
        a0, a1 = torch.zeros(2, A), torch.eye(A)[:2]
        diff = float((k.step(sl, a0) - k.step(sl, a1)).abs().max())
        assert (diff > 1e-4) if on else (diff == 0.0), (on, diff)
    print("[E] falsifier: the prediction depends on the action with the token on, not with it off: PASS")

    wm.eval()
    with torch.no_grad():
        a = torch.eye(A)[:N]
        s1, inf = wm.rssm.observe_step(st2, a, wm.embed(obs, None))
        pe = wm.get_prediction_error(st2, a, obs)
        assert torch.allclose(inf["surprise"], pe, atol=1e-6), (inf["surprise"], pe)
    wm.train()
    print("[F] observe_step's surprise == get_prediction_error (one definition): PASS")

    wm.eval()
    with torch.no_grad():
        seq = clips(2, 6, rng)
        sa = one_hot(2, 6, rng)
        first_ = torch.zeros(2, 6)
        first_[0, 3] = 1.0
        st_all, _ = wm.observe_sequence(seq, sa, is_first=first_)
        st_new, _ = wm.observe_sequence(seq[:1, 3:], sa[:1, 3:])
        assert torch.allclose(st_all["h"][0, 3:], st_new["h"][0], atol=1e-5)
        assert torch.allclose(st_all["z"][0, 3:], st_new["z"][0], atol=1e-5)
        st_plain, _ = wm.observe_sequence(seq, sa)
        assert torch.equal(st_all["h"][1], st_plain["h"][1])
    print("[G] is_first resets that row only, as a fresh unroll: PASS")
    from developmental_ai.world_model.wm2 import world_model_kind, wm2_config_overrides, WM2_OFF
    assert world_model_kind({}) == "rssm_v1" and world_model_kind({"kind": "wm2"}) == "wm2"
    try:
        world_model_kind({"kind": "rssm"})
        raise AssertionError("an unknown kind was accepted")
    except ValueError:
        pass
    on = {"world_model": {"flow_head": True}, "foundation": {"shadow": {"enabled": True}},
          "dream_training": {"trust_gate": True}, "infra": {"autoscaler": {"enabled": True}}}
    import json as _j
    before = _j.dumps(on, sort_keys=True)
    assert wm2_config_overrides(on) == [] and _j.dumps(on, sort_keys=True) == before
    on["world_model"]["kind"] = "wm2"
    lines = wm2_config_overrides(on)
    assert len(lines) == len(WM2_OFF), lines
    for path, value, _ in WM2_OFF:
        d = on
        for k in path:
            d = d[k]
        assert d == value, (path, d)
    assert wm2_config_overrides(on) == []                      # idempotent
    bare = {"world_model": {"kind": "wm2"}}                    # ASS-013 51: keys left out of the config
    lines = wm2_config_overrides(bare)
    assert bare.get("dream_training", {}).get("trust_gate") is False, bare    # the loop's default is True: written off
    assert len(lines) == 2 and lines[0].startswith("dream_training.trust_gate: None -> False"), lines
    assert bare["dream_training"]["distill_measure_only"] is True, bare        # owner 2026-12-21: no distillation step
    ctl = {"world_model": {"kind": "rssm_v1"}, "dream_training": {"distill_measure_only": False}}
    assert wm2_config_overrides(ctl) == [] and ctl["dream_training"]["distill_measure_only"] is False    # FALSIFIER
    assert "flow_head" not in bare["world_model"] and "foundation" not in bare or not bare["foundation"].get("shadow")
    assert wm2_config_overrides(bare) == []
    print("[H] kind selector; wm2 overrides switch the RSSM-only keys off (an absent trust gate too); nothing changes "
          "under rssm_v1: PASS")

    wm.eval()
    with torch.no_grad():
        body = torch.randn(N, P + 7)
        e1 = wm.embed(obs, body)
        body2 = body.clone()
        body2[:, P:] += 5.0
        assert torch.equal(e1, wm.embed(obs, body2))
        body2[:, 0] += 5.0
        assert not torch.equal(e1, wm.embed(obs, body2))
    wm.train()
    print("[I] only the first proprio_dim body columns are read: PASS")

    wm.eval()
    with torch.no_grad():
        frames = clips(2, 3, np.random.default_rng(5))
        spread = {}
        for name, z0 in (("zeros", torch.zeros(2, 320)), ("fresh", None)):
            s_ = {"h": torch.zeros(2, 256), "z": z0} if z0 is not None else wm.rssm.initial_state(2, "cpu")
            for t in range(3):
                s_, _ = wm.rssm.observe_step(s_, torch.zeros(2, A), wm.embed(frames[:, t]))
            spread[name] = (s_, float(s_["z"].view(2, 5, 64).std(1).mean()))
        assert spread["zeros"][1] > 0.1, spread["zeros"][1]
        assert torch.equal(spread["zeros"][0]["z"], spread["fresh"][0]["z"])
        same = torch.zeros(2, 5, 64)
        f0 = wm.rssm.features(F_avg(frames[:, 0]))
        sl, _ = wm.rssm.attend(f0, same)
        sl = wm.rssm.step(sl, torch.zeros(2, A))
        assert float(sl.std(1).mean()) < 1e-5, float(sl.std(1).mean())
    wm.train()
    g = WM2WorldModel(obs_dim=OBS, action_dim=A, image_size=S)
    init0 = g.rssm.init.detach().clone()
    g.train_step(clips(2, 6, rng), one_hot(2, 6, rng), torch.zeros(2, 6), torch.ones(2, 6))
    assert not torch.equal(init0, g.rssm.init.detach()), "init was not trained"
    print("[J] a zeroed reset restarts from the learned start slots (identical zero slots would stay copies); "
          "init is trained: PASS")

    for setter in ("set_terminal_step", "set_carry_across_death", "set_cross_episode"):
        getattr(wm, setter)(False)
        try:
            getattr(wm, setter)(True)
            raise AssertionError(f"{setter}(True) accepted")
        except NotImplementedError:
            pass
    assert hasattr(wm, "reward_predictor") and not hasattr(wm, "reward_head")
    print("[K] unsupported RSSM modes refused when on, allowed off; reward head named reward_predictor: PASS")

    seq, sa = clips(2, 10, np.random.default_rng(7)), one_hot(2, 10, np.random.default_rng(8))
    outs = []
    for kw in ({}, {"occlusion_p": 0.0}):
        torch.manual_seed(5); np.random.seed(5)
        mm = WM2WorldModel(obs_dim=OBS, action_dim=A, image_size=S, **kw)
        outs.append(mm.train_step(seq, sa, torch.zeros(2, 10), torch.ones(2, 10))["total"])
    assert outs[0] == outs[1], outs
    torch.manual_seed(6)
    mo = WM2WorldModel(obs_dim=OBS, action_dim=A, image_size=S, occlusion_p=1.0, occlusion_len=3)
    m = mo._occlusion_mask(4, 10, "cpu")
    assert m.sum(1).tolist() == [3, 3, 3, 3] and not m[:, 0].any() and not m[:, -1].any(), m
    with torch.no_grad():
        u = mo._unroll(seq, sa, occlude=m[:2])
        u0 = mo._unroll(seq, sa)
    hid = m[:2]
    assert torch.equal(u["post"][hid], u["pred"][hid])
    assert not torch.allclose(u0["post"][hid], u0["pred"][hid])
    mo.eval()
    assert mo.training is False
    mo.train()
    loss = mo.train_step(seq, sa, torch.zeros(2, 10), torch.ones(2, 10))["total"]
    assert np.isfinite(loss)
    print("[L] P-D occlusion: off = exactly as before; on = gaps where slots carry their prediction (falsifier: "
          "seen frames differ); trains finite: PASS")
    import inspect
    import json as _json
    import tempfile
    from developmental_ai.world_model import growth
    from developmental_ai.world_model.wm2 import WM2WorldModel as _WM2
    small = _WM2(obs_dim=3 * 64 * 64, action_dim=2, image_size=64, proprio_dim=6)
    d = tempfile.mkdtemp()
    growth.save_arch(small, d)
    rebuilt = growth.build_from_arch(growth.load_arch(d))
    assert isinstance(rebuilt, _WM2)
    rebuilt.load_state_dict(small.state_dict(), strict=True)
    try:
        growth.build_from_arch(growth.load_arch(d), growth.Dims(det=64, stoch=8, classes=8))
        raise AssertionError("a WM2 resize was accepted")
    except ValueError:
        pass
    e = tempfile.mkdtemp()
    J = lambda *a: os.path.join(e, *a)
    assert growth.keep_other_kind(e, "wm2") is None                       # empty folder: nothing to keep
    torch.save({"encoder.w": torch.ones(1)}, J("world_model.pt"))
    with open(J(growth.ARCH_FILE), "w") as fh:
        _json.dump({"deterministic_size": 8}, fh)                            # an RSSM record: no kind
    assert growth.keep_other_kind(e, "rssm_v1") is None and os.path.exists(J("world_model.pt"))
    with open(J("world_model_arch.rssm_v1.kept.json"), "w") as fh:          # a stray record on the first suffix
        fh.write("stray")
    k1 = growth.keep_other_kind(e, "wm2")
    assert k1 and k1.endswith("world_model.rssm_v1.kept.1.pt"), k1          # both names checked: skips the stray
    assert open(J("world_model_arch.rssm_v1.kept.json")).read() == "stray"
    assert os.path.exists(J("world_model_arch.rssm_v1.kept.1.json")) and not os.path.exists(J("world_model.pt"))
    torch.save({"encoder.w": torch.zeros(1)}, J("world_model.pt"))          # no record: read the weights (RSSM)
    k2 = growth.keep_other_kind(e, "wm2")
    assert k2 and k2.endswith("world_model.rssm_v1.kept.2.pt") and torch.load(k1)["encoder.w"].item() == 1.0
    torch.save(small.state_dict(), J("world_model.pt"))                      # WM2 weights, UNREADABLE record
    with open(J(growth.ARCH_FILE), "w") as fh:
        fh.write("{not json")
    assert growth.keep_other_kind(e, "wm2") is None                          # same kind by its weights: no move
    k3 = growth.keep_other_kind(e, "rssm_v1")
    assert k3 and k3.endswith("world_model.wm2.kept.pt"), k3                 # another kind by its weights: kept
    with open(J(growth.ARCH_FILE), "w") as fh:                               # a record left without weights
        _json.dump({"kind": "wm2"}, fh)
    k4 = growth.keep_other_kind(e, "rssm_v1")
    assert k4 and k4.endswith("world_model_arch.wm2.kept.orphan.json") and not os.path.exists(J(growth.ARCH_FILE))
    from developmental_ai.core import developmental_loop as DL
    for fn in (DL.DevelopmentalAI._run_episode_parallel, DL.DevelopmentalAI._start_stream):
        src = inspect.getsource(fn)
        i = src.index("self._parallel_reset(envs)")
        assert "self._flow_prev_latent, self._flow_prev_valid = None, None" in src[i:i + 600], fn.__name__
    save_src = inspect.getsource(DL.DevelopmentalAI._save_checkpoint_locked)
    assert save_src.index("keep_other_kind(") < save_src.index("save_arch(self.world_model") < save_src.index('"world_model.pt"')
    print("[M] WM2 rebuilt from its arch record (resize refused); another kind's world model kept, never overwritten "
          "(falsifier: same kind / empty moves nothing); fleet resets clear the frame cache: PASS")

    # ---- N (GOV-038 3.6): the inverse-dynamics lesson (arXiv 2610.03137), default off
    kw = dict(obs_dim=3 * 64 * 64, action_dim=2, image_size=64, proprio_dim=0)
    torch.manual_seed(3)
    off = WM2WorldModel(**kw)
    torch.manual_seed(3)
    on = WM2WorldModel(**kw, inverse_weight=1.0)
    extra = set(on.state_dict()) - set(off.state_dict())
    assert extra and all(k.startswith("action_reader.") for k in extra) and off.action_reader is None
    assert all(torch.equal(v, on.state_dict()[k]) for k, v in off.state_dict().items()), "the shared start must not move"
    torch.manual_seed(4)
    ob, ac = torch.rand(3, 6, 3 * 64 * 64), torch.rand(3, 6, 2) * 2 - 1
    z1 = torch.zeros(3, 6)
    np.random.seed(0)
    lo = off.compute_loss(ob, ac, z1, z1 + 1)
    np.random.seed(0)
    ln = on.compute_loss(ob, ac, z1, z1 + 1)
    assert float(lo["inverse"]) == 0.0 and float(ln["inverse"]) > 0
    assert abs(float(ln["total"] - ln["inverse"] - lo["total"])) < 1e-3, "it only ADDS its own term"

    got = {}
    keep = on.action_reader.forward
    def spy(a, b):
        got.setdefault("in", []).append((a, b))
        return keep(a, b)
    on.action_reader.forward = spy
    def sight_and_mind(actions):
        got.clear()
        on._inverse_loss(on._unroll(ob, actions))
        return got["in"]
    p1, p2 = sight_and_mind(ac), sight_and_mind(-ac)
    assert torch.equal(p1[0][0], p2[0][0]) and torch.equal(p1[0][1], p2[0][1]), "SIGHT must not be told the action"
    u1, u2 = on._unroll(ob, ac), on._unroll(ob, -ac)
    with torch.no_grad():
        on.rssm.dyn_out.weight.normal_(0, 0.1)
    u1, u2 = on._unroll(ob, ac), on._unroll(ob, -ac)
    assert not torch.allclose(u1["post"], u2["post"]), "FALSIFIER: the tracked slots ARE told the action"

    a0, b0 = p1[0]
    on.zero_grad()
    ((keep(a0, b0)) ** 2).mean().backward()
    assert on.rssm.enc[0].weight.grad.abs().sum() > 0, "sight teaches the eye"
    on.action_reader.forward = spy
    a1, b1 = sight_and_mind(ac)[1]
    on.zero_grad()
    ((keep(a1, b1)) ** 2).mean().backward()
    assert on.rssm.enc[0].weight.grad is None and on.rssm.dyn_out.weight.grad.abs().sum() > 0, "imagination teaches the dynamics only"
    on.action_reader.forward = keep
    cut = torch.zeros(3, 6)
    cut[:, 1:] = 1
    assert float(on._inverse_loss(on._unroll(ob, ac), cut)) == 0.0, "no lesson across two worlds"
    print("[N] inverse-dynamics lesson: off = as before; on = one added term; sight is never told the action (falsifier: tracked "
          "slots are); imagination teaches the dynamics only; nothing across a reset: PASS")
    # O: wm2.lean (GOV-037 5.7) draws the pictures again instead of keeping them: the SAME lesson to the last bit, and off = never.
    def taught(lean, feel=0, **more):
        torch.manual_seed(3)
        np.random.seed(3)
        w = WM2WorldModel(obs_dim=3 * 64 * 64, action_dim=2, image_size=64, proprio_dim=feel, lean=lean, **more)
        g, n, real = torch.Generator().manual_seed(4), [0], w.rssm.decode
        w.rssm.decode = lambda z: (n.__setitem__(0, n[0] + len(z)), real(z))[1]
        x = (torch.rand(2, 12, 3 * 64 * 64, generator=g), torch.rand(2, 12, 2, generator=g), torch.zeros(2, 12), torch.ones(2, 12))
        body = {"proprio": torch.rand(2, 12, feel, generator=g)} if feel else {}
        kept, size = [], lambda t: (kept.append(t.numel()), t)[1]
        with torch.autograd.graph.saved_tensors_hooks(size, lambda t: t):
            loss = w.compute_loss(*x, **body)["total"]
        for _ in range(2):
            w.train_step(*x, **body)
        return w, float(loss.detach()), n[0], sum(kept)
    (w0, l0, n0, k0), (w1, l1, n1, k1) = taught(False), taught(True)
    assert l0 == l1 and all(torch.equal(p, q) for p, q in zip(w0.parameters(), w1.parameters())), "a different lesson"
    assert n1 > n0 and k1 < 0.7 * k0 and WM2WorldModel(obs_dim=12288, action_dim=2, image_size=64).lean is False, (n0, n1, k0, k1)
    for more in ({}, {"scene_token": True}, {"inverse_weight": 0.1}, {"occlusion_p": 0.5}):      # SkyBot's body (13 feelings), and the switches tests combine it with
        (b0, m0, _, _), (b1, m1, _, _) = taught(False, 13, **more), taught(True, 13, **more)
        assert m0 == m1 and m0 != l0 and all(torch.equal(p, q) for p, q in zip(b0.parameters(), b1.parameters())), ("a different lesson", more)
    print(f"[O] lean: the same loss and weights to the last bit, in the body too; pictures drawn {n0} -> {n1}, numbers kept for the way back {k0} -> {k1}: PASS")
    print("[wm2] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
