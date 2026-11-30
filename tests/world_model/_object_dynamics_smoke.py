#!/usr/bin/env python3
"""Contracts for object-centric dynamics alongside the latent (GOV-026 OC-1, world_model/object_dynamics.py), CPU, the real WorldModel.

The slots (slots/attention.py) existed since 2026-08 with no contract test and were off in every measured run. OC-1 adds a model of
how each slot changes, S_hat(t+1) = S(t) + f(S(t), h(t), a(t)), next to the RSSM latent. A small model (3 slots of 16, flow 16,
sequences of 6) keeps every contract under a few seconds a step; the cost on the real size is the bench stage's (GOV-026 section 6).

  A  OFF IS UNCHANGED: `object_dynamics` absent and `{enabled: false}` build no module and give bit-identical losses with slots on.
  B  NO SILENT NO-OP: enabling it without slots raises; an unknown mode raises.
  C  PROBE IS MEASUREMENT: slots on, with and without the dynamics in probe mode, same seed and batches, three steps: EVERY parameter
     outside the dynamics ends bit-identical, and so do the learner's losses (reconstruction, KL, slot). This needs its
     initialisation not to shift the random stream (it is built under fork_rng) and its own clipping group.
  D  JOINT SHAPES THE SLOTS, NEVER THE RSSM DIRECTLY: in joint mode the dynamics loss alone sends gradient to the slot module and
     none to the RSSM's parameters (its context h is detached in every mode). After training the RSSM does end different from the
     probe run, legitimately: the slots read the shared encoder's feature map, so shaping them moves the encoder and the RSSM's
     inputs. That is why joint is a learning change, judged by A/B. (A first version of this contract claimed the RSSM ends
     identical; it cannot, for that reason.)
  E  IT LEARNS: on a fixed batch of frames with a moving square, after 40 steps the dynamics' slot error is below its first value
     and below "copy" (od_vs_copy < 1).
  F  READ-OUTS AND KEYS: the losses carry object_dynamics, od_slot, od_copy, od_flow, od_vs_copy, slots_used, slot_peak; the state
     dict has object_dynamics.* keys; probe mode has its own optimisation group.
  G  DECODE IS THE SAME ARITHMETIC: SAViSlots.step's pred_flow equals decode(slots); decode with detached weights gives the same
     values, a gradient to the slots and none to the decoder.
  H  WIRING (source): the loop passes `object_dynamics=wm_cfg.get("object_dynamics")`; configs/universal.yaml has it enabled: false.
  I  THE COST BENCH (tools/compute_bench.py, small sizes patched in): `slots` and `slots_od` run; `slots_od` is compared against
     `slots` (its `ref`) on the learner's losses only, with zero drift; the dynamics' read-outs and parameter count are reported.
  J  THE DRY-RUN CHECK asks for the effect: a run whose log carries `object dynamics:` lines and world-model blocks passes; a run
     with the switch but no such line fails.

    PYTHONPATH=. python tests/world_model/_object_dynamics_smoke.py
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tools import rssm_size_experiment as X  # noqa: E402

FAILS = []
DEV = torch.device("cpu")
SMALL = {"num_slots": 3, "slot_dim": 16, "flow_size": 16, "flow_photo_size": 16}
OD = {"enabled": True, "d_model": 32, "ff": 64, "layers": 1, "heads": 2}
T = 6


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def frames(n=120, moving=True):
    """A drifting background with a bright square moving one cell per step to the right (what moves together is an object)."""
    r = np.random.default_rng(0)
    base = r.integers(40, 90, (3, 32, 32)).astype(np.uint8)
    obs = np.repeat(base[None], n, 0).copy()
    if moving:
        for t in range(n):
            x = (t * 2) % 24
            obs[t, :, 10:18, x:x + 8] = 230
    return obs, r.integers(0, 48, n)


def build(od=None, slots=True):
    wm = dict(SMALL, slots=slots)
    if od is not None:
        wm["object_dynamics"] = od
    m, _, _ = X.build("tiny", 32, DEV, wm=wm, seed=0)
    return m


def train(m, obs, act, steps, starts=(0, 40)):
    # the world model samples its latent from the global stream while training; every run starts it from the same state, or two
    # identical models compared one after the other differ (the first run of this suite failed A, C and D on exactly that)
    torch.manual_seed(1)
    out = []
    for s in range(steps):
        o, a, r, c = X.make_batch(obs, act, np.array(starts) + s % 3, T, DEV)
        out.append({k: float(v) for k, v in m.train_step(o, a, r, c).items()})
    return out


def outside(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items() if not k.startswith("object_dynamics.")}


def main() -> int:
    obs, act = frames()
    # ---- A
    a0, a1 = build(None), build({"enabled": False})
    la0, la1 = train(a0, obs, act, 2), train(a1, obs, act, 2)
    check("A", a0.object_dynamics is None and a1.object_dynamics is None and la0 == la1, "absent and enabled:false: no module, identical losses")
    # ---- B
    raised = []
    for od, sl in (({"enabled": True}, False), ({"enabled": True, "mode": "sometimes"}, True)):
        try:
            build(od, slots=sl)
            raised.append(False)
        except ValueError:
            raised.append(True)
    check("B", all(raised), f"without slots raised {raised[0]}; unknown mode raised {raised[1]}")
    # ---- C
    base, probe = build(None), build(dict(OD))
    lb, lp = train(base, obs, act, 3), train(probe, obs, act, 3)
    sb, sp = outside(base), outside(probe)
    same_params = set(sb) == set(sp) and all(torch.equal(sb[k], sp[k]) for k in sb)
    same_losses = all(x[k] == y[k] for x, y in zip(lb, lp) for k in ("reconstruction", "kl", "slot"))
    diff = [k for k in sb if k in sp and not torch.equal(sb[k], sp[k])][:3]
    check("C", same_params and same_losses, f"{len(sb)} tensors outside the dynamics identical {same_params} (first differing {diff}); learner losses identical {same_losses}")
    # ---- D
    joint = build(dict(OD, mode="joint"))
    train(joint, obs, act, 3)
    sj = outside(joint)
    slot_keys = [k for k in sj if k.startswith("slot_module.")]
    moved = any(not torch.equal(sj[k], sp[k]) for k in slot_keys)
    o, a, r, c = X.make_batch(obs, act, np.array([0, 40]), T, DEV)
    joint.zero_grad(set_to_none=True)
    joint.compute_loss(o, a, r, c)["object_dynamics"].backward()
    to_slots = any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in joint.slot_module.parameters())
    to_rssm = [n for n, p in joint.rssm.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0]
    check("D", moved and to_slots and not to_rssm,
          f"joint: slot module moved {moved}; the dynamics loss alone reaches the slots {to_slots} and the RSSM's parameters {to_rssm[:3] or 'not at all'}")
    # ---- E
    learner = build(dict(OD, flow_weight=0.0))
    hist = train(learner, obs, act, 40, starts=(0, 0))
    first, last = hist[0]["od_slot"], np.mean([h["od_slot"] for h in hist[-5:]])
    ratio = np.mean([h["od_vs_copy"] for h in hist[-5:]])
    check("E", last < first and ratio < 1.0, f"od_slot {first:.4f} -> {last:.4f}; od_vs_copy over the last 5 steps {ratio:.3f}")
    # ---- F
    keys = {"object_dynamics", "od_slot", "od_copy", "od_flow", "od_vs_copy", "slots_used", "slot_peak"}
    groups = probe._optimization_groups()
    check("F", keys <= set(lp[-1]) and any(k.startswith("object_dynamics.") for k in probe.state_dict())
          and "object_dynamics" in groups and not any(id(p) in {id(q) for q in groups["object_dynamics"]} for p in groups["learner"]),
          f"read-outs {sorted(keys & set(lp[-1]))}; probe group {'object_dynamics' in groups}")
    # ---- G
    sm = probe.slot_module
    fm = torch.randn(2, sm.in_proj[0].in_channels, sm.grid, sm.grid)
    st = sm.initial(fm)
    out = sm.step(fm, st)
    f1, _ = sm.decode(out["slots"])
    sl = out["slots"].detach().clone().requires_grad_(True)
    f2, _ = sm.decode(sl, detach_params=True)
    for p in sm.parameters():
        p.grad = None
    f2.sum().backward()
    no_dec_grad = all(p.grad is None for p in sm.decoder.parameters()) and sm.dec_pos.grad is None
    check("G", torch.equal(out["pred_flow"], f1) and torch.allclose(f1, f2) and sl.grad is not None and no_dec_grad,
          f"step == decode {torch.equal(out['pred_flow'], f1)}; detached decode equal {torch.allclose(f1, f2)}, grad to slots {sl.grad is not None}, none to decoder {no_dec_grad}")
    # ---- H
    src = open(os.path.join(ROOT, "developmental_ai/core/developmental_loop.py")).read()
    cfg = open(os.path.join(ROOT, "configs/universal.yaml")).read()
    blk = cfg[cfg.find("  object_dynamics:"):][:400]
    check("H", 'object_dynamics=wm_cfg.get("object_dynamics")' in src and re.search(r"^    enabled: false", blk, re.M) is not None,
          "loop passes the key; universal default enabled: false")
    # ---- I
    import json
    import tempfile
    from tools import compute_bench as CB
    tmp = tempfile.mkdtemp(prefix="object_dynamics_smoke_")
    data = os.path.join(tmp, "d.npz")
    obs_b, act_b = frames(240)          # the bench trains on 32-step windows: four episodes of 60 frames
    np.savez(data, obs=obs_b, act=act_b.astype(np.int64), ep=np.repeat(np.arange(4), 60))
    CB.VARIANTS["slots"] = {"kind": "learning_change", "wm": dict(SMALL, slots=True)}
    CB.VARIANTS["slots_od"] = {"kind": "same_math", "ref": "slots", "wm": dict(SMALL, slots=True, object_dynamics=dict(OD))}
    CB.IMAG_WIDTHS = (1, 8)
    torch.manual_seed(1)
    rc = CB.main(["--data", data, "--out", os.path.join(tmp, "b"), "--device", "cpu", "--steps", "3", "--warmup", "1",
                  "--variants", "slots,slots_od"])
    tb = json.load(open(os.path.join(tmp, "b", "bench.json")))["table"]
    dr = tb.get("slots_od", {}).get("drift", {})
    check("I", rc == 0 and tb["slots_od"]["ref"] == "slots" and dr and set(dr) <= set(CB.LEARNER_KEYS)
          and all(v["max_rel"] == 0.0 for v in dr.values()) and "od_vs_copy" in tb["slots_od"],
          f"rc {rc}; slots_od against {tb.get('slots_od', {}).get('ref')}: drift keys {sorted(dr)} max {max((v['max_rel'] for v in dr.values()), default=None)}; od_vs_copy {tb.get('slots_od', {}).get('od_vs_copy')}")
    # ---- J
    def fake(stage, arm, log):
        d = os.path.join(stage, "runs", f"{arm}_s1", "devai", "runlogs")
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "minecraft_skybot_run.log"), "w").write(log)
    good, poor = os.path.join(tmp, "good"), os.path.join(tmp, "poor")
    fake(good, "obj_dry", "INFO object dynamics: updates 200 mode probe od_vs_copy 0.8123 od_slot 0.01 od_copy 0.012 od_flow 0.1\n"
                          "  AsyncWM replay-ratio: 9 blocks\n")
    fake(poor, "obj_dry", "  AsyncWM replay-ratio: 9 blocks\n")
    check("J", not CB.check(good, ["obj_dry:object"]) and len(CB.check(poor, ["obj_dry:object"])) == 1,
          "a run with dynamics lines passes; one without fails")
    if FAILS:
        print(f"[object_dynamics_smoke] FAILED: {', '.join(FAILS)}")
        return 1
    print("[object_dynamics_smoke] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
