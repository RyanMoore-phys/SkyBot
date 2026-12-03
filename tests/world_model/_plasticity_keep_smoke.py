"""World-model plasticity: measurement and the two remedies (GOV-024 item 5, world_model/plasticity_keep.py). Mac-ok.

    PYTHONPATH=. python tests/world_model/_plasticity_keep_smoke.py

Why: the end goal is a brain that learns forever (owner, 2026-11-06); a toured brain stalls on FrozenLake at ~0.06 where a
fresh one reaches 0.001 (ASS-029 R4-5, H: loss of plasticity). Nothing measured or protected the WHOLE world model:
WP-9 covers the policy, GOV-020 E07 the prior network only.

Contracts:
  A  Config: absent, {}, mode off and the YAML boolean False all mean NO module; unknown keys, unknown modes and bad
     values raise.
  B  OFF IS THE OLD MODEL: with mode off the module is None, the loss has no `l2_init` key, and five train steps give
     bit-identical weights to a model built without the argument.
  C  l2_init: the loss carries `l2_init` = weight x sum (theta - theta0)^2 (checked by hand), and over 40 steps a strong
     pull keeps the weights nearer their initialisation than the unregularised model.
  D  shrink_perturb: fires exactly every `every` applied steps; with sigma 0 a firing scales every learner weight by
     alpha exactly and Adam's first and second moments by alpha and alpha^2; with sigma > 0 the weights move by noise
     of initialisation scale.
  E  Learner only: the module's parameter set equals WorldModel._optimization_groups()['learner'].
  F  measure(): returns dormant_frac in [0, 1], srank >= 1, weight_rms > 0; changes nothing (weights equal, the train
     flag restored); and SEES deadness: forcing an encoder layer's units off raises dormant_frac.
  G  Checkpoint unchanged: the state_dict has the same keys with and without the module (old brains still resume).
  H  Refused with an experimental package in one arm (ADR-009 3).
  J  THE ANCHOR IS THE SAME IN EVERY PROCESS (a real tour, 2026-11-06: with a per-launch anchor FrozenLake stopped
     learning, 0.0642 -> 0.0665, where the control learned 0.0698 -> 0.0169). Two modules built under different torch
     seeds have identical theta0, a fresh model starts AT theta0, and after a "relaunch" (new seed, load the trained state)
     the l2_init term equals its value before the relaunch. The caller's global RNG stream is unchanged by building it.
  I  Wiring: the loop passes world_model.plasticity_keep; the portability harness records readings per leg and takes the
     PORT_PK overlay.
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from developmental_ai.world_model.rssm import WorldModel  # noqa: E402
from developmental_ai.world_model import plasticity_keep as PK  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def model(seed=3, **kw):
    torch.manual_seed(seed)
    return WorldModel(obs_dim=48, action_dim=3, stochastic_size=2, stochastic_classes=3,
                      deterministic_size=12, hidden_dim=16, **kw)


def batch(seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(2, 5, 48, generator=g), torch.rand(2, 5, 3, generator=g), torch.zeros(2, 5), torch.ones(2, 5))


def train(m, n, seed0=100):
    for i in range(n):
        torch.manual_seed(seed0 + i)
        m.train_step(*batch(seed0 + i))


def flat(m):
    return torch.cat([p.detach().reshape(-1) for p in m.parameters()])


def main():
    print("[plasticity-keep] A: config")
    check(all(PK.parse(c) is None for c in (None, {}, {"mode": "off"}, {"mode": False})), "A1 absent / {} / off / False -> no module")
    bad = 0
    for c in ({"mode": "l2"}, {"mode": "l2_init", "wieght": 1}, {"mode": "l2_init", "weight": -1},
              {"mode": "shrink_perturb", "alpha": 0}, {"mode": "shrink_perturb", "every": 0}):
        try:
            PK.parse(c)
        except ValueError:
            bad += 1
    check(bad == 5, f"A2 bad configs raise ({bad}/5)")

    print("[plasticity-keep] B: off is the old model")
    a, b = model(), model(plasticity_keep={"mode": "off"})
    check(b.plasticity_keep is None, "B1 mode off -> module None")
    train(a, 5)
    train(b, 5)
    check(torch.equal(flat(a), flat(b)), "B2 five steps bit-identical to a model built without the argument")
    torch.manual_seed(1)
    check("l2_init" not in b.compute_loss(*batch(1)), "B3 no l2_init key when off")

    print("[plasticity-keep] C: l2_init")
    m = model(plasticity_keep={"mode": "l2_init", "weight": 0.5})
    with torch.no_grad():
        for p in m._optimization_groups()["learner"]:
            p.add_(0.01)
    expect = 0.5 * sum(float(((dict(m.named_parameters())[n] - m.plasticity_keep.theta0[n]) ** 2).sum())
                       for n in m.plasticity_keep.names)
    got = float(m.plasticity_keep.loss(m))
    check(abs(got - expect) <= 1e-5 * max(1.0, expect), f"C1 l2_init term {got:.6f} == weight x sum sq {expect:.6f}")
    free, pulled = model(), model(plasticity_keep={"mode": "l2_init", "weight": 1.0})
    f0, p0 = flat(free).clone(), flat(pulled).clone()           # each from its OWN start (the module starts at its anchor)
    train(free, 40)
    train(pulled, 40)
    df, dp = float((flat(free) - f0).norm()), float((flat(pulled) - p0).norm())
    check(dp < df, f"C2 40 steps: distance from its own init {dp:.4f} (l2_init) < {df:.4f} (none)")

    print("[plasticity-keep] D: shrink_perturb")
    m = model(plasticity_keep={"mode": "shrink_perturb", "every": 3, "alpha": 0.5, "sigma": 0.0})
    names = m.plasticity_keep.names
    train(m, 2)
    fired = []
    orig = m.plasticity_keep.after_step

    def spy(wm, opt):
        before = {n: p.detach().clone() for n, p in wm.named_parameters() if n in names}
        mom = {n: {k: v.clone() for k, v in opt.state[p].items() if torch.is_tensor(v) and v.shape == p.shape}
               for n, p in wm.named_parameters() if n in names and p in opt.state}
        f = orig(wm, opt)
        if f:
            ok_w = all(torch.allclose(p, 0.5 * before[n]) for n, p in wm.named_parameters() if n in names)
            ok_m = all(torch.allclose(opt.state[p]["exp_avg"], 0.5 * mom[n]["exp_avg"]) and
                       torch.allclose(opt.state[p]["exp_avg_sq"], 0.25 * mom[n]["exp_avg_sq"])
                       for n, p in wm.named_parameters() if n in mom)
            fired.append((m.plasticity_keep.steps, ok_w, ok_m))
        return f
    m.plasticity_keep.after_step = spy
    train(m, 7, seed0=300)
    check([s for s, _, _ in fired] == [3, 6, 9], f"D1 fired at applied steps {[s for s, _, _ in fired]} == [3, 6, 9]")
    check(all(w for _, w, _ in fired), "D2 sigma 0: weights exactly x alpha at each firing")
    check(all(mm for _, _, mm in fired), "D3 Adam moments x alpha and x alpha^2")
    m = model(plasticity_keep={"mode": "shrink_perturb", "every": 1, "alpha": 1.0, "sigma": 0.1})
    pk = m.plasticity_keep
    before = {n: p.detach().clone() for n, p in m.named_parameters() if n in pk.names}
    with torch.no_grad():
        pk.after_step(m, None)
    moved = [float((dict(m.named_parameters())[n] - before[n]).std()) / pk.init_std[n]
             for n in pk.names if pk.init_std[n] > 0 and before[n].numel() > 50]
    check(moved and all(0.05 < r < 0.2 for r in moved), f"D4 sigma 0.1: noise / init std in (0.05, 0.2) on {len(moved)} tensors")

    print("[plasticity-keep] E: learner only")
    m = model(plasticity_keep={"mode": "l2_init"})
    learner = {n for n, p in m.named_parameters() if any(p is q for q in m._optimization_groups()["learner"])}
    check(set(m.plasticity_keep.names) == learner, f"E module acts on exactly the learner's {len(learner)} tensors")

    print("[plasticity-keep] F: measure")
    m = model()
    obs, act, _, _ = batch(7)
    w0, mode0 = flat(m).clone(), m.training
    r = PK.measure(m, obs, act, anchor=PK.snapshot(m))
    check(0.0 <= r["dormant_frac"] <= 1.0 and r["srank"] >= 1 and r["weight_rms"] > 0 and r["units"] > 0,
          f"F1 dormant {r['dormant_frac']} of {r['units']} units, srank {r['srank']}, rms {r['weight_rms']:.4f}")
    check(torch.equal(flat(m), w0) and m.training == mode0 and r["rel_dist_from_anchor"] == 0.0,
          "F2 nothing changed; train flag restored; distance to its own snapshot 0")
    lin = [mod for mod in m.encoder.modules() if isinstance(mod, torch.nn.Linear)][0]
    with torch.no_grad():
        k = lin.out_features // 2
        lin.weight[:k] = 0.0
        lin.bias[:k] = -1.0
    r2 = PK.measure(m, obs, act)
    check(r2["dormant_units"] >= r["dormant_units"] + k // 2,
          f"F3 killing {k} encoder units: dormant {r['dormant_units']} -> {r2['dormant_units']}")

    print("[plasticity-keep] G: checkpoint keys")
    check(set(model().state_dict()) == set(model(plasticity_keep={"mode": "l2_init"}).state_dict()),
          "G state_dict keys identical with and without the module")

    print("[plasticity-keep] H: one package per arm")
    try:
        model(plasticity_keep={"mode": "l2_init"}, experimental={"name": "plasticity"})
        refused = False
    except ValueError:
        refused = True
    except Exception as e:                 # the experimental parser may want more keys; it must still not combine
        refused = "experimental" in str(e) or "plasticity" in str(e)
    check(refused, "H combined with an experimental package -> refused")

    print("[plasticity-keep] J: the anchor is the same in every process")
    a1, a2 = model(seed=1, plasticity_keep={"mode": "l2_init"}), model(seed=2, plasticity_keep={"mode": "l2_init"})
    same = all(torch.equal(a1.plasticity_keep.theta0[n], a2.plasticity_keep.theta0[n]) for n in a1.plasticity_keep.names)
    starts = all(torch.equal(dict(a1.named_parameters())[n], a1.plasticity_keep.theta0[n]) for n in a1.plasticity_keep.names)
    train(a1, 10)
    before = float(a1.plasticity_keep.loss(a1))
    a3 = model(seed=99, plasticity_keep={"mode": "l2_init"})
    a3.load_state_dict(a1.state_dict())
    after = float(a3.plasticity_keep.loss(a3))
    def build_then_draw(pk):
        torch.manual_seed(5)
        WorldModel(obs_dim=48, action_dim=3, stochastic_size=2, stochastic_classes=3, deterministic_size=12,
                   hidden_dim=16, plasticity_keep=pk)
        return torch.rand(3)
    x1, x2 = build_then_draw(None), build_then_draw({"mode": "l2_init"})   # the anchor build must not consume the stream
    check(same and starts and before > 0 and abs(after - before) <= 1e-6 * max(before, 1.0) and torch.equal(x1, x2),
          f"J anchor equal across seeds ({same}); fresh model starts at it ({starts}); l2 term {before:.6f} before, "
          f"{after:.6f} after a relaunch")

    print("[plasticity-keep] I: wiring")
    loop = open(os.path.join(ROOT, "developmental_ai/core/developmental_loop.py")).read()
    harness = open(os.path.join(ROOT, "tools/brain_portability.py")).read()
    check('plasticity_keep=(dict(wm_cfg.get("plasticity_keep") or {}) or None)' in loop
          and '"plasticity": {"before": plast0, "after": plast1}' in harness and 'os.environ.get("PORT_PK"' in harness,
          "I loop passes the key; harness records readings per leg and takes PORT_PK")

    if FAILS:
        print(f"[plasticity-keep] {len(FAILS)} FAILED")
        sys.exit(1)
    print("[plasticity-keep] ALL PASS")


if __name__ == "__main__":
    main()
