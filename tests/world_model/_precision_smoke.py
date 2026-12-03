"""Contracts for GOV-019 WP-24 / GOV-030 step 0.6: learned per-pixel precision (`world_model.precision`).

RES-018 section 3.3: surprise worth keeping is error weighed against the error the model EXPECTED. A model that knows a region
is noise (static) should predict a high variance there, so its errors there count less (the noisy-TV answer). WP-24 adds a
second decoder that predicts each pixel's log-variance, bounded, and trains reconstruction with the beta-NLL.

Contracts (CPU, the real WorldModel, small sizes):
  A  OFF IS UNCHANGED: precision absent and {enabled: false} build no head and give identical losses.
  B  THE INSTRUMENT IS THE SAME: with precision on, losses["reconstruction"] equals the off model's on the same weights and
     batch (the rest of the model initialises identically; the head draws from a forked random stream); the NLL and the mean
     log-variance are reported as precision_nll and precision_logvar.
  C  IT LEARNS WHAT IS NOISE (GOV-019 P24-1): on frames whose left half is a predictable moving square and whose right half is
     fresh noise every frame, after training the noise half's precision is more than 2 x lower than the predictable half's.
     Falsifier: the untrained head does not show it (ratio below 2 at step 0).
  D  BOUNDS: every log-variance lies in [vmin, vmax]; vmin >= vmax raises.
  E  WIRING (source): the loop passes precision=wm_cfg.get("precision"); configs/universal.yaml has it enabled: false.

Run:
    PYTHONPATH=. python tests/world_model/_precision_smoke.py
"""
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tools import rssm_size_experiment as X  # noqa: E402

FAILS = []
DEV = torch.device("cpu")
ON = {"enabled": True, "beta": 0.5, "vmin": -6.0, "vmax": 2.0}
T = 6


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def build(**kw):
    m, _, _ = X.build("tiny", 32, DEV, wm=dict(kw), seed=0)
    return m


def frames(n=200, seed=0):
    r = np.random.default_rng(seed)
    obs = np.full((n, 3, 32, 32), 60, np.uint8)
    for t in range(n):
        y = (t * 2) % 24
        obs[t, :, y:y + 8, 4:12] = 230                         # left half: a square moving down, fully predictable
        obs[t, :, :, 16:] = r.integers(0, 256, (3, 32, 16))   # right half: fresh noise every frame
    return obs, np.zeros(n, np.int64)


def losses(m, o, a, r, c):
    torch.manual_seed(5)
    with torch.no_grad():
        return {k: float(v) for k, v in m.compute_loss(o, a, r, c).items()}


def logvar_halves(m, o, a):
    with torch.no_grad():
        states, _ = m.observe_sequence(o, a)
        lat = torch.cat([states["h"], states["z"]], dim=-1).reshape(-1, states["h"].shape[-1] + states["z"].shape[-1])
        pc = m.precision_cfg
        v = pc["vmin"] + (pc["vmax"] - pc["vmin"]) * torch.sigmoid(m.precision_head(lat).float())
    v = v.view(-1, 3, 32, 32)
    return float(v[..., :16].mean()), float(v[..., 16:].mean()), float(v.min()), float(v.max())


def main() -> int:
    print("[precision] GOV-019 WP-24")
    obs, act = frames()
    o, a, r, c = X.make_batch(obs, act, np.array([0, 50]), T, DEV)
    # ---- A
    m0, m1 = build(), build(precision={"enabled": False})
    check("A", m0.precision_head is None and m1.precision_head is None and losses(m0, o, a, r, c) == losses(m1, o, a, r, c),
          "absent and enabled:false: no head, identical losses")
    # ---- B
    off, on = build(), build(precision=ON)
    lo, ln = losses(off, o, a, r, c), losses(on, o, a, r, c)
    check("B", lo["reconstruction"] == ln["reconstruction"] and "precision_nll" in ln and "precision_logvar" in ln
          and "precision_nll" not in lo, "reconstruction %.6f == %.6f; metrics %s" % (lo["reconstruction"], ln["reconstruction"],
                                                                          sorted(k for k in ln if k.startswith("precision"))))
    # ---- C (and D's range on a trained head)
    m = build(precision=ON)
    p0, n0, _, _ = logvar_halves(m, o, a)
    ratio0 = math.exp(n0 - p0)
    torch.manual_seed(1)
    for step in range(300):
        starts = np.array([(step * 7) % 150, (step * 13 + 40) % 150])
        bo, ba, br, bc = X.make_batch(obs, act, starts, T, DEV)
        m.train_step(bo, ba, br, bc)
    p1, n1, vmin, vmax = logvar_halves(m, o, a)
    ratio1 = math.exp(n1 - p1)
    check("C", ratio1 > 2.0 and ratio0 < 2.0,
          "precision(predictable) / precision(noise) = %.2f after training (falsifier, untrained: %.2f)" % (ratio1, ratio0))
    # ---- D
    try:
        build(precision={"enabled": True, "vmin": 1.0, "vmax": 1.0})
        raised = False
    except ValueError:
        raised = True
    check("D", -6.0 <= vmin and vmax <= 2.0 and raised, "log-variance in [%.2f, %.2f]; vmin >= vmax raised %s" % (vmin, vmax, raised))
    # ---- E
    loop = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    import yaml
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "universal.yaml")))
    check("E", 'precision=wm_cfg.get("precision")' in loop and cfg["world_model"]["precision"]["enabled"] is False,
          "loop passes it; universal.yaml enabled: false")
    print(f"[precision] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
