"""ASS-047 B-1's offline check: does `curiosity.wm_progress` pay for what WM2 is LEARNING, and for nothing else?

One WM2 trains on three kinds of clips mixed equally, and every `--every` updates the pay is read on FRESH clips of each:
    ball    a ball flying and bouncing (learnable: its next frame follows from the last ones)
    noise   a new random picture every frame (never learnable: the noisy TV)
    still   one fixed picture (mastered almost at once)
Beside the drive, on the same transitions: `raw` (paying the error itself), `clip` (the drive with losses cut to zero) and
`frozen` (a WM2 that is not training). Registered bars (ASS-047 5.1) are applied by `verdict`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import torch

KINDS = ("ball", "noise", "still")
STILL = None


def clip(kind: str, rng, T: int, size: int = 64) -> np.ndarray:
    """[T, 3, size, size] in [0, 1]."""
    global STILL
    if kind == "noise":
        x = rng.random((T, 3, 16, 16), dtype=np.float32)
        return np.kron(x, np.ones((1, 1, size // 16, size // 16), np.float32))
    if kind == "still":
        if STILL is None:
            STILL = np.kron(np.random.default_rng(7).random((3, 8, 8), dtype=np.float32), np.ones((1, 8, 8), np.float32))
        return np.repeat(STILL[None], T, 0)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    p, v, r = rng.uniform(12, size - 12, 2), rng.uniform(-4, 4, 2), 7.0
    out = np.full((T, 3, size, size), 0.15, np.float32)
    for t in range(T):
        m = ((xx - p[0]) ** 2 + (yy - p[1]) ** 2) < r * r
        out[t, :, m] = np.array([0.9, 0.5, 0.2], np.float32)
        p = p + v
        for i in (0, 1):
            if p[i] < r or p[i] > size - r:
                v[i], p[i] = -v[i], np.clip(p[i], r, size - r)
    return out


def batch(kind, rng, B, T, dev):
    return torch.from_numpy(np.stack([clip(kind, rng, T) for _ in range(B)])).reshape(B, T, -1).to(dev)


@torch.no_grad()
def read(wm, drive, x, A):
    """Play B clips step by step as the live loop does: WM2's surprise from its previous state, then the drive."""
    B, T = x.shape[:2]
    a = torch.zeros(B, A, device=x.device)
    core = wm.rssm
    state, _ = core.observe_step(core.initial_state(B, x.device), a, wm.embed(x[:, 0]))
    drive._state = None
    drive.pay(wm, torch.zeros(B, device=x.device), a, x[:, 0], torch.zeros(B, dtype=torch.bool, device=x.device))
    pays, errs = [], []
    for t in range(1, T):
        err = wm.get_prediction_error(state, a, x[:, t])
        pays.append(drive.pay(wm, err, a, x[:, t]))
        errs.append(err)
        state, _ = core.observe_step(state, a, wm.embed(x[:, t]))
    k = drive.warmup
    return torch.stack(pays, 1)[:, k:].cpu().numpy(), torch.stack(errs, 1)[:, k:].cpu().numpy()


def run(updates=1500, every=50, lag=100, B=6, T=16, eval_B=24, eval_T=24, seed=0, device="cpu", frozen=False, lr=3e-4,
        log=print, unit="typical"):
    from developmental_ai.curiosity.wm_progress import WMProgress
    from developmental_ai.world_model.wm2 import WM2WorldModel
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng, A = np.random.default_rng(seed), 2
    wm = WM2WorldModel(obs_dim=3 * 64 * 64, action_dim=A, image_size=64, learning_rate=lr, open_loop_starts=1).to(device)
    drive = WMProgress(lag=lag, unit=unit)
    z = lambda *s: torch.zeros(*s, device=device)
    rows, t0 = [], time.time()
    for u in range(updates + 1):
        drive.sync(wm.rssm, wm.updates if not frozen else u)
        if u % every == 0 and drive._old is not drive._mid:
            row = {"update": u}
            for kind in KINDS:
                p, e = read(wm, drive, batch(kind, np.random.default_rng([seed, u, KINDS.index(kind)]), eval_B, eval_T, device), A)
                cm = p.mean(1)                                    # one number per clip: steps inside a clip are not independent
                row[kind] = {"pay": float(p.mean()), "se": float(cm.std(ddof=1) / len(cm) ** 0.5),
                             "clip": float(np.maximum(p, 0).mean()), "err": float(e.mean())}
            rows.append(row)
            log(f"  {u:5d} " + "  ".join(f"{k} pay {row[k]['pay']:+.4f}+-{row[k]['se']:.4f} clip {row[k]['clip']:.4f} "
                                        f"err {row[k]['err']:.5f}" for k in KINDS) + f"  {time.time() - t0:.0f}s")
        if u < updates and not frozen:
            x = torch.cat([batch(k, rng, B // 3, T, device) for k in KINDS])
            wm.train_step(x, z(B, T, A), z(B, T), torch.ones(B, T, device=device))
    return {"rows": rows, "seed": seed, "updates": updates, "lag": lag, "stats": drive.stats, "unit": unit, "frozen": frozen,
            "torch": torch.__version__, "device": str(device)}


MASTERED = 0.05                      # a still picture is mastered once its error is at most this share of its first reading


def verdict(rows) -> dict:
    """ASS-047 5.1's bars, one seed. Means over the readings of the first and the second half."""
    h = len(rows) // 2
    m = lambda part, kind, key="pay": float(np.mean([r[kind][key] for r in part]))
    a, b = rows[:h], rows[h:]
    out = {"ball_learning": m(a, "ball"), "noise_learning": m(a, "noise"), "noise_late": m(b, "noise"),
           "still_late": m(b, "still"), "ball_late": m(b, "ball"), "noise_late_clip": m(b, "noise", "clip"),
           "err_ball": [rows[0]["ball"]["err"], rows[h]["ball"]["err"], rows[-1]["ball"]["err"]]}
    done = [r for r in rows if r["still"]["err"] <= MASTERED * rows[0]["still"]["err"]]
    out["mastered_readings"], out["mastered_pay"] = len(done), (m(done, "still") if done else None)
    out["pays_learning"] = out["ball_learning"] >= 0.05 and out["ball_learning"] >= 5 * abs(out["noise_learning"])
    out["silent_on_noise"] = abs(out["noise_late"]) <= 0.02
    out["silent_when_mastered"] = abs(out["still_late"]) <= 0.05
    out["passes"] = out["pays_learning"] and out["silent_on_noise"] and out["silent_when_mastered"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, v in (("updates", 1500), ("every", 50), ("lag", 100), ("seed", 0), ("threads", 0)):
        ap.add_argument(f"--{k}", type=int, default=v)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--unit", choices=("typical", "relative"), default="typical")
    ap.add_argument("--gpu-share", type=float, default=0.15, help="hard cap, so a full card fails THIS check and no other")
    ap.add_argument("--frozen", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.gpu_share)
    r = run(a.updates, a.every, a.lag, seed=a.seed, device=a.device, frozen=a.frozen, unit=a.unit)
    r["verdict"] = verdict(r["rows"])
    print(json.dumps(r["verdict"], indent=1))
    if a.out:
        json.dump(r, open(a.out, "w"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
