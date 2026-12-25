"""What was too little in a life that hardly learned to reach (GOV-038 3.9.9)? Asked of a kept see-it-and-reach brain; nothing in it changed.

3.9.8: WM2 shows where the ball is, and a touch reader taught on far more reaches. "Far more" was four things at once: touches, balls, the share of
moments with a touch, and a brain that had finished learning. Here the same reader is taught, the same way and for as long, on:
  own        the brain's own whole life (its replay buffer: 204 balls), as its finished WM2 sees it now: only the lesson differs from what it lived
  own_half   the same moments, but half of every batch are touches (in life they are 3 to 5 in 100)
  random     400 balls, random movements: as many moments as a life
  helped     400 balls, half of the movements steered to the ball by the evaluator: as many moments as a life, many more touches
  random_4x  1,600 balls, random movements
  all        1,600 random and 1,600 helped balls: what 3.9.8 taught
and each is examined on the same 80 balls, beside the touch reader the brain had made for itself (`lived`).

    MUJOCO_GL=egl PYTHONPATH=.:tools python tools/devworld/reach_seen_few.py LIFE_DIR --out FILE [--seed 10]
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reach_seen_probe as P  # noqa: E402

BAR, READ_BAR, MOMENTS = 0.10, 0.12, 50               # metres; rad: the brain's own posture reader on its replayed life; moments a ball in life


def own_life(wm, life, dev, touch, episodes=None):
    """Every ball of the life, as the finished WM2 sees it: slots, touches and feeling, [balls, MOMENTS - WARM, ...]."""
    root, got = os.path.join(life, "out", "brain", "logs", "checkpoints", "replay_buffer"), []
    for s in sorted(os.listdir(root)):
        a = {n: np.load(os.path.join(root, s, n + ".npy"), mmap_mode="r") for n in ("observations", "actions", "dones", "proprio")}
        ends = np.flatnonzero(np.asarray(a["dones"]) > 0.5)
        assert len(ends) and (np.diff(np.r_[-1, ends]) == MOMENTS).all(), f"{s}: a ball that did not last {MOMENTS} moments"
        for lot in np.array_split(np.arange(len(ends))[:episodes], max(1, len(ends[:episodes]) // 16)):
            take = lambda n: torch.as_tensor(np.stack([np.asarray(a[n][ends[e] - MOMENTS + 1:ends[e] + 1]) for e in lot]), device=dev)
            body = take("proprio").float()
            with torch.no_grad():                                 # a row holds the picture and the movement chosen THEN; WM2 shifts it itself
                z = wm.observe_sequence(take("observations").float() / 255.0, take("actions").float(), body)[0]["z"]
            z = z.view(len(lot), MOMENTS, -1, wm.rssm.D).float().cpu()
            got.append((z[:, P.WARM:], (body[:, P.WARM:, touch] > 0.5).cpu(), body[:, P.WARM:, :4].cpu()))
    return [torch.cat(x) for x in zip(*got)]


def draw(Y, half, g, n=256):
    """The rows of one batch: any moment, or half of them touches."""
    if not half:
        return torch.randint(len(Y), (n,), device=Y.device, generator=g)
    yes, no = torch.nonzero(Y > 0.5)[:, 0], torch.nonzero(Y <= 0.5)[:, 0]
    pick = lambda x: x[torch.randint(len(x), (n // 2,), device=Y.device, generator=g)]
    return torch.cat([pick(yes), pick(no)])


def teach_touch(D, X, Y, dev, half=False, steps=4000):
    """reach_seen_probe.teach for touches, line for line, with the draw made a choice."""
    from developmental_ai.policy.body_planner import SlotReader
    torch.manual_seed(0)
    net = SlotReader(D, 1).to(dev)
    opt, X, Y = torch.optim.Adam(net.parameters(), 1e-3), X.flatten(0, 1).to(dev), Y.flatten(0, 1).float().to(dev)
    g = torch.Generator(device=dev).manual_seed(0)
    for i in range(steps):
        opt.param_groups[0]["lr"] = 1e-3 * (1 - i / steps) + 1e-5
        j = draw(Y, half, g)
        loss = nn.functional.binary_cross_entropy_with_logits(net(X[j].float())[:, 0], Y[j])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("life")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--dry", action="store_true", help="a few balls and lessons, to see that every line runs; never a result")
    a = ap.parse_args()
    from developmental_ai.policy.body_planner import angle_gap, rank_score
    dev, t0 = "cuda" if torch.cuda.is_available() else "cpu", time.time()
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.2)
    many, few, fresh, exams, steps, moments, eps = (32, 16, 16, 8, 30, 3, 4) if a.dry else (1600, 400, 400, 80, 4000, 50, None)
    wm, p = P.load(a.life, dev)
    weights = lambda: torch.cat([x.flatten().float().cpu() for m in (wm, p.skin, p.reader) for x in m.state_dict().values()]).clone()
    before = weights()
    out = {"life": a.life, "seed": a.seed}
    log = lambda k: print(json.dumps({k: out.get(k), "s": round(time.time() - t0)}), file=sys.stderr, flush=True)
    z, t, feel = own_life(wm, a.life, dev, p.touch, eps)
    out["own_posture_error_rad"] = round(float(np.median(angle_gap(P.told(p.reader, z, dev).numpy(), feel.flatten(0, 1).numpy()))), 4)
    log("own_posture_error_rad")
    with mp.get_context("spawn").Pool(P.WORLDS) as pool:
        see = lambda n, seed, **k: P.watch(wm, pool, a.life, n, seed + a.seed, False, dev, **k)
        rnd, hlp, new = see(many, 1000), see(many, 4000, helped=True), see(fresh, 2000)
    log("lived")
    # `watch` puts whole worlds one after the other: every 4th ball takes the same share of each
    part = lambda c, k: (c["slots"][::k], c["touch"][::k])
    both = tuple(torch.cat(x) for x in zip(part(rnd, 1), part(hlp, 1)))
    k = many // few
    data = {"own": (z, t), "own_half": (z, t), "random": part(rnd, k), "helped": part(hlp, k), "random_4x": part(rnd, 1), "all": both}
    skins = {"lived": p.skin, **{n: teach_touch(wm.rssm.D, *d, dev, half=n == "own_half", steps=steps) for n, d in data.items()}}
    seen = lambda net: rank_score(P.told(net, new["slots"], dev)[:, 0].numpy(), new["touch"].flatten().numpy())
    out["arms"] = {}
    for n, net in skins.items():
        d = data.get(n)
        out["arms"][n] = r = {} if d is None else {"balls": len(d[1]), "balls_touched": int(d[1].any(1).sum()), "touches": int(d[1].sum()),
                                                  "share": round(float(d[1].float().mean()), 4)}
        q = seen(net)
        r["touch_seen"] = None if q is None else round(q, 4)
        r.update(P.exam(wm, a.life, net, dev, 3000 + a.seed, balls=exams, moments=moments))
        r["reaches"] = r["final_m"] <= BAR
        print(json.dumps({n: r, "s": round(time.time() - t0)}), file=sys.stderr, flush=True)
    out["valid"] = out["own_posture_error_rad"] <= READ_BAR and out["arms"]["all"]["reaches"]
    assert torch.equal(before, weights()), "the asking changed the brain"
    out["seconds"] = round(time.time() - t0)
    json.dump(out, open(a.out, "w"), indent=1)
    print("FEW " + json.dumps({"seed": a.seed, "valid": out["valid"], "own_posture_error_rad": out["own_posture_error_rad"],
                               **{n: [r["final_m"], r["within_0.10"]] for n, r in out["arms"].items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
