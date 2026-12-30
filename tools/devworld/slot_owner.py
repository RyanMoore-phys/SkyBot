"""Do WM2's slots divide the picture between them, or are they copies of one another? (GOV-038 3.18.1). Asked from outside, on the processor; nothing in the brain is changed.

  owner       the largest slot's share of a place the eye sees, over the 64 places: 1 / slots = all alike, 1 = every place has one owner
  draw_owner  the same for the drawing, over its pixels;  ball_owner: over the ball's pixels alone (the picture beside the same picture without the ball)
  apart       how far the slots are from each other, over their own size: 0 = copies;  apart_last: at the last moment of a stretch, when they have had time to draw together
  seen        the share of the ball that is in the brain's drawing (as sight.py);  seen_alike: the same when every slot is given the average of the five. About as much:
              one slot's worth of numbers holds the whole scene, and dividing it does nothing for the ball. `needs` = seen - seen_alike. DOES NOT PROVE a division: one slot holding everything passes too (3.20.1)
  divided     asks about two things, the ball and the arm. seen: the share of the ball in the drawing (with it and without it). seen_arm: the same
              moment with the arm somewhere else, really moved there and felt there (hiding it asks nothing: brains draw the arm from its feel, 3.20.1). alone: the most that any ONE slot, drawing the
              whole picture by itself, holds of the thing it holds least of. divided = min(seen, seen_arm) - alone: near 0 = one slot has it all, or the brain does not see; high = it takes several

    MUJOCO_GL=egl CUDA_VISIBLE_DEVICES= PYTHONPATH=.:tools:tools/devworld python tools/devworld/slot_owner.py LIFE [--at 1000 8000] [--stretch 25]     (snaps/snap_<lesson>.pt; the finished brain is always asked)
    ... slot_owner.py LIFE --kept DIR/snap_9000.pt ... --stretch 25 --out FILE        (brains kept by study_on.py, asked in this life's world)
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."), os.path.dirname(os.path.abspath(__file__))]
NAMES = ("owner", "draw_owner", "ball_owner", "apart")


@torch.no_grad()
def owners(rssm, features, slots, there=None):
    """One moment: features [1, places, D], slots [1, K, D], there = a mask of pixels or None."""
    K, D = slots.shape[1:]
    a = torch.softmax(torch.einsum("bnd,bkd->bnk", rssm.k(features), rssm.q(rssm.norm_s(slots))) / math.sqrt(D), -1)
    b = slots.reshape(K, D, 1, 1).expand(-1, -1, 8, 8) + rssm.pos_dec(rssm.grid8).T.reshape(1, D, 8, 8)
    m = torch.softmax(rssm.dec(b)[:, 3], 0).max(0)[0]
    s, off = slots[0], ~torch.eye(K, dtype=torch.bool)
    return [float(a.max(-1)[0].mean()), float(m.mean()), float(m[there].mean()) if there is not None and there.any() else math.nan,
            float(torch.cdist(s, s)[off].mean() / s.norm(dim=-1).mean().clamp(min=1e-9))]


@torch.no_grad()
def two(decode, slots, pics):
    """One moment. slots, pics = (whole, without the ball, with the arm elsewhere), [1, K, D] and [3, h, w]. For ball and arm: [what the drawing holds, what slot k alone holds .., the thing's own size]."""
    import sight as S
    K, out = slots[0].shape[1], []
    alone = [decode(z[0][:, None].expand(-1, K, -1)) for z in slots]          # picture k = drawn by slot k by itself
    own = [decode(z)[0] for z in slots]
    for i in (1, 2):
        got, size = S.share(own[0], own[i], pics[0], pics[i])
        out.append([got, *(S.share(alone[0][k], alone[i][k], pics[0], pics[i])[0] for k in range(K)), size])
    return np.array(out)


def verdict(tot):
    """tot = the sum of `two` over the moments."""
    if not np.isfinite(tot).all() or (tot[:, -1] <= 0).any():
        raise SystemExit(f"broken numbers, or the ball or the arm was never in the picture: nothing was asked ({tot[:, -1].tolist()})")
    x = tot[:, :-1] / tot[:, -1:]
    alone = float(x[:, 1:].min(0).max())
    return {"seen_arm": round(float(x[1, 0]), 3), "alone": round(alone, 3), "divided": round(float(x[:, 0].min()) - alone, 3),
            "ball_by_slot": x[0, 1:].round(2).tolist(), "arm_by_slot": x[1, 1:].round(2).tolist()}


@torch.no_grad()
def ask(life, state=None, moments=60, seed=900, stretch=0):
    import reach_seen_probe as P
    import sight as S
    wm, _ = P.load(life, "cpu")
    if state is not None:
        wm.load_state_dict(state["wm"])
        wm.rssm.open_eye = bool(state.get("open_eye", wm.rssm.open_eye))
    stretch = stretch or S.EPISODE
    pair = [P.Watch(wm, P.worlds(life, 1, seed, False), "cpu") for _ in range(3)]
    S.without(pair[1].w[0])
    other = np.random.default_rng(seed + 1)                                  # the third twin has the same ball and its own movements
    rng, rows, last, got, both = np.random.default_rng(seed), [], [], np.zeros(3), 0.0
    for t in range(moments):
        if t % stretch == 0:
            [w.reset() for w in pair]
        if t % S.HOLD == 0:
            act, else_ = (g.uniform(-1, 1, (1, 2)).astype(np.float32) for g in (rng, other))
        [w.step(a) for w, a in zip(pair, (act, act, else_))]
        (q, ball), (q1, ball1), (_, ball2) = ((w.w[0].data.qpos[:2], w.w[0].target()) for w in pair)
        if not (np.array_equal(q, q1) and np.array_equal(ball, ball1) and np.array_equal(ball, ball2)):
            raise SystemExit("the twins did not live the same moments")
        x = [wm._frames(torch.as_tensor(w.x)) for w in pair]
        rows.append(owners(wm.rssm, wm.rssm.features(x[0][0]), pair[0].slots, (x[0][1] - x[1][1]).abs().sum(1)[0] > 0.05))
        if t % stretch == stretch - 1:
            last.append(rows[-1][3])
        drawn, alike = ([wm.rssm.decode(z) for z in slots] for slots in ([w.slots for w in pair[:2]], [w.slots.mean(1, keepdim=True).expand_as(w.slots) for w in pair[:2]]))
        got += [*S.share(*drawn, x[0][1], x[1][1]), S.share(*alike, x[0][1], x[1][1])[0]]
        both = both + two(wm.rssm.decode, [w.slots for w in pair], [v[1][0] for v in x])
    [w.close() for w in pair]
    more = verdict(both)
    seen, alike = got[0] / got[1], got[2] / got[1]
    return {**dict(zip(NAMES, np.round(np.nanmean(rows, 0), 3).tolist())), "apart_last": round(float(np.mean(last)), 3), "seen": round(seen, 3), "seen_alike": round(alike, 3), "needs": round(seen - alike, 3), **more, "moments": moments, "stretch": stretch}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("life")
    ap.add_argument("--at", nargs="*", type=int, default=[])
    ap.add_argument("--kept", nargs="*", default=[])
    ap.add_argument("--stretch", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    more = {"stretch": a.stretch, "moments": 6 * a.stretch if a.stretch else 60}
    asked = [(f, torch.load(f, map_location="cpu", weights_only=False)) for f in a.kept or [os.path.join(a.life, f"snaps/snap_{n}.pt") for n in a.at]]
    asked = [{"brain": f, "lesson": d["lesson"], **ask(a.life, d, **more)} for f, d in asked]
    if not a.kept:
        asked.append({"brain": a.life, "lesson": "end", **ask(a.life, **more)})
    for r in asked:
        print("SLOTS " + json.dumps(r), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(asked, f, indent=1)


if __name__ == "__main__":
    main()
