"""Do WM2's slots divide the picture between them, or are they copies of one another? (GOV-038 3.18.1). Asked from outside, on the processor; nothing in the brain is changed.

  owner       the largest slot's share of a place the eye sees, over the 64 places: 1 / slots = all alike, 1 = every place has one owner
  draw_owner  the same for the drawing, over its pixels;  ball_owner: over the ball's pixels alone (the picture beside the same picture without the ball)
  apart       how far the slots are from each other, over their own size: 0 = copies

    MUJOCO_GL=egl CUDA_VISIBLE_DEVICES= PYTHONPATH=.:tools:tools/devworld python tools/devworld/slot_owner.py LIFE [--at 1000 8000]     (snaps/snap_<lesson>.pt; the finished brain is always asked)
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
def ask(life, state=None, moments=60, seed=900):
    import reach_seen_probe as P
    import sight as S
    wm, _ = P.load(life, "cpu")
    if state is not None:
        wm.load_state_dict(state["wm"])
        wm.rssm.open_eye = bool(state.get("open_eye", wm.rssm.open_eye))
    pair = [P.Watch(wm, P.worlds(life, 1, seed, False), "cpu") for _ in range(2)]
    S.without(pair[1].w[0])
    rng, rows = np.random.default_rng(seed), []
    for t in range(moments):
        if t % S.EPISODE == 0:
            [w.reset() for w in pair]
        if t % S.HOLD == 0:
            act = rng.uniform(-1, 1, (1, 2)).astype(np.float32)
        [w.step(act) for w in pair]
        x = [wm._frames(torch.as_tensor(w.x)) for w in pair]
        rows.append(owners(wm.rssm, wm.rssm.features(x[0][0]), pair[0].slots, (x[0][1] - x[1][1]).abs().sum(1)[0] > 0.05))
    [w.close() for w in pair]
    return dict(zip(NAMES, np.round(np.nanmean(rows, 0), 3).tolist()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("life")
    ap.add_argument("--at", nargs="*", type=int, default=[])
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    for n in [*a.at, None]:
        st = None if n is None else torch.load(os.path.join(a.life, f"snaps/snap_{n}.pt"), map_location="cpu", weights_only=False)
        print("SLOTS " + json.dumps({"life": a.life, "lesson": "end" if n is None else n, **ask(a.life, st)}), flush=True)


if __name__ == "__main__":
    main()
