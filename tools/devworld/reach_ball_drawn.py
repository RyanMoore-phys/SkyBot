"""How much of the ball does a WM2 that watched the reaching world draw, and what does leaving it out cost? (GOV-038 3.10; read only.)

The same movements are shown twice, with the ball and with a glass ball; the two pictures differ only where the ball is. `drawn` = the share of that difference that is in
WM2's own drawing (1 = the whole ball, 0 = none of it): right after seeing, and AHEAD imagined moments on. `drawn_glass` = the same sum when it was shown the glass
ball (the check: must be near 0). `price` = what a drawing perfect but for the ball would lose, beside what WM2 loses in all.

    MUJOCO_GL=egl PYTHONPATH=.:tools/devworld python tools/devworld/reach_ball_drawn.py RUN_DIR [RUN_DIR ...]      RUN_DIR holds wm.pt (reach_plan.py)
"""
import json
import os
import sys

import numpy as np
import torch

import reach_plan as RP
import reach_plan_diag as D
import reach_world as R

BALLS, MOMENTS, AT, AHEAD, SEED = 100, 20, 10, 8, 770000


def lived(balls: int):
    """[balls, MOMENTS + 1, ...]: pictures with the ball and with glass, movements, body."""
    rng, env, out = np.random.default_rng(SEED), R.ReachWorld(seed=SEED), []
    for b in range(balls):
        acts = np.repeat(rng.uniform(-1, 1, (MOMENTS // 5 + 1, 2)), 5, 0)[:MOMENTS].astype(np.float32)
        two = []
        for glass in (False, True):
            o, _ = env.reset(seed=SEED + b)
            if glass:
                env.hide_target()
                o = env._obs()
            else:
                env.model.geom("ball").rgba[3] = 1.0
                o = env._obs()
            f, p = [o], [RP.body_sense(env)]
            for a in acts:
                f.append(env.step(a)[0])
                p.append(RP.body_sense(env))
            two.append((np.stack(f), np.stack(p)))
        assert np.array_equal(two[0][1], two[1][1]), "the two lives moved differently"
        out.append((two[0][0], two[1][0], acts, two[0][1]))
    env.close()
    return [np.stack(c) for c in zip(*out)]


@torch.no_grad()
def drawings(wm, F, A, P):
    st, prev = wm.rssm.initial_state(len(F), "cpu"), torch.zeros(len(F), 2)
    for t in range(AT + 1):
        st, _ = wm.rssm.observe_step(st, prev, wm.embed(RP.to_rows(F[:, t]), torch.as_tensor(P[:, t])))
        prev = torch.as_tensor(A[:, t])
    draw = wm.rssm.decode
    now = draw(wm.rssm.slots_of(st))
    for t in range(AT, AT + AHEAD):
        st = wm.rssm.imagine_step(st, torch.as_tensor(A[:, t]))
    return now, draw(wm.rssm.slots_of(st))


def main() -> int:
    seen, glass, A, P = lived(BALLS)
    for run in sys.argv[1:]:
        wm = D.load_wm(run, "cpu").eval()
        small = lambda f: wm._frames(RP.to_rows(f))[1]
        out = {"run": os.path.basename(run.rstrip("/"))}
        a, g = drawings(wm, seen, A, P), drawings(wm, glass, A, P)
        for name, k, t in (("now", 0, AT), ("ahead", 1, AT + AHEAD)):
            s, e = small(seen[:, t]), small(glass[:, t])
            ball = s - e
            share = lambda d: round(float(((d - e) * ball).sum() / (ball ** 2).sum()), 3)
            out[name] = {"drawn": share(a[k]), "drawn_glass": share(g[k]), "price": float(f"{(ball ** 2).mean():.3g}"), "loss": float(f"{((a[k] - s) ** 2).mean():.3g}"),
                         "pixels": round(float((ball.abs().amax(1) > 0.02).float().sum((1, 2)).mean()), 1), "hidden_balls": int((ball.abs().amax((1, 2, 3)) <= 0.02).sum())}
        print(json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
