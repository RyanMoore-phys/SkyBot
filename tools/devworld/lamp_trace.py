"""What tells a play brain the colour of the lawful lamp? (ASS-049 test 2; GOV-038 3.19). Evaluator only: a kept brain is asked, nothing is learned and nothing reaches it.

The same unseen random movements are given again and again, with one thing changed each time:
  pictures   intact | again (the control: must be equal to the last bit) | dark (the lawful lamp never lit) | no_arm (the arm not drawn) | patch (as many pixels hidden elsewhere)
             | shuffled (another moment's picture) | grey (no picture at all)
  movements  past (those already made come from another episode) | ahead (those it is told to imagine do) | both
             | felt (where its joints truly are is given, where every other row gives zeros)
Told for 0, 1, 4 and 8 moments ahead: how much of each lamp's true colour it draws (1 = all, 0 = no better than that lamp's average colour), with a 95 % range over episodes; and how far the
posture its slots are read as is from the true one. In this world a movement IS where the joints shall go, so the movements alone could tell a brain where its hand will be.

    MUJOCO_GL=egl PYTHONPATH=.:tools python tools/devworld/lamp_trace.py LIFE_DIR --out FILE [--episodes 60]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."), os.path.dirname(os.path.abspath(__file__))]
AHEAD, SEED = (0, 1, 4, 8), 975_000                               # no seed any life or exam has used
KEEPS, LOSES = 0.8, 0.2                                           # of what the intact row foresees 4 ahead (GOV-038 3.19, frozen before the first reading)


def film(n, seed, side, **toys):
    """play_goals.babble, every moment drawn as it is, without the lawful lamp's light, without the arm, and with a patch as large as the arm somewhere else."""
    import mujoco
    import play_goals as G
    import play_world as W
    import reach_plan as RP
    import reach_world as R
    rng, w = np.random.default_rng(seed), W.PlayWorld(seed=seed, lawful_side=side, **toys)
    lamps = np.any([np.kron(m, np.ones((2, 2), bool)) for m in G.lamp_mask(side).values()], 0)
    arm = [w.model.geom_rgba[g] for g in range(w.model.ngeom) if w.model.geom(g).type[0] == mujoco.mjtGeom.mjGEOM_CAPSULE] + [w.model.site_rgba[w.hand_id]]
    assert len(arm) == 3, "two bones and a hand"
    yy, xx = np.mgrid[:R.SIZE, :R.SIZE]
    F = {k: np.zeros((n, R.T + 1, R.SIZE, R.SIZE, 3), np.uint8) for k in ("intact", "dark", "no_arm", "patch")}
    A, P, Z = np.zeros((n, R.T, 2), np.float32), np.zeros((n, R.T + 1, RP.P_DIM), np.float32), np.full((n, R.T + 1), "between", object)

    def draw():
        w.renderer.update_scene(w.data, camera="eye")
        return w.renderer.render().copy()

    def keep(e, t, seen):
        F["intact"][e, t], P[e, t], Z[e, t] = seen, RP.body_sense(w), w.zone()
        lit = w.model.geom_rgba[w.lamp[side]]
        was = lit.copy()
        lit[:3] = W.DARK
        F["dark"][e, t] = draw()
        lit[:] = was
        for a in arm:
            a[3] = 0
        F["no_arm"][e, t] = bare = draw()
        for a in arm:
            a[3] = 1
        hidden = (bare != seen).any(-1)
        free = ~hidden & ~lamps
        far = np.where(free, (yy - yy[hidden].mean()) ** 2 + (xx - (R.SIZE - 1 - xx[hidden].mean())) ** 2 if hidden.any() else 0, np.inf)
        F["patch"][e, t] = seen
        F["patch"][e, t].reshape(-1, 3)[np.argsort(far, axis=None, kind="stable")[:min(hidden.sum(), free.sum())]] = 90

    for e in range(n):
        seen, _ = w.reset(seed=int(rng.integers(1 << 30)))
        keep(e, 0, seen)
        left = 0
        for t in range(R.T):
            if left <= 0:
                a, left = rng.uniform(-1, 1, 2), int(rng.integers(RP.HOLD[0], RP.HOLD[1] + 1))
            left -= 1
            A[e, t] = a
            keep(e, t + 1, w.step(a)[0])
    w.close()
    return F, A, P, Z


def ways(F, A, seed):
    """{name: (pictures, movements made, movements to imagine, whether the body is felt)}"""
    rng, n = np.random.default_rng(seed), len(A)
    other = np.roll(np.arange(n), 1)                              # another episode's movements, each whole and in its order
    flat = F["intact"].reshape(-1, *F["intact"].shape[2:])
    pics = {**F, "again": F["intact"].copy(), "shuffled": flat[rng.permutation(len(flat))].reshape(F["intact"].shape), "grey": np.full_like(F["intact"], 128)}
    out = {k: (pics[k], A, A, False) for k in ("intact", "again", "dark", "no_arm", "patch", "shuffled", "grey")}
    out.update(past=(F["intact"], A[other], A, False), ahead=(F["intact"], A, A[other], False), both=(F["intact"], A[other], A[other], False), grey_both=(pics["grey"], A[other], A[other], False),
               felt=(F["intact"], A, A, True))
    return out


@torch.no_grad()
def follow(wm, reader, pics, past, ahead, body, mask, dev, warm, moments):
    """What it draws at both lamps and which posture its slots are read as, for every horizon: {h: (lamps {zone: [E, W, 3 x pixels]}, posture [E, W, 4], slots)}"""
    import reach_plan as RP
    c, n = wm.rssm, len(pics)
    st, prev, got = c.initial_state(n, dev), torch.zeros(n, 2, device=dev), {h: ([], [], []) for h in AHEAD}
    past, ahead = (torch.as_tensor(x, device=dev) for x in (past, ahead))
    at = set(range(warm, moments - max(AHEAD), 3))
    for t in range(moments - max(AHEAD)):
        feel = torch.zeros(n, wm.proprio_dim, device=dev)
        if body is not None:                                      # where the joints are; what else a life's body sense holds stays zero
            feel[:, :4] = torch.as_tensor(body[:, t, :4], device=dev)
        st, _ = c.observe_step(st, prev, wm.embed(RP.to_rows(pics[:, t]).to(dev), feel))
        prev = past[:, t]
        if t in at:
            s, h = {k: v.clone() for k, v in st.items()}, 0
            for h in range(max(AHEAD) + 1):
                if h:
                    s = c.imagine_step(s, ahead[:, t + h - 1])
                if h in AHEAD:
                    sl = c.slots_of(s)
                    d = c.decode(sl).cpu().numpy()
                    got[h][0].append({z: d[:, :, m] for z, m in mask.items()})
                    got[h][1].append(reader(sl).cpu().numpy())
                    got[h][2].append(sl.cpu().numpy())
    return {h: ({z: np.stack([x[z] for x in a], 1) for z in mask}, np.stack(b, 1), np.stack(s, 1)) for h, (a, b, s) in got.items()}, sorted(at)


def share(p, y, on, rng, times=400):
    """1 - error / spread over the moments `on`, and the middle 95 % when the episodes are drawn again."""
    ax = tuple(range(2, y.ndim))
    mean = y[on].mean(0)
    e, v = np.where(on, ((p - y) ** 2).mean(ax), 0).sum(1), np.where(on, ((y - mean) ** 2).mean(ax), 0).sum(1)
    pick = rng.integers(len(e), size=(times, len(e)))
    lo, hi = np.percentile(1 - e[pick].sum(1) / np.maximum(v[pick].sum(1), 1e-12), [2.5, 97.5])
    return {"share": float(1 - e.sum() / v.sum()), "range": [float(lo), float(hi)], "moments": int(on.sum())}


def verdict(rows):
    """What the lamp is read from, 4 moments ahead. Frozen in GOV-038 3.19."""
    at = {k: v["4"]["lawful"]["share"] for k, v in rows.items()}
    if at["intact"] < 0.5:
        return "it does not foresee the lamp"
    kept = {k: v / at["intact"] for k, v in at.items()}
    if kept["grey"] >= KEEPS and kept["both"] <= LOSES:
        return "the movements alone"
    if kept["grey"] <= LOSES and kept["both"] >= KEEPS:
        return "the pictures alone"
    return "both, or neither alone"


def ask(life, dev, episodes=60, kept=None):
    import play_goals as G
    import play_life as L
    import reach_plan as RP
    import reach_seen_probe as P
    import reach_world as R
    from developmental_ai.policy.body_planner import angle_gap
    from tools.devworld.reach_body import world_of
    who = L.identity(life)
    kw = world_of(who["toys"], who["seed"])
    side = kw.pop("lawful_side")
    wm, p = P.load(life, dev)
    key = json.dumps([episodes, SEED + who["seed"], side, kw], sort_keys=True)
    if kept and os.path.exists(kept):                             # brains of one world are asked about one film: drawing it takes longer than asking
        with np.load(kept, allow_pickle=False) as z:
            if str(z["key"]) != key:
                raise ValueError(f"{kept} is the film of another world")
            F, A, body, Z = {k[2:]: z[k] for k in z.files if k.startswith("F_")}, z["A"], z["P"], z["Z"].astype(object)
    else:
        F, A, body, Z = film(episodes, SEED + who["seed"], side, **kw)
        if kept:
            np.savez(kept, key=key, A=A, P=body, Z=Z.astype(str), **{"F_" + k: v for k, v in F.items()})
    mask, rows, base = G.lamp_mask(side), {}, None
    true = wm._frames(RP.to_rows(F["intact"].reshape(-1, *F["intact"].shape[2:])))[1].numpy().reshape(episodes, R.T + 1, 3, 32, 32)
    for name, (pics, past, ahead, felt) in ways(F, A, SEED).items():
        got, at = follow(wm, p.reader, pics, past, ahead, body if felt else None, mask, dev, G.WARM, R.T + 1)
        base = base or got
        rows[name] = {}
        for h in AHEAD:
            to = np.array(at) + h
            lamps, posture, slots = got[h]
            moved = np.linalg.norm(slots - base[h][2], axis=-1).mean() / np.linalg.norm(base[h][2] - base[h][2].mean((0, 1)), axis=-1).mean()
            rows[name][str(h)] = {**{z: share(lamps[z], true[:, to][..., mask[z]], Z[:, to] == z, np.random.default_rng(0)) for z in mask},
                                  "posture_off_rad": float(angle_gap(posture, body[:, to, :4]).mean()), "slots_moved": float(moved)}
    same = all(np.array_equal(x, y) for h in AHEAD for x, y in ((rows["again"][str(h)]["slots_moved"], 0.0), (rows["again"][str(h)]["lawful"]["share"], rows["intact"][str(h)]["lawful"]["share"])))
    return {"life": life, **who, "open_eye": bool(getattr(wm.rssm, "open_eye", False)), "scene_token": wm.rssm.scene_tok is not None, "episodes": episodes, "again_is_equal": same,
            "feeling_reaches_the_slots": rows["felt"]["8"]["slots_moved"] > 0, "verdict": verdict(rows) if same else "void: asked twice, it answered twice differently", "rows": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("life")
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--film", help="a .npz that holds the film, or shall hold it")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    out = ask(a.life, "cuda" if torch.cuda.is_available() else "cpu", a.episodes, a.film)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("TRACE", json.dumps({k: v for k, v in out.items() if k != "rows"}))
    for k, v in out["rows"].items():
        print(f"{k:10s}", " | ".join(f"{h}: lawful {x['lawful']['share']:.2f} noisy {x['noisy']['share']:.2f} posture {x['posture_off_rad']:.2f} slots {x['slots_moved']:.2f}" for h, x in v.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
