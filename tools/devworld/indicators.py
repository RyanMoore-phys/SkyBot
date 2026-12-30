"""Four of the consciousness indicators (GOV-041, step 2), asked of brains already kept: ASS-050. Asked from outside, on the processor; nothing in a brain is changed,
trained or paid. Every cut keeps the brain among things it knows: the same pictures, with another past or another movement in place of its own.

  gather (RPT-1)  six looks at pictures too poor for one look. How much of the BALL is in its drawing after all six, after the last alone, and when the five before it were
                  spent on a twin scene that has the ball elsewhere?                   score = all six - the better of the other two - what six CLEAR looks give over one (slots that
                  only need time to settle gather nothing)
  expect (HOT-1)  clear looks, then poor ones. The same for its own expectation of the scene, an expectation of the twin's, and the poor pictures by themselves.
                  score = own - the better of the other two, and nothing unless the poor pictures themselves still change the drawing (`eye`, 1 %
                  of the ball: after clear looks a good brain gives poor ones little weight): memory with the eye shut is not seeing
  mine (AE-2)     one and the same change in the picture, once as the result of its own movement and once beside another movement: in what share is it less surprised by its own?
  outside (AE-2)  while it moves, someone else pushes the ball a little. How well does its own surprise tell pushed scenes from the same ones unpushed (0.5 = not at all), knowing its own
                  movement, given another, or expecting nothing to move?               score = own - the better of the other two. A brain that places its arm by feel alone and does
                  not see passes `mine`; it cannot pass this
  space (HOT-4)   the ball at many places: do the distances inside follow the distances outside, among balls that do not overlap (where pictures say nothing about how far)?
                  score = its rank correlation - the better of the newborn's and the pictures' own. Ranks count differences of any size, so `moves` stands beside it: how far the ball's
                  place moves the slots, over how far the arm's does.   dense: 0.64 = bell-shaped numbers, near 0 = few units active

    MUJOCO_GL=egl CUDA_VISIBLE_DEVICES= PYTHONPATH=.:tools:tools/devworld python tools/devworld/indicators.py ask LIFE --out FILE [--newborn] [--noise S] [--poor K]
    ... indicators.py score DIR          --out DIR/read.json          (DIR holds what `ask` wrote: open_s21 .. s25, newborn_s21 .. s25, blind_s22, blind_s24)
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."), os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
SCENES, CLEAR, AHEAD, HOLD, APART, LOOKS = 60, 10, 5, 5, 0.08, 6   # scenes a set; clear moments first; moments ahead in `mine` and `outside`; moments a movement is held; metres: two balls that do not overlap; looks in `gather`
OPEN = 0.01                                                      # the share of the ball that the poor pictures must still move in `expect`
SETS = (900, 1900)                                               # two sets of scenes: the difference between them is the measure's own noise


def world():
    from tools.devworld.reach_world import ReachWorld
    return ReachWorld(seed=0)


def picture(w, q=None, ball=None, colour=None, hidden=False):
    """The world's picture, with the ball, its colour or the arm put somewhere for this one picture."""
    d, g = w.data, w.model.geom("ball").rgba
    keep = d.qpos.copy(), d.qvel.copy(), d.mocap_pos.copy(), g.copy()
    if q is not None:
        d.qpos[:2] = q
    if ball is not None:
        d.mocap_pos[0, :2] = ball
    if colour is not None:
        g[:3] = colour
    if hidden:
        g[3] = 0.0
    w._mj.mj_forward(w.model, d)
    x = w._obs()
    d.qpos[:], d.qvel[:], d.mocap_pos[:] = keep[:3]
    g[:] = keep[3]
    w._mj.mj_forward(w.model, d)
    return x


def lives(w, seed, n=SCENES, moments=CLEAR + AHEAD, nudge=0.04):
    """n scenes of held random movements. x: pictures; bare: without the ball; twin: the ball somewhere else, everything else the same; act[t] led to x[t].
    `nudged`: the last picture with the ball pushed `nudge` metres by someone else. `else_`: from the last clear moment on, another movement; y: what the world shows after it."""
    out = {k: [] for k in ("x", "bare", "twin", "act", "else_", "y", "nudged")}
    for i in range(n):
        rng = np.random.default_rng([seed, i])
        w.reset(seed=int(rng.integers(2 ** 31)))
        here = w.target()
        while True:                                              # the twin's ball: a place the world itself could have chosen, clear of this one
            keep = w.data.qpos.copy(), w.data.ctrl.copy()
            w.reset()
            there = w.target()
            w.data.qpos[:], w.data.ctrl[:], w.data.mocap_pos[0, :2] = keep[0], keep[1], here
            w._mj.mj_forward(w.model, w.data)
            if np.linalg.norm(here - there) > 2 * APART:
                break
        rows, a = {k: [] for k in ("x", "bare", "twin", "act")}, np.zeros(2, np.float32)
        for t in range(moments):
            if t:
                if (t - 1) % HOLD == 0 and t < CLEAR or t == CLEAR:
                    a = rng.uniform(-1, 1, 2).astype(np.float32)
                w.step(a)
            for k, v in zip(rows, (picture(w), picture(w, hidden=True), picture(w, ball=there), a.copy())):
                rows[k].append(v)
            if t == CLEAR - 1:
                fork = w.data.qpos.copy(), w.data.qvel.copy(), w.data.ctrl.copy()
        way = rng.uniform(0, 2 * np.pi)
        out["nudged"].append(picture(w, ball=here + nudge * np.array([np.cos(way), np.sin(way)])))
        while True:
            b = rng.uniform(-1, 1, 2).astype(np.float32)
            if np.abs(b - a).max() > 0.5:
                break
        w.data.qpos[:], w.data.qvel[:], w.data.ctrl[:] = fork
        w._mj.mj_forward(w.model, w.data)
        ys = []
        for _ in range(AHEAD):
            w.step(b)
            ys.append(picture(w))
        for k, v in rows.items():
            out[k].append(np.stack(v))
        out["else_"].append(b)
        out["y"].append(np.stack(ys))
    return {k: np.stack(v) for k, v in out.items()}


def along(drawn, base, d):
    """How much of the change `d` is in the drawing, measured from `base`: summed over all scenes, 1 = all of it."""
    return float(((drawn - base) * d).sum() / (d ** 2).sum())


class Brain:
    def __init__(self, wm):
        self.wm, self.c = wm, wm.rssm

    def see(self, x, noise=0.0, seed=0):
        """uint8 pictures [n, h, w, 3] -> (what the eye tells, the small clear picture it is judged by)."""
        import torch
        if x.shape[-1] != 3:
            raise ValueError(f"pictures as the world gives them, [n, h, w, 3]: {x.shape}")
        v = torch.as_tensor(np.moveaxis(x, -1, 1).astype(np.float32) / 255.0)      # the loop hands colours first; the other way round is taken silently and is nonsense
        clear = self.wm._frames(v)[1]
        if noise:
            v = (v + noise * torch.randn(v.shape, generator=torch.Generator().manual_seed(seed))).clamp(0, 1)
        return self.c.features(self.wm._frames(v)[0]), clear.numpy()

    def start(self, n):
        return self.c.init[None].expand(n, -1, -1)

    def step(self, z, a):
        import torch
        return self.c.step(z, torch.as_tensor(np.asarray(a), dtype=torch.float32))

    def look(self, eye, z):
        return self.c.attend(eye, z)[0]

    def draw(self, z):
        return self.c.decode(z).numpy()

    def past(self, x, act):
        """Clear looks through x [n, t, ...]; the slots after the last one."""
        z = self.start(len(x))
        for t in range(x.shape[1]):
            z = self.look(self.see(x[:, t])[0], self.step(z, act[:, t]))
        return z


def gather_expect(b, L, noise, poor, seed=0):
    """Every way of looking is lived twice, with the ball and in the same scene without it: the share is of the DIFFERENCE between the two drawings, so a faint or a grey
    drawing earns nothing. A single look starts as every episode does: from the start slots, one step without a movement. Told beside: `clear` = all looks clear."""
    n, last, still = len(L["x"]), CLEAR - 1, np.zeros((len(L["x"]), 2), np.float32)
    single = lambda eye: b.look(eye, b.step(b.start(n), still))      # noqa: E731

    def six(x, before):
        zs = {"six": b.start(n), "twin": b.start(n), "clear": b.start(n)}
        for t in range(LOOKS):
            eye, good = b.see(x[:, t], noise, seed=seed + 100 + t)[0], b.see(x[:, t])[0]
            far = eye if t == LOOKS - 1 else b.see(before[:, t], noise, seed=seed + 100 + t)[0]
            zs = {m: b.look({"six": eye, "twin": far, "clear": good}[m], b.step(z, L["act"][:, t])) for m, z in zs.items()}
        return {**zs, "one": single(eye), "clear_one": single(good)}

    def after(x, before, now):
        own, twin = b.past(x[:, :CLEAR], L["act"]), b.past(before[:, :CLEAR], L["act"])
        zs = {"own": own, "twin": twin, "nolook": own, "clear": own}
        for k in range(1, poor + 1):
            a, eye, good = L["act"][:, last + k], b.see(now[:, last + k], noise, seed=seed + k)[0], b.see(now[:, last + k])[0]
            zs = {m: b.step(z, a) for m, z in zs.items()}
            zs = {m: (z if m == "nolook" else b.look(good if m == "clear" else eye, z)) for m, z in zs.items()}
        return {**zs, "alone": single(eye)}

    def shares(there, gone, t):
        d = b.see(L["x"][:, t])[1] - b.see(L["bare"][:, t])[1]
        return {m: along(b.draw(there[m]), b.draw(gone[m]), d) for m in there}

    x, bare, twin = L["x"], L["bare"], L["twin"]
    g, here = shares(six(x, twin), six(bare, bare), LOOKS - 1), after(x, twin, x)
    e = shares(here, after(bare, bare, bare), last + poor)
    e["eye"] = shares({"own": here["own"]}, {"own": after(x, twin, bare)["own"]}, last + poor)["own"]      # one past, and the poor pictures with the ball or without it
    settle = max(0.0, g["clear"] - g["clear_one"])               # what six looks give when nothing is poor: slots that only need time to settle
    return {"gather": g["six"] - max(g["one"], g["twin"]) - settle, "expect": e["own"] - max(e["twin"], e["alone"]) if e["eye"] >= OPEN else min(0.0, e["own"] - max(e["twin"], e["alone"])), "looks": g, "expects": e}


def auc(high, low):
    """How often a number of `high` lies above one of `low`; a tie is a guess."""
    d = np.asarray(high)[:, None] - np.asarray(low)[None]
    return float(((d > 1e-12) + 0.5 * (np.abs(d) <= 1e-12)).mean())


def own_change(b, L):
    """mine: two movements from one moment, both really made; each picture is met twice, beside the movement that made it and beside the other one.
    outside: the same moments; in the changed ones somebody has pushed the ball a little. The surprise is WM2's own: its expected picture against the one that came."""
    z = b.past(L["x"][:, :CLEAR], L["act"])
    a, o, end = L["act"][:, CLEAR], L["else_"], CLEAR - 1 + AHEAD
    za, zo = z, z
    for _ in range(AHEAD):
        za, zo = b.step(za, a), b.step(zo, o)
    da, do, ds = b.draw(za), b.draw(zo), b.draw(z)
    xa, xo, moved = (b.see(v)[1] for v in (L["x"][:, end], L["y"][:, -1], L["nudged"]))
    err = lambda d, x: ((d - x) ** 2).mean((1, 2, 3))            # noqa: E731
    lead = np.concatenate([err(do, xa) - err(da, xa), err(da, xo) - err(do, xo)])
    tell = {m: auc(err(d, moved), err(d, xa)) for m, d in (("own", da), ("other", do), ("still", ds))}
    return {"mine": float(np.mean((lead > 1e-12) + 0.5 * (np.abs(lead) <= 1e-12))), "outside": tell["own"] - max(tell["other"], tell["still"]), "tells": tell}


def rank(v):
    order = np.argsort(v, kind="stable")
    r = np.empty(len(v))
    r[order] = np.arange(len(v))
    _, inv = np.unique(v, return_inverse=True)
    return (np.bincount(inv, r) / np.bincount(inv))[inv]


def follow(inside, outside):
    a, b = rank(np.asarray(inside)), rank(np.asarray(outside))
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0


def dense(z):
    z = np.abs(np.asarray(z, float))
    return float(z.mean() ** 2 / (z ** 2).mean())


def space(b, w, seed, places=30, postures=4):
    """Still scenes, looked at five times. Places: random ones the world could choose. Colours: a circle of twelve hues; told only, since these brains have only ever lived with a red ball."""
    import colorsys
    from tools.devworld.reach_world import J1, J2
    rng, got = np.random.default_rng([seed, 7]), {k: [] for k in ("place", "place_pixels", "hue", "hue_pixels", "dense")}
    middle, spread = [], []
    lo, hi = np.array([J1[0], J2[0]]), np.array([J1[1], J2[1]])
    for _ in range(postures):
        w.reset(seed=int(rng.integers(2 ** 31)))
        q, here = w.data.qpos[:2].copy(), w.target()
        spots = []
        for _ in range(places):
            w.reset()
            spots.append(w.target())
        hues = np.arange(12) / 12.0
        sets = {"place": [picture(w, q=q, ball=s) for s in spots], "hue": [picture(w, q=q, ball=here, colour=colorsys.hsv_to_rgb(h, 0.83, 0.9)) for h in hues]}
        far = {"place": np.linalg.norm(np.array(spots)[:, None] - np.array(spots)[None], axis=-1), "hue": np.abs(((hues[:, None] - hues[None]) + 0.5) % 1 - 0.5)}
        for name, x in sets.items():
            x = np.stack(x)
            act = np.repeat(((q - lo) / (hi - lo) * 2 - 1)[None, None], len(x), 0).repeat(5, 1)
            z = b.past(np.repeat(x[:, None], 5, 1), act).numpy().reshape(len(x), -1)
            pix = b.see(x)[1].reshape(len(x), -1)
            i, j = np.triu_indices(len(x), 1)
            ok = far[name][i, j] > (APART if name == "place" else 0)
            for key, v in ((name, z), (name + "_pixels", pix)):
                got[key].append(follow(np.linalg.norm(v[i] - v[j], axis=-1)[ok], far[name][i, j][ok]))
            if name == "place":
                got["dense"].append(dense(z))
                middle.append(z.mean(0))
                spread.append(np.linalg.norm(z - z.mean(0), axis=1).mean())
    middle = np.stack(middle)
    arm = np.linalg.norm(middle - middle.mean(0), axis=1).mean()
    return {**{k: float(np.mean(v)) for k, v in got.items()}, "moves": float(np.mean(spread) / arm)}


def ask(life, newborn=False, noise=0.25, poor=3, scenes=SCENES, kept=None, nudge=0.04):
    import torch
    import reach_seen_probe as P
    wm, _ = P.load(life, "cpu")
    if wm.rssm.scene_tok is not None:
        raise SystemExit("this brain predicts from its scene memory too, which this tool does not feed")
    if newborn:                                                  # the same brain on the day it was born
        d = torch.load(os.path.join(life, "snaps", "snap_0.pt"), map_location="cpu", weights_only=False)
        if d["lesson"] != 0:
            raise SystemExit("not a newborn")
        wm.load_state_dict(d["wm"])
        wm.rssm.open_eye = bool(d.get("open_eye", wm.rssm.open_eye))
    if kept:                                                     # a brain of the same build kept by study_on.py
        d = torch.load(kept, map_location="cpu", weights_only=False)
        wm.load_state_dict(d["wm"])
        wm.rssm.open_eye = bool(d.get("open_eye", wm.rssm.open_eye))
    b, w, rows = Brain(wm), world(), []
    with torch.no_grad():
        for s in SETS:
            L = lives(w, s, scenes, nudge=nudge)
            rows.append({"set": s, **gather_expect(b, L, noise, poor, seed=1000 * s), **own_change(b, L), "space": space(b, w, s)})
    w.close()
    if not all(math.isfinite(v) for r in rows for v in (r["gather"], r["expect"], r["mine"], r["outside"], *r["space"].values())):
        raise SystemExit("broken numbers: nothing was asked")
    return {"life": life, "newborn": newborn, "kept": kept, "open_eye": bool(wm.rssm.open_eye), "noise": noise, "poor": poor, "nudge": nudge, "scenes": scenes, "sets": rows}


SEEDS = (21, 22, 23, 24, 25)
LEAST = {"gather": 0.1, "expect": 0.1, "mine": 0.2, "outside": 0.05, "place": 0.1}      # ASS-050 section 3: a tenth of the ball; 70 % right (0.5 + 0.2); a twentieth more told apart; a tenth of a rank correlation
ASKED = {"noise": 0.25, "poor": 3, "nudge": 0.04, "scenes": 60}    # ASS-050 section 3: the bars hold for these settings only
MOVES, DENSE, FAMILY = 0.1, 0.32, 5                              # the ball's place moves the slots at least a tenth as much as the arm does; half of what bell-shaped numbers give; five questions share the 5 %


def numbers(brain, newborn):
    """One brain's scores in each of the two sets of scenes, less what its own newborn already had."""
    out = {k: [] for k in LEAST}
    for a, n in zip(brain["sets"], newborn["sets"]):
        for k in ("gather", "expect", "outside"):
            out[k].append(a[k] - max(0.0, n[k]))
        out["mine"].append(a["mine"] - max(0.5, n["mine"]))
        out["place"].append(a["space"]["place"] - max(n["space"]["place"], a["space"]["place_pixels"]))
    return out


def score(folder):
    """Five opened-eye brains against the bars. A record that is missing, foreign or made with other settings stops it."""
    import power_plan as W
    got = {}
    for kind in ("open", "newborn", "blind"):
        for s in SEEDS if kind != "blind" else (22, 24):
            f = os.path.join(folder, f"{kind}_s{s}.json")
            if not os.path.exists(f):
                raise SystemExit(f"{f} is missing: nothing is read")
            r = got[kind, s] = json.load(open(f))
            want = ("plain" if kind == "blind" else "open") + f"/plain_s{s}"
            if not r["life"].rstrip("/").endswith(want) or r["newborn"] != (kind == "newborn") or r["kept"] or r["open_eye"] != (kind != "blind"):
                raise SystemExit(f"{f} is not {kind} {s}: {r['life']}, newborn {r['newborn']}, opened eye {r['open_eye']}")
            if [v["set"] for v in r["sets"]] != list(SETS) or any(r[k] != v for k, v in ASKED.items()):
                raise SystemExit(f"{f} was asked in another way than ASS-050 registers")
    rows = {s: numbers(got["open", s], got["newborn", s]) for s in SEEDS}
    out, exact, bars = {}, {}, {}                                # every verdict is reached on the exact numbers; only what is shown is rounded
    for k, least in LEAST.items():
        each = [float(np.mean(rows[s][k])) for s in SEEDS]
        # the noise of a brain's mean over two sets: half the difference between them
        sd = max(float(np.sqrt(np.mean([((rows[s][k][0] - rows[s][k][1]) / 2) ** 2 for s in SEEDS]))), 1e-6)
        v = W.kofn_verdict(each, sd, family=FAMILY, floor_rule="t", aa_df=len(SEEDS))
        bar = bars[k] = max(v["floor"], least)
        exact[k] = each
        out[k] = {"each": [round(x, 3) for x in each], "floor": round(v["floor"], 3), "bar": round(bar, 3), "beyond": sum(x > bar for x in each), "holds": sum(x > bar for x in each) >= v["k"] and v["mean"] > 0}
    # a question that a brain with a shut eye passes does not ask about seeing
    mean = lambda r, k: float(np.mean([v["space"][k] for v in r["sets"]]))      # noqa: E731
    blind = {k: [float(np.mean([v[k] for v in got["blind", s]["sets"]])) for s in (22, 24)] for k in ("gather", "expect", "outside")}
    blind["place"] = [mean(got["blind", s], "place") - mean(got["blind", s], "place_pixels") if mean(got["blind", s], "moves") >= MOVES else 0.0 for s in (22, 24)]
    void = [k for k, v in blind.items() if max(v) > bars[k]]
    moves, few, first = ([mean(got[kind, s], k) for s in SEEDS] for kind, k in (("open", "moves"), ("open", "dense"), ("newborn", "dense")))
    smooth = sum(e > bars["place"] and m >= MOVES for e, m in zip(exact["place"], moves)) >= 4      # both, in one and the same brain
    sparse = sum(d <= DENSE and d < f for d, f in zip(few, first)) >= 4
    say = lambda ok, *need: "void" if any(k in void for k in need) else "shown" if ok else "not shown"      # noqa: E731
    return {"questions": out, "blind": {k: [round(x, 3) for x in v] for k, v in blind.items()}, "void": void, "moves": np.round(moves, 3).tolist(), "dense": np.round(few, 3).tolist(), "dense_newborn": np.round(first, 3).tolist(), "smooth": bool(smooth), "sparse": bool(sparse),
            "RPT-1": say(out["gather"]["holds"], "gather"), "HOT-1": say(out["expect"]["holds"], "expect"),
            "AE-2": say(out["mine"]["holds"] and out["outside"]["holds"], "outside"), "HOT-4": say(smooth and sparse, "place")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("ask", "score"))
    ap.add_argument("where")
    ap.add_argument("--out")
    ap.add_argument("--newborn", action="store_true")
    ap.add_argument("--kept")
    ap.add_argument("--noise", type=float, default=0.25)
    ap.add_argument("--nudge", type=float, default=0.04)
    ap.add_argument("--poor", type=int, default=3)
    ap.add_argument("--scenes", type=int, default=SCENES)
    a = ap.parse_args()
    if a.what == "score":
        r = score(a.where)
        if a.out:
            with open(a.out, "w") as f:
                json.dump(r, f, indent=1)
        print("READ " + json.dumps(r), flush=True)
        return
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    r = ask(a.where, a.newborn, a.noise, a.poor, a.scenes, a.kept, a.nudge)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(r, f, indent=1)
    print("INDICATORS " + json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
