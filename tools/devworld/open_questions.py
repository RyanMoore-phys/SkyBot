"""LB-2 (GOV-039 section 5): does SkyBot ask about the mystery and not the flicker?

WM2 studies one life in the button-and-lamps room (ordinary 32-moment lessons from its diary), then a second life in the same room is walked
through and three lists of questions are made from what SkyBot itself sees, never from the truth:
  size      the biggest surprises
  unusual   the surprises furthest beyond what a learned model of its own surprise expects there
  looking   things that keep surprising it AND become foreseeable once something further back than one lesson is remembered: found on the
            first half of the life, and counted only if it also holds on the second half
The kinds of thing are SkyBot's own: surprises that look alike. The truth file is read at the very end, to score the lists.

    python tools/devworld/open_questions.py study --diary ROOT --brain B --session 1 --moments N --steps S --out wm.pt
    python tools/devworld/open_questions.py ask   --diary ROOT --brain B --session 2 --moments N --wm wm.pt --truth FILE --out ask.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
LESSON = 32
APART = 8                            # surprises closer than this are one happening
LEAST = 3.0                          # what stands out is at least this many times the everyday surprise
LONGEST = 6000                       # how far back it looks (moments)
KINDS = ("button", "decoy", "lawful", "random")


# ---------------------------------------------------------------------------------------------------------------- studying
def pages(root, brain, session, n):
    from developmental_ai.world_model.diary import Diary
    d = Diary(root, brain, 1, write=False)
    c = d.clip(session, 0, 0, n)
    if c is None:
        raise SystemExit("the diary has a gap in that stretch")
    if not c["felt"].all():
        raise SystemExit("a moment without a body reading")
    return c


def study(c, steps, seed, dev, batch=8, log=print, **wm2):
    from developmental_ai.world_model.wm2 import WM2WorldModel
    torch.manual_seed(seed), np.random.seed(seed)
    x, a, f = c["observations"], torch.as_tensor(c["actions"], device=dev), torch.as_tensor(c["feel"], device=dev)
    wm = WM2WorldModel(obs_dim=x.shape[1], action_dim=a.shape[1], image_size=64, proprio_dim=f.shape[1], record=dev == "cuda", **wm2).to(dev)
    rng, zero, one = np.random.default_rng(seed), torch.zeros(batch, LESSON, device=dev), torch.ones(batch, LESSON, device=dev)
    for i in range(1, steps + 1):
        at = rng.integers(0, len(x) - LESSON + 1, batch)[:, None] + np.arange(LESSON)
        m = wm.train_step(torch.as_tensor(x[at], device=dev).float() / 255.0, a[at], zero, one, proprio=f[at])
        if i % max(1, steps // 5) == 0:
            log(json.dumps({"step": i, "loss": round(m["total"], 4), "one_step": round(m["kl"], 6)}), flush=True)
    return wm


@torch.no_grad()
def walk(wm, c, dev, rows=64, warm=64):
    """The life walked through as it was lived: at each moment WM2 predicts, then sees. Long lives are walked in `rows` stretches side by side,
    each begun `warm` moments early. -> surprise [N], what was unexpected as a picture [N, 3, 8, 8], the state BEFORE each moment [N, L]."""
    wm.eval()
    x, n = c["observations"], len(c["observations"])
    size = -(-n // rows)
    starts = np.arange(0, n, size)
    s, pic, was = np.zeros(n, np.float32), np.zeros((n, 3, 8, 8), np.float32), None
    a, f = c["actions"], c["feel"]
    state = wm.rssm.initial_state(len(starts), dev)
    for k in range(-warm, size):
        t = starts + k
        ok = (t >= 0) & (t < n)
        at = np.clip(t, 0, n - 1)
        before = wm.rssm.get_latent(state)
        led = np.where((t > 0)[:, None], a[np.clip(t - 1, 0, n - 1)], 0.0).astype(np.float32)
        e = wm.embed(torch.as_tensor(x[at], device=dev).float() / 255.0, torch.as_tensor(f[at], device=dev))
        new, info = wm.rssm.observe_step(state, torch.as_tensor(led, device=dev), e)
        if k >= 0:
            miss = wm.rssm.split_embed(e)[1] - wm.rssm.decode(info["prior_z"].view(-1, wm.rssm.K, wm.rssm.D))
            miss = torch.nn.functional.avg_pool2d(miss, 4)
            if was is None:
                was = np.zeros((n, before.shape[1]), np.float32)
            s[t[ok]], pic[t[ok]], was[t[ok]] = (v.cpu().numpy()[ok] for v in (info["surprise"], miss, before))
        live = torch.as_tensor(ok, device=dev)[:, None]
        state = {q: torch.where(live, new[q], state[q]) for q in state}
    return s, pic, was


# ---------------------------------------------------------------------------------------------------------------- three ways of asking
def happenings(score, skip=LESSON):
    """Moments that stand out from the `APART` on either side, biggest first."""
    s = np.array(score, float)
    s[:skip] = -np.inf
    out, taken = [], np.zeros(len(s), bool)
    taken[:skip] = True
    for t in np.argsort(-s, kind="stable"):                       # beside a bigger one: skip it, never stop here (GOV-039 8.6); and what is only
        if not taken[t] and s[t] == s[max(0, t - APART):t + APART + 1].max():    # the slope of a bigger one is no happening of its own
            out.append(int(t))
            taken[max(0, t - APART):t + APART + 1] = True
    return out


def usual(was, s, seed=0, steps=600):
    """How surprised it usually is in a state like this: learned from its own life, each half judged by the other -> log surprise beyond that."""
    y = np.log(s + 1e-7)
    z = (was - was.mean(0)) / (was.std(0) + 1e-3)
    n, out = len(y), np.zeros(len(y), np.float32)
    for k in (0, 1):
        fit = np.arange(n) < n // 2 if k else np.arange(n) >= n // 2
        torch.manual_seed(seed)
        net = torch.nn.Sequential(torch.nn.Linear(z.shape[1], 64), torch.nn.SiLU(), torch.nn.Linear(64, 1))
        opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
        X, Y, rng = torch.as_tensor(z[fit]), torch.as_tensor(y[fit]), np.random.default_rng(seed)
        mid = Y.mean()
        for _ in range(steps):
            i = rng.integers(0, len(X), 256)
            loss = ((net(X[i])[:, 0] + mid - Y[i]) ** 2).mean()
            opt.zero_grad(), loss.backward(), opt.step()
        with torch.no_grad():
            out[~fit] = y[~fit] - (net(torch.as_tensor(z[~fit]))[:, 0] + mid).numpy()
    return out


def notable(s):
    """Happenings well above the everyday: beyond the middle surprise by 6 times the usual spread (robust, on the log), and at least
    `LEAST` times it: where nothing moves the spread is nil, and ripples of 1 % would all stand out (GOV-039 8.6)."""
    y = np.log(s + 1e-7)
    m = np.median(y)
    floor = m + max(6 * 1.4826 * np.median(np.abs(y - m)), np.log(LEAST))
    return sorted(t for t in happenings(s) if y[t] > floor)


def alike(pic, at, near=0.7):
    """Sort happenings into kinds: the same thing was unexpected in the same place. -> kind of each, in order of first appearance."""
    v = pic[at].reshape(len(at), -1)
    v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
    mean, kind = [], []
    for u in v:
        c = [float(u @ m) / (np.linalg.norm(m) + 1e-9) for m in mean]
        k = int(np.argmax(c)) if c and max(c) >= near else len(mean)
        if k == len(mean):
            mean.append(np.zeros_like(u))
        mean[k] += u
        kind.append(k)
    return np.array(kind, int)


EDGES = np.unique(np.round(np.geomspace(1, LONGEST, 60)).astype(int))   # time is felt in proportion: finer near, coarser far


def rhythm(times, n, half):
    """How often it happens, moment by moment, going by its own past alone (the time since it last happened): learned on the first half."""
    hit = np.zeros(n)
    hit[times] = 1.0
    last = np.full(n, -10 ** 9)
    last[times] = times
    since = np.arange(n) - np.concatenate([[-10 ** 9], np.maximum.accumulate(last)[:-1]])
    bins = np.where(since > LONGEST, len(EDGES), np.searchsorted(EDGES, since, side="right") - 1)
    flat = max(hit[:half].mean(), 1e-6)
    k, e = np.bincount(bins[:half], hit[:half], len(EDGES) + 1), np.bincount(bins[:half], minlength=len(EDGES) + 1) * flat
    return hit, flat * ((k + 1.0) / (e + 1.0))[bins]


def ago(times, n):
    """[stretch, moment]: did it happen that long ago? One row for each stretch of the past that begins further back than a lesson."""
    count = np.concatenate([[0], np.cumsum(np.bincount(times, minlength=n))])     # count[t] = how often before moment t
    now, rows = np.arange(n), []
    far = [e for e in EDGES if e > LESSON]
    for near, end in zip(far[:-1], far[1:]):
        rows.append(count[np.clip(now - near + 1, 0, n)] > count[np.clip(now - end + 1, 0, n)])
    return np.array(rows), list(zip(far[:-1], far[1:]))


def gains(hit, base, was, half):
    """For each row of `was`: how much better it is foreseen when that is remembered, nats a happening: on the first half, where the two rates
    are learned, and on the second, where they are only used."""
    m, out = was.astype(float), []
    k1, e1 = m[:, :half] @ hit[:half], m[:, :half] @ base[:half]
    K, E = hit[:half].sum(), base[:half].sum()
    up, down = (k1 + 1) / (e1 + 1), (K - k1 + 1) / (E - e1 + 1)
    for part in (slice(0, half), slice(half, None)):
        k, e = m[:, part] @ hit[part], m[:, part] @ base[part]
        K, E = hit[part].sum(), base[part].sum()
        out.append((k * np.log(up) - (up - 1) * e + (K - k) * np.log(down) - (down - 1) * (E - e)) / max(1.0, K))
    return out[0], out[1]


def look_back(at, kind, n, few=6, seed=0, turns=40):
    """For each kind that happened often enough: what, how long ago, foretells it best on the first half, and does that hold on the second?
    Chance is measured, not assumed: the same search after the thing itself is slid round the clock, so that nothing foretells it."""
    at, half, rng, out = np.asarray(at, int), n // 2, np.random.default_rng(seed), []
    times = {k: at[kind == k] for k in np.unique(kind)}
    often = {k: t for k, t in times.items() if (t < half).sum() >= few and (t >= half).sum() >= few}
    past = {k: ago(t, n) for k, t in often.items()}

    def best(e, te):
        hit, base = rhythm(te, n, half)
        top = None
        for c in often:
            if c != e:
                g1, g2 = gains(hit, base, past[c][0], half)
                i = int(np.argmax(g1))
                if top is None or g1[i] > top[0]:
                    top = (float(g1[i]), float(g2[i]), int(c), past[c][1][i])
        return top

    for e, te in often.items():
        got = best(e, te)
        if got is None:
            continue
        null = [best(e, np.sort((te + int(rng.integers(n // 10, n - n // 10))) % n))[1] for _ in range(turns)]
        out.append({"kind": int(e), "times": len(te), "suspect": got[2], "ago": [int(v) for v in got[3]], "gain_first": round(got[0], 3),
                    "gain_later": round(got[1], 3), "chance_most": round(max(null), 3), "asked": bool(got[0] > 0 and got[1] > max(0.05, max(null)))})
    return out


# ---------------------------------------------------------------------------------------------------------------- scoring: the truth, last
def truth_of(path, n):
    rows = [json.loads(x) for x in open(path)][1:]
    return {k: np.array([r["t"] for r in rows if k in r["begins"] and r["t"] < n], int) for k in KINDS}


def named(at, truth):
    """What each moment really was: the happening whose stretch it falls in (a push is seen 4 moments before the button is down)."""
    out = []
    for t in at:
        near = [(abs(t - e), k) for k in KINDS for e in truth[k] if -(4 if k in ("button", "decoy") else 1) <= t - e <= 8]
        out.append(min(near)[1] if near else "nothing")
    return np.array(out)


def shares(names):
    return {k: round(float((names == k).mean()), 3) if len(names) else 0.0 for k in KINDS + ("nothing",)}


def ask(s, pic, was, truth, listed=40, seed=0):
    n, out = len(s), {}
    quiet = float(np.median(s))
    seen = {k: np.array([s[max(0, t - (4 if k in ("button", "decoy") else 0)):t + 2].max() for t in truth[k] if t > LESSON]) for k in KINDS}
    out["surprise_over_quiet"] = {k: round(float(np.median(v) / quiet), 2) if len(v) else None for k, v in seen.items()}
    a, b = seen["lawful"], seen["random"]
    out["lawful_above_random"] = round(float(((a[:, None] > b[None]) + 0.5 * (a[:, None] == b[None])).mean()), 3)
    beyond = usual(was, s, seed)
    for name, score in (("size", s), ("unusual", beyond)):
        out[name] = shares(named(happenings(score)[:listed], truth))
    at = np.array(notable(s), int)
    kind = alike(pic, at) if len(at) else np.zeros(0, int)
    names = named(at, truth)
    found = look_back(at, kind, n, seed=seed)
    for f in found:
        for k in ("kind", "suspect"):
            v, c = np.unique(names[kind == f[k]], return_counts=True)
            f[k + "_is"] = f"{v[c.argmax()]} ({c.max()}/{c.sum()})"
    open_ = np.isin(kind, [f["kind"] for f in found if f["asked"]])
    out.update(notable=len(at), notable_are=shares(names), kinds=found, looking=shares(names[open_]), looking_asked=int(open_.sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("study", "ask"))
    ap.add_argument("--diary", required=True)
    ap.add_argument("--brain", required=True)
    ap.add_argument("--session", type=int, required=True)
    ap.add_argument("--moments", type=int, required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=4)              # 8 does not fit beside three benches (2026-12-23)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scene-token", action="store_true")        # the prediction reads the scene memory (wm2.scene_token)
    ap.add_argument("--open-eye", action="store_true")           # born with wm2.open_eye (GOV-039 8.29); a later study takes it from the brain's own record
    ap.add_argument("--wm")
    ap.add_argument("--truth")
    ap.add_argument("--share", type=float, default=0.27)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists")
    dev, t0 = "cuda" if torch.cuda.is_available() else "cpu", time.time()
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.share)
    c = pages(a.diary, a.brain, a.session, a.moments)
    if a.cmd == "study":
        wm = study(c, a.steps, a.seed, dev, a.batch, scene_token=a.scene_token, open_eye=a.open_eye)
        torch.save({"init": wm.init_kwargs, "state": wm.state_dict()}, a.out)
    else:
        from developmental_ai.world_model.wm2 import WM2WorldModel
        got = torch.load(a.wm, map_location=dev, weights_only=False)
        wm = WM2WorldModel(**{**got["init"], "record": False}).to(dev)
        wm.load_state_dict(got["state"])
        s, pic, was = walk(wm, c, dev)
        np.savez_compressed(a.out + ".npz", s=s, pic=pic.astype(np.float16), was=was.astype(np.float16))
        r = ask(s, pic, was, truth_of(a.truth, a.moments), seed=a.seed)
        json.dump(r, open(a.out, "w"), indent=1)
        print("RES " + json.dumps(r))
    print(json.dumps({"seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
