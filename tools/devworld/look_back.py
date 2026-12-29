"""LB-3 and LB-4 (GOV-039 section 5): does looking back find the true cause of one happening, and does studying the pair teach the link?

  find     LB-3. A life in the button-and-lamps room has been walked by WM2 (`open_questions.py ask`). For every lighting of the lawful lamp in the SECOND half
           SkyBot names 5 suspects: standing-out moments further back than one lesson, those first whose kind, that long ago, foretold this kind of thing
           best in the FIRST half. Beside it, out of the same moments: the newest, the most surprising, random ones. Judged on the FIRST suspect: in a quiet
           room the 5 newest reach far back and hold the cause by themselves (GOV-039 8.16).
  learn    LB-4. One brain goes on studying its first life in one of four ways; every other clip of a batch is an ordinary lesson in all of them. Half of the stitched
           ones are QUIET: a memory without a press, as long ago, before a stretch in which the lamp stays dark. Without them the gap alone would foretell the lamp.
             ordinary  ordinary lessons only
             right     12 moments round the press that lit the lamp, the gap told, 20 moments in which the lamp lights (4a: the memory is handed over)
             wrong     the same lightings and the same presses, matched wrongly: another press, with the true time between
             own       as `right`, the memory SkyBot finds by itself for the things it asks about (4b): no truth enters
  foresee  On a life it never studied: how much of the lamp it foresees one moment ahead when the memory of its press is shown first, less how much of a lamp it sees
           coming at the same time after a quiet memory: the LINK. 1 = it knows; 0 = a lamp after any memory, or after none.

Nothing told is untrue (GOV-039 section 3): every moment was lived by this brain, the earlier one comes first, the time skipped is said. Throwaway brains only.

    python tools/devworld/look_back.py find    --walked ask.json.npz --truth FILE --delay D --moments N --out find.json
    python tools/devworld/look_back.py learn   --diary ROOT --brain B --moments N --truth FILE --delay D --wm wm.pt --way right --steps S --seed K --out wm_right.pt
    python tools/devworld/look_back.py foresee --diary ROOT --brain B --moments N --truth FILE --delay D --wm wm_right.pt --out foresee.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import open_questions as Q  # noqa: E402

STEPS = 20000                        # lessons of a study, unless told
FIRST, THEN = 12, 20                 # moments of the memory, moments of the thing it explains: one lesson together
LIT = 8                              # a lamp's light is over by then (lamp_room.LIT = 6)
BEFORE = 6                           # the memory begins this long before the press
Q_AT = (4, 17)                       # where in its 20 moments the thing happens: drawn, so that its place gives nothing away
SUSPECTS, AHEAD = 5, 0.2             # named; how much more often the first must be right than under each other way of picking one
WAYS = ("ordinary", "right", "wrong", "own")


# ---------------------------------------------------------------------------------------------------------------- finding (LB-3)
def table(at, kind, e, n, half):
    """For things of kind `e`: how much better each (kind, how long ago) foretells them, nats a happening on the first half; 0 where it makes them rarer."""
    times = {c: at[kind == c] for c in np.unique(kind)}
    hit, base = Q.rhythm(times[e], n, half)
    out, edges = {}, np.array([v for v in Q.EDGES if v > Q.LESSON])
    for c, t in times.items():
        if c == e or (t < half).sum() < 1:
            continue
        was, _ = Q.ago(t, n)
        m = was[:, :half].astype(float)
        up = (m @ hit[:half] + 1) / (m @ base[:half] + 1)
        out[c] = np.where(up > 1, np.maximum(Q.gains(hit, base, was, half)[0], 0.0), 0.0)
    return out, edges


def suspects(t, at, kind, tab, edges, few=SUSPECTS):
    """The moments that may have caused what happened at `t`, best first; the newest first among equals. Those with nothing for them are not named."""
    j = np.flatnonzero((at < t - Q.LESSON) & (at > t - Q.LONGEST))[::-1]
    row = np.searchsorted(edges, t - at[j], side="right") - 1
    v = np.array([tab[k][r] if k in tab and 0 <= r < len(edges) - 1 else 0.0 for k, r in zip(kind[j], row)])
    order = np.argsort(-v, kind="stable")
    return at[j[order[v[order] > 0]]][:few]


def is_cause(cand, press):
    """The push is seen from 4 moments before the button is down until it is up again (open_questions.named)."""
    return bool(-4 <= cand - press <= 8)


def find(s, pic, truth, delay, n, seed=0):
    at = np.array(Q.notable(s), int)
    kind, half = Q.alike(pic, at) if len(at) else at, n // 2      # a brain that noticed nothing names nothing: every case a miss
    tabs, got = {}, {k: [] for k in ("looking", "looking_first", "newest", "newest_first", "surprising", "surprising_first", "random", "random_first")}
    for t in truth["lawful"]:
        if t < half or t - delay < Q.LESSON:
            continue
        press, seen = t - delay, np.flatnonzero(np.abs(at - t) <= 2)
        past = at[(at < t - Q.LESSON) & (at > t - Q.LONGEST)]
        right = np.array([is_cause(c, press) for c in past], bool)
        named = np.array([], int)
        if len(seen):                                             # a lighting SkyBot did not notice is a miss, not a case left out
            i = seen[np.argmin(np.abs(at[seen] - t))]
            e = kind[i]
            if e not in tabs:
                tabs[e] = table(at, kind, e, n, half)
            named = suspects(at[i], at, kind, *tabs[e])
        got["looking"].append(any(is_cause(c, press) for c in named))
        got["looking_first"].append(bool(len(named)) and is_cause(named[0], press))
        loud = np.argsort(-s[past], kind="stable")
        got["newest"].append(bool(right[-SUSPECTS:].any()))
        got["newest_first"].append(bool(right[-1:].any()))
        got["surprising_first"].append(bool(right[loud[:1]].any()))
        got["random_first"].append(float(right.mean()) if len(right) else 0.0)
        got["surprising"].append(bool(right[loud[:SUSPECTS]].any()))
        miss = 1.0
        for k in range(min(SUSPECTS, len(past))):                 # five at random, reckoned exactly
            miss *= max(0.0, (len(past) - right.sum() - k) / (len(past) - k))
        got["random"].append(1.0 - miss)
    r = {k: round(float(np.mean(v)), 3) if v else None for k, v in got.items()}
    r["cases"] = len(got["looking"])
    r["found"] = bool(r["cases"] and r["looking_first"] >= 0.5 and all(r["looking_first"] >= r[k + "_first"] + AHEAD for k in ("newest", "surprising", "random")))
    return r


# ---------------------------------------------------------------------------------------------------------------- the pairs (LB-4)
def fits(cause, then, n):
    """The memory ends before the lesson's second part can begin, and both lie inside the life."""
    return cause - BEFORE >= 0 and cause - BEFORE + FIRST <= then - Q_AT[1] and then - Q_AT[0] + THEN <= n


def pairs_of(way, truth, delay, n, rng, mine=None):
    """[(cause, thing)]. `wrong`: the same things, each with the press of another."""
    if way == "own":
        return [p for p in mine if fits(*p, n)]
    presses = set(truth["button"].tolist())
    right = [(int(t - delay), int(t)) for t in truth["lawful"] if int(t - delay) in presses and fits(t - delay, t, n)]
    if way == "right" or not right:
        return right
    c, t = (np.array(x) for x in zip(*right))
    out = []
    for i in range(len(t)):                                       # an earlier press, never the true one, no further back than SkyBot looks
        j = np.flatnonzero((t[i] - c < Q.LONGEST) & (np.abs(t[i] - c - delay) > 8) & np.array([fits(x, t[i], n) for x in c]))
        if len(j):
            out.append((int(c[rng.choice(j)]), int(t[i])))
    return out


def quiet(pairs, things, causes, n, rng):
    """As many lessons of the same lengths in which neither happens: [(memory, stretch)], for `stitch`. No thing begins in the stretch or is still on, no cause in the memory."""
    far, out, tries = np.array([t - c for c, t in pairs]), [], 0
    things, causes = np.sort(np.asarray(things)), np.sort(np.asarray(causes))
    free = lambda v, a, b: np.searchsorted(v, a) == np.searchsorted(v, b, side="right")      # nothing in [a, b]
    while len(out) < len(pairs):
        tries += 1
        if tries > 1000 * len(pairs):
            raise SystemExit("no quiet stretches in this life")
        t = int(rng.integers(n))
        c = t - int(far[rng.integers(len(far))])
        if fits(c, t, n) and free(things, t - Q_AT[1] - LIT, t + THEN) and free(causes, c - BEFORE - 8, c - BEFORE + FIRST + 4):
            out.append((c, t))
    return out


def own_pairs(s, pic, n, seed=0):
    """What SkyBot asks about, each with its first suspect: from its own surprises alone."""
    at = np.array(Q.notable(s), int)
    if not len(at):
        return []
    kind, out = Q.alike(pic, at), []
    for f in Q.look_back(at, kind, n, seed=seed):
        if f["asked"]:
            tab = table(at, kind, f["kind"], n, n // 2)
            for t in at[kind == f["kind"]]:
                who = suspects(t, at, kind, *tab)
                if len(who):
                    out.append((int(who[0]), int(t)))
    return out


def stitch(pairs, rng):
    """[(cause, thing)] -> which moments each lesson shows [B, 32], how many were skipped before each [B, 32], where the thing stands."""
    p = np.array(pairs)
    q = rng.integers(*Q_AT, len(p))
    a, b = p[:, :1] - BEFORE + np.arange(FIRST), (p[:, 1] - q)[:, None] + np.arange(THEN)
    gap = np.zeros((len(p), FIRST + THEN), np.float32)
    gap[:, FIRST] = b[:, 0] - a[:, -1] - 1
    if (gap < 0).any():
        raise ValueError("a memory lies before what it explains")
    return np.concatenate([a, b], 1), gap, FIRST + q


# ---------------------------------------------------------------------------------------------------------------- studying them
def brain(path, dev, **more):
    from developmental_ai.world_model.wm2 import WM2WorldModel
    got = torch.load(path, map_location=dev, weights_only=False)
    torch.manual_seed(0)                                          # the gap's own weights are born here: the same in every arm
    wm = WM2WorldModel(**{**got["init"], **more}).to(dev)
    miss = wm.load_state_dict(got["state"], strict=False)
    if miss.unexpected_keys or any("gap_tok" not in k for k in miss.missing_keys):
        raise SystemExit(f"not this brain: {miss}")
    return wm, bool(miss.missing_keys)


def learn(wm, c, pairs, steps, seed, dev, batch=4, log=print, calm=None):
    """Half of every batch is an ordinary lesson, half stitched ones (`pairs` None: ordinary too), one of a pair to one of `calm`, the quiet ones."""
    torch.manual_seed(seed), np.random.seed(seed)
    x, a, f = c["observations"], torch.as_tensor(c["actions"], device=dev), torch.as_tensor(c["feel"], device=dev)
    rng, pick, half, T = np.random.default_rng(seed), np.random.default_rng([seed, 1]), batch // 2, Q.LESSON
    zero, one, told = torch.zeros(batch, T, device=dev), torch.ones(batch, T, device=dev), 0
    wm.train()
    for i in range(1, steps + 1):
        at, gap = rng.integers(0, len(x) - T + 1, batch)[:, None] + np.arange(T), None      # the ordinary half is the same in every way
        if pairs is not None:
            ix, g, _ = stitch([(calm if calm and k % 2 else pairs)[j] for k, j in enumerate(pick.integers(0, len(pairs), batch - half))], pick)
            at[half:], gap = ix, np.zeros((batch, T), np.float32)
            gap[half:] = g
            told += int((g > 0).sum())
        m = wm.train_step(torch.as_tensor(x[at], device=dev).float() / 255.0, a[at], zero, one, proprio=f[at],
                          **({} if gap is None else {"gap": torch.as_tensor(gap, device=dev)}))
        if i % max(1, steps // 5) == 0:
            log(json.dumps({"step": i, "loss": round(m["total"], 4), "one_step": round(m["kl"], 6), "gaps_told": told}), flush=True)
    return told


@torch.no_grad()
def one_ahead(wm, c, pairs, seed, dev, batch=16):
    """For each lesson, the pictures (32 x 32) at the moment the thing happens, or would: what was, what is, and what was foreseen one moment before; the memory shown first."""
    wm.eval()
    x, a, f, rng, out = c["observations"], c["actions"], c["feel"], np.random.default_rng(seed), []
    for i in range(0, len(pairs), batch):
        ix, gap, at = stitch(pairs[i:i + batch], rng)
        t = lambda v: torch.as_tensor(v, device=dev)
        u, row = wm._unroll(t(x[ix]).float() / 255.0, t(a[ix]), t(f[ix]), gap=t(gap)), np.arange(len(ix))
        out.append(torch.stack([u["tgt"][row, at - 1], u["tgt"][row, at], wm.rssm.decode(u["pred"][row, at])], 1).float().cpu().numpy())
    return np.concatenate(out)


def foresee(wm, c, truth, delay, n, seed, dev):
    """LINK = the share of the lamp foreseen after its press, less the share foreseen after a quiet memory as long ago."""
    right = pairs_of("right", truth, delay, n, np.random.default_rng(seed))
    sets = {"right_memory": right, "quiet_memory": quiet(right, truth["lawful"], truth["button"], n, np.random.default_rng([seed, 2])),
            "wrong_memory": pairs_of("wrong", truth, delay, n, np.random.default_rng(seed))}
    got = {k: one_ahead(wm, c, p, seed, dev) for k, p in sets.items()}
    light = (got["right_memory"][:, 1] - got["right_memory"][:, 0]).mean(0)                  # what the lamp adds to the picture
    r = {}
    for k, v in got.items():
        share = ((v[:, 2] - v[:, 0]) * light).sum((1, 2, 3)) / (light ** 2).sum()
        r[k] = {"cases": len(v), "lamp_foreseen": round(float(share.mean()), 4), "middle": round(float(np.median(share)), 4),
                "error": float(((v[:, 2] - v[:, 1]) ** 2).mean())}
    r["link"] = round(r["right_memory"]["lamp_foreseen"] - r["quiet_memory"]["lamp_foreseen"], 4)
    return r


def asked(words=None):
    """What the command line says; also read by lesson_watch.py, so that both count the same lessons."""
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("find", "learn", "foresee"))
    ap.add_argument("--walked")
    ap.add_argument("--diary")
    ap.add_argument("--brain")
    ap.add_argument("--session", type=int)
    ap.add_argument("--moments", type=int, required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--delay", type=int, required=True)
    ap.add_argument("--wm")
    ap.add_argument("--way", choices=WAYS)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--share", type=float, default=0.27)
    ap.add_argument("--out", required=True)
    return ap.parse_args(words)


def main():
    a = asked()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists")
    dev, t0, truth = "cuda" if torch.cuda.is_available() else "cpu", time.time(), Q.truth_of(a.truth, a.moments)
    if a.cmd == "find":
        w = np.load(a.walked)
        r = find(w["s"], w["pic"].astype(np.float32), truth, a.delay, a.moments, a.seed)
        json.dump(r, open(a.out, "w"), indent=1)
        print("FOUND " + json.dumps(r))
        return
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.share)
    c = Q.pages(a.diary, a.brain, a.session or (1 if a.cmd == "learn" else 2), a.moments)
    if a.cmd == "learn":
        wm, newborn_gap = brain(a.wm, dev, gap_token=True, record=dev == "cuda")
        mine, things, causes = None, truth["lawful"], truth["button"]
        if a.way == "own":                                        # quiet = where it noticed nothing itself
            s, pic, _ = Q.walk(wm, c, dev)
            mine = own_pairs(s, pic, a.moments, a.seed)
            things = causes = np.array(Q.notable(s), int)
        pairs = None if a.way == "ordinary" else pairs_of(a.way, truth, a.delay, a.moments, np.random.default_rng(a.seed), mine)
        note = {"way": a.way, "pairs": 0 if pairs is None else len(pairs), "gap_weights_new": newborn_gap}
        if pairs:                                                 # the truth is read here to describe the pairs, never to choose them (`own`)
            note["true_cause"] = round(float(np.mean([any(is_cause(p, t - a.delay) and abs(t - e) <= 2 for t in truth["lawful"]) for p, e in pairs])), 3)
        elif pairs is not None:
            raise SystemExit("no pair to study: " + json.dumps(note))
        calm = quiet(pairs, things, causes, a.moments, np.random.default_rng([a.seed, 2])) if pairs else None
        if calm:                                                  # described by the truth, as above: how often the lamp lit after all
            note["quiet_with_lamp"] = round(float(np.mean([any(-Q_AT[1] <= t - e <= THEN for t in truth["lawful"]) for _, e in calm])), 3)
        note["gaps_told"] = learn(wm, c, pairs, a.steps, a.seed, dev, calm=calm)
        torch.save({"init": wm.init_kwargs, "state": wm.state_dict(), "note": note}, a.out)
        print("LEARNED " + json.dumps({**note, "steps": a.steps}))
    else:
        wm, _ = brain(a.wm, dev, gap_token=True, record=False)
        r = foresee(wm, c, truth, a.delay, a.moments, a.seed, dev)
        json.dump(r, open(a.out, "w"), indent=1)
        print("FORESEEN " + json.dumps(r))
    print(json.dumps({"seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
