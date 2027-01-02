"""The touch sense was given the memory and still took either lid (GOV-038 3.28). Is the ball missing from what WM2 imagines, or were there too few moments that could teach it? (GOV-038 3.28.2)

Asked of copies of the kept brains; WM2 stands still. The TELLING moments are those imagined from a start with the lids down and no lid met yet, in which the hand then really comes to one of the
two places: under one lies the ball, under the other nothing, and only memory tells them apart. Everything else (the hand in the open, a ball in sight) can be told without it.
  holds     in those very moments, at the end of the look ahead: is the ball's side still in the scene memory or the slots, and is the side the hand comes to?  (read from outside, as where_lost.py does)
  taught    the touch sense of 3.28's `many/ahead_scene`, taught on the same moments, drawn four ways:
              plain      any moment as likely as another (3.28's own)
              long       the same, five times as many lessons
              surprised  half of each lesson from the moments it is most wrong about at that time: its own doing, nobody tells it which
              telling    half of each lesson from the telling moments: the evaluator's knowledge, only to learn whether it CAN be taught
Scored on other balls' telling moments: how often one with a touch is put above one without (0.5 = luck), beside the same with glass balls and with the taught balls themselves (high there and
low on others = learned by heart). Only what reaches THERE sits the hidden-ball exam. Told beside it: what `surprised` reaches with FEW balls, as a life has them.

    tell_lids.py ask LIFE --lived DIR --seed 5 --out FILE
    tell_lids.py score DIR --seeds 5 6 7
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."), os.path.dirname(os.path.abspath(__file__))]
import use_memory as U  # noqa: E402

DRAWS, THERE, LUCK, HOLDS, POOL = ("plain", "long", "surprised", "telling"), 0.65, 0.60, 0.85, 4096
SURE, HEART, MOST, FEW = 0.80, 0.90, 3000, (200, 800, 3200)      # a planner that used a rank of 0.65 perfectly would still fail the exam 3 times in 4, one of 0.80 hardly ever; by heart; balls for the outside reader


def meta(c, touch, batch=100) -> dict:
    """What use_memory.rows' `ahead` rows are, one by one in its own order: the ball, how far ahead, whether it is a telling moment, whether the lids were down and unmet at the start, what was felt."""
    down, met = np.asarray(c["down"]).astype(bool), np.asarray(c["met"]).astype(bool)
    felt, never = np.asarray(c["body"][..., touch]) > 0.5, ~np.maximum.accumulate(met, 1)
    n, T = down.shape
    out = {k: [] for k in ("ball", "u", "covered", "telling", "felt")}
    for b in np.array_split(np.arange(n), max(1, n // batch)):
        for t in range(U.SETTLE, T - U.AHEAD):
            if (t - U.SETTLE) % U.EVERY:
                continue
            for u in range(U.FIRST, U.AHEAD + 1):
                covered = down[b, t] & never[b, t]
                for k, v in (("ball", b), ("u", np.full(len(b), u)), ("covered", covered), ("telling", covered & met[b, t + u]), ("felt", felt[b, t + u])):
                    out[k].append(v)
    return {k: np.concatenate(v) for k, v in out.items()}


def teach(make, z, y, dev, steps, draw, telling, seed=0):
    """use_memory.teach, but for which moments a lesson is made of."""
    torch.manual_seed(seed)
    net, rng = make().to(dev), np.random.default_rng([seed, 9])
    opt, tell = torch.optim.Adam(net.parameters(), 1e-3), np.flatnonzero(telling)
    bce = nn.functional.binary_cross_entropy_with_logits
    for i in range(steps):
        opt.param_groups[0]["lr"] = 1e-3 * (1 - i / steps) + 1e-5
        j = rng.integers(0, len(z), 256)
        if draw == "telling":
            j[:128] = tell[rng.integers(0, len(tell), 128)]
        elif draw == "surprised":
            p = torch.as_tensor(rng.integers(0, len(z), POOL))
            with torch.no_grad():
                wrong = bce(net(z[p].to(dev).float())[:, 0], y[p].to(dev), reduction="none")
            j[:128] = p[wrong.topk(128).indices.cpu()].numpy()
        j = torch.as_tensor(j)
        loss = bce(net(z[j].to(dev).float())[:, 0], y[j].to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()


def says(net, z, dev):
    with torch.no_grad():
        return torch.cat([net(v.to(dev).float())[:, 0].float().cpu() for v in z.split(4096)]).numpy()


def one_a_ball(m, want) -> np.ndarray:
    """One wanted row of every ball, drawn by chance (never always the soonest after the lids): a ball counts once."""
    i = np.random.default_rng(3).permutation(np.flatnonzero(want))
    return i[np.unique(m["ball"][i], return_index=True)[1]]


def holds(d, dev, K) -> dict:
    """d = {teach | fresh: (rows, meta, side of every ball)}. The share of fresh balls whose side, and the side the hand comes to, is read right 8 moments ahead: scored on TELLING moments, where the
    touch sense is scored too (a side lost only as the imagined hand arrives would not show elsewhere)."""
    import where_lost as W
    out, last = {}, {p: m["u"] == U.AHEAD for p, (_, m, _) in d.items()}
    for what in ("ball", "hand"):
        pick = {"teach": one_a_ball(d["teach"][1], d["teach"][1]["covered" if what == "ball" else "telling"] & last["teach"])[:MOST], "fresh": one_a_ball(d["fresh"][1], d["fresh"][1]["telling"] & last["fresh"])}
        y = {p: d[p][2][d[p][1]["ball"][i]] * (1 if what == "ball" else np.where(d[p][1]["felt"][i], 1.0, -1.0)) for p, i in pick.items()}
        for name, cut in (("scene", slice(K, None)), ("slots", slice(0, K))):
            X = {p: d[p][0][torch.as_tensor(i)][:, cut].flatten(1).float() for p, i in pick.items()}
            s = W.told(X["teach"], y["teach"], X["fresh"], dev, slots=d["teach"][0].shape[-1] if name == "slots" else 0)
            out[f"{what}_in_{name}"] = round(float((s == y["fresh"]).mean()), 4)
        out[f"{what}_rows"] = [len(pick["teach"]), len(pick["fresh"])]
    return out


def answer(r) -> str:
    """One brain. r: holds; rank[draw] = [other balls, glass balls, the taught balls]; exam[draw] = its exam, for those that reached THERE. A passed exam comes first: it proves that the ball is there."""
    if any(g > LUCK for _, g, _ in r["rank"].values()):
        return "void: a glass ball is known"
    for draw, name in (("plain", "more balls"), ("long", "more lessons"), ("surprised", "its own surprises"), ("telling", "too rarely asked")):
        if draw in r["exam"] and U.passes(r["exam"][draw]):
            return name
    for what, name in (("ball", "lost in the look ahead"), ("hand", "the hand is lost in the look ahead")):
        if max(r["holds"][f"{what}_in_scene"], r["holds"][f"{what}_in_slots"]) < HOLDS:
            return name
    best = max(DRAWS, key=lambda d: r["rank"][d][0])
    if r["rank"][best][0] >= SURE:
        return "told, and not used by the planner" if U.finds(r["exam"][best]) else "taught too badly to find a ball in sight"
    if r["rank"]["telling"][2] >= HEART:
        return "learned by heart: too few different balls"
    return "told too weakly" if r["rank"][best][0] >= THERE else "there, and not learned"


def verdict(got) -> dict:
    each = {s: answer(r) for s, r in got.items()}
    top = max(set(each.values()), key=list(each.values()).count)
    return {"answer": top if len(each) >= 3 and list(each.values()).count(top) >= 2 else "no common answer", "each": each}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("ask", "score"))
    ap.add_argument("path")
    ap.add_argument("--lived")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--seeds", nargs="+", default=["5", "6", "7"])
    ap.add_argument("--out")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.what == "score":
        d = {s: json.load(open(os.path.join(a.path, f"s{s}.json"))) for s in a.seeds}
        if len({(r["dry"], r["tree"]) for r in d.values()}) != 1 or (any(r["dry"] for r in d.values()) and not a.dry):
            raise SystemExit("TELL_LIDS these records are not of one kind, or practice")
        out = {**verdict(d), "brains": {s: {k: r[k] for k in ("holds", "moments", "rank", "few", "exam")} for s, r in d.items()}}
        json.dump(out, open(os.path.join(a.path, "score.json"), "w"), indent=1)
        print("TELL_LIDS " + json.dumps(out))
        return 0
    import hidden as H
    import reach_seen_probe as P
    from developmental_ai.policy.body_planner import rank_score
    dev, t0 = "cuda" if torch.cuda.is_available() else "cpu", time.time()
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.25)
    wm, p = P.load(a.path, dev)
    was = torch.cat([v.flatten().float().cpu() for v in wm.state_dict().values()]).clone()
    K, D, HH, d = wm.rssm.K, wm.rssm.D, wm.rssm.deterministic_size, {}
    for name, part in (("teach", "hidden_teach"), ("fresh", "hidden_fresh"), ("glass", "unseen_fresh")):
        c = {k: np.load(os.path.join(a.lived, f"{part}_{k}.npy"), mmap_mode="r") for k in ("x", "body", "act", "down", "met", "ball")}
        z, y = U.rows(wm, c, p.touch, dev)["ahead"]
        m = meta(c, p.touch)
        assert np.array_equal(y.numpy() > 0.5, m["felt"]), "the rows and what they are do not stand beside each other"
        d[name] = (z, m, np.where(np.asarray(c["ball"])[:, 0, 0] > 0, 1.0, -1.0))
    count = lambda m: {"all": len(m["u"]), "telling": int(m["telling"].sum()), "with_a_touch": int((m["telling"] & m["felt"]).sum()), "balls": len(np.unique(m["ball"][m["telling"]]))}
    out = {"life": a.path, "seed": a.seed, "dry": a.dry, "tree": os.path.basename(os.getcwd()), "moments": {k: count(m) for k, (_, m, _) in d.items()}, "rank": {}, "few": {}, "exam": {}}
    print("MOMENTS", json.dumps(out["moments"]), round(time.time() - t0), "s", flush=True)
    out["holds"] = holds({k: d[k] for k in ("teach", "fresh")}, dev, K)
    print("HOLDS", json.dumps(out["holds"]), round(time.time() - t0), "s", flush=True)
    z, m, _ = d["teach"]
    rank = lambda net, part: round(rank_score(says(net, d[part][0][torch.as_tensor(np.flatnonzero(d[part][1]["telling"]))], dev), d[part][1]["felt"][d[part][1]["telling"]]), 4)
    for n in FEW:
        i = np.flatnonzero(m["ball"] < n)
        net = teach(lambda: U.Reader(K, D, HH, True), z[torch.as_tensor(i)], torch.as_tensor(m["felt"][i]).float(), dev, 40 if a.dry else U.STEPS, "surprised", m["telling"][i], seed=a.seed)
        out["few"][n] = [rank(net, "fresh"), int(len(np.unique(m["ball"][i][m["telling"][i]])))]
    print("FEW", json.dumps(out["few"]), round(time.time() - t0), "s", flush=True)
    for draw in DRAWS:
        steps = 40 if a.dry else U.STEPS * (5 if draw == "long" else 1)
        net = teach(lambda: U.Reader(K, D, HH, True), z, torch.as_tensor(m["felt"]).float(), dev, steps, draw, m["telling"], seed=a.seed)
        out["rank"][draw] = [rank(net, part) for part in ("fresh", "glass", "teach")]
        print("RANK", draw, out["rank"][draw], round(time.time() - t0), "s", flush=True)
        if out["rank"][draw][0] >= THERE or (a.dry and draw == "telling"):
            sit = lambda c, wait: H.exam(wm, a.path, net, dev, 7100 + a.seed, wait=wait, balls=8 if a.dry else U.BALLS, core=U.WithMemory(wm.rssm), **H.CONDITIONS[c])
            out["exam"][draw] = {**{c: sit(c, 0) for c in H.CONDITIONS}, **{f"{c}_later": sit(c, U.LATER) for c in ("hidden", "unseen")}}
            print("EXAM", draw, json.dumps(out["exam"][draw]), round(time.time() - t0), "s", flush=True)
    assert torch.equal(was, torch.cat([v.flatten().float().cpu() for v in wm.state_dict().values()])), "WM2 was changed"
    json.dump(out, open(a.out, "w"), indent=1)
    print("TELL_LIDS_ASKED", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
