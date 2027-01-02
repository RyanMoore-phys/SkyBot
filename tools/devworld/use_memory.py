"""SkyBot remembers where a covered ball lies, and the part that acts cannot get at it (GOV-038 3.23.3). What would let it? (GOV-038 3.28)

Asked of copies of the kept brains: WM2 stands still, only a fresh touch sense is taught, and then takes the hidden-ball exam (hidden.py). Two things are changed, each alone and both:
  reads     slots          what the touch sense reads today
            scene          the slots and the scene memory h
  taught on seen           the moment of the touch itself, as today. A lid lifts as the hand arrives, so the ball is in sight then: nothing in it asks for memory
            ahead          what WM2 imagined 5 to 8 moments before, through the movements then really made: the very thing the planner asks it about
and with two amounts of life: `own` = every ball in this brain's own memory; `many` = 3,200 balls more, each covered, random movements that follow nothing (can it work at all?).
Nobody tells it where the ball is or that things go on existing: what it is taught is only whether its hand then felt something.

    use_memory.py ask LIFE --lived DIR --seed 5 --out FILE        DIR = what `where_lost.py live` left
    use_memory.py score DIR --seeds 5 6 7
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
AHEAD, FIRST, EVERY, SETTLE, STEPS, BALLS = 8, 5, 2, 3, 4000, 240      # the planner looks 8 on and counts moments 5 to 8; a start every 2 moments; the lesson's own first moment; lessons; exam balls
ARMS = tuple(f"{d}/{t}_{r}" for d in ("own", "many") for t in ("seen", "ahead") for r in ("slots", "scene"))
OPEN = 0.85                                              # a ball in sight must still be found


class Reader(nn.Module):
    """The touch sense's own make (body_planner.SlotReader). With `scene` the rows after the K slots are the scene memory, and every slot is read beside it."""

    def __init__(self, K, D, H, scene):
        super().__init__()
        self.K, self.D, self.H, self.scene, wide = K, D, H, scene, D + (128 if scene else 0)
        self.mem = nn.Sequential(nn.LayerNorm(H), nn.Linear(H, 128), nn.SiLU()) if scene else None
        self.f = nn.Sequential(nn.LayerNorm(wide), nn.Linear(wide, 128), nn.SiLU(), nn.Linear(128, 129))
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))

    def forward(self, z):
        sl, h = z[..., :self.K, :], z[..., self.K:, :].flatten(-2)
        if self.scene:
            sl = torch.cat([sl, self.mem(h)[..., None, :].expand(*sl.shape[:-1], 128)], -1)
        v = self.f(sl)
        return self.out((torch.softmax(v[..., 128:], -2) * v[..., :128]).sum(-2))


class WithMemory:
    """WM2's core for the planner: the same imagining, and the scene memory laid beside the slots."""

    def __init__(self, core):
        self.core, self.imagine_step = core, core.imagine_step

    def slots_of(self, st):
        sl = self.core.slots_of(st)
        return torch.cat([sl, st["h"].reshape(len(sl), -1, sl.shape[-1])], 1)


def own_life(life) -> dict:
    """Every whole ball of the brain's own memory: x [n, 50, pixels] uint8, body [n, 50, 50], act [n, 50, 2] the movement that led to each moment."""
    import study_on as O
    out = {"x": [], "body": [], "act": []}
    for s in O.kept(life):
        ends = np.flatnonzero(np.asarray(s["dones"]).ravel() > 0.5)
        for a, b in zip(np.r_[0, ends[:-1] + 1], ends + 1):
            if b - a == 50:
                act = np.asarray(s["actions"][a:b], np.float32)
                out["x"].append(np.asarray(s["observations"][a:b])), out["body"].append(np.asarray(s["proprio"][a:b, :50], np.float32)), out["act"].append(np.r_[np.zeros((1, act.shape[1]), np.float32), act[:-1]])
    return {k: np.stack(v) for k, v in out.items()}


@torch.no_grad()
def rows(wm, c, touch, dev, batch=100) -> dict:
    """{seen | ahead: (what the touch sense reads [N, K + H/D, D], whether the hand felt something at the moment meant [N])}."""
    core, got = WithMemory(wm.rssm), {"seen": ([], []), "ahead": ([], [])}
    n, T = c["x"].shape[:2]
    for b in np.array_split(np.arange(n), max(1, n // batch)):
        act = torch.as_tensor(np.asarray(c["act"][b]), dtype=torch.float32, device=dev)
        body = torch.as_tensor(np.asarray(c["body"][b]), dtype=torch.float32, device=dev)
        felt, st = body[..., touch] > 0.5, wm.rssm.initial_state(len(b), dev)
        for t in range(T):
            x = torch.as_tensor(np.asarray(c["x"][b, t]), device=dev).float() / 255.0
            st, _ = wm.rssm.observe_step(st, act[:, t], wm.embed(x, body[:, t]))
            if t < SETTLE:
                continue
            got["seen"][0].append(core.slots_of(st).half().cpu()), got["seen"][1].append(felt[:, t].cpu())
            if (t - SETTLE) % EVERY or t + AHEAD >= T:
                continue
            q = st
            for u in range(1, AHEAD + 1):
                q = core.imagine_step(q, act[:, t + u])
                if u >= FIRST:
                    got["ahead"][0].append(core.slots_of(q).half().cpu()), got["ahead"][1].append(felt[:, t + u].cpu())
    return {k: (torch.cat(z), torch.cat(y).float()) for k, (z, y) in got.items()}


def teach(make, z, y, dev, steps, seed=0):
    """As reach_seen_probe.teach: any moment as likely as another."""
    torch.manual_seed(seed)
    net, rng = make().to(dev), np.random.default_rng([seed, 9])
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for i in range(steps):
        opt.param_groups[0]["lr"] = 1e-3 * (1 - i / steps) + 1e-5
        j = torch.as_tensor(rng.integers(0, len(z), 256))
        loss = nn.functional.binary_cross_entropy_with_logits(net(z[j].to(dev).float())[:, 0], y[j].to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()


def passes(r) -> bool:
    """The hidden-ball exam's own bars, and a ball in sight is still found."""
    import hidden as H
    return bool(H.passes(r) and r["open"]["right"] is not None and r["open"]["right"] >= OPEN)


def verdict(got) -> dict:
    """got[seed][arm] = {hidden, unseen, open}. An arm works when it passes in at least 2 of 3 brains; the answer is the first line that fits."""
    n = {a: sum(passes(r[a]) for r in got.values()) for a in ("lived", *ARMS)}
    ok = lambda a: len(got) >= 3 and n[a] >= 2
    both, scene, ahead = ok("many/ahead_scene"), ok("many/seen_scene"), ok("many/ahead_slots")
    need = "nothing: it passes already" if ok("lived") else "only more practice" if ok("many/seen_slots") else "only the look ahead" if ahead else "only the memory" if scene else "both" if both else "not by the touch sense"
    arm = {"only more practice": "seen_slots", "only the look ahead": "ahead_slots", "only the memory": "seen_scene", "both": "ahead_scene"}.get(need)
    return {"needs": need, "own_life_is_enough": bool(arm and ok(f"own/{arm}")), "passes_in": n, "brains": len(got)}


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
            raise SystemExit("USE_MEMORY these records are not of one kind, or practice")
        out = {**verdict({s: r["arms"] for s, r in d.items()}), "right": {s: {k: [r["arms"][k][c]["right"] for c in ("hidden", "unseen", "open")] for k in r["arms"]} for s, r in d.items()}}
        json.dump(out, open(os.path.join(a.path, "score.json"), "w"), indent=1)
        print("USE_MEMORY " + json.dumps(out))
        return 0
    import hidden as H
    import reach_seen_probe as P
    from developmental_ai.policy.body_planner import rank_score
    dev, t0 = "cuda" if torch.cuda.is_available() else "cpu", time.time()
    wm, p = P.load(a.path, dev)
    was = torch.cat([v.flatten().float().cpu() for v in wm.state_dict().values()]).clone()
    K, D, HH = wm.rssm.K, wm.rssm.D, wm.rssm.deterministic_size
    many = {k: np.load(os.path.join(a.lived, f"hidden_teach_{k}.npy"), mmap_mode="r") for k in ("x", "body", "act")}
    new = {k: np.load(os.path.join(a.lived, f"hidden_fresh_{k}.npy"), mmap_mode="r") for k in ("x", "body", "act")}
    data, fresh = {"own": rows(wm, own_life(a.path), p.touch, dev), "many": rows(wm, many, p.touch, dev)}, rows(wm, new, p.touch, dev)
    out = {"life": a.path, "seed": a.seed, "dry": a.dry, "tree": os.path.basename(os.getcwd()), "touches": {d: {k: [int(y.sum()), len(y)] for k, (_, y) in v.items()} for d, v in data.items()}, "arms": {}, "tells_a_touch_ahead": {}}
    print("ROWS", json.dumps(out["touches"]), round(time.time() - t0), "s", flush=True)
    for arm in ("lived", *ARMS):
        if arm == "lived":
            net, core = p.skin, wm.rssm
        else:
            d, how = arm.split("/")
            taught, reads = how.split("_")
            net, core = teach(lambda: Reader(K, D, HH, reads == "scene"), *data[d][taught], dev, 40 if a.dry else STEPS, seed=a.seed), WithMemory(wm.rssm)
        with torch.no_grad():                                      # told beside it: on fresh covered balls, is what it imagines before a touch told from what it imagines before none?
            z, y = fresh["ahead"]
            s = torch.cat([net((v if arm != "lived" else v[:, :K]).to(dev).float())[:, 0].float().cpu() for v in z.split(4096)])
        out["tells_a_touch_ahead"][arm] = round(rank_score(s.numpy(), y.numpy() > 0.5), 4)
        out["arms"][arm] = {c: H.exam(wm, a.path, net, dev, 7000 + a.seed, wait=0, balls=8 if a.dry else BALLS, core=core, **kw) for c, kw in H.CONDITIONS.items()}
        print("ARM", arm, json.dumps({c: out["arms"][arm][c] for c in H.CONDITIONS}), out["tells_a_touch_ahead"][arm], round(time.time() - t0), "s", flush=True)
    assert torch.equal(was, torch.cat([v.flatten().float().cpu() for v in wm.state_dict().values()])), "WM2 was changed"
    json.dump(out, open(a.out, "w"), indent=1)
    print("USE_MEMORY_ASKED", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
