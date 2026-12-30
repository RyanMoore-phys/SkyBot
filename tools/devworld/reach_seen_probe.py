"""What a kept see-it-and-reach brain can see (GOV-038 3.9.4): asked of the brain from outside, nothing in it changed.

In `reach_seen`'s own world, through the loop's own senses, the brain's WM2 watches random held movements beside balls it never met; the evaluator
knows where they are, the brain is never told.
  PLACE   a reader is taught to say where the ball is, from WM2's slots, and scored on other balls. Beside it: the same on the SAME movements with a
          glass ball (no ball in the picture: a guess); the same reader asked for the hand (the tool works); a small network on the pictures themselves
          (the ball is there to be seen, and these are balls enough to learn from); and the reader on slots IMAGINED 8 moments on, where the planner looks.
  TOUCH   a touch reader like the brain's own, taught on at least 5 times the touches of its whole life (half of these movements are steered to the ball
          by the evaluator: touches are what is wanted here). Then the exam, the same 40 fresh balls for every arm: the brain's own touch reader, the
          new one, a glass life's own new one with glass balls, and told the right posture (what arm, planner and WM2 can do).
A "no" means: not by this reader, taught on this many balls.

    MUJOCO_GL=egl PYTHONPATH=.:tools python tools/devworld/reach_seen_probe.py LIFE_DIR --out FILE [--seed 9]      LIFE_DIR holds games/ and out/brain
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch import nn

WORLDS = 8                                            # side by side: each has a renderer of its own, and 40 at once crashed the card's driver
LIVES, FRESH, HELPED, STEPS, WARM, AHEAD = 1600, 400, 1600, 25, 3, 8     # balls to learn from, to be scored on, to touch; moments a ball; first ones left out
PLACE_BAR, SHARE_BAR, ABSENT = 0.06, 0.5, 0.8         # metres (a touch); of the glass ball's error: at most this = there; at least this = not there
REACH_BAR, LEAD, MORE = 0.10, 0.05, 5                 # metres, and metres nearer than glass (3.9.2's bars); times the life's own touches


def load(life: str, dev):
    from developmental_ai.policy.body_planner import BodyPlanner
    from developmental_ai.world_model.wm2 import WM2WorldModel
    ck = os.path.join(life, "out", "brain", "logs", "checkpoints")
    kw = {k: v for k, v in json.load(open(os.path.join(ck, "world_model_arch.json"))).items() if k != "kind"}
    wm = WM2WorldModel(**{**kw, "record": False}).to(dev)
    wm.load_state_dict(torch.load(os.path.join(ck, "world_model.pt"), map_location=dev, weights_only=False))
    d = torch.load(os.path.join(ck, "body_planner.pt"), map_location=dev, weights_only=False)
    p = BodyPlanner(2, 1, dev, slot_dim=wm.rssm.D, touch=int(d.get("touch", -1)))
    p.load_state_dict(d)
    return wm.eval(), p


def worlds(life: str, n: int, seed: int, glass: bool, exam: bool = False, world=None, place=None):
    os.environ["PORT_GAMES_DIR"] = os.path.abspath(os.path.join(life, "games"))
    import brain_portability as BP
    from developmental_ai.environments.wrappers import make_env
    cfg = BP.runnable("reach_seen", "/nonexistent", seed=seed)
    game = {k: v for k, v in cfg["parallel_envs"]["streams"][0]["game_cfg"].items() if k != "return_log"}
    game.update(ball="glass" if glass else "seen", exam_every=0)
    if world is not None:                                        # asked in another world than the one it lives in (GOV-038 3.12)
        game.update(world=world, place="table")
    if place is not None:                                        # GOV-038 3.13: the table with two lids
        game.update(place)
    return [make_env(env_name=game["env_name"], normalize=True, curriculum=False, pixel_obs=True, image_size=64, stream_index=i, seed=seed, game_cfg=game,
                     sensors_cfg=cfg.get("sensors") or None, lifelong=True, universal=cfg["universal"])[0] for i in range(n)]


def sense(info):
    return np.asarray(info["sensors"] if info.get("sensors") is not None else info["proprio"], np.float32)


class Watch:
    """n worlds side by side and WM2's state in each, fed as the loop feeds it: the movement that led here, the picture, the body."""

    def __init__(self, wm, envs, dev):
        self.wm, self.envs, self.dev, self.pool = wm, envs, dev, ThreadPoolExecutor(8)
        self.w = [e.unwrapped.world for e in envs]

    def _see(self, out, act):
        self.x = np.stack([o for o, _ in out]).astype(np.float32)
        self.body = np.stack([sense(i) for _, i in out])
        with torch.no_grad():
            e = self.wm.embed(torch.as_tensor(self.x, device=self.dev), torch.as_tensor(self.body, device=self.dev))
            self.state, _ = self.wm.rssm.observe_step(self.state, torch.as_tensor(act, dtype=torch.float32, device=self.dev), e)
            self.slots = self.wm.rssm.slots_of(self.state).float()

    def reset(self):
        n = len(self.envs)
        self.state = self.wm.rssm.initial_state(n, self.dev)
        self._see(list(self.pool.map(lambda e: e.reset()[:2], self.envs)), np.zeros((n, 2)))

    def step(self, act):
        out = list(self.pool.map(lambda ea: ea[0].step(ea[1]), zip(self.envs, act)))
        self._see([(o[0], o[-1]) for o in out], act)

    def truth(self):
        return np.stack([w.target() for w in self.w]), np.stack([w.hand() for w in self.w]), np.array([w.touching() for w in self.w])

    def close(self):
        [e.close() for e in self.envs]
        self.pool.shutdown()


def live(job):
    """One world in a process of its own: random held movements, a new ball every STEPS moments. `helped`: half of the movements go to the ball."""
    life, balls, seed, glass, helped, k = job
    from tools.devworld import reach_world as R
    e = worlds(life, 1, seed * 100 + k, glass)[0]
    w, rng = e.unwrapped.world, np.random.default_rng([seed, k])
    lo, hi = np.array([R.J1[0], R.J2[0]]), np.array([R.J1[1], R.J2[1]])
    out = {n: [] for n in ("x", "body", "act", "ball", "hand", "touch")}

    def note(o, i, a):
        for n, v in zip(out, (np.round(np.asarray(o) * 255).astype(np.uint8), sense(i)[:64], a, w.target(), w.hand(), w.touching())):
            out[n].append(v)
    for _ in range(balls):
        o, i = e.reset()[:2]
        note(o, i, np.zeros(2))
        a, left = np.zeros(2), 0
        for _ in range(STEPS):
            if left <= 0:
                a, left = rng.uniform(-1, 1, 2), int(rng.integers(3, 13))
                if helped and rng.random() < 0.5:
                    a = np.clip((R.ik(w.target(), w.forearm) - lo) / (hi - lo) * 2 - 1 + rng.normal(0, 0.1, 2), -1, 1)
            left -= 1
            r = e.step(a.astype(np.float32))
            note(r[0], r[-1], a)
    e.close()
    return {n: np.stack(v).reshape(balls, STEPS + 1, *np.shape(v[0])) for n, v in out.items()}


def watch(wm, pool, life, balls, seed, glass, dev, helped=False):
    """What was lived, and what WM2 made of it, from moment WARM on: [balls, STEPS + 1 - WARM, ...]. `ahead`: slots imagined AHEAD moments on from there."""
    got = pool.map(live, [(life, balls // WORLDS, seed, glass, helped, k) for k in range(WORLDS)])
    c = {n: np.concatenate([g[n] for g in got]) for n in got[0]}
    slots, ahead = [], []
    with torch.no_grad():
        for b in np.array_split(np.arange(balls), max(1, balls // 200)):
            st, rows = wm.rssm.initial_state(len(b), dev), []
            for t in range(STEPS + 1):
                e = wm.embed(torch.as_tensor(c["x"][b, t], device=dev).float() / 255.0, torch.as_tensor(c["body"][b, t], device=dev))
                st, _ = wm.rssm.observe_step(st, torch.as_tensor(c["act"][b, t], dtype=torch.float32, device=dev), e)
                rows.append(wm.rssm.slots_of(st).float().cpu())
                if t == STEPS // 2:
                    im = st
                    for u in range(1, AHEAD + 1):
                        im = wm.rssm.imagine_step(im, torch.as_tensor(c["act"][b, t + u], dtype=torch.float32, device=dev))
                    ahead.append(wm.rssm.slots_of(im).float().cpu())
            slots.append(torch.stack(rows, 1)[:, WARM:])
    r = {n: torch.as_tensor(c[n][:, WARM:]) for n in ("x", "ball", "hand", "touch")}
    return dict(r, feel=torch.as_tensor(c["body"][:, WARM:, :4]), slots=torch.cat(slots), ahead=torch.cat(ahead)[:, None])


class Eye(nn.Module):
    def __init__(self):
        super().__init__()
        c = lambda i, o: [nn.Conv2d(i, o, 4, 2, 1), nn.SiLU()]
        self.f = nn.Sequential(*c(3, 32), *c(32, 64), *c(64, 64), *c(64, 64), nn.Flatten(), nn.Linear(1024, 128), nn.SiLU(), nn.Linear(128, 2))

    def forward(self, x):
        return self.f(x.float().view(-1, 3, 64, 64) / 255.0 - 0.5)


def teach(net, X, Y, dev, touch=False, steps=4000):
    torch.manual_seed(0)
    net = net().to(dev)
    opt, X, Y = torch.optim.Adam(net.parameters(), 1e-3), X.flatten(0, 1).to(dev), Y.flatten(0, 1).float().to(dev)
    g = torch.Generator(device=dev).manual_seed(0)
    for i in range(steps):
        opt.param_groups[0]["lr"] = 1e-3 * (1 - i / steps) + 1e-5
        j = torch.randint(len(X), (256,), device=dev, generator=g)
        r = net(X[j].float())
        loss = nn.functional.binary_cross_entropy_with_logits(r[:, 0], Y[j]) if touch else ((r - Y[j] * 10) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def told(net, X, dev):
    return torch.cat([net(x.float().to(dev)).cpu() for x in X.flatten(0, 1).split(2048)])


def miss(net, X, Y, dev):
    return round(float((told(net, X, dev) / 10 - Y.flatten(0, 1)).norm(dim=-1).mean()), 4)


def exam(wm, life, reader, dev, seed, glass=False, posture=False, balls=40, moments=50, n=WORLDS, world=None):
    from developmental_ai.policy.body_planner import TouchCost, plan_held
    from tools.devworld import reach_world as R
    v, rng, start, near = Watch(wm, worlds(life, n, seed, glass, world=world), dev), np.random.default_rng(seed), [], []
    for _ in range(balls // n):
        v.reset()
        v.state = wm.rssm.initial_state(n, dev)                   # as in life: a new life's first picture never reaches the acting state,
        mu = np.zeros((n, 2))                                     # and its first movement is SkyBot's own
        if posture:
            q = np.stack([R.ik(w.target(), w.forearm) for w in v.w])
            goal, cost = np.concatenate([np.cos(q), np.sin(q)], -1), reader
        else:
            goal, cost = np.zeros((n, 1)), TouchCost(reader)
        start.append([w.distance() for w in v.w])
        way = []
        for t in range(moments):
            mu = rng.uniform(-1, 1, (n, 2)) if t == 0 else plan_held(wm.rssm, cost, v.state, torch.as_tensor(goal, dtype=torch.float32, device=dev), mu, rng)
            v.step(np.clip(mu, -1, 1).astype(np.float32))
            mu = mu * (t > 0)
            way.append([w.distance() for w in v.w])
        near.append(way)
    v.close()
    near = np.concatenate(near, 1)                                # [moments, balls]
    d = near[-1]
    return {"start_m": round(float(np.mean(start)), 4), "final_m": round(float(d.mean()), 4), "within_0.10": int((d <= 0.10).sum()), "of": len(d),
            "closest_m": round(float(near.min(0).mean()), 4), "each": [round(float(x), 4) for x in d],
            "raw": {"seed": seed, "start": np.concatenate(start).tolist(), "closest": near.min(0).tolist(), "final": d.tolist()}}      # ball by ball, in the order the seed gives them


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("life")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument("--dry", action="store_true", help="a few balls and lessons, to see that every line runs; never a result")
    a = ap.parse_args()
    from developmental_ai.policy.body_planner import SlotReader, angle_gap, rank_score
    dev, t0 = "cuda" if torch.cuda.is_available() else "cpu", time.time()
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.2)
    lives, fresh, helped, balls, steps, moments = (32, 16, 32, 8, 30, 3) if a.dry else (LIVES, FRESH, HELPED, 40, 4000, 50)
    wm, p = load(a.life, dev)
    weights = lambda: torch.cat([x.flatten().float().cpu() for m in (wm, p.skin, p.reader) for x in m.state_dict().values()]).clone()
    before, D = weights(), wm.rssm.D
    out = {"life": a.life, "seed": a.seed}
    log = lambda k: print(json.dumps({k: out.get(k), "s": round(time.time() - t0)}), file=sys.stderr, flush=True)
    with mp.get_context("spawn").Pool(WORLDS) as pool:
        see = lambda n, seed, glass, **k: watch(wm, pool, a.life, n, seed + a.seed, glass, dev, **k)
        seen, seen_f, glass, glass_f = see(lives, 1000, False), see(fresh, 2000, False), see(lives, 1000, True), see(fresh, 2000, True)
        log("lived")
        more, more_glass = see(helped, 4000, False, helped=True), see(helped, 4000, True, helped=True)
    assert torch.equal(seen["ball"], glass["ball"]) and torch.equal(seen["hand"], glass["hand"]), "the glass twin did not live the same life"
    assert not torch.equal(seen["x"], glass["x"]), "the glass ball was seen"
    assert not {tuple(b) for b in seen["ball"][:, 0].tolist()} & {tuple(b) for b in seen_f["ball"][:, 0].tolist()}, "a ball is in both sets"
    log("touched")
    slot = lambda: SlotReader(D, 2)
    where = teach(slot, seen["slots"], seen["ball"], dev, steps=steps)
    out["place"] = f = {
        "slots": miss(where, seen_f["slots"], seen_f["ball"], dev),
        "slots_imagined": miss(where, seen_f["ahead"], seen_f["ball"][:, :1], dev),
        "slots_glass": miss(teach(slot, glass["slots"], glass["ball"], dev, steps=steps), glass_f["slots"], glass_f["ball"], dev),
        "slots_hand": miss(teach(slot, seen["slots"], seen["hand"], dev, steps=steps), seen_f["slots"], seen_f["hand"], dev),
        "picture": miss(teach(Eye, seen["x"], seen["ball"], dev, steps=steps), seen_f["x"], seen_f["ball"], dev),
        "one_spot": round(float((seen_f["ball"].flatten(0, 1) - seen["ball"].flatten(0, 1).mean(0)).norm(dim=-1).mean()), 4)}
    log("place")
    both = lambda k: [torch.cat([u[k], v[k]]) for u, v in ((seen, more), (glass, more_glass))]
    (z, zg), (t, tg) = both("slots"), both("touch")
    skin, blind = (teach(lambda: SlotReader(D, 1), x, y, dev, touch=True, steps=steps) for x, y in ((z, t), (zg, tg)))
    q = lambda net, d: (lambda x: None if x is None else round(x, 4))(rank_score(told(net, d["slots"], dev)[:, 0].numpy(), d["touch"].flatten().numpy()))
    out["touches"] = {"life": int(p.touched), "new": int(t.sum())}
    out["touch_seen"] = {"own": q(p.skin, seen_f), "new": q(skin, seen_f), "new_glass": q(blind, glass_f)}
    out["own_posture_error_rad"] = round(float(np.median(angle_gap(told(p.reader, seen_f["slots"], dev).numpy(), seen_f["feel"].flatten(0, 1).numpy()))), 4)
    log("touch_seen")
    go = lambda r, **k: exam(wm, a.life, r, dev, 3000 + a.seed, balls=balls, moments=moments, **k)
    out["exam"] = e = {"own": go(p.skin), "new": go(skin), "new_glass": go(blind, glass=True), "told_posture": go(p.reader, posture=True)}
    out["place_valid"] = f["picture"] <= PLACE_BAR and f["slots_hand"] <= PLACE_BAR
    out["place_read"] = "there" if f["slots"] <= min(PLACE_BAR, SHARE_BAR * f["slots_glass"]) else "not there" if f["slots"] >= ABSENT * f["slots_glass"] else "partly"
    out["touch_valid"] = e["told_posture"]["final_m"] <= REACH_BAR and out["touches"]["new"] >= MORE * out["touches"]["life"]
    passes = lambda k: e[k]["final_m"] <= REACH_BAR and e["new_glass"]["final_m"] - e[k]["final_m"] >= LEAD
    out["own_reaches"], out["more_touches_reach"] = passes("own"), passes("new")
    assert torch.equal(before, weights()), "the asking changed the brain"
    out["seconds"] = round(time.time() - t0)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
