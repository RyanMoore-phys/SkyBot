"""What was too little in a life that hardly learned to reach (GOV-038 3.9.9, 3.9.10)? Asked of a kept see-it-and-reach brain; nothing in it changed.

3.9.8: WM2 shows where the ball is, and a touch reader taught on far more reaches. "Far more" was several things at once: touches, balls, the share of
moments with a touch, a brain that had finished learning, and another way of teaching. Here a fresh reader is taught on:
  lesson     the brain's own life through its finished WM2, by the lesson of a life itself (BodyPlanner.lesson, as often): only WM2 stands still
  own        the same life, taught as 3.9.8 taught
  own_half   as `own`, and half of every batch are touches (in life they are 3 to 5 in 100)
  random     400 balls, random movements: a life's moments and touches on twice the balls
  helped     400 balls, half of the movements steered to the ball by the evaluator: a life's moments, many more touches
  random_4x  1,600 balls, random movements
  all        1,600 random and 1,600 helped balls: what 3.9.8 taught
Three readers an arm, each examined on 40 balls of its own, the same 40 for every arm, beside the reader the brain made for itself (`lived`).

    MUJOCO_GL=egl PYTHONPATH=.:tools python tools/devworld/reach_seen_few.py LIFE_DIR --out FILE [--seed 10]
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reach_seen_probe as P  # noqa: E402

BAR, READ_BAR, MOMENTS, WINDOW = 0.10, 0.12, 50, 32   # metres; rad: the brain's own posture reader on its replayed life; moments a ball / a lesson's clip
READERS, GAP, HALF, FELL = 3, 0.03, 0.5, 0.02         # readers an arm; m a brain must have to gain; share of it an arm must give; touch_seen lost by overlearning
ORDER = ("lesson", "own", "own_half", "random", "helped", "random_4x")


def own_life(wm, life, dev, episodes=None):
    """The life as the finished WM2 sees it. Whole balls: slots [balls, MOMENTS, K, D], body [.., 7]. And every clip a lesson could draw, each seen from its
    own first moment on, as in life: [balls * 19, WINDOW, ...]."""
    root, whole, clips = os.path.join(life, "out", "brain", "logs", "checkpoints", "replay_buffer"), [], []

    def look(x, act, body):
        z = []
        with torch.no_grad():                                     # a row holds the picture and the movement chosen THEN; WM2 shifts it itself
            for j in torch.arange(len(x)).split(64):
                z.append(wm.observe_sequence(x[j].to(dev).float() / 255.0, act[j].to(dev), body[j].to(dev))[0]["z"].float().cpu())
        return torch.cat(z).view(*x.shape[:2], -1, wm.rssm.D), body[..., :7].float().clone()
    for s in sorted(os.listdir(root)):
        a = {n: np.load(os.path.join(root, s, n + ".npy"), mmap_mode="r") for n in ("observations", "actions", "dones", "proprio")}
        ends = np.flatnonzero(np.asarray(a["dones"]) > 0.5)
        assert len(ends) and (np.diff(np.r_[-1, ends]) == MOMENTS).all(), f"{s}: a ball that did not last {MOMENTS} moments"
        n = len(ends[:episodes])
        x, act, body = (torch.as_tensor(np.array(a[k][:n * MOMENTS]).reshape(n, MOMENTS, -1)) for k in ("observations", "actions", "proprio"))
        whole.append(look(x, act.float(), body.float()))
        clips += [look(*(v[:, i:i + WINDOW].float() if v is not x else v[:, i:i + WINDOW] for v in (x, act, body))) for i in range(MOMENTS - WINDOW + 1)]
    return [torch.cat(v) for v in zip(*whole)], [torch.cat(v) for v in zip(*clips)]


def draw(Y, half, g, n=256):
    """The rows of one batch: any moment, or half of them touches."""
    if not half:
        return torch.randint(len(Y), (n,), device=Y.device, generator=g)
    yes, no = torch.nonzero(Y > 0.5)[:, 0], torch.nonzero(Y <= 0.5)[:, 0]
    pick = lambda x: x[torch.randint(len(x), (n // 2,), device=Y.device, generator=g)]
    return torch.cat([pick(yes), pick(no)])


def teach_touch(D, X, Y, dev, half=False, steps=4000, seed=0, look=None):
    """reach_seen_probe.teach for touches, line for line, with the draw and the seed made a choice. `look(net)` at an eighth, a quarter and the end."""
    from developmental_ai.policy.body_planner import SlotReader
    torch.manual_seed(seed)
    net = SlotReader(D, 1).to(dev)
    opt, X, Y = torch.optim.Adam(net.parameters(), 1e-3), X.flatten(0, 1).to(dev), Y.flatten(0, 1).float().to(dev)
    g, seen = torch.Generator(device=dev).manual_seed(seed), []
    for i in range(steps):
        opt.param_groups[0]["lr"] = 1e-3 * (1 - i / steps) + 1e-5
        j = draw(Y, half, g)
        loss = nn.functional.binary_cross_entropy_with_logits(net(X[j].float())[:, 0], Y[j])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if look and i + 1 in (steps // 8, steps // 4, steps):
            seen.append(look(net))
    return net.eval(), seen


def life_lesson(job):
    """A life's own lesson, as often as in life, four clips at a time, on clips WM2 sees with finished eyes. In a process of its own, on the processor."""
    from developmental_ai.policy.body_planner import BodyPlanner
    D, z, body, touch, calls, seed = job
    torch.set_num_threads(2)
    p, rng = BodyPlanner(2, 1, "cpu", slot_dim=D, touch=touch, seed=seed), np.random.default_rng([seed, 5])
    for _ in range(calls):
        j = torch.as_tensor(rng.integers(0, len(z), 4))
        p.lesson(z[j], body[j])
    return {k: v.clone() for k, v in p.skin.state_dict().items()}


def judge(arms: dict, posture: float) -> dict:
    """Which arm is the first to give at least half of what `all` gives over `lived`, ball by ball. Its "no" counts only if it did not overlearn."""
    each = {n: np.asarray(r["each"], float) for n, r in arms.items()}

    def gain(n):
        d = each["lived"] - each[n]
        return float(d.mean()), 2 * float(d.std(ddof=1) / np.sqrt(len(d)))
    room, sure = gain("all")
    out = {"room_m": round(room, 4), "counts": bool(posture <= READ_BAR and room >= max(GAP, sure)), "gives": {}, "overlearned": [], "first": None}
    for n in ORDER:
        g, s = gain(n)
        yes = bool(g >= HALF * room and g > s)
        out["gives"][n] = [round(g, 4), round(s, 4), yes]
        way = [w for w in arms[n].get("touch_seen_by_steps") or [] if w and None not in w]
        if not yes and way and np.mean([max(w) - w[-1] for w in way]) > FELL:
            out["overlearned"].append(n)
        if yes and out["first"] is None:
            out["first"] = n
    before = ORDER[:ORDER.index(out["first"])] if out["first"] else ORDER
    out["clear"] = bool(out["counts"] and not set(before) & set(out["overlearned"]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("life")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--dry", action="store_true", help="a few balls and lessons, to see that every line runs; never a result")
    a = ap.parse_args()
    from developmental_ai.policy.body_planner import SlotReader, angle_gap, rank_score
    dev, t0 = "cuda" if torch.cuda.is_available() else "cpu", time.time()
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.2)
    many, few, fresh, exams, steps, moments, eps, readers = (32, 16, 16, 8, 40, 3, 4, 2) if a.dry else (1600, 400, 400, 40, 4000, 50, None, READERS)
    wm, p = P.load(a.life, dev)
    weights = lambda: torch.cat([x.flatten().float().cpu() for m in (wm, p.skin, p.reader) for x in m.state_dict().values()]).clone()
    before, D, W = weights(), wm.rssm.D, P.WARM
    out = {"life": a.life, "seed": a.seed}
    log = lambda k: print(json.dumps({k: out.get(k), "s": round(time.time() - t0)}), file=sys.stderr, flush=True)
    (z, body), (cz, cb) = own_life(wm, a.life, dev, eps)
    z, body = z[:, W:], body[:, W:]
    own = (z, body[..., p.touch] > 0.5)
    out["own_posture_error_rad"] = round(float(np.median(angle_gap(P.told(p.reader, z, dev).numpy(), body[..., :4].flatten(0, 1).numpy()))), 4)
    out["clips"], calls = len(cz), 40 if a.dry else p.count["learned"] // p.learn_steps
    log("own_posture_error_rad")
    with mp.get_context("spawn").Pool(P.WORLDS) as pool:
        see = lambda n, seed, **k: P.watch(wm, pool, a.life, n, seed + a.seed, False, dev, **k)
        rnd, hlp, new = see(many, 1000), see(many, 4000, helped=True), see(fresh, 2000)
        log("lived")
        taught = pool.map(life_lesson, [(D, cz, cb, p.touch, calls, k) for k in range(readers)])
    log("lessons")
    # `watch` puts whole worlds one after the other: every 4th ball takes the same share of each
    part = lambda c, k: (c["slots"][::k], c["touch"][::k])
    k = many // few
    data = {"own": own, "own_half": own, "random": part(rnd, k), "helped": part(hlp, k), "random_4x": part(rnd, 1),
            "all": tuple(torch.cat(x) for x in zip(part(rnd, 1), part(hlp, 1)))}

    def seen(net):
        q = rank_score(P.told(net, new["slots"], dev)[:, 0].numpy(), new["touch"].flatten().numpy())
        return None if q is None else round(q, 4)

    def as_net(sd):
        net = SlotReader(D, 1).to(dev)
        net.load_state_dict(sd)
        return net.eval()
    out["lesson_calls"], out["arms"] = calls, {}
    for n in ("lived", "all", *ORDER):
        d, way = data.get(n), []
        if n == "lived":
            nets = [p.skin] * readers
        elif n == "lesson":
            nets = [as_net(sd) for sd in taught]
        else:
            nets, way = zip(*(teach_touch(D, *d, dev, half=n == "own_half", steps=steps, seed=r, look=seen) for r in range(readers)))
        e = [P.exam(wm, a.life, net, dev, 3000 + a.seed + r, balls=exams, moments=moments) for r, net in enumerate(nets)]
        each = [x for r in e for x in r["each"]]
        out["arms"][n] = r = {"final_m": round(float(np.mean(each)), 4), "by_reader": [x["final_m"] for x in e], "within_0.10": sum(x <= BAR for x in each),
                              "of": len(each), "reaches": bool(np.mean(each) <= BAR), "touch_seen": [seen(net) for net in nets], "touch_seen_by_steps": list(way)}
        if d is not None:
            r.update(balls=len(d[1]), balls_touched=int(d[1].any(1).sum()), touches=int(d[1].sum()), share=round(float(d[1].float().mean()), 4))
        print(json.dumps({n: r, "s": round(time.time() - t0)}), file=sys.stderr, flush=True)
        r["each"] = each
    out["read"] = judge(out["arms"], out["own_posture_error_rad"])
    assert torch.equal(before, weights()), "the asking changed the brain"
    out["seconds"] = round(time.time() - t0)
    json.dump(out, open(a.out, "w"), indent=1)
    print("FEW " + json.dumps({"seed": a.seed, "own_posture_error_rad": out["own_posture_error_rad"], **out["read"],
                               "arms": {n: [r["final_m"], r["within_0.10"]] for n, r in out["arms"].items()}, "seconds": out["seconds"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
