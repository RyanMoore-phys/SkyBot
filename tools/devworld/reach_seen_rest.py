"""How long must WM2 rest for the touch reader to catch up? (GOV-038 3.9.12). Asked of a kept see-it-and-reach brain; nothing in it changed.

3.9.11: a life's own lesson, repeated on the life's own clips through the FINISHED WM2, wins back most of what the life lacked. It was repeated a whole
life long (20,352 lessons), by a newborn reader. Here the reader the brain really has goes on learning while WM2 stands still, and is examined
after 320, 1,280, 5,120 and 20,352 lessons; beside it a newborn one after 5,120 and 20,352. Three runs of lessons each, the same balls for every arm.

    MUJOCO_GL=egl PYTHONPATH=.:tools python tools/devworld/reach_seen_rest.py LIFE_DIR --out FILE [--seed 20]
"""
import argparse
import copy
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reach_seen_few as F  # noqa: E402
import reach_seen_probe as P  # noqa: E402

RESTS, NEWBORN, SHARE = (320, 1280, 5120, 20352), (5120, 20352), 0.75    # lessons; share of the best rest's gain a shorter one must give
FILL = 40                                             # clips by fours that fill the reader's store before it is taught (4,096 moments, about 36)


def on_cpu(x):
    return x.detach().cpu() if torch.is_tensor(x) else {k: on_cpu(v) for k, v in x.items()} if isinstance(x, dict) else [on_cpu(v) for v in x] if isinstance(x, list) else x


def rest(job):
    """BodyPlanner.lesson on clips a resting WM2 sees, by the brain's own reader (`brain`: its planner's saved state) or a newborn one (None): what the
    touch reader has become at each stop."""
    from developmental_ai.policy.body_planner import BodyPlanner
    D, z, body, touch, stops, seed, brain = job
    torch.set_num_threads(2)
    p, rng, out = BodyPlanner(2, 1, "cpu", slot_dim=D, touch=touch, seed=seed), np.random.default_rng([seed, 6]), []
    if brain is not None:
        p.load_state_dict(copy.deepcopy(brain))                   # Adam takes over the state it is handed, and `Pool` hands every run the SAME memory
        steps, p.learn_steps = p.learn_steps, 0                   # its store of recent moments was not saved: filled first, without teaching
        for _ in range(FILL):
            j = torch.as_tensor(rng.integers(0, len(z), 4))
            p.lesson(z[j], body[j])
        p.learn_steps = steps
    for i in range(max(stops)):
        j = torch.as_tensor(rng.integers(0, len(z), 4))
        p.lesson(z[j], body[j])
        if i + 1 in stops:
            out.append({k: v.clone() for k, v in p.skin.state_dict().items()})
    return out


def judge(arms: dict) -> dict:
    """The shortest rest that gives at least SHARE of the BEST one's gain over `lived`, more than two standard errors, and something in every run of
    lessons. No rest gains: the newborn readers that do."""
    each = {n: np.asarray(r["each"], float) for n, r in arms.items()}
    d = {n: each["lived"] - v for n, v in each.items() if n != "lived"}
    gain = {n: (float(v.mean()), 2 * float(v.std(ddof=1) / np.sqrt(len(v)))) for n, v in d.items()}
    runs = {n: [round(float(x.mean()), 4) for x in np.array_split(v, arms[n].get("runs", F.READERS))] for n, v in d.items()}
    has = lambda n: gain[n][0] >= F.GAP and gain[n][0] > gain[n][1]
    rests, new = [f"rest_{k}" for k in RESTS], [f"newborn_{k}" for k in NEWBORN]
    room, counts = max(gain[n][0] for n in rests), any(has(n) for n in rests)
    ok = [n for n in rests if gain[n][0] >= SHARE * room and gain[n][0] > gain[n][1] and min(runs[n]) > 0]
    return {"counts": counts, "shortest": ok[0] if counts and ok else None, "newborn_has_it": [n for n in new if has(n)],
            "gains": {n: [round(g, 4), round(e, 4)] for n, (g, e) in gain.items()}, "by_run": runs}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("life")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20)
    ap.add_argument("--dry", action="store_true", help="a few balls and lessons, to see that every line runs; never a result")
    a = ap.parse_args()
    from developmental_ai.policy.body_planner import SlotReader
    dev, t0 = "cuda" if torch.cuda.is_available() else "cpu", time.time()
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.2)
    exams, moments, eps, readers, cut = (8, 3, 4, 2, 160) if a.dry else (40, F.MOMENTS, None, F.READERS, 1)
    wm, p = P.load(a.life, dev)
    weights = lambda: torch.cat([x.flatten().float().cpu() for m in (wm, p.skin, p.reader) for x in m.state_dict().values()]).clone()
    before, D = weights(), wm.rssm.D
    _, (cz, cb) = F.own_life(wm, a.life, dev, eps)
    stops, mine = tuple(k // cut for k in RESTS), on_cpu(p.state_dict())
    with mp.get_context("spawn").Pool(2 * readers) as pool:
        got = pool.map(rest, [(D, cz, cb, p.touch, stops, k, mine) for k in range(readers)] + [(D, cz, cb, p.touch, tuple(k // cut for k in NEWBORN), k, None) for k in range(readers)])
    print(json.dumps({"clips": len(cz), "taught_s": round(time.time() - t0)}), file=sys.stderr, flush=True)

    def as_net(sd):
        net = SlotReader(D, 1).to(dev)
        net.load_state_dict(sd)
        return net.eval()
    nets = {"lived": [p.skin] * readers, **{f"rest_{k}": [as_net(g[i]) for g in got[:readers]] for i, k in enumerate(RESTS)},
            **{f"newborn_{k}": [as_net(g[i]) for g in got[readers:]] for i, k in enumerate(NEWBORN)}}
    arms = {}
    for n, xs in nets.items():
        e = [P.exam(wm, a.life, net, dev, 3000 + a.seed + r, balls=exams, moments=moments) for r, net in enumerate(xs)]
        each = [x for r in e for x in r["each"]]
        arms[n] = {"final_m": round(float(np.mean(each)), 4), "by_reader": [x["final_m"] for x in e], "within_0.10": sum(x <= F.BAR for x in each), "of": len(each), "runs": readers}
        print(json.dumps({n: arms[n], "s": round(time.time() - t0)}), file=sys.stderr, flush=True)
        arms[n]["each"] = each
    assert torch.equal(before, weights()), "the asking changed the brain"
    out = {"life": a.life, "seed": a.seed, "read": judge(arms), "arms": arms, "seconds": round(time.time() - t0)}
    json.dump(out, open(a.out, "w"), indent=1)
    print("REST " + json.dumps({**out["read"], "arms": {n: [r["final_m"], r["within_0.10"]] for n, r in arms.items()}, "seconds": out["seconds"]}))
    return 0



if __name__ == "__main__":
    sys.exit(main())
