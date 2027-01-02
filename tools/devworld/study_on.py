"""Stuck, or only slow? A finished life's WM2 goes on studying the moments that life kept (GOV-038 3.10.7). A copy: nothing in the life is changed.

    python tools/devworld/study_on.py LIFE --into DIR [--from LIFE/snaps/snap_10000.pt] [--lessons 20000] [--every 1000] [--seed 1] [--harder 8] [--open-eye] [--newborn] [--stay-self 0.1] [--lr 1e-4] [--newest 5120]

Each lesson is what a life's lesson is: 4 windows of 32 moments in a row, none across a ball's end, picture, movement and body sense as they were lived.
Two things differ from the life: windows are drawn evenly (a life prefers those it told worst), and no new moments come in. `--from` starts at a kept lesson, its Adam included; without it the finished brain
goes on, with its Adam from `snap_*.pt` nowhere to be had, so with a newborn one. DIR/snap_<lesson>.pt is for `sight.py --at`; DIR/lessons.npz holds every lesson's error and push.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."), os.path.dirname(os.path.abspath(__file__))]
WINDOW, BATCH = 32, 4
NAMES = ("observations", "actions", "rewards", "dones", "proprio")


def kept(life: str) -> list:
    """The life's streams, each {name: array [moments, ...]}."""
    root = os.path.join(life, "out", "brain", "logs", "checkpoints", "replay_buffer")
    out = [{n: np.load(os.path.join(root, s, n + ".npy"), mmap_mode="r") for n in NAMES} for s in sorted(os.listdir(root)) if s.startswith("stream_")]
    if not out:
        raise SystemExit("this life kept no moments")
    return out


def newest(stream: dict, n: int) -> dict:
    """The last n moments of a stream (GOV-038 3.24: the world it lived in last); n = 0: all of them."""
    if n and n > len(stream["dones"]):
        raise SystemExit(f"--newest {n}: this life kept only {len(stream['dones'])} moments a stream")
    return {k: v[-n:] for k, v in stream.items()} if n else stream


def starts(dones) -> np.ndarray:
    """Every moment from which WINDOW moments follow with no end among all but the last of them."""
    d = np.asarray(dones).ravel() > 0.5
    ends = np.r_[0, np.cumsum(d)]
    i = np.arange(len(d) - WINDOW + 1)
    return i[ends[i + WINDOW - 1] == ends[i]]


def batch(streams, where, rng, dev) -> dict:
    """One lesson. where: [(stream, first moment)]."""
    pick = [where[j] for j in rng.integers(0, len(where), BATCH)]
    x = {n: torch.as_tensor(np.stack([np.asarray(streams[s][n][i:i + WINDOW]) for s, i in pick])).to(dev).float() for n in NAMES}
    end = x["dones"].reshape(BATCH, WINDOW)
    return dict(observations=x["observations"].reshape(BATCH, WINDOW, -1) / 255.0, actions=x["actions"].reshape(BATCH, WINDOW, -1),
                rewards=x["rewards"].reshape(BATCH, WINDOW), continues=1.0 - end, proprio=x["proprio"].reshape(BATCH, WINDOW, -1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("life")
    ap.add_argument("--into", required=True)
    ap.add_argument("--from", dest="start")
    ap.add_argument("--lessons", type=int, default=20000)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--harder", type=float, default=0.0, help="wm2.look_harder for this study (GOV-038 3.15); 0 = as the brain lived")
    ap.add_argument("--open-eye", action="store_true", help="wm2.open_eye for this study (GOV-038 3.17)")
    ap.add_argument("--stay-self", type=float, default=0.0, help="wm2.stay_self for this study (GOV-038 3.20); 0 = as the brain lived")
    ap.add_argument("--lr", type=float, default=0.0, help="WM2's step size for a newborn (GOV-039 8.28); 0 = the life's own")
    ap.add_argument("--newborn", action="store_true", help="a newborn WM2, born with --seed, studies this life's moments from the first lesson on")
    ap.add_argument("--newest", type=int, default=0, help="study only the last so many moments of each stream (GOV-038 3.24); 0 = all that the life kept")
    a = ap.parse_args()
    if a.newborn and a.start:
        raise SystemExit("--newborn and --from do not go together")
    if a.lr and not a.newborn:
        raise SystemExit("--lr is for a newborn: a kept brain's Adam brings its own")
    from developmental_ai.world_model.wm2 import WM2WorldModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = os.path.join(a.life, "out", "brain", "logs", "checkpoints")
    kw = {k: v for k, v in json.load(open(os.path.join(ck, "world_model_arch.json"))).items() if k != "kind"}
    torch.manual_seed(a.seed), np.random.seed(a.seed)
    wm, first = WM2WorldModel(**{**kw, "record": bool(kw.get("record")) and dev == "cuda", **({"look_harder": a.harder} if a.harder else {}), **({"open_eye": True} if a.open_eye else {}),
                               **({"stay_self": a.stay_self} if a.stay_self else {}), **({"learning_rate": a.lr} if a.lr else {})}).to(dev), 0
    if a.start:
        d = torch.load(a.start, map_location=dev, weights_only=False)
        wm.load_state_dict(d["wm"]), wm.optimizer.load_state_dict(d["adam"])
        first, wm.rssm.open_eye = int(d["lesson"]), bool(a.open_eye or d.get("open_eye", wm.rssm.open_eye))      # an opened eye stays open
    elif not a.newborn:
        wm.load_state_dict(torch.load(os.path.join(ck, "world_model.pt"), map_location=dev, weights_only=False))
    streams, rng, rows, t0 = [newest(x, a.newest) for x in kept(a.life)], np.random.default_rng([a.seed, 7]), [], time.time()
    where = [(s, int(i)) for s, x in enumerate(streams) for i in starts(x["dones"])]
    os.makedirs(a.into, exist_ok=True)

    def keep(n):
        torch.save({"lesson": first + n, "wm": wm.state_dict(), "adam": wm.optimizer.state_dict(), "open_eye": wm.rssm.open_eye}, os.path.join(a.into, f"snap_{first + n}.pt"))
        np.savez_compressed(os.path.join(a.into, "lessons.npz"), harder=a.harder, stay_self=wm.stay_self, step_size=wm.optimizer.param_groups[0]["lr"], open_eye=wm.rssm.open_eye, newborn=a.newborn, seed=a.seed, life=os.path.realpath(a.life), **{k: np.array([r[j] for r in rows], np.float32) for j, k in enumerate(("total", "reconstruction", "kl", "push", "look", "self", "apart"))})
    keep(0)
    for n in range(1, a.lessons + 1):
        m = wm.train_step(**batch(streams, where, rng, dev))
        rows.append([m["total"], m["reconstruction"], m["kl"], wm.last_step_stats["grad_norm"], m.get("look", m["reconstruction"]), m.get("self", np.nan), m.get("apart", np.nan)])
        if n % a.every == 0:
            keep(n)
    r = np.array(rows)
    print("STUDIED", json.dumps({"life": a.life, "from": first, "lessons": len(r), "windows": len(where), "newest": a.newest, "drawing_error_first_500": round(float(np.median(r[:500, 1])), 5),
                                 "last_500": round(float(np.median(r[-500:, 1])), 5), "push_most": round(float(r[:, 3].max()), 2), "harder": a.harder, "stay_self": wm.stay_self, "step_size": wm.optimizer.param_groups[0]["lr"], "open_eye": wm.rssm.open_eye, "newborn": a.newborn, "look_over_drawing": round(float(np.median(r[:, 4] / r[:, 1])), 3), "seconds_a_lesson": round((time.time() - t0) / max(1, len(r)), 3),
                                 "card_mb": round(torch.cuda.max_memory_reserved() / 2 ** 20) if dev == "cuda" else 0}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
