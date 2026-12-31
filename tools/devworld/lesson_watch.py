"""Watch every lesson of a WM2 study (GOV-039 8.18): the very same `look_back.py learn`, with each lesson's error and step written down.

In LB-4's seed 5 the error rose 15-fold partway and that brain learned nothing; the study's own log holds one lesson in 4,000. Nothing in the study is
changed here: the recorder stands around `WM2WorldModel.train_step`. A study on the card does not repeat exactly (GOV-039 8.21): each run is a new draw.

    python tools/devworld/lesson_watch.py --log FILE.npz [--clip C] [--lr X] [--eps E] [--fade] [--plain] [--stop N] -- learn ...look_back.py's own words...

  --clip, --lr, --eps   another limit on a lesson's push, another step size, another floor under Adam's own scaling (left out: as the study has it)
  --fade                the step size falls in a straight line to a tenth of itself over the study
  --slow-after N --slow-lr X   from lesson N on the step size is X (GOV-039 8.30): the usual one while young, a smaller one after
  --plain               without `wm2.record`, the card's recorded walk: the same lesson sent piece by piece, about three times as slow
  --last-round          `wm2.last_round`: a lesson flows back through the last round of the slots' sorting only (GOV-039 8.24)
  --calm-sort           `wm2.calm_sort`: no lesson flows back through which slot wins which part of the picture (GOV-039 8.32)
  --part-limit K        `wm2.part_limit`: no part of the brain is pushed more than K times the middle of its own last 100 pushes (GOV-039 8.33). The record then also says how hard each
                        part was pushed by every lesson, before the limit (`part_push`), and how many lessons each part was held in (`part_held`); `push` is the push before any limit
  --trusted-parts       `wm2.trusted_parts`, with --part-limit: a push that was held is not remembered, so a run of hard lessons cannot loosen the limit (GOV-039 8.35)
  --part-give N         `wm2.part_give`, with --trusted-parts: a held push is remembered as N times the middle, so a limit cannot stay shut for ever (GOV-039 8.38)
  --cap C               no lesson moves the brain more than C times the middle of the last 200 lessons' moves (a longer step is shortened, never dropped)
  --snap N --into DIR   the whole study is kept every N lessons: DIR/snap_<lesson>.pt
  --from FILE           goes on from such a file: the lessons before it are drawn and not studied, so the rest are the very same lessons
  --birth               watches a newborn's study instead: what follows -- is for open_questions.py study
  --life                watches a whole life instead: what follows -- is for tools/brain_portability.py
  --stop N              ends after N lessons; no brain is written
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

KEEP = ("total", "reconstruction", "kl", "horizon")
JUMP, BACK = 5.0, 200                                             # an upset: the mean one-step error of BACK lessons, JUMP times the best such mean before it


class Stop(Exception):
    pass


def upsets(kl, back=BACK, jump=JUMP):
    """[(first lesson of the rise, how many times the best so far at its worst)], one entry a rise; a rise ends below half of `jump`."""
    kl = np.asarray(kl, float)
    n = len(kl) // back
    m = kl[:n * back].reshape(n, back).mean(1)
    out, best, up = [], np.inf, False
    for i, v in enumerate(m):
        if v >= jump * best:
            if not up:
                out.append([i * back, 0.0])
            up = True
            out[-1][1] = max(out[-1][1], float(v / best))
        elif v < jump * best / 2:
            up = False
        best = min(best, v)
    return [tuple(x) for x in out]


def collapsed(push, row=20, times=5.0, before=300):
    """The lesson where the push exploded (GOV-039 8.22): the first of `row` in a row above `times` the middle of the `before` before it. None = never.
    A push that is no number counts as an endless one, and `row` of those in a row are a collapse anywhere. Otherwise the first `before` lessons are a newborn's and are not judged."""
    raw = np.asarray(push, float).ravel()
    g, n = np.nan_to_num(raw, nan=1e30, posinf=1e30), len(raw) - row + 1
    if n <= 0:
        return None
    window = np.lib.stride_tricks.sliding_window_view
    least = window(g, row).min(1)                                 # a middle is never below its window's smallest: only where even that could be passed is the middle worked out
    may = ~window(np.isfinite(raw), row).any(1)
    if n > before:
        with np.errstate(over="ignore"):
            may[before:] |= least[before:] > times * window(g, before)[:n - before].min(1)
    for i in np.flatnonzero(may).tolist():
        if not np.isfinite(raw[i:i + row]).any():
            return i
        if i >= before and g[i] > times * (m := np.median(g[i - before:i])) and (g[i:i + row] > times * m).all():
            return i
    return None


def watch(log, clip=None, lr=None, eps=None, fade=False, stop=0, steps=0, cap=None, snap=0, into=None, start=None, slow=None):
    """Stand around WM2's lesson. Returns (rows, undo)."""
    from developmental_ai.world_model.wm2 import PART_NAMES, WM2WorldModel
    first, rows, base, parts = WM2WorldModel.train_step, [], {}, []
    parent = os.path.abspath(start) if start else ""
    start = torch.load(start, map_location="cpu", weights_only=False) if start else None
    resume = start["lesson"] if start else 0
    if fade and resume and lr is None and start.get("full_lr") is None:
        raise ValueError("this snapshot does not say from which step size its study faded: give --lr")
    prefix = np.empty(0, np.float32)
    if resume:
        if "push_history" in start:
            prefix = start["push_history"]
        else:  # Older snapshots were written beside the original study's log.
            with np.load(os.path.join(os.path.dirname(parent), "lessons.npz")) as history:
                prefix = history["push"][:resume]
        if len(prefix) != resume:
            raise ValueError("incomplete parent push history")
    moves = list(start["moves"]) if start else []

    def pushes():
        return np.concatenate((prefix, np.asarray([r[4] for r in rows[resume:]], np.float32)))

    def whole(wm):
        return {"lesson": len(rows), "push_history": pushes(), "wm": wm.state_dict(), "adam": wm.optimizer.state_dict(), "full_lr": base.get("lr", start["full_lr"] if start and "full_lr" in start else None), "moves": moves[-200:], "luck": (torch.get_rng_state(), np.random.get_state(),
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])}

    shortened = 0

    def save():
        data = {k: np.asarray([r[j] for r in rows], np.float32)
                for j, k in enumerate(KEEP + ("push", "step_size", "moved", "clock"))}
        # Only push has a full history. Other series start at resume, with NaN padding.
        if parts:                                                 # wm2.part_limit is on: its effect, from `resume` on
            data.update(part_push=np.stack([np.full(len(PART_NAMES), np.nan, np.float32)] * resume + parts), part_held=np.asarray(list(base["wm"].parts_held().values())), part_names=PART_NAMES)
        np.savez_compressed(log, **{**data, "push": pushes()}, resume=resume, parent=parent, cap=cap or 0, shortened=shortened, last_round=bool(base.get("round")), how=json.dumps(base.get("how", {})))

    def lesson(wm, *a, **k):
        nonlocal shortened
        if start and len(rows) < start["lesson"]:                 # drawn, not studied
            rows.append([np.nan] * 8)
            return dict.fromkeys(KEEP, float("nan"))
        if start and len(rows) == start["lesson"]:
            wm.load_state_dict(start["wm"]), wm.optimizer.load_state_dict(start["adam"])
            torch.set_rng_state(start["luck"][0]), np.random.set_state(start["luck"][1])
            if torch.cuda.is_available() and start["luck"][2]:
                torch.cuda.set_rng_state_all(start["luck"][2])
        if snap and len(rows) % snap == 0:
            torch.save(whole(wm), os.path.join(into, f"snap_{len(rows)}.pt"))
        g = wm.optimizer.param_groups[0]
        if not base:
            wm.grad_clip = wm.grad_clip if clip is None else clip
            g["lr"], g["eps"] = g["lr"] if lr is None else lr, g["eps"] if eps is None else eps
            base["how"] = {"argv": sys.argv, "code": os.path.basename(os.getcwd()), "grad_clip": float(wm.grad_clip),      # everything that could make two studies differ
                           "adam": [{k: v for k, v in x.items() if k != "params"} for x in wm.optimizer.param_groups],
                           "model": {k: v for k, v in getattr(wm, "init_kwargs", {}).items() if isinstance(v, (int, float, str, bool))}}
            whence = start.get("full_lr") if start and lr is None else None      # the step size before any fading: the snapshot's own is already faded
            base["lr"], base["t"], base["round"] = whence or g["lr"], time.time(), getattr(getattr(wm, "rssm", None), "last_round", False)
        if fade:
            g["lr"] = base["lr"] * (1 - 0.9 * min(1.0, len(rows) / max(1, steps)))
        if slow:
            g["lr"] = base["lr"] if len(rows) < slow[0] else slow[1]
        look = len(rows) % 10 == 0                                # how far a lesson moves the brain, every tenth one
        old = [p.detach().clone() for p in wm.parameters()] if look or cap or snap else None
        got = first(wm, *a, **k)
        m = got[0] if isinstance(got, tuple) else got            # the main loop also asks for each window's error
        moved = float(torch.stack([(p.detach() - q).norm() for p, q in zip(wm.parameters(), old)]).norm()) if old else np.nan
        if cap and len(moves) >= 50 and moved > cap * (most := float(np.median(moves[-200:]))):
            with torch.no_grad():
                for p, q in zip(wm.parameters(), old):
                    p.copy_(q + (p - q) * (cap * most / moved))
            moved = cap * most
            shortened += 1
        if old:
            moves.append(moved)
            del moves[:-200]
        if getattr(wm, "part_limit", 0):
            base["wm"] = wm
            taken = np.isfinite(wm.last_step_stats["grad_norm"])  # a refused lesson leaves no trace in WM2: what is there is the lesson before
            parts.append(wm.last_part_push.cpu().numpy().astype(np.float32) if taken else np.full(len(PART_NAMES), np.nan, np.float32))
        rows.append([m[x] for x in KEEP] + [wm.last_step_stats["grad_norm"], g["lr"], moved, time.time() - base["t"]])
        if len(rows) % 500 == 0:
            save()
        if stop and len(rows) >= stop:
            save()
            raise Stop
        return got

    WM2WorldModel.train_step = lesson
    return rows, save, lambda: setattr(WM2WorldModel, "train_step", first)


def look_back_limit(clip):
    return 100.0 if clip is None else clip                       # WM2's own `grad_clip`


def main() -> int:
    cut = sys.argv.index("--")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True)
    for n in ("clip", "lr", "eps", "cap"):
        ap.add_argument("--" + n, type=float)
    ap.add_argument("--fade", action="store_true")
    ap.add_argument("--slow-after", type=int)
    ap.add_argument("--slow-lr", type=float)
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--last-round", action="store_true")
    ap.add_argument("--calm-sort", action="store_true")
    ap.add_argument("--part-limit", type=float, default=0.0)
    ap.add_argument("--trusted-parts", action="store_true")
    ap.add_argument("--part-give", type=float, default=0.0)
    ap.add_argument("--stop", type=int, default=0)
    ap.add_argument("--snap", type=int, default=0)
    ap.add_argument("--into")
    ap.add_argument("--from", dest="start")
    ap.add_argument("--birth", action="store_true")
    ap.add_argument("--life", action="store_true")
    a, words = ap.parse_args(sys.argv[1:cut]), sys.argv[cut + 1:]
    sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
    if (a.slow_after is None) != (a.slow_lr is None) or a.slow_after is not None and (a.slow_after < 1 or a.slow_lr <= 0 or a.fade or a.start):
        raise SystemExit("--slow-after and --slow-lr go together, above nought, and with neither --fade nor --from")
    if a.birth and (a.life or a.fade or a.plain or a.last_round or a.start):
        raise SystemExit("--birth goes with none of --life, --fade, --plain, --last-round, --from")
    if a.trusted_parts and not a.part_limit:
        raise SystemExit("--trusted-parts goes with --part-limit")
    if a.part_give and not a.trusted_parts:
        raise SystemExit("--part-give goes with --trusted-parts")
    if a.life:
        import brain_portability as look_back
    elif a.birth:
        import open_questions as look_back
    else:
        import look_back
    if a.plain:
        born = look_back.brain
        look_back.brain = lambda path, dev, **k: born(path, dev, **{**k, "record": False})
    way = {k: True for k in ("last_round", "calm_sort", "trusted_parts") if getattr(a, k)}
    if a.part_limit:
        way["part_limit"] = a.part_limit
    if a.part_give:
        way["part_give"] = a.part_give
    if way:
        if a.life:
            raise SystemExit("--last-round, --calm-sort and --part-limit are for a study; a life takes them from its own settings (world_model.wm2)")
        made = look_back.study if a.birth else look_back.brain
        setattr(look_back, "study" if a.birth else "brain", lambda *x, **k: made(*x, **{**k, **way}))      # born with them, or woken with them
    rows, save, _ = watch(a.log, a.clip, a.lr, a.eps, a.fade, a.stop, 0 if a.life or a.birth else look_back.asked(words).steps, a.cap, a.snap, a.into, a.start, a.slow_after and (a.slow_after, a.slow_lr))
    sys.argv = [look_back.__name__] + words
    rc = 0
    try:
        rc = look_back.main() or 0
    except Stop:
        pass
    save()
    r = np.array(rows, float)
    with np.load(a.log) as record:  # lint: plain-log-ok — own compressed NPZ, just written by save()
        if "part_held" in record:
            print("HELD", {"limit": a.part_limit or "from its settings", "lessons": len(r) - int(record["resume"]), **dict(zip(record["part_names"].tolist(), record["part_held"].tolist()))}, flush=True)
        resume = int(record["resume"])
        print("HISTORY", {"resume": resume, "collapse": collapsed(record["push"])}, flush=True)
    r = r[resume:]  # A real NaN is evidence. Only the skipped prefix is padding.
    if not len(r):
        raise ValueError("no lessons studied after restart")
    print("WATCHED", {"lessons": len(r), "upsets": [(i, round(x, 1)) for i, x in upsets(r[:, 2])], "push_middle": round(float(np.median(r[:, 4])), 4),
                      "push_99": round(float(np.quantile(r[:, 4], .99)), 4), "push_most": round(float(r[:, 4].max()), 3),
                      "over_limit": int((r[:, 4] > (look_back_limit(a.clip))).sum()), "seconds_a_lesson": round(float((r[-1, 7] - r[0, 7]) / max(1, len(r) - 1)), 3)}, flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
