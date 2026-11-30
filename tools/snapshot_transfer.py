#!/usr/bin/env python3
"""Block D of GOV-027 section 4 (owner, 2026-11-09: "Build all four node2 blocks and queue them"): how fast does the continuous
run's world model, at a given age, learn a game it has never seen? On a CPU node, evaluation only (the snapshot is read, never
written; nothing reaches the run).

    python tools/snapshot_transfer.py --game GAME --seed S --out DIR [--snapshot DIR] [--segs 4]

One leg of the portability harness (tools/brain_portability.py `leg`: the REAL trainer, its world-model training, its held-out
error before and after) on a gym game, from pixels only, at the Doom brain's own size and image size (128 px), so the world model
loads WHOLE: with --snapshot, every world-model tensor of the snapshot is copied into the new brain before the leg (the match is
recorded; all 111 tensors matched on a live Doom brain, 2026-11-09); without it, the same leg from a fresh brain (the reference).
A snapshot that does not load WHOLE (less than --min-match of the world model's parameters, default all of them) is REFUSED
(exit 2): a mostly fresh brain must never be read as the snapshot (review of 2026-11-09, GOV-027 section 7.2).
Policy, critic and curiosity start fresh in both arms, so the comparison is the world model's.

result.json: `curve` [held-out error before, after], `first` (zero-shot), `end`, `fall` = end / first, `matched` tensors,
`params_matched`, `seconds`, and the leg's own record (frames trained, plasticity, `trained`). The brain directory is removed.
Harness sizing as in the portability waves (PORT_SEG 128, PORT_TRAIN_ITERS 16, PORT_WM_EVERY 32, synchronous training), legs of
`--segs` segments; two streams.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULTS = {"PORT_IMAGE": "128", "PORT_SEG": "128", "PORT_SEGS": "4", "PORT_TRAIN_ITERS": "16", "PORT_WM_EVERY": "32",
            "PORT_ASYNC_WM": "0", "PORT_PORTABLE": "1", "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy",
            "CUDA_VISIBLE_DEVICES": ""}


def seed_brain(BP, game, root, snapshot, seed):
    """A new brain for `game` in `root` whose world model is the snapshot's (every tensor whose name and shape match)."""
    import torch
    from developmental_ai.world_model import growth
    ck = os.path.join(snapshot, "logs", "checkpoints")
    ck = ck if os.path.isfile(os.path.join(ck, "world_model.pt")) else snapshot
    sd = torch.load(os.path.join(ck, "world_model.pt"), map_location="cpu", weights_only=False)
    ai = BP.build(BP.runnable(game, root, size="tiny", seed=seed))
    try:
        mine = ai.world_model.state_dict()
        hit = {k: v for k, v in sd.items() if k in mine and tuple(v.shape) == tuple(mine[k].shape)}
        mine.update(hit)
        ai.world_model.load_state_dict(mine, strict=True)
        info = {"matched": len(hit), "tensors": len(mine), "params_matched": int(sum(v.numel() for v in hit.values())),
                "params": int(sum(v.numel() for v in mine.values())), "snapshot_arch_same": None}
        try:
            info["snapshot_arch_same"] = {k: v for k, v in growth.load_arch(ck).items()
                                          if str(v) != str(ai.world_model.init_kwargs.get(k))} == {}
        except (OSError, ValueError):
            pass
        ai._save_checkpoint()
    finally:
        BP._close(ai)
    return info


def accept(info, min_match=1.0):
    """True when the seeded brain carries at least `min_match` of its world-model parameters from the snapshot."""
    return info["params"] > 0 and info["params_matched"] >= min_match * info["params"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--game", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--snapshot")
    ap.add_argument("--segs", type=int, default=None, help="segments in the leg (default PORT_SEGS, 4)")
    ap.add_argument("--scale", help="scale.json to size the fresh arm (default: the snapshot's)")
    ap.add_argument("--size-key", default=None, help="recorded in the result (the watcher keys fresh references by size)")
    ap.add_argument("--min-match", type=float, default=1.0)
    a = ap.parse_args(argv)
    for k, v in DEFAULTS.items():
        os.environ.setdefault(k, v)
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import torch
    torch.set_num_threads(int(os.environ.get("PORT_THREADS", "4")))
    import brain_portability as BP
    res_path = os.path.join(a.out, "result.json")
    try:
        prev = json.load(open(res_path))
        if "seconds" in prev:
            print(f"{res_path} is final; kept")
            return 0
    except (OSError, ValueError):
        pass
    root = os.path.join(a.out, "brain")
    shutil.rmtree(root, ignore_errors=True)            # restart safety: the job owns its brain directory
    os.makedirs(root)
    scale = a.scale or (os.path.join(a.snapshot, "scale.json") if a.snapshot else None)
    if not scale or not os.path.isfile(scale):
        print("snapshot_transfer: no scale.json (the brain's size); refusing to guess")
        return 2
    shutil.copy(scale, os.path.join(root, "scale.json"))
    t0 = time.time()
    res = {"game": a.game, "seed": a.seed, "snapshot": os.path.abspath(a.snapshot) if a.snapshot else None,
           "image": BP.IMAGE, "seg": BP.SEG, "streams": BP.STREAMS, "torch": torch.__version__, "size_key": a.size_key}
    if a.snapshot:
        res["seeded"] = seed_brain(BP, a.game, root, a.snapshot, a.seed)
        if not accept(res["seeded"], a.min_match):
            print(f"snapshot_transfer: the snapshot's world model does not load whole ({res['seeded']}); refusing "
                  f"(this would read a mostly fresh brain as the snapshot)")
            shutil.rmtree(root, ignore_errors=True)
            return 2
    batch = BP.heldout(a.game)
    segs = a.segs or BP.SEGS
    info = BP.leg(a.game, root, "tiny", a.seed + 500, segs, batch=batch)
    c = info["curve"]
    res.update(leg=info, curve=c, first=c[0], end=c[-1], fall=(c[-1] / c[0]) if c[0] else None, segs=segs)
    res["pass"] = bool(info.get("finite")) and bool(info.get("trained"))
    res["seconds"] = round(time.time() - t0, 1)
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(a.out, exist_ok=True)
    with open(res_path + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(res_path + ".tmp", res_path)
    print(f"{a.game} s{a.seed} {'snapshot' if a.snapshot else 'fresh'}: first {c[0]:.5f} end {c[-1]:.5f} "
          f"trained {info.get('trained')} {res['seconds']} s")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
