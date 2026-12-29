"""Can this brain still SEE the small thing its test is about? Asked after every life, before its result is read (GOV-038 3.10.5).

WM2 can go blind to something small, or never come to see it (GOV-038 3.9.20, GOV-039 8.19); a test of reaching, choosing or remembering then says nothing about these.
The brain lives the same moments twice, with the thing and without it (the ball, the lamps' light, the two discs). `seen` = how much of the difference between the two
pictures is in the difference between its two drawings: 1 = all of it, 0 = blind. Asked from outside, on the processor; nothing in the brain is changed.

    MUJOCO_GL=egl CUDA_VISIBLE_DEVICES= PYTHONPATH=.:tools:tools/devworld python tools/devworld/sight.py LIFE --out LIFE/sight.json [--not-blind]

  LIFE holds games/ and out/brain.   --not-blind: exit 3 when it is blind (a brain that is to be raised further must see first)
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."), os.path.dirname(os.path.abspath(__file__))]
BLIND, MOMENTS, EPISODE, HOLD = 0.25, 90, 10, 5                 # a share below BLIND = blind; 3.10.5 says why


def share(drawn, bare_drawn, seen, bare) -> tuple:
    """(what the drawings' difference holds of the pictures' difference, that difference's own size), summed over a picture."""
    d = np.asarray(seen, float) - np.asarray(bare, float)
    return float(((np.asarray(drawn, float) - np.asarray(bare_drawn, float)) * d).sum()), float((d ** 2).sum())


def without(world) -> str:
    """Takes the small thing out of this world's picture, and says what it was. Nothing else about the world changes."""
    if hasattr(world, "_set_lamps"):
        from play_world import DARK

        def dark():
            for g in world.lamp.values():
                world.model.geom_rgba[g, :3] = DARK
        world._set_lamps = dark
        return "lamps"
    if hasattr(world, "heights"):                                  # the rail world draws its discs itself: a radius below 0 draws none
        first = world._obs

        def bare():
            f, (h, w) = first(), (world.yy, world.xx)
            import rail_world as W
            for x, y in zip(W.X, world.heights()):
                disc = (w - x) ** 2 + (h - y) ** 2 <= W.R * W.R
                f[disc] = (28, 34, 60)
                f[disc & (w >= x - 1) & (w < x + 1)] = (70, 76, 100)
            return f
        world._obs = bare
        return "discs"
    world.hide_target()
    return "ball"


def blind(seen: float) -> bool:
    """Broken numbers (nan) are blind too."""
    return not seen >= BLIND


def told(folder: str, name: str = "sight.json"):
    """What a life's own sight check said, or None if it was never asked."""
    f = os.path.join(folder, name)
    return json.load(open(f)) if os.path.exists(f) else None


def guard(lives: dict) -> dict:
    """lives[seed][name] = (sight before, sight after), each a record of `sight` or None (never asked). A brain born in the test is
    (None, after, "born") or (None, after, "born", "must see"). A seed is VOID, in every arm, when one of its brains was never asked, came into the test blind, or lost its sight in it. A brain born in the test that does not
    see is told, and voids its seed only with "must see"."""
    void, born = {}, {}
    for s, arms in lives.items():
        for name, (before, after, *must) in arms.items():
            why = None
            if after is None or before is None and not (must and must[0] == "born"):
                why = "never asked"
            elif before and before["blind"]:
                why = "came in blind"
            elif before and after["blind"]:
                why = "lost its sight"
            elif after["blind"]:
                born.setdefault(s, []).append(name)
                why = "never came to see" if len(must) > 1 and must[1] == "must see" else None
            if why:
                void.setdefault(s, []).append(f"{name}: {why}")
    return {"void": void, "born_blind": born}


def sight(life: str, seed: int = 900, moments: int = MOMENTS, world_of: str = "", state=None) -> dict:
    import torch
    import reach_seen_probe as P
    wm, _ = P.load(life, "cpu")
    if state is not None:                                          # this brain as it was earlier in its life
        wm.load_state_dict(state["wm"])
        wm.rssm.open_eye = bool(state.get("open_eye", wm.rssm.open_eye))      # a study may have given it (GOV-038 3.17)
    pair = [P.Watch(wm, P.worlds(world_of or life, 1, seed, False), "cpu") for _ in range(2)]
    thing = without(pair[1].w[0])
    rng, got, shown, held = np.random.default_rng(seed), 0.0, 0.0, []
    with torch.no_grad():
        for t in range(moments):
            if t % EPISODE == 0:
                [w.reset() for w in pair]
            if t % HOLD == 0:
                act = rng.uniform(-1, 1, (1, 2)).astype(np.float32)
            [w.step(act) for w in pair]
            a, b = (w.w[0].data.qpos[:2] for w in pair)
            if not np.array_equal(a, b):
                raise SystemExit("the two did not live the same moments")
            pics = [wm._frames(torch.as_tensor(w.x))[1].numpy() for w in pair]
            x, y = share(*(wm.rssm.decode(w.slots).numpy() for w in pair), *pics)
            got, shown = got + x, shown + y
            held.append(wm.rssm.attend(wm.rssm.features(wm._frames(torch.as_tensor(pair[0].x))[0]), pair[0].slots)[1][0].numpy())
    [w.close() for w in pair]
    if shown <= 0:
        raise SystemExit(f"without the {thing} the picture is the same: nothing was asked")
    seen = got / shown
    return {"life": life, "thing": thing, "seen": round(seen, 4), "seen_raw": [float(got), float(shown)], "blind": blind(seen), "moments": moments, "slot_shares": [round(float(v), 3) for v in np.mean(held, 0)]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("life")
    ap.add_argument("--out")
    ap.add_argument("--world-of", default="", help="ask in the world of another life (its games/): one the brain already knows")
    ap.add_argument("--at", nargs="+", default=[], help="snap_<lesson>.pt files of lesson_watch.py --snap: the same life's brain at those lessons, one line each")
    ap.add_argument("--not-blind", action="store_true")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    if a.at:
        out = []
        for f in a.at:
            d = torch.load(f, map_location="cpu", weights_only=False)
            out.append({"lesson": d["lesson"], **sight(a.life, world_of=a.world_of, state=d)})
            print("SIGHT_AT " + json.dumps(out[-1]), flush=True)
        if a.out:
            json.dump(sorted(out, key=lambda r: r["lesson"]), open(a.out, "w"), indent=1)
        return 0
    r = sight(a.life, world_of=a.world_of)
    if a.out:
        json.dump(r, open(a.out, "w"), indent=1)
    print("SIGHT " + json.dumps(r), flush=True)
    return 3 if a.not_blind and r["blind"] else 0


if __name__ == "__main__":
    sys.exit(main())
