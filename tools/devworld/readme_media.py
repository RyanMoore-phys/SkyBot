"""The README's reaching chart and first-person clip, made from kept records only (GOV-038 3.8.3).

    PYTHONPATH=. python tools/devworld/readme_media.py chart RUNS assets/readme      RUNS holds imagine_s{2,3,4} and unstudied_s{2,3,4}/returns.jsonl
    PYTHONPATH=. python tools/devworld/readme_media.py clip DIARY_ROOT RETURNS OUT.gif [--n 4]

`clip` shows moments one life really lived, out of its diary: its FIRST n told reaches beside its LAST n, never chosen by how they went.
Each one's end distance is the evaluator's (the return log). Before anything is drawn, the distance is worked out again from the diary
itself (the posture it felt, the ball in the picture); if the two tell a different story, the wrong moments were found and it stops.
"""
import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIDE, STEPS, GROUP = 64, 50, 40                                  # the eye's picture; movements a reach; reaches a point of the chart
EYE, UP, BACK = np.array([0, -0.12, 0.42]), np.array([0, 0.757, 0.654]), np.array([0, -0.654, 0.757])      # reach_world.XML's camera
THEMES = {"light": dict(bg="#ffffff", ink="#191919", soft="#666666", grid="#e6e6e6", on="#257de0", off="#f47230"),
          "dark": dict(bg="#191919", ink="#efefef", soft="#9c9c9c", grid="#333333", on="#338ced", off="#e76624")}


def rows_of(path):
    with open(path) as f:
        return [json.loads(x) for x in f]


def chart(runs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = (np.arange(5) + 0.5) * GROUP * STEPS
    lives = {}
    for arm in ("imagine", "unstudied"):
        for s in (2, 3, 4):
            r = rows_of(f"{runs}/{arm}_s{s}/returns.jsonl")
            lives.setdefault(arm, []).append([100 * np.mean([e["final"] for i, e in enumerate(r) if e["told"] and k <= i // GROUP < k + 1]) for k in range(5)])
    for name, c in THEMES.items():
        plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 12})
        fig, ax = plt.subplots(figsize=(8, 4.4), dpi=200, facecolor=c["bg"])
        fig.subplots_adjust(left=0.09, right=0.76, top=0.80, bottom=0.15)
        ax.set_facecolor(c["bg"])
        for arm, col, label in (("unstudied", c["off"], "Same life,\nhardly any study"), ("imagine", c["on"], "Studies what it\nlived, then imagines")):
            y = np.array(lives[arm])
            for one in y:
                ax.plot(x, one, color=col, lw=1, alpha=0.4, solid_capstyle="round", zorder=2)
            m = y.mean(0)
            ax.plot(x, m, color=col, lw=2.4, solid_capstyle="round", zorder=3)
            ax.plot(x[-1], m[-1], "o", ms=9, mfc=col, mec=c["bg"], mew=2, zorder=4, clip_on=False)
            ax.annotate(f"{m[-1]:.0f} cm", (x[-1], m[-1]), (12, 0), textcoords="offset points", color=c["ink"], weight="bold", va="center", annotation_clip=False)
            ax.annotate(label, (x[-1], m[-1]), (12, 9), textcoords="offset points", color=c["soft"], fontsize=10.5, va="bottom", annotation_clip=False)
        ax.set(xlim=(0, 9_000), ylim=(0, 42), xticks=range(0, 8_001, 2000), yticks=range(0, 41, 10))
        ax.set_xticklabels([f"{t:,}" for t in range(0, 8_001, 2000)])
        ax.grid(axis="y", color=c["grid"], lw=0.8)
        ax.set_axisbelow(True)
        for e in ax.spines.values():
            e.set_visible(False)
        ax.tick_params(colors=c["soft"], length=0)
        ax.set_xlabel("Movements made since birth", color=c["soft"])
        fig.text(0.03, 0.93, "SkyBot teaches itself to reach, with no reward", color=c["ink"], fontsize=15, weight="bold")
        fig.text(0.03, 0.865, "Distance from hand to target at the end of a reach (cm). Thin lines: single lives; thick: mean of 3.", color=c["soft"], fontsize=10.5)
        fig.savefig(f"{out}/reaching-{name}.png", facecolor=c["bg"])
        plt.close(fig)
    print({k: np.round(np.mean(v, 0), 1).tolist() for k, v in lives.items()})


def reaches(root, returns):
    """The told reaches in the order they were lived: (pictures, end distance by the evaluator, end distance worked out from the diary)."""
    from developmental_ai.world_model.diary import Diary
    brain, = [b for b in os.listdir(root) if not b.startswith(".")]
    d, out = Diary(root, brain, 2, write=False), []
    lived = {}
    for (session, stream), stretches in d.spans().items():
        if session != 1 or len(stretches) != 1:
            raise SystemExit(f"stream {stream}: {stretches} in waking {session}: this life has a gap")
        a, b = stretches[0]
        c = d.clip(session, stream, a, b - a)
        seen = next(v for v in c.values() if v.ndim >= 2 and v[0].size == 3 * SIDE * SIDE).reshape(-1, 3, SIDE, SIDE)
        ends = np.flatnonzero(c["done"]) + 1
        lived[stream] = [(seen[i:j], c["feel"][i:j]) for i, j in zip(np.r_[0, ends[:-1]], ends)]
    for r in rows_of(returns):
        if r["told"] and r["episode"] <= len(lived[r["stream"]]):
            seen, feel = lived[r["stream"]][r["episode"] - 1]
            out.append((seen[-STEPS:].transpose(0, 2, 3, 1), r["final"], distance(seen[-1], feel[-1])))
    return out


def distance(picture, feel):
    """Hand to ball (m): the hand from the posture felt, the ball from where it is red in the picture. None: the arm hides the ball."""
    q1, q2 = np.arctan2(feel[2], feel[0]), np.arctan2(feel[3], feel[1])
    hand = 0.2 * np.array([-np.sin(q1) - np.sin(q1 + q2), np.cos(q1) + np.cos(q1 + q2)])
    p = picture.astype(int)
    v, u = np.nonzero((p[0] > 90) & (p[1] < 0.45 * p[0]) & (p[2] < 0.45 * p[0]))
    if len(u) < 6:
        return None
    k = np.tan(np.radians(37.5)) / (SIDE / 2)
    ray = np.array([1, 0, 0]) * (u.mean() - 31.5) * k + UP * (31.5 - v.mean()) * k - BACK
    ball = EYE + ray * (0.05 - EYE[2]) / ray[2]
    return float(np.linalg.norm(ball[:2] - hand))


def clip(root, returns, path, n):
    all_ = reaches(root, returns)
    off = [abs(a - b) for _, a, b in all_ if b is not None]
    print(f"{len(all_)} told reaches; the diary agrees with the evaluator to {np.median(off):.3f} m (median of {len(off)}), worst {max(off):.3f}")
    if len(off) < 10 or np.median(off) > 0.02:
        raise SystemExit("the diary and the return log do not tell the same story: nothing is drawn")
    first, last = all_[:n], all_[-n:]
    print("first", [round(a, 3) for _, a, _ in first], "last", [round(a, 3) for _, a, _ in last])
    Z, pad, top, c = 5, 16, 64, THEMES["dark"]
    side = SIDE * Z
    try:
        big, small = (ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", s) for s in (19, 15))
    except OSError:
        big = small = ImageFont.load_default()
    frames, holds = [], []
    for k in range(n):
        for t in range(STEPS + 1):
            im = Image.new("RGB", (2 * side + 3 * pad, side + top + 40), c["bg"])
            w = ImageDraw.Draw(im)
            for j, (life, name) in enumerate(((first, "Newborn"), (last, "End of the same life"))):
                x, (seen, end, _) = pad + j * (side + pad), life[k]
                im.paste(Image.fromarray(seen[min(t, len(seen) - 1)]).resize((side, side), Image.NEAREST), (x, top))
                w.text((x, 12), name, fill=c["ink"], font=big)
                w.text((x, 37), f"told reach {k + 1 if j == 0 else len(all_) - n + k + 1} of {len(all_)}", fill=c["soft"], font=small)
                if t == STEPS:
                    w.text((x, top + side + 10), f"hand ends {100 * end:.0f} cm from the ball", fill=c["ink"], font=small)
            frames.append(im)
            holds.append(1300 if t == STEPS else 50)                # 20 movements a second: the speed it lived at
    pal = Image.new("RGB", (frames[0].width, frames[0].height * 6))
    for i in range(6):
        pal.paste(frames[i * (len(frames) - 1) // 5], (0, i * frames[0].height))
    pal = pal.quantize(128, dither=Image.Dither.NONE)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=holds, loop=0, optimize=False)
    print(path, f"{os.path.getsize(path) / 1e6:.2f} MB, {sum(holds) / 1000:.0f} s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("chart", "clip"))
    p.add_argument("source")
    p.add_argument("rest", nargs="+")
    p.add_argument("--n", type=int, default=4)
    a = p.parse_args()
    if a.what == "chart":
        os.makedirs(a.rest[0], exist_ok=True)
        chart(a.source, a.rest[0])
    else:
        clip(a.source, *a.rest, a.n)
