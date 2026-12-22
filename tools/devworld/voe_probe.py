"""D0's surprise probe: is SkyBot's world model more surprised by physically impossible events than by possible ones?
(GOV-035 stage D0; ASS-044; owner 2026-12-06: "keep building D0"). The measure infant studies use (looking time), read
from the world model itself.

For a run directory holding a kept brain (tour/brain) and its overlay.json, rebuilt exactly as tools/reftest/cue_hprobe.py
rebuilds one, the probe plays every held-out pair through the watch world in probe mode (tools/devworld/watch_env.py,
the same adapter the brain trained through). Per frame:

    surprise_t = KL( posterior_t || prior_t ), summed over the RSSM's categorical groups (nats)

i.e. how far what it saw moved it from what it predicted. Per pair, the GAP is the mean surprise over the WINDOW frames
starting at the onset (impossible minus possible); a positive gap is "more surprised by the impossible".

Reported per event and overall:
- the VoE rate: the share of pairs with a positive gap;
- the mean gap;
- the PRE-ONSET gap on events whose onset is after frame 1 (an instrument check: the pairs are the same until the onset,
  so it should be about 0).

References beside it (GOV-035 section 2):
- `--untrained`: the same architecture and seed, never trained;
- a PIXEL-CHANGE baseline, computed from the clips themselves with no model: mean |frame_t - frame_t-1| in the same
  window. It shows how much of any "surprise" low-level motion alone explains.

    python tools/devworld/voe_probe.py RUN_DIR [--untrained] [--window 10]

Needs DEVWORLD_CLIPS (the clip set) and the harness environment of the D0 wave (PORT_GAMES_DIR with game dev_watch).
Writes RUN_DIR/voe_probe.json (or voe_probe_untrained.json).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np

WINDOW = 10


def kl_categorical(post_logits, prior_logits, groups: int, classes: int) -> float:
    """KL(q || p) summed over `groups` categoricals of `classes` each; logits are flat [1, groups*classes] tensors."""
    import torch
    q = torch.log_softmax(post_logits.reshape(-1, groups, classes).float(), -1)
    p = torch.log_softmax(prior_logits.reshape(-1, groups, classes).float(), -1)
    return float((q.exp() * (q - p)).sum(-1).sum(-1).mean())


def pair_gap(s_pos, s_imp, onset: int, window: int = WINDOW):
    """Mean over the window from the onset (impossible minus possible), and the pre-onset gap (None if onset <= 1)."""
    s_pos, s_imp = np.asarray(s_pos, float), np.asarray(s_imp, float)
    w = slice(onset, min(onset + window, len(s_pos)))
    gap = float(s_imp[w].mean() - s_pos[w].mean())
    pre = float(s_imp[1:onset].mean() - s_pos[1:onset].mean()) if onset > 1 else None
    return gap, pre


def pixel_change(frames):
    f = np.asarray(frames, np.float32)
    return np.concatenate([[0.0], np.abs(np.diff(f, axis=0)).mean(axis=(1, 2, 3))])


def summarise(rows):
    """rows: dicts with event, gap, pre, pix_gap. Per event and overall: VoE rate, mean gap, pre-onset gap, pixel rate."""
    out = {}
    for ev in sorted({r["event"] for r in rows}) + ["all"]:
        rs = [r for r in rows if ev == "all" or r["event"] == ev]
        pre = [r["pre"] for r in rs if r["pre"] is not None]
        out[ev] = {"pairs": len(rs), "voe_rate": round(float(np.mean([r["gap"] > 0 for r in rs])), 3),
                   "mean_gap": round(float(np.mean([r["gap"] for r in rs])), 4),
                   "pre_onset_gap": round(float(np.mean(pre)), 4) if pre else None,
                   "pixel_voe_rate": round(float(np.mean([r["pix_gap"] > 0 for r in rs])), 3)}
    return out


def find_watch(root, depth=6):
    """The WatchEnv inside the adapter (evaluator truth: which clip is shown)."""
    seen, stack = set(), [(root, 0)]
    while stack:
        o, d = stack.pop()
        if id(o) in seen or d > depth:
            continue
        seen.add(id(o))
        if type(o).__name__ == "WatchEnv":
            return o
        for k in ("env", "_env", "unwrapped", "envs", "_parallel_envs"):
            v = getattr(o, k, None)
            if v is None:
                continue
            for x in (v if isinstance(v, (list, tuple)) else [v]):
                stack.append((x, d + 1))
    raise RuntimeError("no WatchEnv found under the adapter")


def collect(ai):
    import torch
    wm = ai.world_model
    watch = find_watch(ai.env)
    if watch.mode != "probe":
        raise RuntimeError("the watch world is not in probe mode (DEVWORLD_MODE=probe)")
    cat = wm.rssm.categorical
    G, C = int(cat.num_categoricals), int(cat.num_classes)
    n_act = int(ai.action_dim)
    zero = torch.zeros(1, n_act, device=ai.device)
    stay = torch.zeros(1, n_act, device=ai.device)
    stay[0, 1 if n_act > 1 else 0] = 1.0
    series = []
    with torch.no_grad():
        for _ in range(watch.n):
            obs, info = ai.env.reset()
            cur = dict(watch.current)
            st = wm.rssm.initial_state(1, ai.device)
            s = []
            o = torch.from_numpy(np.asarray(obs, dtype=np.float32)[None]).to(ai.device)
            st, inf = wm.rssm.observe_step(st, zero, wm.embed(o, ai._wm_proprio_batch([info], 1)))
            s.append(kl_categorical(inf["posterior_logits"], inf["prior_logits"], G, C))
            for _t in range(1, watch.T):
                obs, r, te, tr, info = ai.env.step(1 if n_act > 1 else 0)
                o = torch.from_numpy(np.asarray(obs, dtype=np.float32)[None]).to(ai.device)
                st, inf = wm.rssm.observe_step(st, stay, wm.embed(o, ai._wm_proprio_batch([info], 1)))
                s.append(kl_categorical(inf["posterior_logits"], inf["prior_logits"], G, C))
            series.append((cur, s))
    return series, watch


def probe(run_dir, untrained, window):
    ov = json.load(open(os.path.join(run_dir, "overlay.json")))
    os.environ["PORT_OVERLAY"] = json.dumps(ov)
    os.environ["DEVWORLD_MODE"] = "probe"
    seed = int(run_dir.rstrip("/").rsplit("_s", 1)[1])
    import brain_portability as BP
    scratch = tempfile.mkdtemp(prefix="voeprobe_")
    try:
        root = os.path.join(scratch, "b")
        if not untrained:
            src = os.path.join(run_dir, "tour", "brain")
            if not os.path.isdir(os.path.join(src, "logs", "checkpoints")):
                raise RuntimeError(f"{src}: no kept brain (logs/checkpoints)")
            shutil.copytree(src, root, ignore=shutil.ignore_patterns("replay_buffer", "*.lock"))
        os.makedirs(root, exist_ok=True)
        ai = BP.build(BP.runnable("dev_watch", root, seed=seed + 4242))
        resumed = list(getattr(ai, "_resumed_ok", None) or [])
        if not untrained and "world_model" not in resumed:
            raise RuntimeError(f"the world model was not restored (restored: {resumed})")
        series, watch = collect(ai)
        frames = watch.data["frames"]
        BP._close(ai)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    by_pair = {}
    for k, (cur, s) in enumerate(series):
        by_pair.setdefault(cur["pair"], {})[cur["variant"]] = (cur, s, frames[cur["index"]])
    rows = []
    for pair, v in sorted(by_pair.items()):
        (cp, sp, fp), (_, si, fi) = v["possible"], v["impossible"]
        gap, pre = pair_gap(sp, si, cp["onset"], window)
        pg, _ = pair_gap(pixel_change(fp), pixel_change(fi), cp["onset"], window)
        rows.append({"pair": pair, "event": cp["event"], "onset": cp["onset"], "gap": gap, "pre": pre, "pix_gap": pg})
    return {"run": run_dir, "untrained": untrained, "window": window, "restored": resumed, "pairs": len(rows),
            "summary": summarise(rows), "rows": rows}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--untrained", action="store_true")
    ap.add_argument("--window", type=int, default=WINDOW)
    ap.add_argument("--tag", default="", help="D0b (ASS-045): output voe_probe[_untrained]_<tag>.json, so a probe on "
                                                "another clip set never overwrites D0's result")
    a = ap.parse_args(argv)
    name = ("voe_probe_untrained" if a.untrained else "voe_probe") + (f"_{a.tag}" if a.tag else "") + ".json"
    if a.tag and os.path.exists(os.path.join(a.run_dir, name)):
        raise SystemExit(f"{name} exists in {a.run_dir}: never overwrite a probe result")
    res = probe(a.run_dir, a.untrained, a.window)
    res["clips"] = os.environ.get("DEVWORLD_CLIPS")
    with open(os.path.join(a.run_dir, name), "w") as f:
        json.dump(res, f, indent=1)
    print("VOEPROBE " + json.dumps({"run": res["run"], "untrained": res["untrained"], "all": res["summary"]["all"]}))
    return 0 if res["pairs"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
