"""P-C, novelty versus violation by habituation rate (GOV-038 3.4 / 3.4.1 / 3.4.2; owner 2026-12-20: "go ahead and build P-C").

Why: surprise as prediction error tracks how much changes, not whether physics was broken. A never-watched possible
event (the novel twin: a hinged flap, a thrown ball, a ball that stops hidden) can be far more surprising than a
violation (ASS-046 9.8: the flap's surprise was about 10 times the ball-through-the-wall's). Infant studies separate the
two by HABITUATION: looking at a new but lawful event falls off fast with repetition; at an impossible one it falls off
slowly. Here the same measure is applied to a saved model, by its OWN learning (no outside signal). The rule as amended
before any read after two independent reviews (GOV-038 3.4.1, 3.4.2):

    habituate  a copy of the model takes up to S steps of its own training loss on H clips of one family (other seeds
               than the probe pairs: HAB_SEED0 + i), never on the probe clips themselves; read at CHECKS steps
    floor      each FAMILY's own floor: the median window surprise on that family's own habituation clips after S steps
               (where this family's surprise goes once learned)
    removed    per probe clip: (before - after) / (before - floor), the share of the surprise above what its family can
               reach that habituation took away (a clip that starts higher does not drop "more" by construction); a
               clip less than 10 % above its floor is already absorbed (1.0); clipped to [-1, 2]
    rate       mean of `removed` over the checkpoints
    D          per pair: rate(twin | habituated to twins) - rate(impossible | habituated to impossibles). D > 0: the
               lawful event's excess surprise wore off faster (novelty); D <= 0: no difference
    A/A        each family habituated twice (minibatch seeds s, s + 1000): D' = [tw(s) - tw(s')] - [im(s) - im(s')] is
               D's own noise; A/A floor = 2 sqrt(2) SD(D') / sqrt(pairs)
    (D0's familiar level f, the model's median window surprise on watched-kind possible clips, is reported, descriptive)

Read for the trained model AND the untrained model of the same seed, on the decoded-frame surprise (`primary`, the
bench's instrument; carries the verdict) and, descriptively, in object space (`object`: each slot's prediction error
against the slot later inferred, weighted by the slot's share of the image).

    python tools/devworld/wm_bench_habituate.py render --out HAB.npz [--n 20] [--check D0B.npz,D0C.npz]   (main/node1)
    python tools/devworld/wm_bench_habituate.py read RUNS_ROOT --runs wmbc_slots_s4 --events support --hab HAB.npz \
        --pairs D0B.npz,D0C.npz --familiar D0.npz --out part.json [--steps 200] [--cpu]
    python tools/devworld/wm_bench_habituate.py merge PART.json ... --registered wmbc_slots_s4,... --out pc.json
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_bench as W  # noqa: E402

HAB_SEED0 = 700000        # disjoint from D0 train (100000+), P1b/P-B stream (300000-359999) and probes (900000+)
HAB_EVENTS = ("permanence", "support", "gravity", "solidity")     # the events with a never-watched possible twin
FAMILIES = ("novel", "impossible")
STEPS, BATCH, WIN, CHECKS = 200, 8, 20, (25, 50, 100, 200)        # registered (GOV-038 3.4.1, 3.4.2)
SHARE_PCT, OVER_UNTRAINED, MIN_DROP, EXCESS = 70, 0.20, 0.20, 1.10
AA_ALT = 1000                                                       # the A/A's other minibatch seed: s + 1000


# ------------------------------------------------------------------------------------------------------------ render
def render(out: str, n: int, events=HAB_EVENTS, check=None) -> dict:
    """Render n clips of each family (novel twin, impossible) per event, seeds HAB_SEED0 + i, into one .npz.
    check: optional {event: {variant: (saved_clip, seed)}} to re-render and compare (the renderer is not bit-exact
    across hosts: the result records how far this host's frames are from the saved probe set's)."""
    import voe_scenes as V
    if os.path.exists(out):
        raise SystemExit(f"{out} exists: never overwrite a clip set")
    data, meta = {}, {"hab_seed0": HAB_SEED0, "n": n, "events": list(events), "families": list(FAMILIES)}
    for ev in events:
        for fam in FAMILIES:
            clips, onsets = [], []
            for i in range(n):
                c = V.make_clip(ev, fam, HAB_SEED0 + i)
                clips.append(c["frames"])
                onsets.append(-1 if c["onset"] is None else int(c["onset"]))
            data[f"{ev}_{fam}"] = np.stack(clips)
            data[f"{ev}_{fam}_onset"] = np.array(onsets, np.int64)
    meta["renderer_check"] = {}
    for ev, by_var in (check or {}).items():
        for var, (saved, seed) in by_var.items():
            fr = V.make_clip(ev, var, seed)["frames"]
            diff = np.abs(fr.astype(np.int16) - saved.astype(np.int16))
            meta["renderer_check"][f"{ev}_{var}"] = {"seed": int(seed), "max_level": int(diff.max()),
                                                     "share_over_2": round(float((diff > 2).mean()), 6)}
    data["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(out, **data)
    return meta


# ------------------------------------------------------------------------------------------------------------ measure
def window_means(s, onset):
    return np.array([float(s[i, int(o):min(int(o) + W.WINDOW, s.shape[1])].mean()) for i, o in enumerate(onset)])


def clip_means(s):
    """Mean surprise over every predicted frame (1 .. T-1) of each clip: the in-sample habituation check."""
    return s[:, 1:].mean(1)


def object_surprise(model, state, mass):
    """Object-space surprise per frame: sum_k mass_k * mean_d (pred_k - post_k)^2 / sum_k mass_k, where pred_t is the
    model's own prediction step(post_{t-1}) and post_t the slots it inferred at t. Frame 0 has no prediction: 0.
    state [N, T, K, D], mass [N, T, K] (numpy, from wm_bench.infer)."""
    import torch
    dev = next(model.parameters()).device
    out = np.zeros(state.shape[:2], np.float32)
    with torch.no_grad():
        for i in range(state.shape[0]):
            post = torch.as_tensor(state[i], device=dev)                           # [T, K, D]
            pred = model.step(post[:-1])                                             # [T-1, K, D]
            err = ((pred - post[1:]) ** 2).mean(-1).cpu().numpy()                    # [T-1, K]
            m = mass[i, 1:]
            out[i, 1:] = (m * err).sum(-1) / np.maximum(m.sum(-1), 1e-8)
    return out


def surprise(model, frames, dev, seed):
    """Per-frame surprise channels for clips frames [N, T, 64, 64, 3]: `primary` always, `object` for slot models."""
    import torch
    torch.manual_seed(seed)
    o = W.infer(model, frames, dev)
    ch = {"primary": o["primary"]}
    if "state" in o and "mass" in o and hasattr(model, "step"):
        ch["object"] = object_surprise(model, o["state"], o["mass"])
    return ch


def habituate(model, clips, dev, steps, seed, K=8, lr=3e-4, batch=BATCH, window=WIN, checks=(), on_check=None):
    """A COPY of the model after `steps` of its own training loss on random windows of `clips` (uint8 [H, T, 64, 64,
    3]); on_check(step, copy) is called after each step count in `checks`. The original is untouched; steps = 0 returns
    an unchanged copy. Repeats exactly: torch, this function's generator AND numpy's global generator (the model draws
    its open-loop starts and occlusion gaps from it) are seeded here, and numpy's global state is restored after."""
    import torch
    m = copy.deepcopy(model).to(dev)
    m.train()
    if steps <= 0:
        return m
    saved = np.random.get_state()
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr)
    H, T = clips.shape[:2]
    window = min(window, T)
    try:
        for step in range(1, steps + 1):
            ci = rng.integers(0, H, batch)
            t0 = rng.integers(0, T - window + 1, batch)
            x = np.stack([clips[c, s:s + window] for c, s in zip(ci, t0)])
            x = torch.as_tensor(x, device=dev).float().div_(255.0).movedim(-1, -3)
            loss, _ = m.run(x, train=True, K=min(K, window - 2), frac=1.0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 100.0)
            opt.step()
            if hasattr(m, "ema"):
                m.ema()
            if on_check is not None and step in checks:
                st, ts = np.random.get_state(), torch.get_rng_state()        # a reading must not move the generators
                cs = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                on_check(step, m)
                m.train()
                np.random.set_state(st)
                torch.set_rng_state(ts)
                if cs is not None:
                    torch.cuda.set_rng_state_all(cs)
    finally:
        np.random.set_state(saved)
    return m


def drop(before, after):
    """Per clip: 1 - after / before. A clip with no surprise before cannot drop: 0. (In-sample check only.)"""
    before, after = np.asarray(before, float), np.asarray(after, float)
    return np.where(before > 0, 1.0 - after / np.where(before > 0, before, 1.0), 0.0)


def removed(before, after, f):
    """Per clip (GOV-038 3.4.2): (before - after) / (before - f), f = the clip's FAMILY floor, clipped to [-1, 2]. A clip
    less than EXCESS x f (or not above f) has nothing left to learn: 1.0 (already absorbed)."""
    before, after = np.asarray(before, float), np.asarray(after, float)
    ex = before - f
    ok = (before >= EXCESS * f) & (ex > 0)
    r = np.where(ok, (before - after) / np.where(ok, ex, 1.0), 1.0)
    return np.clip(r, -1.0, 2.0)


def absorbed(before, f):
    before = np.asarray(before, float)
    return ~((before >= EXCESS * f) & (before - f > 0))


def pair_stats(before_tw, before_im, curves, f_tw, f_im):
    """curves: {(family, seed_key): [after arrays per checkpoint]} for family in novel/impossible, seed_key a/b; f_tw,
    f_im: each family's own floor. Returns D and the A/A D' over all pairs, and descriptive extras."""
    b = {"novel": (before_tw, f_tw), "impossible": (before_im, f_im)}
    rate = {k: np.stack([removed(b[k[0]][0], a, b[k[0]][1]) for a in v]).mean(0) for k, v in curves.items()}
    ok = np.ones(len(before_tw), bool)
    D = (rate[("novel", "a")] - rate[("impossible", "a")])[ok]
    AA = ((rate[("novel", "a")] - rate[("novel", "b")]) - (rate[("impossible", "a")] - rate[("impossible", "b")]))[ok]
    n = int(ok.sum())
    sd = float(np.std(AA, ddof=1)) if n > 1 else float("nan")
    ex_tw, ex_im = (before_tw - f_tw)[ok], (before_im - f_im)[ok]
    r = float("nan")
    if n > 2 and np.all(ex_tw > 0) and np.all(ex_im > 0):
        lx = np.log(ex_tw / ex_im)
        if np.std(lx) > 0 and np.std(D) > 0:
            r = float(np.corrcoef(lx, D)[0, 1])
    return {"readable": n, "n_pos": int((D > 0).sum()),
            "absorbed_twin": int(absorbed(before_tw, f_tw).sum()), "absorbed_imp": int(absorbed(before_im, f_im).sum()), "mean_D": round(float(np.mean(D)), 5) if n else None,
            "aa_sd": round(sd, 5) if n > 1 else None,
            "aa_floor": round(2 * math.sqrt(2) * sd / math.sqrt(n), 5) if n > 1 else None,
            "aa_mean": round(float(np.mean(AA)), 5) if n else None,
            "rate_twin": round(float(np.mean(rate[("novel", "a")][ok])), 4) if n else None,
            "rate_imp": round(float(np.mean(rate[("impossible", "a")][ok])), 4) if n else None,
            "r_D_vs_log_excess_ratio": None if math.isnan(r) else round(r, 3)}


def read_event(model, pairs, hab, familiar, dev, seed, steps, K=8, lr=3e-4):
    """One model, one event. pairs: {"twin", "imp", "onset"} probe clips; hab: {"novel", "impossible"} habituation
    clips and {"novel_onset", "impossible_onset"}; familiar: {"frames", "onset"} watched-kind possible clips of the event
    (D0's familiar level, descriptive)."""
    on = pairs["onset"]
    checks = tuple(c for c in CHECKS if c < steps) + (steps,)
    base = {"twin": surprise(model, pairs["twin"], dev, seed), "imp": surprise(model, pairs["imp"], dev, seed),
            "fam": surprise(model, familiar["frames"], dev, seed)}
    hab_before = {fam: surprise(model, hab[fam], dev, seed) for fam in FAMILIES}
    probe_of = {"novel": "twin", "impossible": "imp"}
    after, hab_after, imp_after_twin = {}, {}, {}
    for fam in FAMILIES:
        for key, sd in (("a", seed), ("b", seed + AA_ALT)):
            rec = []

            def on_check(step, m, fam=fam, key=key, rec=rec):
                rec.append(surprise(m, pairs[probe_of[fam]], dev, seed))
                if step == steps and key == "a":
                    hab_after[fam] = surprise(m, hab[fam], dev, seed)
                    if fam == "novel":
                        imp_after_twin.update(surprise(m, pairs["imp"], dev, seed))
            habituate(model, hab[fam], dev, steps, sd, K, lr, checks=checks, on_check=on_check)
            after[(fam, key)] = rec
    out = {}
    for ch in base["twin"]:
        bt, bi = window_means(base["twin"][ch], on), window_means(base["imp"][ch], on)
        f = float(np.median(window_means(base["fam"][ch], familiar["onset"])))
        curves = {k: [window_means(r[ch], on) for r in v] for k, v in after.items()}
        floor = {fam: float(np.median(hab_window(hab_after[fam][ch], hab[f"{fam}_onset"]))) for fam in FAMILIES}
        st = pair_stats(bt, bi, curves, floor["novel"], floor["impossible"])
        ins = {fam: round(float(np.median(drop(clip_means(hab_before[fam][ch]), clip_means(hab_after[fam][ch])))), 4)
               for fam in FAMILIES}
        hi = window_means(imp_after_twin[ch], on)
        out[ch] = {"pairs": int(len(on)), "familiar_f": round(f, 6),
                   "floor_twin": round(floor["novel"], 6), "floor_imp": round(floor["impossible"], 6),
                   "median_before_twin": round(float(np.median(bt)), 6),
                   "median_before_imp": round(float(np.median(bi)), 6),
                   "insample_drop_twin": ins["novel"], "insample_drop_imp": ins["impossible"],
                   "plain_share": round(float(np.mean(bi > bt)), 3),                 # D0b / D0c, no habituation
                   "habituated_share": round(float(np.mean(hi > curves[("novel", "a")][-1])), 3),
                   "checks": list(checks), **st}
    return out


def hab_window(s, onset):
    """Window means on habituation clips; a clip with no onset (-1) reads its whole predicted span."""
    onset = np.asarray(onset)
    return np.array([float(s[i, 1:].mean()) if int(o) < 0 else float(s[i, int(o):min(int(o) + W.WINDOW,
                                                                                         s.shape[1])].mean())
                     for i, o in enumerate(onset)])


def event_verdict(tr: dict, un: dict) -> dict:
    """GOV-038 3.4.2 for one event and channel. tr / un: read_event()[channel] of the trained and untrained model, both
    over all pairs. VALID: habituation took on both families' own clips (median in-sample drop >= MIN_DROP).
    FAVOURS violation (counts, no floating-point edge): D > 0 in >= SHARE_PCT % of the pairs, that count >= OVER_UNTRAINED
    x pairs above the untrained model's, and mean D - mean D(untrained) >= the A/A floor."""
    n = tr["readable"]
    valid = tr["insample_drop_twin"] >= MIN_DROP and tr["insample_drop_imp"] >= MIN_DROP
    fav = False
    if valid and n > 1 and un.get("readable") == n and tr["aa_floor"] is not None:
        # integer cross-multiplication: (n_pos - n_pos_untrained) / n >= 0.20 exactly (round(0.20 * n) rounded DOWN at
        # n = 7; CodeRabbit on PR #4, ASS-013 section 51). Identical at the registered n = 20 (4 of 20).
        fav = (100 * tr["n_pos"] >= SHARE_PCT * n
               and 100 * (tr["n_pos"] - un["n_pos"]) >= round(100 * OVER_UNTRAINED) * n
               and tr["mean_D"] - un["mean_D"] >= tr["aa_floor"])
    return {"valid": bool(valid), "violation": bool(fav)}


def load_pairs(paths):
    """Probe pairs from D0b / D0c control sets: possible slot = the novel twin, impossible slot = the impossible clip."""
    by_ev = {}
    for p in paths:
        z = np.load(p)
        for ev in sorted(set(map(str, z["probe_event"]))):
            idx = np.array([i for i, e in enumerate(z["probe_event"]) if str(e) == ev])
            by_ev[ev] = {"twin": z["probe_possible"][idx], "imp": z["probe_impossible"][idx],
                         "onset": z["probe_onset"][idx]}
    return by_ev


def load_familiar(path, events):
    """D0's held-out POSSIBLE probe clips per event (the watched kind): the familiar level f."""
    z = np.load(path)
    ev_all = z["probe_event"]
    out = {}
    for ev in events:
        idx = np.array([i for i, e in enumerate(ev_all) if str(e) == ev])
        out[ev] = {"frames": z["probe_possible"][idx], "onset": z["probe_onset"][idx]}
    return out


def read_run(run, pairs, hab, familiar, dev, steps, events):
    import torch
    with open(os.path.join(run, "bench.json")) as fh:
        rec = json.load(fh)
    if not rec.get("done") or not os.path.exists(os.path.join(run, "model.pt")):
        return {"valid": False, "why": "no final model"}
    seed, tgt, K, lr = int(rec["seed"]), rec.get("target", "colour"), int(rec.get("K", 8)), float(rec.get("lr", 3e-4))
    torch.manual_seed(seed)
    untrained = W.build(rec["model"], target=tgt).to(dev)
    model = W.build(rec["model"], target=tgt).to(dev)
    model.load_state_dict(torch.load(os.path.join(run, "model.pt"), map_location=dev))
    for m in (model, untrained):
        m.occlude_p = float(rec.get("occlude", 0.0) or 0.0)                  # P-D models habituate on their own loss
    res = {"valid": True, "model": rec["model"], "seed": seed, "target": tgt, "occlude": model.occlude_p,
           "steps": steps, "events": {}}
    for ev in events:
        t0 = time.time()
        tr = read_event(model, pairs[ev], hab[ev], familiar[ev], dev, seed, steps, K, lr)
        un = read_event(untrained, pairs[ev], hab[ev], familiar[ev], dev, seed, steps, K, lr)
        res["events"][ev] = {"trained": tr, "untrained": un,
                             "verdict": {ch: event_verdict(tr[ch], un[ch]) for ch in tr},
                             "wall_s": round(time.time() - t0, 1)}
        p = tr["primary"]
        print(json.dumps({"run": os.path.basename(run), "event": ev, "verdict": res["events"][ev]["verdict"],
                          "readable": p["readable"], "n_pos": p["n_pos"], "mean_D": p["mean_D"],
                          "aa_floor": p["aa_floor"], "untrained_n_pos": un["primary"]["n_pos"],
                          "insample": [p["insample_drop_twin"], p["insample_drop_imp"]]}), flush=True)
    return res


def summarise(runs: dict, events, registered) -> dict:
    """Per event and channel: valid and favourable counts over the REGISTERED runs, and the P-C verdict (3.4.2).
    Each event is judged on its own validity; P-C needs support AND gravity valid and favourable in >= 2 runs."""
    s = {}
    for ev in events:
        for ch in ("primary", "object"):
            rs = [r["events"][ev]["verdict"].get(ch) for n, r in runs.items()
                  if n in registered and r.get("valid") and ev in r.get("events", {})]
            rs = [v for v in rs if v is not None]
            s.setdefault(ev, {})[ch] = {"runs": len(rs), "valid": sum(v["valid"] for v in rs),
                                        "violation": sum(v["violation"] for v in rs)}
    ok = lambda ev: s.get(ev, {}).get("primary", {}).get("violation", 0) >= 2
    measurable = lambda ev: s.get(ev, {}).get("primary", {}).get("valid", 0) >= 2
    return {"by_event": s, "registered_runs": len(registered),
            "P_C_measure_works": bool(ok("support") and ok("gravity")),
            "measurable": {ev: bool(measurable(ev)) for ev in events},
            "reads_as_violation": {ev: bool(ok(ev)) for ev in events}}


def file_sha256(path) -> str:
    """The habituation set's identity by content: two sets both named HAB.npz (different --n, different folders) must
    not merge into one result (CodeRabbit on PR #4, ASS-013 section 51)."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def merge(paths, registered, events) -> dict:
    """Combine per-task reads into one result with the P-C summary. Parts must agree on steps, hab set and batch; one
    (run, event) twice is refused; a run is valid if any part read it validly."""
    res = {"rule": "GOV-038 3.4.2 (P-C)", "parts": sorted(os.path.basename(p) for p in paths), "runs": {}}
    for p in sorted(paths):
        with open(p) as fh:
            part = json.load(fh)
        for k in ("steps", "batch", "window", "hab", "hab_sha256", "checks"):   # same set by CONTENT, not only name
            if k in res and res[k] != part.get(k):
                raise SystemExit(f"{os.path.basename(p)}: {k} {part.get(k)!r} differs from {res[k]!r}")
            res[k] = part.get(k)
        res.setdefault("hab_meta", part.get("hab_meta"))
        if not part.get("hab_sha256"):     # a part from before the digest cannot prove which set it read (CodeRabbit, PR #4)
            raise SystemExit(f"{os.path.basename(p)}: no hab_sha256 (read before 2026-12-21): re-read it to merge")
        res.setdefault("devices", sorted({part.get("device")}))
        if part.get("device") not in res["devices"]:
            res["devices"] = sorted(set(res["devices"]) | {part.get("device")})
        for name, r in part["runs"].items():
            cur = res["runs"].setdefault(name, {k: v for k, v in r.items() if k not in ("events", "valid")}
                                         | {"valid": False, "events": {}})
            cur["valid"] = cur["valid"] or bool(r.get("valid"))
            for ev, e in r.get("events", {}).items():
                if ev in cur["events"]:
                    raise SystemExit(f"{name}:{ev} read twice ({os.path.basename(p)})")
                cur["events"][ev] = e
    res["events"] = list(events)
    res["registered"] = sorted(registered)
    res["missing"] = sorted(f"{n}:{ev}" for n in registered for ev in events
                            if ev not in res["runs"].get(n, {}).get("events", {}))
    res["summary"] = summarise(res["runs"], events, set(registered))
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("merge")
    g.add_argument("parts", nargs="+")
    g.add_argument("--registered", required=True)
    g.add_argument("--events", default=",".join(HAB_EVENTS))
    g.add_argument("--out", required=True)
    r = sub.add_parser("render")
    r.add_argument("--out", required=True)
    r.add_argument("--n", type=int, default=20)
    r.add_argument("--check", default=None, help="D0b,D0c sets: re-render seed 900000's pair per event and compare")
    q = sub.add_parser("read")
    q.add_argument("runs_root")
    q.add_argument("--runs", required=True, help="comma-separated run folders under RUNS_ROOT")
    q.add_argument("--hab", required=True)
    q.add_argument("--pairs", required=True)
    q.add_argument("--familiar", required=True, help="D0's clip set: its possible probe clips give the familiar level")
    q.add_argument("--events", default=",".join(HAB_EVENTS))
    q.add_argument("--steps", type=int, default=STEPS)
    q.add_argument("--out", required=True)
    q.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if a.cmd == "merge":
        if os.path.exists(a.out):
            raise SystemExit(f"{a.out} exists: refuse to overwrite")
        res = merge(a.parts, a.registered.split(","), a.events.split(","))
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)
        print(json.dumps({"missing": res["missing"], "summary": res["summary"]}))
        return 0 if not res["missing"] else 4
    if a.cmd == "render":
        check = {}
        for p in (a.check.split(",") if a.check else []):
            z = np.load(p)
            for ev in sorted(set(map(str, z["probe_event"]))):
                i = [k for k, e in enumerate(z["probe_event"]) if str(e) == ev][0]
                check[ev] = {"novel": (z["probe_possible"][i], 900000), "impossible": (z["probe_impossible"][i], 900000)}
        meta = render(a.out, a.n, check=check)
        print(json.dumps(meta))
        # the habituation clips must look like the probe clips: off by more than 2 levels in more than 0.1 % of values
        # (the renderer's own noise is 1 level in about 0.07 %, GOV-035 3.4) stops the chain; the set is kept to inspect
        far = {k: c for k, c in meta["renderer_check"].items() if c["share_over_2"] > 0.001}
        if far:
            print(json.dumps({"renderer_check_failed": far}))
            return 5
        return 0
    import torch
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists: refuse to overwrite")
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    events = a.events.split(",")
    pairs = load_pairs(a.pairs.split(","))
    missing = [ev for ev in events if ev not in pairs]
    if missing:
        raise SystemExit(f"no probe pairs for {missing}")
    familiar = load_familiar(a.familiar, events)
    if any(len(familiar[ev]["frames"]) == 0 for ev in events):
        raise SystemExit("no familiar clips for some event")
    z = np.load(a.hab)
    hab = {ev: {**{fam: z[f"{ev}_{fam}"] for fam in FAMILIES},
                **{f"{fam}_onset": (z[f"{ev}_{fam}_onset"] if f"{ev}_{fam}_onset" in z.files
                                    else np.full(len(z[f"{ev}_{fam}"]), -1)) for fam in FAMILIES}} for ev in events}
    names = a.runs.split(",")
    checks = tuple(c for c in CHECKS if c < a.steps) + (a.steps,)
    res = {"rule": "GOV-038 3.4.2 (P-C)", "steps": a.steps, "checks": list(checks), "batch": BATCH, "window": WIN,
           "events": events, "hab": os.path.basename(a.hab), "hab_sha256": file_sha256(a.hab),
           "hab_meta": json.loads(str(z["meta"])),
           "device": dev, "runs": {}}
    for n in names:
        res["runs"][n] = read_run(os.path.join(a.runs_root, n), pairs, hab, familiar, dev, a.steps, events)
        with open(a.out + ".part", "w") as fh:
            json.dump(res, fh, indent=1)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    if os.path.exists(a.out + ".part"):
        os.remove(a.out + ".part")
    print(json.dumps({"done": names}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
