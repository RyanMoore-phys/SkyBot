#!/usr/bin/env python3
"""The measurement battery of the learning ladder (GOV-021 WP-30, ASS-027 rungs 1 to 3). BUILT; run on `main`, read as development evidence only.

    learning_ladder.py collect --out data.npz [--frames 18000]              real play with EVALUATOR labels kept beside the frames
    learning_ladder.py pilot   --data data.npz --out DIR --arms base,rate_v3 --seeds 1,2,3 [--steps 3000]
    learning_ladder.py battery --data data.npz --checkpoint X.pt --out X.json
    learning_ladder.py scan    --data data.npz --root STAGE_DIR --out DIR   every checkpoint under a stage, e.g. the RSSM screens

Labels grade and NEVER enter a model (ADR-002): `make_batch` reads only `obs` and `act`, and tests/world_model/_learning_ladder_smoke.py asserts a model
trained with and without the label columns is identical. Each measure reports a shuffled control beside it, because a probe can pass on nothing.
A measure that cannot run on a given model records its error instead of a number; nothing is silently skipped.

Deviation from ASS-027 M-05, recorded: real matched interventions need a repeatable start, so M-05 here scores the model against what really followed, by
how well the prior under the TAKEN action explains the next posterior compared with the other actions. Measured interventions wait for the synchronous clock.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

# The Doom controller's layout, for grouping evaluation results only (configs/games/doom.yaml).
FAMILIES = {"noop": (0,), "move": (1, 2, 8, 9, 12), "turn": (3, 4), "move_turn": (10, 11), "fire": (5, 6), "use": (7, 15), "weapon": (13, 14)}
FAMILY_OF = {a: f for f, acts in FAMILIES.items() for a in acts}
FAMILY_NAMES = tuple(FAMILIES)
VALID_ACTIONS = 16
MONSTERS = {"ZombieMan", "ShotgunGuy", "ChaingunGuy", "DoomImp", "Demon", "Spectre", "LostSoul", "Cacodemon", "HellKnight", "BaronOfHell", "Arachnotron",
            "PainElemental", "Revenant", "Fatso", "Archvile", "SpiderMastermind", "Cyberdemon", "MarineChainsawVzd", "DeadZombieMan"}
NOT_ITEMS = MONSTERS | {"DoomPlayer", "BulletPuff", "Blood", "TeleportFog", "ExplosiveBarrel", "BurningBarrel", "Rocket", "PlasmaBall", "DoomImpBall",
                        "CacodemonBall", "BaronBall", "ArachnotronPlasma", "RevenantTracer", "FatShot"}


def write_json(path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, sort_keys=True, default=float))
    os.replace(tmp, path)


def verify_snapshot() -> Optional[str]:
    """If this tool runs from an immutable snapshot, refuse a drifted one (the program's rule, ASS-026 RX-20)."""
    mf = ROOT / "EXPERIMENT_MANIFEST.json"
    if not mf.exists():
        return None
    from tools.rssm_snapshot_manifest import listed
    m = json.loads(mf.read_text())
    # Only what the manifest lists: a stray runtime file is not drift of the code (the false stop of ASS-026 RX-20).
    now = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in listed(ROOT)}
    bad = sorted(k for k in m["files"] if now.get(k) != m["files"][k])
    if bad:
        raise SystemExit(f"snapshot drift: {bad[:5]}")
    return m["snapshot"]


# ---------------------------------------------------------------------- collection
def label_row(ev: Dict) -> Dict[str, float]:
    """One frame's evaluator labels."""
    vis = set(ev.get("visible") or ())
    return {"kills": float(ev.get("kills_total", 0.0)), "items": float(ev.get("items_total", 0.0)), "health": float(ev.get("health", 0.0)),
            "armor": float(ev.get("armor", 0.0)), "ammo": float(ev.get("ammo", 0.0)), "deaths": float(ev.get("deaths", 0.0)),
            "pos_x": float(ev.get("pos_x", 0.0)), "pos_y": float(ev.get("pos_y", 0.0)), "depth": float(ev.get("depth_center", float("nan"))),
            "enemy": float(bool(vis & MONSTERS)), "item": float(bool(vis - NOT_ITEMS))}


def collect(path, frames: int = 18000, seed: int = 801, env_factory: Optional[Callable] = None) -> None:
    """Real-time collection, the same action process as the RSSM program's data, with labels per frame. The interval's label is the EXECUTED action."""
    import yaml
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    engine_cwd = path.parent / "engine_cwd"             # the engine writes _vizdoom.ini where it runs (ASS-026 RX-20)
    engine_cwd.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "configs/games/doom.yaml").read_text())["game"]
    cfg = dict(cfg, rom=str(ROOT / cfg["rom"]), realtime=True, checkpoint={"enabled": False}, stuck={"enabled": False}, evaluator_labels=True)
    if env_factory is None:
        from developmental_ai.environments.vizdoom_env import ViZDoomEnvAdapter
        env_factory = lambda c, s: ViZDoomEnvAdapter(c, image_size=128, seed=s)  # noqa: E731
    previous = os.getcwd()
    os.chdir(engine_cwd)
    rng = np.random.default_rng(seed)
    obs, act, dt, eps, dom, labels, episode, dropped, started = [], [], [], [], [], [], 0, 0, time.monotonic()
    domains = (["MAP01", "MAP02"], ["MAP05", "MAP06"], ["MAP29", "MAP30"])
    try:
        for d, maps in enumerate(domains):
            env = env_factory(dict(cfg, maps=maps), seed + d)
            try:
                o, _ = env.reset()
                requested = int(rng.integers(VALID_ACTIONS))
                o, _, _, _, info = env.step(requested)
                received, count, length = time.monotonic(), 0, 0
                while count < frames // len(domains):
                    if time.monotonic() - started > 3600:
                        raise SystemExit("one-hour collection cap reached")
                    time.sleep(float(rng.choice([.05, .10, .20])))
                    nxt = requested if rng.random() < .8 else int(rng.integers(VALID_ACTIONS))
                    next_o, _, term, trunc, next_info = env.step(nxt)
                    now = time.monotonic()
                    purity, executed = float(next_info.get("executed_purity", 0.0)), next_info.get("executed_action")
                    if executed is None or purity < .95 or not 0 < now - received < 5 or "evaluator" not in info:
                        dropped += 1
                        episode += 1
                        length = 0
                    else:
                        obs.append((np.asarray(o).reshape(3, 128, 128).clip(0, 1) * 255).astype(np.uint8))
                        act.append(int(executed))
                        dt.append(now - received)
                        eps.append(episode)
                        dom.append(d)
                        labels.append(label_row(info["evaluator"]))
                        count += 1
                        length += 1
                    o, info, received, requested = next_o, next_info, now, nxt
                    if term or trunc or length >= 256:
                        o, _ = env.reset()
                        o, _, _, _, info = env.step(requested)
                        received = time.monotonic()
                        episode += 1
                        length = 0
                    if count and count % 1000 == 0:
                        print("collected", d, count, "dropped", dropped, flush=True)
            finally:
                env.close()
                episode += 1
    finally:
        os.chdir(previous)
    arrays = {"lab_" + k: np.asarray([r[k] for r in labels], np.float32) for k in labels[0]}
    np.savez_compressed(path, obs=np.stack(obs), act=np.asarray(act, np.int64), elapsed=np.asarray(dt, np.float32), ep=np.asarray(eps, np.int64),
                        domain=np.asarray(dom, np.int64), **arrays)
    write_json(path.with_suffix(".json"), {"frames": len(obs), "dropped": dropped, "seed": seed, "episodes": len(set(eps)),
                                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                           "enemy_rate": float(arrays["lab_enemy"].mean()), "item_rate": float(arrays["lab_item"].mean()),
                                           "note": "lab_* are evaluator-only; no model reads them (ADR-002)"})


# ---------------------------------------------------------------------- pure measures
def auroc(score, y) -> float:
    """Rank AUROC with tied ranks averaged. NaN when a class is absent."""
    score, y = np.asarray(score, float), np.asarray(y).astype(bool)
    if y.all() or not y.any():
        return float("nan")
    u, inv = np.unique(score, return_inverse=True)
    cnt = np.bincount(inv)
    cum = np.cumsum(cnt)
    ranks = (cum - (cnt - 1) / 2.0)[inv]
    n1, n0 = int(y.sum()), int((~y).sum())
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def fit_probe(xtr, ytr, xte, yte, n_classes: int, device, steps: int = 400, lr: float = 0.05, wd: float = 1e-3) -> Dict[str, float]:
    """A linear classifier, class-balanced in training. Returns balanced accuracy and the majority baseline's on the test split."""
    import torch
    xtr, xte = np.asarray(xtr, np.float32), np.asarray(xte, np.float32)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    a = torch.as_tensor((xtr - mu) / sd, device=device)
    b = torch.as_tensor((xte - mu) / sd, device=device)
    ya = torch.as_tensor(np.asarray(ytr), device=device).long()
    w = torch.as_tensor(1.0 / np.maximum(1, np.bincount(np.asarray(ytr), minlength=n_classes)), device=device, dtype=torch.float32)
    lin = torch.nn.Linear(a.shape[1], n_classes).to(device)
    opt = torch.optim.Adam(lin.parameters(), lr=lr, weight_decay=wd)
    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(lin(a), ya, weight=w).backward()
            opt.step()
    with torch.no_grad():
        pred = lin(b).argmax(-1).cpu().numpy()
    yte = np.asarray(yte)
    present = [c for c in range(n_classes) if (yte == c).any()]
    bal = float(np.mean([(pred[yte == c] == c).mean() for c in present])) if present else float("nan")
    return {"balanced_accuracy": bal, "chance": 1.0 / max(1, len(present)), "test_rows": int(len(yte))}


def probe_target(features, y, ep, device, seed: int = 0, min_each: int = 20) -> Dict[str, float]:
    """Held out by episode, with a label-shuffled control (permuted across training rows)."""
    y = np.asarray(y).astype(np.int64)
    tr = (np.asarray(ep) % 2) == 0
    te = ~tr
    n = int(y.max()) + 1 if len(y) else 0
    if n < 2 or tr.sum() == 0 or te.sum() == 0:
        return {"error": "too few classes or rows"}
    counts_tr, counts_te = np.bincount(y[tr], minlength=n), np.bincount(y[te], minlength=n)
    if (counts_tr > 0).sum() < 2 or (counts_te > 0).sum() < 2 or counts_tr[counts_tr > 0].min() < min_each or counts_te[counts_te > 0].min() < min_each:
        return {"error": "a class has too few examples", "counts_train": counts_tr.tolist(), "counts_test": counts_te.tolist()}
    out = fit_probe(features[tr], y[tr], features[te], y[te], n, device)
    shuffled = np.random.default_rng(seed).permutation(y[tr])
    out["shuffled_balanced_accuracy"] = fit_probe(features[tr], shuffled, features[te], y[te], n, device)["balanced_accuracy"]
    return out


def event_mask(lab: Dict[str, np.ndarray], idx: np.ndarray, ep: np.ndarray) -> Dict[str, np.ndarray]:
    """For rows idx: did this event occur between the previous frame and this one, or this one and the next (real-time alignment is not exact)?"""
    n = len(ep)
    same_prev = np.zeros(n, bool)
    same_prev[1:] = ep[1:] == ep[:-1]

    def rising(key):
        d = np.zeros(n, bool)
        d[1:] = (lab[key][1:] - lab[key][:-1]) > 0
        return d & same_prev

    def falling(key):
        d = np.zeros(n, bool)
        d[1:] = (lab[key][1:] - lab[key][:-1]) < 0
        return d & same_prev
    ev = {"kill": rising("kills"), "pickup": rising("items"), "damage": falling("health")}
    out = {}
    for k, v in ev.items():
        w = v.copy()
        w[:-1] |= v[1:] & same_prev[1:]
        out[k] = w[idx]
    return out


def place_classes(lab, idx, domain, cell: float = 384.0, top: int = 12) -> np.ndarray:
    """Coarse place, evaluator only. The `top` most visited cells of a domain become classes; the others are dropped (-1)."""
    keys = np.stack([domain[idx], np.floor(lab["pos_x"][idx] / cell), np.floor(lab["pos_y"][idx] / cell)], 1).astype(np.int64)
    uniq, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    keep = np.argsort(-cnt)[:top]
    remap = -np.ones(len(uniq), np.int64)
    remap[keep] = np.arange(len(keep))
    return remap[inv.reshape(-1)]


# ---------------------------------------------------------------------- reading a model
def gather(m, d, starts, T, device, X, batch: int = 8, skip: int = 8, id_every: int = 4) -> Dict[str, np.ndarray]:
    """Per-frame quantities from observing real windows. The first `skip` frames of a window are context only. Also the action-identification block of M-05."""
    import torch
    S, C = m.rssm.stochastic_size, m.rssm.stochastic_classes
    was = m.training
    m.eval()
    out: Dict[str, List[np.ndarray]] = {k: [] for k in ("h", "z", "embed", "kl", "pri_ent", "post_ent", "index")}
    ident: Dict[str, List[np.ndarray]] = {k: [] for k in ("rank", "gap", "sens", "taken", "shuffled_rank", "entropy_by_action", "index")}
    id_error = None
    rng = np.random.default_rng(5)
    act_all = np.eye(m.rssm.action_dim, dtype=np.float32)[:VALID_ACTIONS]
    kw = {}
    ex = m.rssm.experiment
    with torch.no_grad():
        for i in range(0, len(starts), batch):
            st = starts[i:i + batch]
            o, a, _, _ = X.make_batch(d["obs"], d["act"], st, T, device)
            if ex is not None and ex.name == "elapsed_time":
                kw = {"elapsed": torch.as_tensor(np.stack([d["elapsed"][s:s + T] for s in st]), device=device)}
            states, infos = m.observe_sequence(o, a, None, **kw)
            pri = torch.log_softmax(infos["prior_logits"].float().view(len(st), T, S, C), -1)
            post = torch.log_softmax(infos["posterior_logits"].float().view(len(st), T, S, C), -1)
            kl = (post.exp() * (post - pri)).sum((-1, -2))
            pe = -(pri.exp() * pri).sum((-1, -2))
            qe = -(post.exp() * post).sum((-1, -2))
            ix = np.stack([np.arange(s, s + T) for s in st])
            out["h"].append(states["h"][:, skip:].float().cpu().numpy().reshape(-1, states["h"].shape[-1]))
            out["z"].append(states["z"][:, skip:].float().cpu().numpy().reshape(-1, states["z"].shape[-1]))
            emb = infos.get("embed")
            if emb is not None:
                out["embed"].append(emb[:, skip:].float().cpu().numpy().reshape(-1, emb.shape[-1]))
            out["kl"].append(kl[:, skip:].cpu().numpy().ravel())
            out["pri_ent"].append(pe[:, skip:].cpu().numpy().ravel())
            out["post_ent"].append(qe[:, skip:].cpu().numpy().ravel())
            out["index"].append(ix[:, skip:].ravel())
            if id_error is None:
                try:
                    for t in range(skip, T, id_every):
                        n = len(st)
                        prev = {"h": states["h"][:, t - 1], "z": states["z"][:, t - 1]}
                        rep = {k: v.repeat_interleave(VALID_ACTIONS, 0) for k, v in prev.items()}
                        cand = torch.as_tensor(act_all, device=device).repeat(n, 1)
                        with m.rssm.sampling("mode"):
                            nx = m.rssm.imagine_step(rep, cand)
                        lp = torch.log_softmax(m.rssm.prior_net(nx["h"]).float().view(n, VALID_ACTIONS, S, C), -1)
                        q = post[:, t].unsqueeze(1)
                        kl_a = (q.exp() * (q - lp)).sum((-1, -2))
                        # actions[:, t-1] carried o_{t-1} to o_t: the pairing the horizon term uses
                        taken = a[:, t - 1].argmax(-1).cpu().numpy()
                        order = kl_a.argsort(1).argsort(1).cpu().numpy()
                        rows = np.arange(n)
                        ident["rank"].append(order[rows, taken])
                        ident["taken"].append(taken)
                        ident["shuffled_rank"].append(order[rows, rng.integers(VALID_ACTIONS, size=n)])
                        pbar = torch.logsumexp(lp, 1, keepdim=True) - math.log(VALID_ACTIONS)
                        kl_bar = (q.exp() * (q - pbar)).sum((-1, -2))
                        ident["gap"].append((kl_bar.squeeze(1) - kl_a[torch.as_tensor(rows, device=device), torch.as_tensor(taken, device=device)]).cpu().numpy())
                        ident["sens"].append(((lp.exp() * (lp - pbar)).sum((-1, -2))).mean(1).cpu().numpy())
                        ident["entropy_by_action"].append((-(lp.exp() * lp).sum((-1, -2))).cpu().numpy())
                        ident["index"].append(ix[:, t])
                except Exception as e:  # e.g. a package whose prior needs more than h; recorded, never silently absent
                    id_error = f"{type(e).__name__}: {e}"
    m.train(was)
    res = {k: np.concatenate(v) for k, v in out.items() if v}
    res["id"] = {k: np.concatenate(v) for k, v in ident.items() if v}
    res["id_error"] = id_error
    return res


def m01_probes(g, d, device) -> Dict:
    lab = {k[4:]: d[k] for k in d.files if k.startswith("lab_")}
    idx, ep = g["index"], d["ep"][g["index"]]
    depth = lab["depth"][idx]
    near = np.nan_to_num(depth, nan=np.inf) < np.nanmedian(depth) if np.isfinite(depth).any() else None
    targets = {"enemy_visible": lab["enemy"][idx], "item_visible": lab["item"][idx], "health_low": lab["health"][idx] < 50, "ammo_low": lab["ammo"][idx] < 10}
    if near is not None:
        targets["wall_near"] = near
    place = place_classes(lab, idx, d["domain"])
    out: Dict[str, Dict] = {"latent": {}, "z": {}}
    feats = {"latent": np.concatenate([g["h"], g["z"]], 1), "z": g["z"]}
    for fname, x in feats.items():
        for name, y in targets.items():
            out[fname][name] = probe_target(x, np.asarray(y).astype(np.int64), ep, device)
        ok = place >= 0
        out[fname]["place"] = probe_target(x[ok], place[ok], ep[ok], device)
    return out


def m02_rate(g, m) -> Dict:
    S, C = m.rssm.stochastic_size, m.rssm.stochastic_classes
    cap = S * math.log(C)
    zi = float(g["kl"].mean())
    return {"z_info": zi, "capacity_nats": cap, "capacity_share": zi / cap, "prior_entropy": float(g["pri_ent"].mean()), "posterior_entropy": float(g["post_ent"].mean()),
            "kl_p50": float(np.percentile(g["kl"], 50)), "kl_p95": float(np.percentile(g["kl"], 95)), "kl_p99": float(np.percentile(g["kl"], 99))}


def m03_events(g, d) -> Dict:
    lab = {k[4:]: d[k] for k in d.files if k.startswith("lab_")}
    idx = g["index"]
    ev = event_mask(lab, idx, d["ep"])
    out = {}
    for k, y in ev.items():
        shift = np.roll(y, len(y) // 3 + 7)
        out[k] = {"n": int(y.sum()), "auroc": auroc(g["kl"], y), "shuffled_auroc": auroc(g["kl"], shift)}
    return out


def m04_gap(g, d) -> Dict:
    idx = g["index"]
    act, ep = d["act"], d["ep"]
    acts = act[np.maximum(idx - 1, 0)]
    fam = {f: float(g["kl"][np.isin(acts, list(a))].mean()) for f, a in FAMILIES.items() if np.isin(acts, list(a)).any()}
    # steps since the action last changed, inside an episode
    since = np.zeros(len(act), np.int64)
    for i in range(1, len(act)):
        since[i] = since[i - 1] + 1 if act[i] == act[i - 1] and ep[i] == ep[i - 1] else 0
    s = since[np.maximum(idx - 1, 0)]
    bins = {"0": s == 0, "1": s == 1, "2-4": (s >= 2) & (s <= 4), "5+": s >= 5}
    return {"by_family": fam, "by_steps_since_change": {k: float(g["kl"][v].mean()) for k, v in bins.items() if v.any()},
            "by_domain": {str(int(k)): float(g["kl"][d["domain"][idx] == k].mean()) for k in np.unique(d["domain"][idx])}}


def m05_action(g) -> Dict:
    if g.get("id_error"):
        return {"error": g["id_error"]}
    i = g["id"]
    taken = i["taken"]
    fam = np.asarray([FAMILY_OF.get(int(a), "other") for a in taken])
    by = {f: {"top1": float((i["rank"][fam == f] == 0).mean()), "n": int((fam == f).sum())} for f in FAMILY_NAMES if (fam == f).any()}
    return {"top1": float((i["rank"] == 0).mean()), "mean_rank": float(i["rank"].mean()), "shuffled_top1": float((i["shuffled_rank"] == 0).mean()),
            "shuffled_mean_rank": float(i["shuffled_rank"].mean()), "chance_top1": 1.0 / VALID_ACTIONS, "agency_gap_nats": float(i["gap"].mean()),
            "sensitivity_nats": float(i["sens"].mean()), "by_family": by}


def m06_inverse(g, d, device) -> Dict:
    """Family of the action between consecutive frames, from their embeddings, held out by episode. Per-family recall beside the majority's rate."""
    if "embed" not in g:
        return {"error": "no embedding"}
    idx = g["index"]
    pos = {int(ix): n for n, ix in enumerate(idx)}
    rows = [(pos[int(ix)], pos[int(ix) + 1]) for ix in idx if int(ix) + 1 in pos and d["ep"][int(ix)] == d["ep"][int(ix) + 1]]
    if len(rows) < 200:
        return {"error": "too few consecutive rows"}
    a, b = np.asarray(rows).T
    e = g["embed"]
    x = np.concatenate([e[a], e[b], e[b] - e[a]], 1)
    fam_index = {f: n for n, f in enumerate(FAMILY_NAMES)}
    y = np.asarray([fam_index[FAMILY_OF.get(int(act), "noop")] for act in d["act"][idx[a]]])
    ep = d["ep"][idx[a]]
    te = (ep % 2) == 1
    out = probe_target(x, y, ep, device, min_each=1)
    if "error" in out:
        return out
    return dict(out, majority=float(np.bincount(y[te]).max() / max(1, te.sum())), families=list(FAMILY_NAMES))


def m09_m10_calibration(m, d, device, X, C, windows: int = 64, seed: int = 99) -> Dict:
    starts = X.windows(d["ep"], 32, set(np.unique(d["ep"]).tolist()))
    ev = starts[np.random.default_rng(seed).choice(len(starts), min(windows, len(starts)), replace=False)]
    c = C.calibration(m, d["obs"], d["act"], ev, 32, device, X)
    k = c["C5_drift_kl"]
    copy = []
    for h in range(1, 13):
        a = d["obs"][ev + 15].astype(np.float32) / 255.0
        b = d["obs"][ev + 15 + h].astype(np.float32) / 255.0
        copy.append(float(((a - b) ** 2).mean()))
    by = c["C2_sampled_mse_by_step"]
    return {"calibration": c, "copy_last_by_step": copy, "sampled_over_copy_by_step": [s / max(1e-9, q) for s, q in zip(by, copy)],
            "drift_above_floor_nats": float(k["12"] - k["1"]), "pixel_growth_12_over_1": float(by[-1] / max(1e-9, by[0]))}


def m11_sampling(m, g, d, device, K: int = 8, H: int = 8) -> Dict:
    """Does the sampling switch do what it says, under ONE fixed action sequence? 'default' in eval mode must read 0 and 'stochastic' above it (FIX-02)."""
    import torch
    was = m.training
    m.eval()
    res = {}
    with torch.no_grad():
        n = min(4, len(g["h"]))
        h = torch.as_tensor(g["h"][:n], device=device)
        z = torch.as_tensor(g["z"][:n], device=device)
        s0 = {"h": h.repeat_interleave(K, 0), "z": z.repeat_interleave(K, 0)}
        act = torch.as_tensor(np.eye(m.rssm.action_dim, dtype=np.float32)[np.random.default_rng(3).integers(VALID_ACTIONS, size=H)], device=device)
        for mode in ("default", "mode", "stochastic"):
            torch.manual_seed(11)
            st, spread = dict(s0), []
            with m.rssm.sampling(mode):
                for t in range(H):
                    st = m.rssm.imagine_step(st, act[t].expand(n * K, -1))
                    lat = torch.cat([st["h"], st["z"]], -1).view(n, K, -1)
                    spread.append(float(lat.std(1).mean()))
            res[mode] = {"spread_by_step": spread, "spread_mean": float(np.mean(spread))}
    m.train(was)
    return res


def m12_branching(g, seed: int = 0) -> Dict:
    """Prior entropy per action, by how familiar the state's embedding is (mean distance to its 8 nearest neighbours among other frames)."""
    i = g.get("id") or {}
    if not i or "embed" not in g:
        return {"error": g.get("id_error") or "no embedding"}
    pos = {int(ix): n for n, ix in enumerate(g["index"])}
    keep = [n for n, ix in enumerate(i["index"]) if int(ix) in pos]
    if len(keep) < 40:
        return {"error": "too few rows"}
    e = g["embed"]
    rng = np.random.default_rng(seed)
    bank = e[rng.choice(len(e), min(2000, len(e)), replace=False)]
    q = e[[pos[int(i["index"][n])] for n in keep]]
    dist = np.sqrt(((q[:, None] - bank[None]) ** 2).sum(-1))
    dist.sort(1)
    fam = dist[:, 1:9].mean(1)
    ent = i["entropy_by_action"][keep]
    edges = np.quantile(fam, [.25, .5, .75])
    band = np.digitize(fam, edges)
    return {"prior_entropy_by_familiarity_quartile": [float(ent[band == b].mean()) for b in range(4)],
            "entropy_spread_across_actions": float(ent.std(1).mean()), "quartile_0_is": "most familiar"}


def m01_acting(m, d, device, windows: int = 128, seed: int = 7, T: int = 32, skip: int = 8, batch: int = 8) -> Dict:
    """IMP-04 (RES-015 PF-01). Every other measure reads the posterior; the policy reads one prior step ahead of it. The label is the frame that step predicts, t + 1, because that is the state the
    next action starts in. `oracle` is the posterior of that frame, which the policy cannot have. A gap between `sample` and `h` or `probs` is the cost of the noise in the sampled part."""
    import torch
    from tools import rssm_size_experiment as X
    starts = X.windows(d["ep"], T, set(np.unique(d["ep"]).tolist()))
    rng = np.random.default_rng(seed)
    st_all = starts[rng.choice(len(starts), min(windows, len(starts)), replace=False)]
    S, C = m.rssm.stochastic_size, m.rssm.stochastic_classes
    feats: Dict[str, List[np.ndarray]] = {k: [] for k in ("posterior_now", "sample", "mode", "probs", "h", "oracle")}
    index, entropy, match = [], [], []
    was = m.training
    m.eval()
    with torch.no_grad():
        for i in range(0, len(st_all), batch):
            st = st_all[i:i + batch]
            o, a, _, _ = X.make_batch(d["obs"], d["act"], st, T, device)
            states, _ = m.observe_sequence(o, a, None)
            for t in range(skip, T - 1):
                prev = {"h": states["h"][:, t], "z": states["z"][:, t]}
                with m.rssm.sampling("stochastic"):
                    nx = m.rssm.imagine_step(prev, a[:, t])
                with m.rssm.sampling("mode"):
                    nm = m.rssm.imagine_step(prev, a[:, t])
                lp = torch.log_softmax(m.rssm.prior_net(nx["h"]).float().view(len(st), S, C), -1)
                cat = lambda h, z: torch.cat([h, z], -1).float().cpu().numpy()  # noqa: E731
                feats["posterior_now"].append(cat(prev["h"], prev["z"]))
                feats["sample"].append(cat(nx["h"], nx["z"]))
                feats["mode"].append(cat(nm["h"], nm["z"]))
                feats["probs"].append(cat(nx["h"], lp.exp().reshape(len(st), -1)))
                feats["h"].append(nx["h"].float().cpu().numpy())
                feats["oracle"].append(cat(states["h"][:, t + 1], states["z"][:, t + 1]))
                entropy.append((-(lp.exp() * lp).sum((-1, -2))).cpu().numpy())
                match.append((nx["z"].view(len(st), S, C).argmax(-1) == lp.argmax(-1)).float().mean(-1).cpu().numpy())
                index.append(np.asarray(st) + t + 1)
    m.train(was)
    idx = np.concatenate(index)
    lab = {k[4:]: d[k] for k in d.files if k.startswith("lab_")}
    ep = d["ep"][idx]
    depth = lab["depth"][idx]
    targets = {"enemy_visible": lab["enemy"][idx], "item_visible": lab["item"][idx], "health_low": lab["health"][idx] < 50, "ammo_low": lab["ammo"][idx] < 10}
    if np.isfinite(depth).any():
        targets["wall_near"] = np.nan_to_num(depth, nan=np.inf) < np.nanmedian(depth)
    out: Dict = {"frames": int(len(idx)), "prior_entropy_nats": float(np.concatenate(entropy).mean()), "capacity_nats": float(S * math.log(C)),
                 "sample_is_prior_argmax": float(np.concatenate(match).mean()), "balanced_accuracy": {}}
    for name, parts in feats.items():
        x = np.concatenate(parts)
        out["balanced_accuracy"][name] = {t: probe_target(x, np.asarray(y).astype(np.int64), ep, device).get("balanced_accuracy") for t, y in targets.items()}
    return out


def battery(m, d, device, windows: int = 128, quick: bool = False, seed: int = 7) -> Dict:
    from tools import rssm_size_experiment as X, wm_calibration as C
    T = 32
    starts = X.windows(d["ep"], T, set(np.unique(d["ep"]).tolist()))
    rng = np.random.default_rng(seed)
    st = starts[rng.choice(len(starts), min(windows, len(starts)), replace=False)]
    g = gather(m, d, st, T, device, X)
    measures: Dict[str, Callable[[], Dict]] = {"M01_probes": lambda: m01_probes(g, d, device), "M02_rate": lambda: m02_rate(g, m), "M03_events": lambda: m03_events(g, d),
                                               "M04_gap": lambda: m04_gap(g, d), "M05_action": lambda: m05_action(g), "M06_inverse": lambda: m06_inverse(g, d, device)}
    if not quick:
        measures.update({"M09_M10": lambda: m09_m10_calibration(m, d, device, X, C), "M11_sampling": lambda: m11_sampling(m, g, d, device), "M12_branching": lambda: m12_branching(g)})
    out: Dict[str, Dict] = {"frames_read": int(len(g["kl"])), "windows": int(len(st))}
    for name, fn in measures.items():
        try:
            out[name] = fn()
        except Exception as e:
            out[name] = {"error": f"{type(e).__name__}: {e}"}
    return out


# ---------------------------------------------------------------------- pilot
SUMMARY_KEYS = {"z_info": lambda r: r["M02_rate"]["z_info"], "capacity_share": lambda r: r["M02_rate"]["capacity_share"],
                "dispersion": lambda r: r["M09_M10"]["calibration"]["C4_dispersion"], "sampled_error": lambda r: r["M09_M10"]["calibration"]["C2_sampled_mse"],
                "kill_auroc": lambda r: r["M03_events"]["kill"]["auroc"], "pickup_auroc": lambda r: r["M03_events"]["pickup"]["auroc"],
                "damage_auroc": lambda r: r["M03_events"]["damage"]["auroc"], "action_top1": lambda r: r["M05_action"]["top1"],
                "enemy_probe": lambda r: r["M01_probes"]["latent"]["enemy_visible"]["balanced_accuracy"], "item_probe": lambda r: r["M01_probes"]["latent"]["item_visible"]["balanced_accuracy"],
                "wall_probe": lambda r: r["M01_probes"]["latent"]["wall_near"]["balanced_accuracy"], "place_probe": lambda r: r["M01_probes"]["latent"]["place"]["balanced_accuracy"],
                "health_probe": lambda r: r["M01_probes"]["latent"]["health_low"]["balanced_accuracy"]}


def train_arm(arm: str, seed: int, steps: int, data_path: str, out: Path, device_name: str) -> Dict:
    """One arm, one seed: fresh tiny model, the same minibatch stream per seed in every arm, a kept checkpoint, then the battery. Resumes by skipping a finished file."""
    import torch
    from tools import rssm_size_experiment as X, wm_pilot as W
    result_path = out / f"{arm}_s{seed}.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    device = torch.device(device_name)
    d = np.load(data_path)
    obs, act, ep = d["obs"], d["act"], d["ep"]
    eps = np.unique(ep)
    held = set(eps[::5].tolist())
    tr = set(eps.tolist()) - held
    overlay = dict(W.ARMS[arm])
    m, B, T = X.build("tiny", obs.shape[-1], device, core="rssm", wm=overlay, seed=seed)
    starts = X.windows(ep, T, tr)
    rng = np.random.default_rng(1234 + seed)
    curve, t_train = [], 0.0
    for s in range(1, steps + 1):
        o, a, r, c = X.make_batch(obs, act, starts[rng.integers(len(starts), size=B)], T, device)
        t0 = time.time()
        met = m.train_step(o, a, r, c)
        t_train += time.time() - t0
        bad = [k for k, v in met.items() if not math.isfinite(float(v))]
        if bad:
            res = {"arm": arm, "seed": seed, "diverged_at": s, "bad": bad}
            write_json(result_path, res)
            return res
        if s % max(1, steps // 12) == 0 or s == steps:
            curve.append({"step": s, **{k: float(v) for k, v in met.items() if k in ("reconstruction", "kl", "horizon", "inverse", "flow", "flow_mask", "rate_raw_kl", "rate_rep_scale", "lt_rank")}})
            print(f"{arm} s{seed} step {s} " + " ".join(f"{k}={v:.4f}" for k, v in curve[-1].items() if k != "step"), flush=True)
    ckpt = out / f"{arm}_s{seed}.pt"
    torch.save({"model": m.state_dict(), "architecture": m.init_kwargs, "arm": arm, "seed": seed, "steps": steps}, str(ckpt))
    res = {"arm": arm, "seed": seed, "steps": steps, "overlay": overlay, "curve": curve, "s_per_step": t_train / steps, "checkpoint": str(ckpt), "params": sum(p.numel() for p in m.parameters()),
           "battery": battery(m, d, device)}
    if device.type == "cuda":
        res["peak_vram_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
        torch.cuda.reset_peak_memory_stats()
    write_json(result_path, res)
    del m
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def summarise(results: List[Dict]) -> Dict:
    """Per-arm, per-seed ratios to that seed's `base`. A report: nothing here decides or promotes (ADR-010; the reading rule is ASS-027 section 5)."""
    def read(r, fn):
        try:
            v = fn(r["battery"])
            return float(v) if v is not None and math.isfinite(float(v)) else None
        except (KeyError, TypeError, ValueError):
            return None
    base = {r["seed"]: r for r in results if r["arm"] == "base" and "battery" in r}
    arms: Dict[str, Dict] = {}
    for r in results:
        a = arms.setdefault(r["arm"], {"values": {k: [] for k in SUMMARY_KEYS}, "ratio_to_base": {k: [] for k in SUMMARY_KEYS}, "seeds": [], "diverged": []})
        if "diverged_at" in r:
            a["diverged"].append(r["seed"])
            continue
        a["seeds"].append(r["seed"])
        b = base.get(r["seed"])
        for k, fn in SUMMARY_KEYS.items():
            v = read(r, fn)
            a["values"][k].append(v)
            bv = read(b, fn) if b else None
            a["ratio_to_base"][k].append(None if v is None or not bv else v / bv)
    for a in arms.values():
        a["mean"] = {k: (float(np.mean([x for x in v if x is not None])) if any(x is not None for x in v) else None) for k, v in a["values"].items()}
    return {"arms": arms, "evidence_class": "development evidence on fixed data; no behavioural claim (ASS-027, ADR-010)", "automatic_promotion": False}


def load_checkpoint(path, device):
    import torch
    from developmental_ai.world_model.rssm import WorldModel
    c = torch.load(str(path), map_location=device, weights_only=False)
    kw = c.get("architecture")
    if not kw:
        raise ValueError("checkpoint has no architecture")
    m = WorldModel(**{k: v for k, v in kw.items() if k not in ("self", "__class__")}).to(device)
    m.load_state_dict(c["model"], strict=False)
    return m


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--out", required=True)
    c.add_argument("--frames", type=int, default=18000)
    p = sub.add_parser("pilot")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--arms", required=True)
    p.add_argument("--seeds", default="1,2,3")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--device", default="cuda")
    b = sub.add_parser("battery")
    b.add_argument("--data", required=True)
    b.add_argument("--checkpoint", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--device", default="cuda")
    ai = sub.add_parser("acting")
    ai.add_argument("--data", required=True)
    ai.add_argument("--checkpoint", required=True, action="append")
    ai.add_argument("--out", required=True)
    ai.add_argument("--device", default="cuda")
    s = sub.add_parser("scan")
    s.add_argument("--data", required=True)
    s.add_argument("--root", required=True, action="append")
    s.add_argument("--out", required=True)
    s.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    snap = verify_snapshot()
    if a.cmd == "collect":
        collect(a.out, a.frames)
    elif a.cmd == "pilot":
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        results = []
        arms = a.arms.split(",")
        for seed in [int(x) for x in a.seeds.split(",")]:
            # one arm order per seed, so `base` is not always first on the card
            for arm in sorted(arms, key=lambda n: hashlib.sha256(f"{n}:{seed}".encode()).hexdigest()):
                results.append(train_arm(arm, seed, a.steps, a.data, out, a.device))
                write_json(out / "summary.json", dict(summarise(results), snapshot=snap, steps=a.steps))
    elif a.cmd == "acting":
        import torch
        device = torch.device(a.device)
        d = np.load(a.data)
        write_json(a.out, {"snapshot": snap, **{p: m01_acting(load_checkpoint(p, device), d, device) for p in a.checkpoint}})
    elif a.cmd == "battery":
        import torch
        device = torch.device(a.device)
        write_json(a.out, battery(load_checkpoint(a.checkpoint, device), np.load(a.data), device))
    else:
        import torch
        device = torch.device(a.device)
        d = np.load(a.data)
        out = Path(a.out)
        report = {}
        for root in a.root:
            for path in sorted(Path(root).rglob("*.pt")):
                name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(path.relative_to(Path(root).parent)))
                target = out / (name + ".json")
                if not target.exists():
                    try:
                        write_json(target, battery(load_checkpoint(path, device), d, device, windows=64, quick=True))
                    except Exception as e:
                        write_json(target, {"error": f"{type(e).__name__}: {e}"})
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                report[name] = json.loads(target.read_text())
        write_json(out / "scan.json", report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
