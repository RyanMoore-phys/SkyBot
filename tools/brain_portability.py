"""Brain portability across environments (ASS-029, owner 2026-11-04): one saved brain, carried unchanged across games.

Each command builds the REAL trainer (`DevelopmentalAI`) from the REAL composed universal config
(`tools/compose_run_config.compose` over `configs/games/gym/`), so what is tested is what a launch would run.
Every leg is a new trainer that resumes the brain from disk, exactly as a relaunch onto another game does.

    shapes  --out DIR                         P1 (one learning process) and P2 (one brain shape, tiny and small)
    shift   --a G --b G --seed S --out DIR    P3: train in A, save; resume in B; bit-exact before any step; re-save identical;
                                              a perturbed tensor is caught (the falsifier); then B keeps learning
    tour    --order g1,g2,.. --seed S --out DIR [--grow-at K]
                                              P4 (continuity, forgetting on return) and P5 (grow tiny -> small before leg K)
    transfer --held G --seed S --out DIR      P6: a brain that toured the other games against a fresh brain on G

Every command writes DIR/result.json and exits 0 on PASS, 1 on FAIL.
Run: PYTHONPATH=. python tools/brain_portability.py shift --a cartpole --b taxi --seed 1 --out /tmp/x
"""
from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import json
import logging
import math
import os
import shutil
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

GAMES = ["cartpole", "acrobot", "mountaincar", "frozenlake", "cliffwalking", "taxi"]
GAMES_DIR = os.path.join(ROOT, "configs", "games", "gym")
IMAGE = int(os.environ.get("PORT_IMAGE", 64))
SEG = int(os.environ.get("PORT_SEG", 256))          # decisions per segment
SEGS = int(os.environ.get("PORT_SEGS", 6))          # segments per leg
STREAMS = int(os.environ.get("PORT_STREAMS", 2))
DEVICE = os.environ.get("PORT_DEVICE", "cpu")
PORTABLE = os.environ.get("PORT_PORTABLE", "0") == "1"
TRAIN_ITERS = int(os.environ.get("PORT_TRAIN_ITERS", 0))
# ASS-030 (2026-11-04): a RAM ring small enough to overflow within a tour, as `main`'s does within the hour (0 = the default
# 20,000 per stream, which never fills in a tour), and a lifelong-memory overlay (JSON for world_model.lifelong_memory; its
# `dir` is put under the brain's root so it travels with the brain from leg to leg).
RING = int(os.environ.get("PORT_RING", 0))
LM = json.loads(os.environ.get("PORT_LM", "") or "null")
# keys that name the game interface; everything else in the composed config is the learning process
GAME_KEYS = {("parallel_envs", "streams"), ("universal", "games"), ("environment", "name"), ("environment", "env_name")}
# metadata a relaunch is MEANT to rewrite (clocks, counters, run ids); never a learned tensor
META = (".json", ".log", ".txt", "loop_meta", "autoscale")
BACKUP = "pre_resize"          # grow_brain's backups of the old size, kept beside the checkpoint


def compose(game):
    import compose_run_config as C
    return C.compose([game], os.path.join(ROOT, "configs/minecraft_skybot.yaml"), os.path.join(ROOT, "configs/universal.yaml"), GAMES_DIR)


def runnable(game, log_dir, size="tiny", seed=0):
    """The composed config, made runnable here: sizes from the ladder, small images, short segments, our own directories,
    nothing that needs a side service (VLM, LLM, video). The learning blocks are the composed ones, otherwise untouched."""
    from developmental_ai.infra.autoscaler import SIZE_LADDER
    cfg = compose(game)
    det, st, cl, enc = dict(SIZE_LADDER)[size]
    try:
        with open(os.path.join(log_dir, "scale.json")) as f:
            d = json.load(f)["dims"]
        det, st, cl, enc = int(d["det"]), int(d["stoch"]), int(d["classes"]), int(d.get("encoder") or enc)
    except (OSError, KeyError, ValueError):
        pass
    wm = cfg.setdefault("world_model", {})
    wm.update(deterministic_size=det, stochastic_size=st, stochastic_classes=cl, encoder_hidden=enc, decoder_hidden=enc,
              buffer_persist=True, buffer_persist_max_gb=0.5)
    wm["buffer_growth"] = {"enabled": False}
    wm["buffer_capacity"] = min(int(wm.get("buffer_capacity", 20000) or 20000), 20000)
    if TRAIN_ITERS:   # test sizing, identical in every arm: the live 384 world-model steps per 250 decisions are sized for a GPU
        wm["train_iters"] = TRAIN_ITERS
    if RING:
        wm["buffer_capacity"] = RING * STREAMS
    if LM:
        wm["lifelong_memory"] = dict(LM, enabled=True, dir=os.path.join(log_dir, "lifelong_memory"))
    cfg["seed"] = int(seed)
    cfg.setdefault("environment", {})["image_size"] = IMAGE
    cfg["universal"]["image_size"] = IMAGE
    cfg["universal"]["scale_file"] = os.path.join(log_dir, "scale.json")
    pe = cfg["parallel_envs"]
    while len(pe["streams"]) < STREAMS:
        pe["streams"].append(copy.deepcopy(pe["streams"][-1]))
    pe["streams"] = pe["streams"][:STREAMS]
    pe["num_envs"] = STREAMS
    lf = cfg.setdefault("lifelong", {})
    lf.update(enabled=True, forever=False, segment_len=SEG, stop_file=os.path.join(log_dir, "STOP"))
    cfg.setdefault("policy", {})["n_steps"] = SEG
    lp = cfg.setdefault("loop", {})
    lp.update(log_dir=os.path.join(log_dir, "logs"), verbose=0, checkpoint_wall_minutes=0)
    if PORTABLE:      # the arm under test: loop.portable_brain and the two gated components (ASS-029)
        lp["portable_brain"] = True
        lp["resume_components"] = list(lp.get("resume_components") or []) + ["curiosity_full", "dream_actor_full"]
    cfg.setdefault("skill_bank", {})["storage_dir"] = os.path.join(log_dir, "skill_bank")
    for k in ("llm", "vlm", "video", "vision_scaffold", "symbolizer", "viewer"):
        if isinstance(cfg.get(k), dict):
            cfg[k]["enabled"] = False
    cfg["device"] = DEVICE
    for blk in ("world_model", "policy", "curiosity"):
        if isinstance(cfg.get(blk), dict) and "device" in cfg[blk]:
            cfg[blk]["device"] = DEVICE
    return _redirect_paths(cfg, log_dir)


def _redirect_paths(cfg, log_dir):
    """Every relative brain_universal/ or runlogs/ path goes under log_dir, so parallel runs never share a file."""
    def walk(o):
        if isinstance(o, dict):
            return {k: walk(v) for k, v in o.items()}
        if isinstance(o, list):
            return [walk(v) for v in o]
        if isinstance(o, str) and o.lstrip("./").startswith(("brain_universal", "runlogs/")):
            return os.path.join(log_dir, "paths", o.lstrip("./"))
        return o
    return walk(cfg)


def build(cfg):
    import developmental_ai.core.developmental_loop as dl
    return dl.DevelopmentalAI(config=cfg)


def ckpt_dir(ai):
    return os.path.join(ai.config["loop"]["log_dir"], "checkpoints")


# ---------------------------------------------------------------- fingerprints
def _tensors(obj, prefix, out):
    import torch
    if isinstance(obj, torch.Tensor):
        t = obj.detach().cpu().contiguous()
        if t.dtype == torch.bfloat16:
            t = t.float()
        out[prefix] = (tuple(t.shape), str(obj.dtype), hashlib.sha256(t.numpy().tobytes()).hexdigest()[:20])
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _tensors(v, f"{prefix}.{k}", out)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _tensors(v, f"{prefix}[{i}]", out)
    elif isinstance(obj, np.ndarray):
        out[prefix] = (tuple(obj.shape), str(obj.dtype), hashlib.sha256(np.ascontiguousarray(obj).tobytes()).hexdigest()[:20])
    elif isinstance(obj, (int, float, str, bool)) or obj is None:
        out[prefix] = ("scalar", type(obj).__name__, repr(obj)[:60])
    elif isinstance(obj, (set, frozenset)):
        out[prefix] = ("set", str(len(obj)), hashlib.sha256(repr(sorted(map(repr, obj))).encode()).hexdigest()[:20])
    elif hasattr(obj, "__dict__"):
        _tensors(vars(obj), f"{prefix}<{type(obj).__name__}>", out)
    else:
        out[prefix] = ("object", type(obj).__name__, hashlib.sha256(repr(obj).encode()).hexdigest()[:20])


def fingerprint(d):
    """{file: {path-in-file: (shape, dtype, hash)}} for every file of a checkpoint; non-tensor files hashed whole."""
    import torch
    fp = {}
    for p in sorted(glob.glob(os.path.join(d, "**", "*"), recursive=True)):
        if os.path.isdir(p) or p.endswith(".tmp"):
            continue
        rel = os.path.relpath(p, d)
        out = {}
        try:
            if p.endswith(".pt"):
                _tensors(torch.load(p, map_location="cpu", weights_only=False), "", out)
            elif p.endswith(".npy"):
                _tensors(np.load(p, allow_pickle=False), "", out)
            elif p.endswith(".npz"):
                z = np.load(p, allow_pickle=False)
                for k in z.files:
                    _tensors(z[k], k, out)
            elif p.endswith(".pkl"):          # by content: pickled bytes can differ in order for equal state
                import pickle
                with open(p, "rb") as f:
                    _tensors(pickle.load(f), "", out)
            else:
                out[""] = ("file", "bytes", hashlib.sha256(open(p, "rb").read()).hexdigest()[:20])
        except Exception as e:
            out[""] = ("unreadable", type(e).__name__, str(e)[:60])
        fp[rel] = out
    return fp


def _is_meta(f):
    return BACKUP in f or any(f.endswith(i) or os.path.basename(f).startswith(i) for i in META)


def signature(fp):
    return {f: {k: v[:2] for k, v in d.items()} for f, d in fp.items() if not _is_meta(f)}


# PER-PROCESS CLOCKS, reset on purpose at every load: ProbeSetProgress.load_state_dict restores the evidence and restarts its
# step clock (the 2026-10-05 latch fix, CLAUDE.md 4.1), like total_timesteps. Excused by name and reported, never counted as loss.
PROCESS_CLOCKS = {("progress_probes.pkl", ".state." + k) for k in (
    "_step", "_last_eval_step", "_last_success_step", "_last_version", "last_event", "last_error", "_rate", "last_progress")}
EXCUSED = []


def compare(a, b):
    """Differences between two fingerprints over the learned (non-metadata) files."""
    diffs = []
    for f in sorted(set(a) | set(b)):
        if _is_meta(f):
            continue
        if f not in a or f not in b:
            diffs.append(("file", f, f in a, f in b))
            continue
        for k in sorted(set(a[f]) | set(b[f])):
            if a[f].get(k) != b[f].get(k):
                if (f, k) in PROCESS_CLOCKS or (f == "progress_probes.pkl" and k.startswith(".state.last_event")):
                    EXCUSED.append(f"{f}{k}")
                    continue
                diffs.append(("entry", f, k, a[f].get(k), b[f].get(k)))
    return diffs


def learned_entries(fp):
    return sum(len(v) for f, v in fp.items() if not _is_meta(f))


# ---------------------------------------------------------------- held-out frames and the world model's error on them
def heldout(game, n=24, T=16, seed=12345):
    """Fixed sequences of the game, played by uniform random buttons with their own seed; never written to any replay."""
    from developmental_ai.environments.wrappers import make_env
    cfg = compose(game)
    s = cfg["parallel_envs"]["streams"][0]
    env, _ = make_env(env_name=s["env_name"], curriculum=False, image_size=IMAGE, universal=dict(cfg["universal"], enabled=True, image_size=IMAGE),
                      game_cfg=s["game_cfg"], stream_index=0, seed=seed)
    rng = np.random.default_rng(seed)
    native = len(s["game_cfg"]["controller"]) - 1
    obs, act = np.zeros((n, T, 3 * IMAGE * IMAGE), np.float32), np.zeros((n, T, 48), np.float32)
    o, _ = env.reset(seed=seed)
    for i in range(n):
        for t in range(T):
            a = int(rng.integers(0, native + 1))
            obs[i, t] = np.asarray(o, np.float32)
            act[i, t, a] = 1.0
            o, _, te, tr, _ = env.step(a)
            if te or tr:
                o, _ = env.reset()
    env.close()
    return obs, act


def wm_error(ai, batch):
    """The world model's reconstruction loss on held-out sequences (no gradient; no body or sensor input, as the held-out
    frames carry none, the same for every arm)."""
    import torch
    wm = ai.world_model
    obs, act = batch
    dev = next(wm.parameters()).device
    o = torch.as_tensor(obs, device=dev)
    a = torch.as_tensor(act[..., : ai.action_dim], device=dev)
    n, T = o.shape[:2]
    was = wm.training
    wm.eval()
    try:
        with torch.no_grad():
            out = wm.compute_loss(o, a, torch.zeros(n, T, device=dev), torch.ones(n, T, device=dev))
    finally:
        wm.train(was)
    d = out[0] if isinstance(out, tuple) else out
    return float(d["reconstruction"])


def wm_dyn_error(ai, batch):
    """The dynamics' error on held-out sequences (ASS-030): unclamped KL(posterior || prior), nats per step summed over the
    categoricals. The latent archive rehearses the dynamics only, so reconstruction cannot show its effect and this can."""
    import torch
    import torch.nn.functional as F
    wm = ai.world_model
    obs, act = batch
    dev = next(wm.parameters()).device
    o = torch.as_tensor(obs, device=dev)
    a_ = torch.as_tensor(act[..., : ai.action_dim], device=dev)
    S, K = wm.rssm.stochastic_size, wm.rssm.stochastic_classes
    was = wm.training
    wm.eval()
    try:
        with torch.no_grad():
            _, info = wm.observe_sequence(o, a_)
    finally:
        wm.train(was)
    q = info["posterior_logits"].reshape(*o.shape[:2], S, K).float()
    p = info["prior_logits"].reshape(*o.shape[:2], S, K).float()
    kl = (F.softmax(q, -1) * (F.log_softmax(q, -1) - F.log_softmax(p, -1))).sum(-1).sum(-1)
    return float(kl[:, 1:].mean())


def finite_brain(ai):
    import torch
    for mod in (ai.world_model, getattr(ai.policy, "actor", None), getattr(ai.policy, "critic", None)):
        if mod is None:
            continue
        for p in mod.parameters():
            if not torch.isfinite(p).all():
                return False
    return True


def leg(game, root, size, seed, segs, batch=None, matrix=None):
    """One leg: a new trainer for `game` resumes whatever brain is in root/logs/checkpoints, plays `segs` segments, saves.
    `matrix` ({game: held-out batch}): the world model's error on every game after the leg (the forgetting matrix, ASS-030)."""
    t0 = time.time()
    ai = build(runnable(game, root, size=size, seed=seed))
    curve = [wm_error(ai, batch)] if batch is not None else []
    dyn0 = wm_dyn_error(ai, batch) if (batch is not None and matrix) else None
    # the REAL loop: run() drives segments, the (async) world-model trainer, PPO and the end-of-run checkpoint
    ai.run(total_timesteps=segs * SEG * STREAMS, verbose=0, log_interval=10 ** 9)
    if batch is not None:
        curve.append(wm_error(ai, batch))
    ok = finite_brain(ai)
    ai._save_checkpoint()
    info = {"game": game, "size": size, "segs": segs, "curve": curve, "finite": ok, "seconds": round(time.time() - t0, 1),
            "steps": int(getattr(ai, "total_timesteps", 0)), "lifetime": int(getattr(ai, "lifetime_timesteps", 0)),
            "wm_frames_trained": int(getattr(ai, "_wm_frames_trained", -1)), "_dyn0": dyn0}
    if matrix:
        info["matrix"] = {g: wm_error(ai, b) for g, b in matrix.items()}
        info["matrix_dyn"] = {g: wm_dyn_error(ai, b) for g, b in matrix.items()}
        if batch is not None:
            info["curve_dyn"] = [info.pop("_dyn0", None), info["matrix_dyn"][game]]
    info.pop("_dyn0", None)
    if getattr(ai, "_lifelong_memory", None) is not None:
        info["lifelong_memory"] = ai._lifelong_memory.stats()
    _close(ai)
    return info


def _close(ai):
    try:
        ai.close()
    except Exception as e:
        logging.warning("close: %s", e)


def _expected_optim(ai, stored, dims):
    """G-1 (ASS-029 Result 3): after a growth with expand_optim the stored policy moments are at the OLD width by design and
    are widened at resume (world_model/growth_optim.py). The expected resumed state is that widening of the stored state."""
    from developmental_ai.world_model.growth import Dims
    from developmental_ai.world_model.growth_optim import expand_adam_state
    params = [p for g in ai.policy.optimizer.param_groups for p in g["params"]]
    exp, _ = expand_adam_state(stored, params, Dims(**dims[0]), Dims(**dims[1]))
    return exp


def resave_check(game, root, size, seed, out_dir, grown=None):
    """Resume the brain in `game` and save it again before any step; a refused or re-initialised component shows as a change.
    `grown` = (old dims, new dims) right after a growth with expand_optim: the policy moments are then compared with their
    expected widening instead of their stored (old-width) form, and an entry is excused only if it equals that widening."""
    import torch
    ck = os.path.join(root, "logs", "checkpoints")
    saved = fingerprint(ck)
    stored_optim = None
    if grown and os.path.isfile(os.path.join(ck, "policy_optim.pt")):
        stored_optim = torch.load(os.path.join(ck, "policy_optim.pt"), map_location="cpu", weights_only=False)
    shutil.rmtree(out_dir, ignore_errors=True)
    shutil.copytree(ck, out_dir)              # the reference, set aside (the trainer's config is tracked; its log_dir cannot be redirected)
    ai = build(runnable(game, root, size=size, seed=seed))
    expected = _expected_optim(ai, stored_optim, grown) if stored_optim is not None else None
    ai._save_checkpoint()                     # in place, before any step
    _close(ai)
    resaved = fingerprint(ck)
    d = compare(saved, resaved)
    widened = []
    if expected is not None:
        got = torch.load(os.path.join(ck, "policy_optim.pt"), map_location="cpu", weights_only=False)
        keep = []
        for x in d:
            if x[0] == "entry" and x[1] == "policy_optim.pt" and x[2].startswith(".state."):
                _, _, i, key = x[2].split(".", 3)
                e, g_ = expected["state"].get(int(i), {}).get(key), got["state"].get(int(i), {}).get(key)
                if e is not None and g_ is not None and torch.equal(e.cpu(), g_.cpu()):
                    widened.append(x[2])
                    continue
            keep.append(x)
        d = keep
    files = sorted(f for f in saved if not _is_meta(f))
    shutil.rmtree(out_dir, ignore_errors=True)
    return {"entries": learned_entries(saved), "files": files, "n_differing": len(d), "excused_clocks": sorted(set(EXCUSED)), "by_file_all": _by_file([list(map(str, x)) for x in d]),
            "widened_by_design": widened, "differing": [list(map(str, x)) for x in d[:40]], "pass": not d and learned_entries(saved) > 0}, saved


# ---------------------------------------------------------------- commands
def _flat(d, pre=()):
    r = {}
    for k, v in d.items():
        if isinstance(v, dict) and v:
            r.update(_flat(v, pre + (k,)))
        else:
            r[pre + (k,)] = v
    return r


def cmd_shapes(a):
    out = {"P1": {}, "P2": {}}
    flats = {g: _flat(compose(g)) for g in GAMES}
    bad = []
    for i, g in enumerate(GAMES):
        for h in GAMES[i + 1:]:
            for k in set(flats[g]) | set(flats[h]):
                if flats[g].get(k) != flats[h].get(k) and not any(k[: len(x)] == x for x in GAME_KEYS):
                    bad.append((g, h, ".".join(map(str, k))))
    out["P1"] = {"pairs": 15, "keys_compared": len(flats[GAMES[0]]), "differing": bad[:50], "n_differing": len(bad), "pass": not bad}
    for size in ("tiny", "small"):
        sigs = {}
        for g in GAMES:
            root = os.path.join(a.out, f"{size}_{g}")
            ai = build(runnable(g, root, size=size, seed=0))
            ai._save_checkpoint()
            sigs[g] = signature(fingerprint(ckpt_dir(ai)))
            _close(ai)
            shutil.rmtree(root, ignore_errors=True)
        ref = sigs[GAMES[0]]
        diff = {}
        for g in GAMES[1:]:
            d = [("file", f) for f in set(ref) ^ set(sigs[g])]
            d += [("entry", f, k, ref[f].get(k), sigs[g][f].get(k)) for f in set(ref) & set(sigs[g]) for k in set(ref[f]) | set(sigs[g][f])
                  if ref[f].get(k) != sigs[g][f].get(k)]
            if d:
                diff[g] = [list(map(str, x)) for x in d[:20]]
        out["P2"][size] = {"entries": sum(len(v) for v in ref.values()), "files": sorted(ref), "differing": diff, "pass": not diff}
    out["pass"] = out["P1"]["pass"] and all(v["pass"] for v in out["P2"].values())
    return out


def cmd_shift(a):
    import torch
    root = os.path.join(a.out, "brain")
    res = {"a": a.a, "b": a.b, "seed": a.seed}
    res["leg_a"] = leg(a.a, root, "tiny", a.seed, SEGS)
    # falsifier first, on a copy: one weight of the saved world model moved by 1e-6 must be caught, and only it
    ck = os.path.join(root, "logs", "checkpoints")
    fake = os.path.join(a.out, "perturbed")
    shutil.rmtree(fake, ignore_errors=True)
    shutil.copytree(ck, fake)
    ref = fingerprint(fake)
    sd = torch.load(os.path.join(fake, "world_model.pt"), map_location="cpu", weights_only=False)
    key = next(k for k, v in sd.items() if isinstance(v, torch.Tensor) and v.is_floating_point() and v.numel() > 1 and k.endswith("weight"))
    sd[key] = sd[key].clone()
    sd[key].view(-1)[0] += 1e-6
    torch.save(sd, os.path.join(fake, "world_model.pt"))
    caught = compare(ref, fingerprint(fake))
    res["P3_falsifier"] = {"perturbed": f"world_model.pt.{key}[0] += 1e-6", "caught": len(caught), "pass": len(caught) == 1}
    shutil.rmtree(fake, ignore_errors=True)
    res["P3_bit_exact"], saved = resave_check(a.b, root, "tiny", a.seed + 1000, os.path.join(a.out, "resaved"))
    res["resume_log"] = _resume_lines(a.out)
    # then B keeps learning on the same brain
    res["leg_b"] = leg(a.b, root, "tiny", a.seed + 1000, max(1, SEGS // 2))
    res["pass"] = res["P3_bit_exact"]["pass"] and res["P3_falsifier"]["pass"] and res["leg_a"]["finite"] and res["leg_b"]["finite"]
    if not a.keep:
        shutil.rmtree(root, ignore_errors=True)
    return res


def _by_file(differing):
    out = {}
    for x in differing:
        out[x[1]] = out.get(x[1], 0) + 1
    return out


def _resume_lines(out_dir):
    try:
        return [l.strip()[:300] for l in open(os.path.join(out_dir, "run.log")) if "resume" in l.lower()][-30:]
    except OSError:
        return []


def _learning(curve):
    return len(curve) >= 2 and all(map(math.isfinite, curve)) and curve[-1] < curve[0]


def cmd_tour(a):
    order = a.order.split(",")
    root = os.path.join(a.out, "brain")
    batches = {g: heldout(g) for g in set(order)}
    legs, size, left_at = [], "tiny", None
    for i, g in enumerate(order):
        if a.grow_at is not None and i == a.grow_at:
            import grow_brain
            # the portable arm also grows the optimiser's moments (grow_brain's own option); the default arm uses the tool's default
            rep = grow_brain.resize(os.path.join(root, "logs", "checkpoints"), "small", os.path.join(root, "scale.json"), expand_optim=PORTABLE)
            size = "small"
            gr = {k: rep.get(k) for k in ("from", "to", "result", "verify_max_abs")}
            dims = (rep["old"], rep["new"]) if PORTABLE and "kept; expanded" in str(rep.get("optim", "")) else None
            gr["resume_in_next_game"], _ = resave_check(g, root, size, a.seed + i, os.path.join(a.out, "resaved_grown"), grown=dims)
            legs.append({"grow": gr})
        info = leg(g, root, size, a.seed + i, SEGS, batch=batches[g], matrix=batches if a.matrix else None)
        info["learning"] = _learning(info["curve"])
        legs.append(info)
        if i == 0:
            left_at = info["curve"][-1]
    g0 = order[0]
    ai = build(runnable(g0, root, size=size, seed=a.seed + 99))
    back = wm_error(ai, batches[g0])
    final = {g: wm_error(ai, b) for g, b in batches.items()} if a.matrix else None
    final_dyn = {g: wm_dyn_error(ai, b) for g, b in batches.items()} if a.matrix else None
    _close(ai)
    played = [x for x in legs if "game" in x]
    res = {"order": order, "seed": a.seed, "legs": legs,
           "return": {"game": g0, "left_at": left_at, "on_return": back, "forgetting_ratio": back / left_at if left_at else None}}
    if a.matrix:
        res["forgetting"] = forgetting_summary(played, final)
        res["forgetting_dyn"] = forgetting_summary(played, final_dyn, key="curve_dyn")
        res["lm"] = LM
        res["ring"] = RING
    res["P4"] = {"all_finite": all(x["finite"] for x in played), "learning_legs": sum(x["learning"] for x in played), "legs": len(played)}
    res["P4"]["pass"] = res["P4"]["all_finite"] and res["P4"]["learning_legs"] == len(played)
    grows = [x["grow"] for x in legs if "grow" in x]
    if grows:
        gr = grows[0]
        mx = max((gr.get("verify_max_abs") or {"none": float("inf")}).values())
        res["P5"] = {"max_abs": mx, "grown": gr.get("result"), "resume_in_next_game": gr["resume_in_next_game"]["pass"],
                     "pass": mx < 1e-4 and gr["resume_in_next_game"]["pass"] and all(x["finite"] for x in played)}
    res["pass"] = res["P4"]["pass"] and res.get("P5", {"pass": True})["pass"]
    if not a.keep:
        shutil.rmtree(root, ignore_errors=True)
    return res


def forgetting_summary(played, final, key="curve"):
    """Per game (ASS-030): its error before its own leg (`start`), right after it (`learned`), at the end of the tour
    (`end`), the retention (start - end) / (start - learned) (1 = nothing forgotten, 0 = back to where it started) and the
    end / learned ratio. Only games whose leg improved them enter the mean retention."""
    out, rets = {}, []
    for x in played:
        g = x["game"]
        cv = x.get(key) or []
        if g in out or len(cv) < 2 or cv[0] is None:
            continue
        start, learned = cv
        end = final.get(g, float("nan"))
        gain = start - learned
        r = (start - end) / gain if gain > 0 else float("nan")
        out[g] = {"start": start, "learned": learned, "end": end, "retention": r, "end_over_learned": end / learned if learned else None}
        if gain > 0 and math.isfinite(r) and g != played[-1]["game"]:
            rets.append(r)
    return {"per_game": out, "mean_retention": float(np.mean(rets)) if rets else None, "games_scored": len(rets)}


def cmd_transfer(a):
    others = [g for g in GAMES if g != a.held]
    batch = heldout(a.held)
    tour_root = os.path.join(a.out, "toured")
    for i, g in enumerate(others):
        leg(g, tour_root, "tiny", a.seed + i, SEGS)
    res = {"held": a.held, "seed": a.seed}
    for arm, root in (("toured", tour_root), ("fresh", os.path.join(a.out, "fresh"))):
        info = leg(a.held, root, "tiny", a.seed + 500, SEGS, batch=batch)
        info["auc"] = float(np.mean(info["curve"]))
        res[arm] = info
        if not a.keep:
            shutil.rmtree(root, ignore_errors=True)
    res["P6"] = {"auc_toured": res["toured"]["auc"], "auc_fresh": res["fresh"]["auc"], "first_toured": res["toured"]["curve"][0],
                 "first_fresh": res["fresh"]["curve"][0], "toured_better": res["toured"]["auc"] < res["fresh"]["auc"]}
    res["pass"] = res["toured"]["finite"] and res["fresh"]["finite"]
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("shapes", "shift", "tour", "transfer"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--a")
    ap.add_argument("--b")
    ap.add_argument("--order")
    ap.add_argument("--held")
    ap.add_argument("--grow-at", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep", action="store_true", help="keep the brain directories (default: delete them, keep result.json)")
    ap.add_argument("--matrix", action="store_true", help="tour: every game's error after every leg, and the forgetting summary")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    logging.basicConfig(level=logging.WARNING, filename=os.path.join(a.out, "run.log"))
    import torch
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(int(os.environ.get("PORT_THREADS", 2)))
    t0 = time.time()
    try:
        res = {"shapes": cmd_shapes, "shift": cmd_shift, "tour": cmd_tour, "transfer": cmd_transfer}[a.cmd](a)
    except Exception as e:
        import traceback
        res = {"pass": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-4000:]}
    res.update(cmd=a.cmd, seconds=round(time.time() - t0, 1), image=IMAGE, seg=SEG, segs=SEGS, streams=STREAMS, device=DEVICE, portable=PORTABLE, train_iters=TRAIN_ITERS,
               ring=RING, lifelong_memory=LM)
    with open(os.path.join(a.out, "result.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    print(json.dumps({k: res.get(k) for k in ("cmd", "pass", "error", "seconds")}, default=str))
    return 0 if res.get("pass") else 1


if __name__ == "__main__":
    sys.exit(main())
