"""Brain portability across environments (ASS-029, owner 2026-11-04): one saved brain, carried unchanged across games.

Each command builds the REAL trainer (`DevelopmentalAI`) from the REAL composed universal config
(`tools/compose_run_config.compose` over `configs/games/gym/`), so what is tested is what a launch would run.
Every leg is a new trainer that resumes the brain from disk, exactly as a relaunch onto another game does.

    shapes  --out DIR                         P1 (one learning process) and P2 (one brain shape, tiny and small)
    replaymix --order G,G,G --held G --seed S --out DIR   GOV-025 step 1: weights x old replay on the held-out game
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
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

GAMES = ["cartpole", "acrobot", "mountaincar", "frozenlake", "cliffwalking", "taxi"]
GAMES_DIR = os.path.join(ROOT, "configs", "games", "gym")
# GOV-030 AF-05b (2026-11-15): PORT_GAMES_DIR runs the same harness on another files-only game family, e.g.
# configs/games/minimal (the simplest worlds); the game list is then that folder's games. Unset = the six gym games.
if os.environ.get("PORT_GAMES_DIR"):
    GAMES_DIR = os.path.join(ROOT, os.environ["PORT_GAMES_DIR"]) if not os.path.isabs(os.environ["PORT_GAMES_DIR"]) else os.environ["PORT_GAMES_DIR"]
    GAMES = sorted(f[:-5] for f in os.listdir(GAMES_DIR) if f.endswith(".yaml"))
IMAGE = int(os.environ.get("PORT_IMAGE", 64))
SEG = int(os.environ.get("PORT_SEG", 256))          # decisions per segment
SEGS = int(os.environ.get("PORT_SEGS", 6))          # segments per leg
STREAMS = int(os.environ.get("PORT_STREAMS", 2))
# Keep the historical automatic placement unless the caller requests a device.
DEVICE = os.environ.get("PORT_DEVICE", "auto")
if DEVICE == "auto":
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PORTABLE = os.environ.get("PORT_PORTABLE", "0") == "1"
TRAIN_ITERS = int(os.environ.get("PORT_TRAIN_ITERS", 0))
# Revision 7d (2026-11-05, ASS-029 Result 5): the `_v2` waves trained NOTHING. A 256-iteration leg queued one background block
# at `lifelong.wm_train_every` = 250 and ended before the trainer published, so every leg measured and saved the untrained
# model. Test sizing, identical in every arm and game: WM_EVERY sets the cadence (0 = the composed value), and ASYNC_WM=0
# trains on the acting thread (the lifelong body's synchronous trainer, a path of the real loop), so every leg gets the same
# number of blocks and the measurement sees them. With the async trainer, settle_wm() waits for it to publish before measuring.
WM_EVERY = int(os.environ.get("PORT_WM_EVERY", 0))
ASYNC_WM = os.environ.get("PORT_ASYNC_WM", "1") == "1"
# ASS-030 (2026-11-04): a RAM ring small enough to overflow within a tour, as `main`'s does within the hour (0 = the default
# 20,000 per stream, which never fills in a tour), and a lifelong-memory overlay (JSON for world_model.lifelong_memory; its
# `dir` is put under the brain's root so it travels with the brain from leg to leg).
RING = int(os.environ.get("PORT_RING", 0))
LM = json.loads(os.environ.get("PORT_LM", "") or "null")
# GOV-024 item 5 (2026-11-06): a world_model.plasticity_keep overlay (JSON, e.g. {"mode": "l2_init", "weight": 1e-4}); null =
# off, the model before this work. Every leg also RECORDS plasticity readings (evaluation only) whatever the arm.
PK = json.loads(os.environ.get("PORT_PK", "") or "null")
# GOV-025 MEM-1 (2026-11-07): a world_model.new_data_share overlay (JSON, e.g. {"fraction": 0.5, "window_rows": 256}); null = off.
# cmd_newshare sets it per arm; the env value applies to every leg of any other command.
NDS = json.loads(os.environ.get("PORT_NDS", "") or "null")
# GOV-025 MEM-1b (owner decision M5, 2026-11-08): world_model.cross_episode_windows on ("1") or off. cmd_xep sets it per arm.
XEP = os.environ.get("PORT_XEP", "0") == "1"
# GOV-033 IMP-50 (2026-11-30): a world_model overlay that _held_out_experiment sets per arm from ARM_SPECS[arm]["wm"] (e.g. the
# replay mix and the held-out reserve). None outside a held-out leg: no other command and no tour leg is touched.
WMO = None
# GOV-030 AF-07 (2026-11-15): PORT_OVERLAY, a JSON dict deep-merged into every leg's config after the harness's own settings.
OVERLAY = json.loads(os.environ.get("PORT_OVERLAY", "") or "null")
# GOV-032 FL-3a (2026-11-17): PORT_LEG_OVERLAYS, a JSON LIST; entry i (a dict, or null) is deep-merged after PORT_OVERLAY into the
# i-th leg of a tour only, e.g. [null, {"fast_learner": {"enabled": false}}] for the hot-stove leg. Unset = every leg alike.
LEG_OVERLAYS = json.loads(os.environ.get("PORT_LEG_OVERLAYS", "") or "null") or []
_LEG_I = None     # cmd_tour sets the index of the leg being built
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
    if PK:
        wm["plasticity_keep"] = dict(PK)
    if NDS:
        wm["new_data_share"] = dict(NDS, enabled=True)
    if XEP:
        wm["cross_episode_windows"] = True
    if WMO:          # GOV-033 IMP-50: a per-arm world_model overlay set by _held_out_experiment (None = nothing)
        wm.update(copy.deepcopy(WMO))
    if OVERLAY:     # GOV-030 AF-07: a settings overlay (JSON), deep-merged, e.g. the appraisal on and its dump path
        import compose_run_config as C
        cfg = C.deep_merge(cfg, copy.deepcopy(OVERLAY))
        wm = cfg.setdefault("world_model", {})
    if _LEG_I is not None and _LEG_I < len(LEG_OVERLAYS) and LEG_OVERLAYS[_LEG_I]:
        import compose_run_config as C
        cfg = C.deep_merge(cfg, copy.deepcopy(LEG_OVERLAYS[_LEG_I]))
        wm = cfg.setdefault("world_model", {})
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
    if WM_EVERY:
        lf["wm_train_every"] = WM_EVERY
    if not ASYNC_WM:
        cfg.setdefault("async_wm", {})["enabled"] = False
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
            if f == "whole.pt" and k.startswith((".random", ".seed", ".beside")):
                continue                                          # a save's luck, its seed and its file's fingerprint: nothing learned; its weights and momentum are compared
            if a[f].get(k) != b[f].get(k):
                if (f, k) in PROCESS_CLOCKS or (f == "progress_probes.pkl" and k.startswith(".state.last_event")):
                    EXCUSED.append(f"{f}{k}")
                    continue
                diffs.append(("entry", f, k, a[f].get(k), b[f].get(k)))
    return diffs


def learned_entries(fp):
    return sum(len(v) for f, v in fp.items() if not _is_meta(f))


# ---------------------------------------------------------------- held-out frames and the world model's error on them
class HeldOut(tuple):
    """(obs, act), unpacked as before, plus `.cont` (n, T): 0 where that step ended an episode, so the next row is a new
    episode's first frame (the replay's own convention). GOV-025 MEM-1b: a model trained with cross_episode_windows is
    measured with its reset at those rows; for every other model `cont` reaches only the reward and continue terms, never
    the reconstruction this harness reads (contract in tests/world_model/_cross_episode_smoke.py)."""
    cont = None


def heldout(game, n=24, T=16, seed=12345):
    """Fixed sequences of the game, played by uniform random buttons with their own seed; never written to any replay."""
    from developmental_ai.environments.wrappers import make_env
    cfg = compose(game)
    s = cfg["parallel_envs"]["streams"][0]
    if s["game_cfg"].get("body"):
        s["game_cfg"].pop("return_log", None)        # these episodes are the harness's, not SkyBot's: keep them out of its record
    env, _ = make_env(env_name=s["env_name"], curriculum=False, image_size=IMAGE, universal=dict(cfg["universal"], enabled=True, image_size=IMAGE),
                      game_cfg=s["game_cfg"], stream_index=0, seed=seed)
    rng = np.random.default_rng(seed)
    native = len(s["game_cfg"]["controller"]) - 1
    joints = int(np.prod(env.action_space.shape)) if s["game_cfg"].get("body") else 0      # GOV-037 A2: a body, not buttons
    obs, act = np.zeros((n, T, 3 * IMAGE * IMAGE), np.float32), np.zeros((n, T, joints or 48), np.float32)
    cont = np.ones((n, T), np.float32)
    o, _ = env.reset(seed=seed)
    for i in range(n):
        for t in range(T):
            a = rng.uniform(-1.0, 1.0, joints).astype(np.float32) if joints else int(rng.integers(0, native + 1))
            obs[i, t] = np.asarray(o, np.float32)
            if joints:
                act[i, t] = a
            else:
                act[i, t, a] = 1.0
            o, _, te, tr, _ = env.step(a)
            if te or tr:
                cont[i, t] = 0.0
                o, _ = env.reset()
    env.close()
    out = HeldOut((obs, act))
    out.cont = cont
    return out


def wm_error(ai, batch, reset=True):
    """The world model's reconstruction loss on held-out sequences (no gradient; no body or sensor input, as the held-out
    frames carry none, the same for every arm). GOV-025 MEM-1b: the batch's own episode ends are passed as `continues`, so a
    model trained with cross_episode_windows resets where it would in training (reset=False: all ones, the old measure)."""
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
            cont = getattr(batch, "cont", None)
            c = (torch.as_tensor(cont, device=dev) if (reset and cont is not None) else torch.ones(n, T, device=dev))
            out = wm.compute_loss(o, a, torch.zeros(n, T, device=dev), c)
    finally:
        wm.train(was)
    d = out[0] if isinstance(out, tuple) else out
    return float(d["reconstruction"])


def wm_open_loop(ai, batch, context=4, ks=(1, 4, 12)):
    """GOV-025 MEM-0a: the dynamics' error that does not collapse with an empty latent. Observe `context` held-out frames,
    imagine ahead from there with the recorded actions, and compare each imagined frame with the real one: mean squared error
    at horizon k, and the same relative to copying the last observed frame (`rel` < 1 = better than "nothing changes").
    Eval mode, so the imagined latent is the argmax class (RES-011 M-9), the same in every arm. Evaluation only; never raises:
    a failure is recorded, not fatal."""
    import torch
    try:
        wm = ai.world_model
        obs, act = batch
        dev = next(wm.parameters()).device
        o = torch.as_tensor(obs, device=dev)
        a_ = torch.as_tensor(act[..., : ai.action_dim], device=dev)
        H = min(max(ks), o.shape[1] - context)
        was = wm.training
        wm.eval()
        try:
            with torch.no_grad():
                _f = _held_is_first(wm, batch, dev)          # GOV-025 MEM-1b: the context resets as in training
                states, _ = wm.observe_sequence(o[:, :context], a_[:, :context],
                                                is_first=None if _f is None else _f[:, :context])
                st = {"h": states["h"][:, -1], "z": states["z"][:, -1]}
                preds = []
                for k in range(H):
                    # a[:, t] is the action taken AT o_t, so the state after frame context-1 needs a[:, context-1] (ASS-020 F-02)
                    st = wm.rssm.imagine_step(st, a_[:, context - 1 + k])
                    preds.append(wm.decoder(torch.cat([st["h"], st["z"]], dim=-1)).reshape(o.shape[0], -1).clamp(0, 1))
        finally:
            wm.train(was)
        out = {}
        last = o[:, context - 1]
        for k in ks:
            if k > H:
                continue
            true = o[:, context - 1 + k]
            mse = float(((preds[k - 1] - true) ** 2).mean())
            base = float(((last - true) ** 2).mean())
            out[f"k{k}"] = {"mse": mse, "copy_last": base, "rel": mse / base if base > 0 else None}
        return out
    except Exception as e:              # noqa: BLE001 - a reading, not the experiment
        return {"error": f"{type(e).__name__}: {e}"}


class ReplayMix:
    """GOV-025 MEM-0c: what each training batch was made of during one leg, by AGE of the data (no game label): the share of
    sampled sequences that start in rows written during this leg. Wraps the buffer's sampler for the leg only (evaluation; the
    samples themselves are unchanged). Rows written this leg = (position - position at leg start) mod capacity per stream."""

    def __init__(self, ai):
        self.rb = getattr(ai, "replay_buffer", None)
        self.n, self.new, self.by_len = 0, 0, {}
        streams = getattr(self.rb, "streams", None)
        self.streams = list(streams) if streams is not None else ([self.rb] if self.rb is not None else [])
        self.pos0 = [int(getattr(s, "position", 0)) for s in self.streams]
        self.size0 = [int(getattr(s, "size", 0)) for s in self.streams]
        self.orig = getattr(self.rb, "sample_sequences", None)
        if self.orig is not None:
            self.rb.sample_sequences = self._wrap

    def _is_new(self, stream_i, idx):
        s = self.streams[stream_i]
        cap = int(getattr(s, "capacity", 0) or 0) or 1
        written = (int(getattr(s, "position", 0)) - self.pos0[stream_i]) % cap
        if int(getattr(s, "size", 0)) - self.size0[stream_i] >= cap:
            return True
        return (int(idx) - self.pos0[stream_i]) % cap < written

    def _wrap(self, *args, **kw):
        batch = self.orig(*args, **kw)
        try:
            si = np.asarray(batch.get("start_indices"))
            L = int(kw.get("seq_len", args[1] if len(args) > 1 else 0))
            rows = si if si.ndim == 2 else np.stack([np.zeros(len(si), np.int64), si], 1)
            new = sum(1 for st, ix in rows if self._is_new(int(st), int(ix)))
            self.n += len(rows)
            self.new += new
            d = self.by_len.setdefault(L, [0, 0])
            d[0] += len(rows)
            d[1] += new
        except Exception:                   # noqa: BLE001 - a reading
            pass
        return batch

    def usable(self, seq_len):
        """GOV-025 rev 15 (2026-11-07): how many of this leg's rows the world model could train on at all. A window is usable
        only if no episode ends inside it (except on its last step), as `_scan_valid_starts` decides; a game whose episodes are
        shorter than seq_len has almost none (FrozenLake: 0 and 14 of 224 in the local 2 x 2 after a tour). Counted over every
        stream: rows written this leg, usable windows starting in them, and usable windows in the whole buffer."""
        out = {"seq_len": int(seq_len), "new_rows": 0, "new_usable": 0, "all_usable": 0}
        for i, s in enumerate(self.streams):
            try:
                normal, term = s._scan_valid_starts(int(seq_len), cross_episode=XEP)
                starts = np.concatenate([normal, term])
                cap = int(getattr(s, "capacity", 0) or 0) or 1
                written = min(cap, int(getattr(s, "size", 0)) - self.size0[i]) if int(getattr(s, "size", 0)) < cap else \
                    (int(getattr(s, "position", 0)) - self.pos0[i]) % cap
                out["new_rows"] += int(written)
                out["new_usable"] += int(sum(1 for ix in starts if self._is_new(i, int(ix))))
                out["all_usable"] += int(len(starts))
            except Exception as e:          # noqa: BLE001 - a reading
                out["error"] = f"{type(e).__name__}: {e}"
        out["new_usable_share"] = (out["new_usable"] / out["all_usable"]) if out["all_usable"] else None
        return out

    def close(self):
        if self.orig is not None:
            self.rb.sample_sequences = self.orig
        res = {"sampled": self.n, "new_share": (self.new / self.n) if self.n else None,
               "by_seq_len": {str(k): {"sampled": v[0], "new_share": v[1] / v[0] if v[0] else None} for k, v in self.by_len.items()}}
        if self.by_len:
            res["usable"] = self.usable(max(self.by_len))
        nds = [getattr(s, "new_share_stats", None) for s in self.streams]
        nds = [x for x in nds if x]
        if nds:                             # MEM-1's own counters, summed over streams (only when the share is on)
            res["new_data_share"] = {k: sum(x.get(k, 0) for x in nds) for k in ("calls", "asked", "drawn", "pool")}
        xs = [getattr(s, "cross_episode_stats", None) for s in self.streams]
        xs = [x for x in xs if x]
        if xs:                              # MEM-1b's own counters (only when it is on)
            res["cross_episode"] = {k: sum(x.get(k, 0) for x in xs) for k in ("calls", "windows", "crossing", "starts")}
        res["usable_mode"] = "cross_episode" if XEP else "within_episode"
        return res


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
            _, info = wm.observe_sequence(o, a_, is_first=_held_is_first(wm, batch, dev))
    finally:
        wm.train(was)
    q = info["posterior_logits"].reshape(*o.shape[:2], S, K).float()
    p = info["prior_logits"].reshape(*o.shape[:2], S, K).float()
    kl = (F.softmax(q, -1) * (F.log_softmax(q, -1) - F.log_softmax(p, -1))).sum(-1).sum(-1)
    return float(kl[:, 1:].mean())


def _held_is_first(wm, batch, dev):
    """GOV-025 MEM-1b: the held-out batch's episode starts, for a model trained to reset there; None for every other model."""
    import torch
    cont = getattr(batch, "cont", None)
    if not getattr(wm, "cross_episode", False) or cont is None:
        return None
    from developmental_ai.world_model.rssm import _episode_starts
    first = _episode_starts(torch.as_tensor(cont, device=dev))
    return first if bool((first > 0).any()) else None


def plasticity(ai, batch, anchor=None):
    """GOV-024 item 5: the world model's plasticity readings on the held-out frames (evaluation only; never raises: a
    failure is recorded, not fatal, so it cannot cost a leg). `anchor` (the weights at the start of the leg) adds how far
    the leg moved them."""
    try:
        from developmental_ai.world_model import plasticity_keep as pk
        r = pk.measure(ai.world_model, batch[0], batch[1][..., : ai.action_dim], anchor=anchor)
        r.pop("dormant_by_layer", None)
        return r
    except Exception as e:              # noqa: BLE001 - a reading, not the experiment
        return {"error": f"{type(e).__name__}: {e}"}


def _pk_snapshot(ai):
    try:
        from developmental_ai.world_model import plasticity_keep as pk
        return pk.snapshot(ai.world_model)
    except Exception:                   # noqa: BLE001
        return None


def finite_brain(ai):
    import torch
    for mod in (ai.world_model, getattr(ai.policy, "actor", None), getattr(ai.policy, "critic", None)):
        if mod is None:
            continue
        for p in mod.parameters():
            if not torch.isfinite(p).all():
                return False
    return True


def settle_wm(ai, wait_s=600.0):
    """Wait for the background world-model trainer (async_wm) to finish its queued block and publish into the acting
    model, so a measurement after run() sees what was trained. True at once without an async trainer. A guard on a stuck
    trainer, not a time limit on the leg: on expiry the leg is measured anyway and the result says so."""
    if getattr(ai, "_wm_trainer_thread", None) is None:
        return True
    t0 = time.time()
    while time.time() - t0 < wait_s:
        q, busy = getattr(ai, "_wm_ticket", None), getattr(ai, "_wm_busy", None)
        if (q is None or q.empty()) and (busy is None or not busy.is_set()):
            return True
        time.sleep(0.1)
    return False


def trained(curve):
    """A leg trained the world model if its held-out error moved at all. Exactly equal before and after (ASS-029
    Result 5: 1.1385 -> 1.1385 in every leg) means no gradient step reached the measured model."""
    return len(curve) >= 2 and all(map(math.isfinite, curve)) and curve[-1] != curve[0]


def _fast_save(ai):
    ai._fast.save()
    out = dict(ai._fast.summary())
    ds = getattr(ai.policy, "distill_stats", None)       # GOV-032 FL-3a: the imitation term's effect counters
    if ds:
        out.update({f"distill_{k}": float(v) for k, v in ds.items()})
    return out


def _events_save(ai):
    """GOV-030 AF-13: the event store saved at the end of a leg, and its counters (digest included) for the carry check."""
    st = ai._aff_store
    st.save()
    return st.summary()


def _look_stats(ai):
    """GOV-031 fix 2: the look-strata draw counters summed over the replay's streams (None when it never drew)."""
    rb = getattr(ai, "replay_buffer", None)
    tot = None
    for st in (getattr(rb, "streams", None) or [rb]):
        x = getattr(st, "look_strata_stats", None)
        if x:
            tot = tot or {"calls": 0, "windows": 0, "groups_live": 0}
            for k in tot:
                tot[k] += int(x.get(k, 0))
    return tot


def _event_share_stats(ai):
    """GOV-032 FL-3b: the event-rehearsal counters summed over the replay's streams (None when it is off)."""
    rb = getattr(ai, "replay_buffer", None)
    tot = None
    for st in (getattr(rb, "streams", None) or [rb]):
        x = getattr(st, "event_share_stats", None)
        if x:
            tot = tot or {}
            for k, v in x.items():
                tot[k] = tot.get(k, 0) + int(v)
    return tot


def _dream_stats(ai):
    """GOV-030 AF-20: dream batches trained (every arm), the failure-dream counters (None when off) and the distill gate's
    mean open fraction (None when the distillation never ran)."""
    tm = getattr(ai, "training_metrics", None) or {}
    g = [float(x) for x in (tm.get("dream_distill_gate_frac") or [])]
    return {"batches": int(getattr(ai, "_dream_batches", 0) or 0),
            "failure": (dict(ai._fail_stats) if getattr(ai, "_fail_dreams", None) is not None else None),
            "gate": (sum(g) / len(g) if g else None), "distills": len(g),
            # updates of the REAL policy by distillation, over the whole run (the lists above keep the last 100 only)
            "distill_steps": int(getattr(ai, "_distill_steps", 0) or 0),
            "measure_only": bool(getattr(ai, "dream_distill_measure_only", False))}


def _heldout_sum(ai):
    """GOV-029 IP-2's held-out reserve counters summed over the replay's streams; None when the reserve was never set."""
    rb = getattr(ai, "replay_buffer", None)
    sts = [getattr(s, "heldout_stats", None) for s in (getattr(rb, "streams", None) or ([rb] if rb is not None else []))]
    sts = [x for x in sts if x]
    return {k: sum(int(x.get(k, 0)) for x in sts) for k in ("calls", "windows", "fresh_overlap", "in_reserve", "refused")} \
        if sts else None


def leg(game, root, size, seed, segs, batch=None, matrix=None):
    """One leg: a new trainer for `game` resumes whatever brain is in root/logs/checkpoints, plays `segs` segments, saves.
    `matrix` ({game: held-out batch}): the world model's error on every game after the leg (the forgetting matrix, ASS-030)."""
    t0 = time.time()
    ai = build(runnable(game, root, size=size, seed=seed))
    curve = [wm_error(ai, batch)] if batch is not None else []
    plast0, anchor = (plasticity(ai, batch), _pk_snapshot(ai)) if batch is not None else (None, None)
    dyn0 = wm_dyn_error(ai, batch) if (batch is not None and matrix) else None
    mix = ReplayMix(ai)                 # GOV-025 MEM-0c: evaluation only
    # the REAL loop: run() drives segments, the (async) world-model trainer, PPO and the end-of-run checkpoint
    try:
        ai.run(total_timesteps=segs * SEG * STREAMS, verbose=0, log_interval=10 ** 9)
        settled = settle_wm(ai)
    finally:
        replay_mix = mix.close()
    if batch is not None:
        curve.append(wm_error(ai, batch))
    # GOV-025 MEM-1b: a model trained to reset at episode starts is also read WITHOUT the reset (the measure every earlier
    # wave used), so a gain that exists only under its own convention is visible
    end_noreset = (wm_error(ai, batch, reset=False)
                   if (batch is not None and getattr(ai.world_model, "cross_episode", False)) else None)
    plast1 = plasticity(ai, batch, anchor) if batch is not None else None
    # ASS-038 (owner 2026-11-27): run() is driven with its progress printer off, so the RF-0 and RW effect counters it prints
    # per segment never reach a wave. Read them here, at the leg's end (evaluation only; an arm with every switch off has none).
    effect_counters = []
    try:
        effect_counters += list(ai._rw_segment_lines()) if hasattr(ai, "_rw_segment_lines") else []
        if getattr(ai, "_wmp", None) is not None:
            effect_counters += ai._wmp.lines()               # ASS-047 B-1
        if getattr(ai, "_planner", None) is not None:
            effect_counters += ai._planner.lines()           # GOV-038 3.8
        learner = getattr(ai, "_wm_train", None) or ai.world_model
        if getattr(learner, "part_limit", 0):
            effect_counters += learner.lines()               # GOV-039 8.33
        if getattr(ai, "_diary", None) is not None:
            effect_counters.append(ai._diary.line())         # GOV-039 LB-1
        if getattr(ai, "_bodies_at_reset", 0):
            effect_counters.append(f"body at reset: {ai._bodies_at_reset} lives began with their own body")
        if any((ai.__dict__.get("_rf0_flags") or {}).values()):
            from developmental_ai.core.reward_fixes import segment_lines as _rf0_lines
            effect_counters += list(_rf0_lines(ai))
    except Exception as e:                                  # measurement only: never fail a leg on it
        effect_counters.append(f"effect counters unreadable: {type(e).__name__}: {e}")
    ok = finite_brain(ai)
    ai._save_checkpoint()
    info = {"game": game, "size": size, "segs": segs, "curve": curve, "finite": ok, "seconds": round(time.time() - t0, 1),
            "steps": int(getattr(ai, "total_timesteps", 0)), "lifetime": int(getattr(ai, "lifetime_timesteps", 0)),
            "wm_frames_trained": int(getattr(ai, "_wm_frames_trained", -1)), "_dyn0": dyn0,
            "trained": trained(curve) if batch is not None else None, "wm_settled": settled, "async_wm": ASYNC_WM,
            "wm_every": WM_EVERY or None, "plasticity": {"before": plast0, "after": plast1}, "pk": PK,
            "effect_counters": effect_counters,
            # parallel_envs.step_timeout_grace_s (GOV-036 L4 harness finding): steps kept after a suspension vs real hangs
            "step_timeouts": {"late_kept": int(getattr(ai, "_step_late_kept", 0)), "hung": int(getattr(ai, "_step_hung", 0))},
            "pk_steps": getattr(getattr(ai.world_model, "plasticity_keep", None), "steps", None),
            "pk_events": getattr(getattr(ai.world_model, "plasticity_keep", None), "events", None),
            "replay_mix": replay_mix, "cross_episode": bool(getattr(ai.world_model, "cross_episode", False)),
            "mix_bandit": (ai._replay_mix.stats() if getattr(ai, "_replay_mix", None) is not None else None),   # IMP-50
            "feed_probs": (dict(ai.world_model.rssm.feed_probs_stats, mode=ai.world_model.rssm.feed_probs_mode)   # ASS-042
                           if getattr(getattr(ai.world_model, "rssm", None), "feed_probs_mode", None) else None),
            # GOV-029 IP-2's leak counter, summed over streams (None when no reserve is set): `in_reserve` > 0 means training
            # drew the held-out window anyway (the sampler's "every start" fallback), which IMP-50's dry-run check refuses
            "heldout_reserve": _heldout_sum(ai),
            "end_noreset": end_noreset,
            # GOV-031: the effect counters of the fixes and of pain/fear, kept in the result (the tour deletes its brain folder)
            "life_value": (ai._lv.summary() if getattr(ai, "_lv", None) not in (None, False) else None),
            "recon_balance": getattr(ai.world_model, "recon_balance_stats", None),
            "slow_teacher": (dict(ai.world_model.slow_teacher.stats) if getattr(ai.world_model, "slow_teacher", None) is not None else None),
            "look_strata": _look_stats(ai),
            "event_rehearsal": _event_share_stats(ai),         # GOV-032 FL-3b
            # GOV-030 AF-17: deaths lived through in acting, windows trained through a death (None when off)
            "carry": ({"act": dict(ai._carry_act), "train": dict(getattr(ai.world_model, "carry_stats", {}) or {})}
                      if getattr(ai, "_carry_death", False) else None),
            "dreams": _dream_stats(ai),                         # GOV-030 AF-20
            "context": bool(getattr(ai.world_model.rssm, "ctx_proj", None) is not None),
            # GOV-032: the fast learner's counters (it saves its memory itself at every report and here)
            "fast_learner": (_fast_save(ai) if getattr(ai, "_fast", None) is not None else None),
            "fast_off": getattr(ai, "_fast", None) is None,
            # RES-015 IMP-49: the segment-group advantage's effect counters (None when the actor reads the critic)
            "ta_grpo": (dict(getattr(ai.policy, "ta_stats", None) or {}) or None),
            "policy_resume": getattr(ai, "_policy_resume_mode", None),   # ASS-047 B-6: full | kept | features | None (fresh)
            # GOV-037 A2: the continuous head at the leg's end (None on buttons)
            "body": ({"draw": ai.policy.continuous_draw, "std": ai.policy.actor.log_std.detach().exp().cpu().tolist(),
                      "joints": int(ai.action_dim)} if getattr(ai.policy, "continuous", False) else None),
            "resumed": getattr(ai, "_resumed_ok", None),   # GOV-032 FL-3a: the hot-stove leg runs the slow policy alone
            # GOV-030 AF-13: the event store's counters, saved here so the next leg loads exactly this store
            "events": (_events_save(ai) if getattr(ai, "_aff_store", None) is not None else None)}
    if matrix:
        info["matrix"] = {g: wm_error(ai, b) for g, b in matrix.items()}
        info["matrix_dyn"] = {g: wm_dyn_error(ai, b) for g, b in matrix.items()}
        info["matrix_ol"] = {g: wm_open_loop(ai, b) for g, b in matrix.items()}     # GOV-025 MEM-0a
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
    global _LEG_I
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
        _LEG_I = i
        try:
            info = leg(g, root, size, a.seed + i, SEGS, batch=batches[g], matrix=batches if a.matrix else None)
        finally:
            _LEG_I = None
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
    res["P4"] = {"all_finite": all(x["finite"] for x in played), "learning_legs": sum(x["learning"] for x in played), "legs": len(played),
                 "untrained_legs": sum(1 for x in played if x.get("trained") is False)}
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


REPLAYMIX_ARMS = ("toured_full", "toured_full_aa", "toured_noreplay", "fresh_oldreplay", "fresh")
# Each arm: which weights it starts from, whether the old games' replay is kept, its own leg-seed offset (the A/A twin), and a
# MEM-1 overlay (None = off). `replaymix` = GOV-025 step 1; `newshare` = step 2 (MEM-1), revision 15.
ARM_SPECS = {
    "toured_full": {"weights": "toured", "replay": True},
    "toured_full_aa": {"weights": "toured", "replay": True, "seed_off": 1000},
    "toured_noreplay": {"weights": "toured", "replay": False},
    "fresh_oldreplay": {"weights": "fresh", "replay": True},
    "fresh": {"weights": "fresh", "replay": False},
    "toured_nds25_w256": {"weights": "toured", "replay": True, "nds": {"fraction": 0.25, "window_rows": 256}},
    "toured_nds50_w256": {"weights": "toured", "replay": True, "nds": {"fraction": 0.5, "window_rows": 256}},
    "toured_nds50_w512": {"weights": "toured", "replay": True, "nds": {"fraction": 0.5, "window_rows": 512}},
    # GOV-025 MEM-1b (owner decision M5, 2026-11-08): windows across episode ends, alone, with MEM-1, and without old replay
    "toured_xep": {"weights": "toured", "replay": True, "xep": True},
    "toured_xep_nds50_w256": {"weights": "toured", "replay": True, "xep": True, "nds": {"fraction": 0.5, "window_rows": 256}},
    "toured_noreplay_xep": {"weights": "toured", "replay": False, "xep": True},
    # GOV-033 IMP-50, the smallest learned replay mix (owner 2026-11-30: "go with the small IMP-50, build it"; ASS-040). EVERY
    # arm holds the newest window out of training (heldout_reserve 0), because the bandit learns from that window's loss: the
    # reserve is the same in all four, so the bandit is the only difference from the control.
    "mixr_full": {"weights": "toured", "replay": True, "wm": {"heldout_reserve": 0}},
    "mixr_full_aa": {"weights": "toured", "replay": True, "seed_off": 1000, "wm": {"heldout_reserve": 0}},
    "mixr_nds50_w256": {"weights": "toured", "replay": True, "nds": {"fraction": 0.5, "window_rows": 256},
                        "wm": {"heldout_reserve": 0}},
    "mixr_bandit": {"weights": "toured", "replay": True,
                    "wm": {"heldout_reserve": 0, "replay_mix": {"mode": "bandit", "levels": [0.0, 0.25, 0.5, 0.75],
                                                                "explore": 0.1, "min_share": 0.05, "window_rows": 256}}},
    "mixr_bandit_shuffled": {"weights": "toured", "replay": True,
                             "wm": {"heldout_reserve": 0, "replay_mix": {"mode": "bandit_shuffled",
                                                                         "levels": [0.0, 0.25, 0.5, 0.75], "explore": 0.1,
                                                                         "min_share": 0.05, "window_rows": 256}}},
}
# The screen runs the first four; the shuffled falsifier joins only if the bandit leans favourably (ASS-040).
MIX_ARMS = ("mixr_full", "mixr_full_aa", "mixr_nds50_w256", "mixr_bandit")
MIX_ARMS_FALSIFIER = MIX_ARMS + ("mixr_bandit_shuffled",)
NEWSHARE_ARMS = ("toured_full", "toured_full_aa", "toured_nds25_w256", "toured_nds50_w256", "toured_nds50_w512", "toured_noreplay")
XEP_ARMS = ("toured_full", "toured_full_aa", "toured_xep", "toured_xep_nds50_w256", "toured_noreplay", "toured_noreplay_xep")


def _clean_job_dir(out, arms):
    """Restart safety (GOV-025 rev 15, 2026-11-07): a job interrupted by a host restart is re-run from the start by the wave
    runner, and found its own half-written brain directories (`FileExistsError` in shutil.copytree; 3 of 5 long FrozenLake seeds
    of mem_20261107_replaymix_wave were lost that way). The job owns these directories, so it removes them before it begins."""
    for k in ("tour",) + tuple(arms):
        shutil.rmtree(os.path.join(out, k), ignore_errors=True)


def _held_out_experiment(a, arms):
    """A tour of a.order, then the held-out game a.held from each arm's start (ARM_SPECS). The held-out leg lasts PORT_HELD_SEGS
    segments (default: the tour's). Every arm records every game's reconstruction, KL and open-loop error after its leg, the
    old games' end / learned, the batch's new-data share and usable windows, and the plasticity readings."""
    global NDS, XEP, WMO
    _clean_job_dir(a.out, arms)
    tour = a.order.split(",")
    held = a.held
    games = tour + [held]
    mats = {g: heldout(g) for g in games}
    held_segs = int(os.environ.get("PORT_HELD_SEGS", SEGS))
    troot = os.path.join(a.out, "tour")
    legs = []
    for i, g in enumerate(tour):
        info = leg(g, troot, "tiny", a.seed + i, SEGS, batch=mats[g], matrix=mats)
        legs.append(info)
    learned = {l["game"]: l["curve"][-1] for l in legs}
    rb = os.path.join(troot, "logs", "checkpoints", "replay_buffer")
    roots = {k: os.path.join(a.out, k) for k in arms}
    for k in arms:
        spec = ARM_SPECS[k]
        if spec["weights"] == "toured":
            shutil.copytree(troot, roots[k])
            if not spec["replay"]:
                shutil.rmtree(os.path.join(roots[k], "logs", "checkpoints", "replay_buffer"))
        else:
            os.makedirs(os.path.join(roots[k], "logs", "checkpoints"))
            if spec["replay"]:
                shutil.copytree(rb, os.path.join(roots[k], "logs", "checkpoints", "replay_buffer"))
    res = {"tour": tour, "held": held, "seed": a.seed, "held_segs": held_segs, "learned": learned, "arms": list(arms),
           "arm_specs": {k: ARM_SPECS[k] for k in arms},
           "tour_legs": [{k: l.get(k) for k in ("game", "curve", "wm_frames_trained", "replay_mix")} for l in legs]}
    env_nds, env_xep = NDS, XEP
    try:
        for arm in arms:
            spec = ARM_SPECS[arm]
            NDS = spec.get("nds") or env_nds
            XEP = bool(spec.get("xep")) or env_xep
            WMO = spec.get("wm")                 # GOV-033 IMP-50: this arm's world_model overlay (None for every older arm)
            leg_seed = a.seed + 500 + int(spec.get("seed_off", 0))
            info = leg(held, roots[arm], "tiny", leg_seed, held_segs, batch=mats[held], matrix=mats)
            old = {g: (info["matrix"][g] / learned[g]) if learned.get(g) else None for g in tour}
            res[arm] = {k: info.get(k) for k in ("curve", "curve_dyn", "matrix", "matrix_dyn", "matrix_ol", "wm_frames_trained",
                                                 "plasticity", "trained", "replay_mix", "finite", "cross_episode",
                                                 "end_noreset", "mix_bandit", "heldout_reserve")}
            res[arm]["old_end_over_learned"] = old
            res[arm]["wm"] = WMO
            res[arm]["nds"] = NDS
            res[arm]["xep"] = XEP
            json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1, default=str)
            if not a.keep:
                shutil.rmtree(roots[arm], ignore_errors=True)
    finally:
        NDS, XEP, WMO = env_nds, env_xep, None
    if not a.keep:
        shutil.rmtree(troot, ignore_errors=True)
    res["pass"] = all(res[k].get("finite", False) for k in arms)
    return res


def cmd_replaymix(a):
    """GOV-025 step 1 (owner, 2026-11-07: "Approve M1 and M2, build and queue step 1"): why does a toured brain learn a new game
    worse? A 2 x 2 on the held-out game after a tour: weights (toured | fresh) x the old games' replay (kept | removed), plus an
    A/A twin of `toured_full` (same weights, same replay, its own leg seed) for the noise floor."""
    return _held_out_experiment(a, REPLAYMIX_ARMS)


def cmd_newshare(a):
    """GOV-025 step 2, MEM-1 (owner, 2026-11-07: "Stage the next revision"): the same tour and held-out leg, with the old replay
    KEPT, and a guaranteed share of every world-model batch from the newest rows (world_model.new_data_share). Arms: the control
    (toured_full) and its A/A twin, shares 25 % and 50 % over the newest 256 rows per stream (= one held-out leg in this
    harness: the best-placed window), 50 % over 512 rows (a window that also holds the previous game), and toured_noreplay as
    the reference for how fast the new game CAN be learned and how much the old games are forgotten without rehearsal."""
    return _held_out_experiment(a, NEWSHARE_ARMS)


def cmd_mixbandit(a):
    """GOV-033 IMP-50, smallest version (owner 2026-11-30: "go with the small IMP-50, build it"; protocol ASS-040): the MEM-1
    tour and held-out leg, every arm with the newest window held out of training (heldout_reserve 0). Arms: the control and
    its A/A twin; MEM-1 hand-set at 50 % over 256 rows (the known positive, GOV-025 section 14: if it does not beat the
    control the tree is broken); and the bandit that picks MEM-1's share per world-model block. PORT_MIX_FALSIFIER=1 adds
    the shuffled-outcome bandit (GOV-033 P-TM-6), run only if the bandit leans favourably."""
    arms = MIX_ARMS_FALSIFIER if os.environ.get("PORT_MIX_FALSIFIER", "0") == "1" else MIX_ARMS
    return _held_out_experiment(a, arms)


def cmd_xep(a):
    """GOV-025 step 3, MEM-1b (owner, 2026-11-08: "Approve M5, build and queue it"): the same tour and held-out leg, with the
    old replay KEPT, and world-model windows allowed to cross an episode end with the state reset at the start
    (world_model.cross_episode_windows). Arms: the control (toured_full) and its A/A twin; MEM-1b alone (toured_xep); MEM-1b
    with MEM-1's 50 % / 256 share (the pair the plan expects a game with short episodes needs); toured_noreplay, the reference
    from step 1; and toured_noreplay_xep, which separates "the reset is correct" from "the windows are usable" (without old
    replay every window was already sampled, rolling through resets)."""
    return _held_out_experiment(a, XEP_ARMS)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("shapes", "shift", "tour", "transfer", "replaymix", "newshare", "xep", "mixbandit"))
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
    # PORT_LOG_LEVEL (owner 2026-11-27, ASS-038): INFO lets a wave read the per-segment effect counters; default unchanged.
    logging.basicConfig(level=getattr(logging, os.environ.get("PORT_LOG_LEVEL", "WARNING").upper(), logging.WARNING),
                        filename=os.path.join(a.out, "run.log"))
    import torch
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(int(os.environ.get("PORT_THREADS", 2)))
    t0 = time.time()
    try:
        res = {"shapes": cmd_shapes, "shift": cmd_shift, "tour": cmd_tour, "transfer": cmd_transfer,
               "replaymix": cmd_replaymix, "newshare": cmd_newshare, "xep": cmd_xep,
               "mixbandit": cmd_mixbandit}[a.cmd](a)
    except Exception as e:
        import traceback
        res = {"pass": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-4000:]}
    res.update(cmd=a.cmd, seconds=round(time.time() - t0, 1), image=IMAGE, seg=SEG, segs=SEGS, streams=STREAMS, device=DEVICE, portable=PORTABLE, train_iters=TRAIN_ITERS,
               ring=RING, lifelong_memory=LM, new_data_share=NDS, cross_episode_windows=XEP)
    with open(os.path.join(a.out, "result.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    print(json.dumps({k: res.get(k) for k in ("cmd", "pass", "error", "seconds")}, default=str))
    return 0 if res.get("pass") else 1


if __name__ == "__main__":
    sys.exit(main())
