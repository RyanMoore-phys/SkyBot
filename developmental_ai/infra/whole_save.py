"""The whole brain, saved in one step and checked before it wakes (`loop.whole_save`, default off; GOV-040 B1, B2).

What the ordinary save leaves out (found 2026-12-24) goes into `whole.pt` beside it: WM2's learning momentum and its count of lessons, the random numbers' states, and
the planner and the learning-progress drive whole. Then the folder is SEALED: copied to a new one of its own, every file written through to the drive and fingerprinted
(SHA-256), and only then given its name, in one step. The last good saves are never written to. Waking takes the newest save whose every fingerprint holds; a torn
or damaged one is passed over and named, never loaded, never deleted.

    seal(checkpoints, saves, name)      -> the sealed folder            newest_whole(saves) -> (folder or None, [damaged])            wake(saves, checkpoints)
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import shutil
from typing import List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)
LIST, WHOLE, LONE = "fingerprints.json", "whole.pt", "world_model_without_record.pt"


def _sync(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _print(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _files(root: str) -> List[str]:
    return sorted(os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs if not f.endswith(".tmp"))


def seal(src: str, saves: str, name: str, keep: int = 3) -> str:
    """`keep` newest good saves stay; older GOOD ones go. A damaged one is left for a person to look at."""
    new, done = os.path.join(saves, f".new_{name}"), os.path.join(saves, name)
    made = os.path.abspath(saves)
    while not os.path.isdir(made):
        made = os.path.dirname(made)
    os.makedirs(saves, exist_ok=True)
    at = os.path.abspath(saves)
    while at != made:                                             # a folder is on the drive only once the one that holds it is written through too
        at = os.path.dirname(at)
        _sync(at)
    if os.path.exists(done):
        raise FileExistsError(f"a save is never written over: {done}")
    for d in os.listdir(saves):                                   # what a kill left half made: never had a name, holds nothing that is not elsewhere
        if d.startswith(".new_"):
            shutil.rmtree(os.path.join(saves, d))
    prints = {}
    for f in _files(src):
        to = os.path.join(new, f)
        os.makedirs(os.path.dirname(to), exist_ok=True)
        shutil.copyfile(os.path.join(src, f), to)
        _sync(to)
        prints[f] = _print(to)
    with open(os.path.join(new, LIST), "w") as f:
        json.dump({"name": name, "files": prints}, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    for d, _, _ in os.walk(new):
        _sync(d)
    os.rename(new, done)
    _sync(saves)
    good = [d for d in _named(saves) if not faults(os.path.join(saves, d))] if len(_named(saves)) > keep else []
    for d in good[:-keep]:
        shutil.rmtree(os.path.join(saves, d))
    return done


def _named(saves: str) -> List[str]:
    return sorted(d for d in os.listdir(saves) if d.startswith("save_") and os.path.isdir(os.path.join(saves, d))) if os.path.isdir(saves) else []


def next_name(saves: str) -> str:
    return f"save_{1 + max([int(d[5:]) for d in _named(saves) if d[5:].isdigit()] or [0]):08d}"


def faults(save: str) -> List[str]:
    """What is wrong with a sealed folder: [] = every file is there, none more, each as it was written."""
    try:
        with open(os.path.join(save, LIST)) as f:
            want = dict(json.load(f)["files"])
        if not want:
            return [f"{LIST}: names no file"]
        have = set(_files(save)) - {LIST}
    except (OSError, ValueError, KeyError, TypeError) as e:
        return [f"{LIST}: {type(e).__name__}"]

    def wrong(f):
        try:
            return _print(os.path.join(save, f)) != want[f] and "changed"
        except OSError as e:                                      # a bad spot on the drive is damage like any other: the search goes on to the save before it
            return f"cannot be read ({type(e).__name__})"
    return ([f"{f}: missing" for f in sorted(set(want) - have)] + [f"{f}: not on the list" for f in sorted(have - set(want))]
            + [f"{f}: {why}" for f in sorted(have & set(want)) if (why := wrong(f))])


def newest_whole(saves: str) -> Tuple[Optional[str], List[str]]:
    bad = []
    for d in reversed(_named(saves)):
        wrong = faults(os.path.join(saves, d))
        if not wrong:
            return os.path.join(saves, d), bad
        bad.append(f"{d}: {wrong[:3]}")
    return None, bad


def _rescue(ckpt: str) -> Optional[str]:
    """Weights kept without the record that reads them (ASS-049) are in no whole save. They are moved beside the working copy before it is
    replaced, never over another; nothing loads them by itself."""
    lone = os.path.join(ckpt, LONE)
    if not os.path.exists(lone):
        return None
    home = os.path.join(os.path.dirname(os.path.abspath(ckpt)), "rescued")
    os.makedirs(home, exist_ok=True)
    n = 1
    while os.path.exists(to := os.path.join(home, f"{n:04d}_{LONE}")):
        n += 1
    _sync(lone)                                                   # whoever wrote it may not have waited for the drive
    os.rename(lone, to)
    _sync(home)
    _sync(os.path.dirname(home))
    logger.error("whole save: weights saved without their record are kept at %s. They are newer than the save now woken from; a person decides about them", to)
    return to


def wake(saves: str, ckpt: str) -> Optional[str]:
    """Lay the newest whole save out as the folder the loop loads from. No save at all: None (a newborn). Saves, but none whole: refused."""
    save, bad = newest_whole(saves)
    if bad:
        logger.error("whole save: DAMAGED, passed over: %s", bad)
    if save is None:
        if bad:
            raise RuntimeError(f"every save of this brain is damaged; nothing was loaded or written: {bad}")
        return None
    tmp = ckpt.rstrip("/") + ".waking"
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(save, tmp, ignore=shutil.ignore_patterns(LIST))
    _rescue(ckpt)
    shutil.rmtree(ckpt, ignore_errors=True)                       # the working copy: after a kill it may be torn, and all of it is in the save
    os.rename(tmp, ckpt)
    logger.info("whole save: woke from %s, every fingerprint holds", save)
    return save


# ---------------------------------------------------------------------------------------------------------------- what the ordinary save leaves out
def _learner(loop):
    return getattr(loop, "_wm_train", None) or loop.world_model


def rest_of(loop) -> dict:
    wm = _learner(loop)
    return {"wm": loop.world_model.state_dict(), "reward": loop._reward_fingerprint()[0], "wm_opt": wm.optimizer.state_dict(), "wm_updates": int(getattr(wm, "updates", 0)), "wm_frames": int(getattr(loop, "_wm_frames_trained", 0)),
            "planner": getattr(loop, "_planner", None), "drive": getattr(loop, "_wmp", None),
            "random": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                       "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}}


def give_back(loop, path: str) -> None:
    """After the ordinary restore. The random numbers wait until the first decision (`set_random`): building the rest of the brain draws some."""
    d = torch.load(path, map_location=loop.device, weights_only=False)      # written by this brain and fingerprinted; never a file from elsewhere
    wm = _learner(loop)
    if d["reward"] == loop._reward_fingerprint()[0]:              # the ordinary restore leaves the reward predictor newborn at EVERY start (found by G1, 2026-12-26)
        loop.world_model.load_state_dict(d["wm"])
    else:
        logger.warning("whole save: the rewards changed since, so the world model's reward predictor starts anew")
    wm.optimizer.load_state_dict(d["wm_opt"])
    wm.updates, loop._wm_frames_trained = d["wm_updates"], d["wm_frames"]
    if hasattr(loop.world_model, "updates"):
        loop.world_model.updates = d["wm_updates"]
    if d["planner"] is not None:
        loop._whole_planner = d["planner"]
    if d["drive"] is not None and getattr(loop, "_wmp", None) is not None:
        loop._wmp = d["drive"]
        loop._wmp.reset()                                         # it wakes in a new episode: what the older copy was watching is over
    loop._whole_random = d["random"]


def same_settings(woken, asked) -> None:
    """The planner wakes as it was. If the configuration now asks for another one, say so instead of quietly ignoring it."""
    import inspect
    if not hasattr(woken, "settings"):                            # saved before 2026-12-29: only what it kept under the asked names can be compared, as then
        plain = (int, float, str, bool, type(None))
        other = {k: (getattr(woken, k, None), getattr(asked, k)) for k in asked.settings
                 if hasattr(asked, k) and isinstance(getattr(asked, k), plain) and getattr(woken, k, None) != getattr(asked, k)}
        if other:
            raise ValueError(f"whole save: the planner was saved with other settings (saved, asked): {other}")
        logger.warning("whole save: a planner from before 2026-12-29 did not write down its settings; its search and memory size are not compared")
        return
    born = {k: p.default for k, p in inspect.signature(type(asked).__init__).parameters.items()}      # a setting younger than the save: the save lived by its default
    had, want = {**born, **getattr(woken, "settings", {})}, asked.settings
    other = {k: (had[k], want.get(k, "not asked")) for k in sorted(set(had) - {"self", "device"}) if had[k] != want.get(k, "not asked")}
    if other:
        raise ValueError(f"whole save: the planner was saved with other settings (saved, asked): {other}")


def set_random(r: dict) -> None:
    random.setstate(r["python"])
    np.random.set_state(r["numpy"])
    torch.set_rng_state(r["torch"].cpu().to(torch.uint8))
    if r["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu().to(torch.uint8) for x in r["cuda"]])
