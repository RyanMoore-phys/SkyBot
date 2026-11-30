"""GOV-029 IP-3 / GOV-030 step 0.5: a fixed probe bank, recorded once, never in the replay, scored every segment.

The live `fresh=` reading scores each stream's NEWEST window, so it moves with what the agent happens to be doing and with
every replay change (ASS-033 A-03). A probe bank is a fixed set of windows from a DIFFERENT run (a kept replay of a finished
run, saved by ReplayBuffer.save), so by construction it is never in this run's replay and never trained on. Scoring uses
WorldModel.fresh_both_ways (no grad, a forked random stream, cached statistics restored; GOV-029 IP-1), so the measurement
leaves training untouched and reads both ways around episode starts.

record(dir, windows, seq_len, seed) -> bank (numpy); save / load; score(model, bank) -> means of reset, roll, z_reset, z_roll.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional

import numpy as np

KEYS = ("observations", "actions", "rewards", "continues")


def record(replay_dir: str, windows: int = 64, seq_len: int = 32, seed: int = 0) -> Dict[str, np.ndarray]:
    """Pick `windows` windows of `seq_len` rows from a saved replay (ReplayBuffer.save layout), uniformly over the valid
    starts, without any restart row inside (a restart is a stream rebuild, not an episode). Episode ends may lie inside;
    fresh_both_ways reads them both ways."""
    with open(os.path.join(replay_dir, "manifest.json")) as fh:
        meta = json.load(fh)
    n, start = int(meta["n"]), int(meta.get("start", 0))
    col = lambda k: np.load(os.path.join(replay_dir, k + ".npy"), mmap_mode="r")  # noqa: E731
    obs, act, rew, done = col("observations"), col("actions"), col("rewards"), col("dones")
    rst = col("restarts") if os.path.exists(os.path.join(replay_dir, "restarts.npy")) else np.zeros(n, np.float32)
    starts = [s for s in range(start, n - seq_len + 1) if not np.any(np.asarray(rst[s + 1:s + seq_len]) > 0.5)]
    if not starts:
        raise ValueError(f"{replay_dir}: no window of {seq_len} rows")
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(np.asarray(starts), size=min(int(windows), len(starts)), replace=False))
    scale = 1.0 / 255.0 if bool(meta.get("obs_uint8")) else 1.0
    a = np.asarray(act)
    if a.ndim == 1:                                              # an index column: one-hot it at the stored width
        a = np.eye(int(meta["action_dim"]), dtype=np.float32)[a.astype(np.int64)]
    bank = {"observations": np.stack([np.asarray(obs[s:s + seq_len], np.float32) * scale for s in pick]),
            "actions": np.stack([a[s:s + seq_len].astype(np.float32) for s in pick]),
            "rewards": np.stack([np.asarray(rew[s:s + seq_len], np.float32) for s in pick]),
            "continues": np.stack([1.0 - np.asarray(done[s:s + seq_len], np.float32) for s in pick]),
            "starts": pick.astype(np.int64)}
    if os.path.exists(os.path.join(replay_dir, "proprio.npy")):
        p = col("proprio")
        bank["proprio"] = np.stack([np.asarray(p[s:s + seq_len], np.float32) for s in pick])
    return bank


def save(bank: Dict[str, np.ndarray], path: str) -> None:
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **bank)
    os.replace(tmp, path)


def load(path: str, device=None) -> Dict:
    import torch
    with np.load(path) as z:
        out = {k: torch.as_tensor(z[k]) for k in z.files if k != "starts"}
    return {k: (v.to(device) if device is not None else v) for k, v in out.items()}


def score(model, bank: Dict, chunk: int = 8) -> Optional[Dict[str, float]]:
    """Means over the bank of WorldModel.fresh_both_ways, in chunks of `chunk` windows. None if the bank is empty."""
    n = int(bank["observations"].shape[0])
    if n == 0:
        return None
    acc = {"reset": 0.0, "roll": 0.0, "z_reset": 0.0, "z_roll": 0.0, "starts": 0, "windows": 0}
    for i in range(0, n, chunk):
        sl = slice(i, min(n, i + chunk))
        f = model.fresh_both_ways(bank["observations"][sl], bank["actions"][sl], bank["rewards"][sl],
                                  bank["continues"][sl], proprio=(bank["proprio"][sl] if "proprio" in bank else None))
        k = sl.stop - sl.start
        for key in ("reset", "roll", "z_reset", "z_roll"):
            acc[key] += float(f[key]) * k
        acc["starts"] += int(f["starts"])
        acc["windows"] += k
    for key in ("reset", "roll", "z_reset", "z_roll"):
        acc[key] /= acc["windows"]
    return acc
