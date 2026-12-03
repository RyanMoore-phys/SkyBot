#!/usr/bin/env python3
"""GOV-029 IP-3: record a fixed probe bank from a kept replay of ANOTHER run (never this run's replay).

    python3 tools/probe_bank.py record --replay RUN/brain_universal/replay_buffer/stream_0 --windows 64 --seq 32 --seed 0 \
        --out probe_banks/doom_map01.npz
    python3 tools/probe_bank.py info probe_banks/doom_map01.npz

Then set `world_model.probe_bank: <path>` in the overlay; the loop prints `infra/probe_bank:` every segment.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from developmental_ai.world_model import probe_bank as PB  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--replay", required=True, help="a ReplayBuffer.save directory from a DIFFERENT run")
    r.add_argument("--windows", type=int, default=64)
    r.add_argument("--seq", type=int, default=32)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", required=True)
    n = sub.add_parser("record-npz", help="from a recorded-play file (obs, act, ep; tools/learning_ladder.py collect)")
    n.add_argument("--npz", required=True)
    n.add_argument("--held", type=float, default=0.15, help="the last share of episodes, the ones wm_pilot never trains on")
    n.add_argument("--windows", type=int, default=64)
    n.add_argument("--seq", type=int, default=32)
    n.add_argument("--seed", type=int, default=0)
    n.add_argument("--out", required=True)
    i = sub.add_parser("info")
    i.add_argument("bank")
    a = ap.parse_args(argv)
    if a.cmd == "record":
        bank = PB.record(a.replay, a.windows, a.seq, a.seed)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        PB.save(bank, a.out)
        print(f"probe bank: {bank['observations'].shape[0]} windows x {a.seq} rows -> {a.out}")
        return 0
    import numpy as np
    if a.cmd == "record-npz":
        # the same window and encoding rules as the pilot (tools/rssm_size_experiment.py), from held-out episodes only
        from tools import rssm_size_experiment as X
        d = np.load(a.npz)
        obs, act, ep = d["obs"], d["act"], d["ep"]
        eps = np.unique(ep)
        held = set(eps[-max(1, int(round(len(eps) * a.held))):].tolist())
        starts = X.windows(ep, a.seq, held)
        pick = np.sort(np.random.default_rng(a.seed).choice(starts, min(a.windows, len(starts)), replace=False))
        o, ac, r, c = X.make_batch(obs, act, pick, a.seq, "cpu")
        bank = {"observations": o.numpy(), "actions": ac.numpy(), "rewards": r.numpy(), "continues": c.numpy(),
                "starts": pick.astype(np.int64)}
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        PB.save(bank, a.out)
        print(f"probe bank: {len(pick)} windows x {a.seq} rows from {len(held)} held-out episodes -> {a.out}")
        return 0
    with np.load(a.bank) as z:
        for k in z.files:
            print(f"  {k}: {z[k].shape} {z[k].dtype}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
