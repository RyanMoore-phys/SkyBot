#!/usr/bin/env python3
"""Per-channel reward audit from kept runs (GOV-021 WP-30, ASS-027 M-17, RES-012 POL-06, FIX-07, FIX-08). Reads only; development evidence.

    reward_channel_audit.py --runs RUN_DIR [RUN_DIR ...] --out audit.json

For each run's learning.jsonl(.gz), per reward channel: share of the summed positive pay, pay per step, and its change from the first third of the segments to
the last. A flat per-step pay across a run is what FIX-07 predicts of the episodic term; the share says which term the policy is mostly being taught by.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from typing import Dict, Iterable, List


def _open(path: str):
    return gzip.open(path, "rt", encoding="utf-8", errors="replace") if path.endswith(".gz") else open(path, encoding="utf-8", errors="replace")


def segments(path: str) -> List[Dict[str, float]]:
    """One {channel: per-step pay, averaged over streams} per logged segment."""
    out = []
    with _open(path) as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            reward, steps = row.get("reward"), float(row.get("segment_steps") or 0.0)
            if not isinstance(reward, dict) or steps <= 0:
                continue
            total: Dict[str, float] = {}
            # IMP-06 (RES-015 PF-17): the per-stream channels have no episodic line, so `icm_base` hides it. Stream 0's ledger itemises it, one stream's pay per step.
            for k, v in (row.get("ledger_signed") or {}).items():
                if isinstance(v, (int, float)):
                    total[f"ledger0:{k}"] = float(v) / steps
            for channels in reward.values():
                if isinstance(channels, dict):
                    for k, v in channels.items():
                        if isinstance(v, (int, float)):
                            total[k] = total.get(k, 0.0) + float(v) / steps / max(1, len(reward))
            out.append(total)
    return out


def audit(rows: List[Dict[str, float]]) -> Dict:
    if not rows:
        return {"segments": 0}
    names = sorted({k for r in rows for k in r})
    third = max(1, len(rows) // 3)
    first, last = rows[:third], rows[-third:]
    mean = lambda part, k: sum(r.get(k, 0.0) for r in part) / len(part)  # noqa: E731
    pos = sum(max(0.0, mean(rows, k)) for k in names)
    channels = {k: {"per_step": mean(rows, k), "share_of_positive": (max(0.0, mean(rows, k)) / pos if pos > 0 else 0.0),
                    "first_third": mean(first, k), "last_third": mean(last, k)} for k in names}
    return {"segments": len(rows), "channels": channels}


def find_logs(run: str) -> Iterable[str]:
    for dirpath, _, files in os.walk(run):
        for name in sorted(files):
            if name in ("learning.jsonl", "learning.jsonl.gz"):
                yield os.path.join(dirpath, name)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    report = {path: audit(segments(path)) for run in a.runs for path in find_logs(run)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, sort_keys=True)
    print(f"audited {len(report)} logs -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
