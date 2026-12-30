"""Whose diaries are on the drive, and which belong to a brain that no longer lives (GOV-039 section 4).

    python tools/diaries.py list ROOT
    python tools/diaries.py delete ROOT BRAIN --owner-agreed        # one diary, by its full name, after the owner agreed to the list

A brain lives while the folder it is saved in still names it. `keep: true` in a diary's brain.json (the continuing brain) can never be deleted here.
"""
import argparse
import json
import os
import shutil
import sys
import time


def look(root):
    out = []
    for b in sorted(os.listdir(root)):
        p = os.path.join(root, b, "brain.json")
        if not os.path.isfile(p):
            continue
        with open(p) as f:
            who = json.load(f)
        files = [os.path.join(d, x) for d, _, fs in os.walk(os.path.join(root, b)) for x in fs if x.endswith(".dy")]
        try:
            with open(os.path.join(who.get("home") or "/nowhere", "loop_meta.json")) as f:
                lives = json.load(f).get("brain_id") == b
        except (OSError, ValueError):
            lives = False
        out.append({"brain": b, "keep": bool(who.get("keep")), "lives": lives, "gb": sum(map(os.path.getsize, files)) / 1e9,
                    "moments": sum(int(os.path.basename(x)[13:19]) for x in files), "last": max(map(os.path.getmtime, files), default=os.path.getmtime(p))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("list", "delete"))
    ap.add_argument("root")
    ap.add_argument("brain", nargs="?")
    ap.add_argument("--owner-agreed", action="store_true")
    a = ap.parse_args()
    rows = look(a.root)
    if a.cmd == "list":
        for r in rows:
            state = "KEPT FOR LIFE" if r["keep"] else "living" if r["lives"] else "no living brain: ask the owner"
            print(f"{r['brain']}  {r['moments']:>12,} moments  {r['gb']:8.2f} GB  last lived {time.strftime('%Y-%m-%d', time.gmtime(r['last']))}  {state}")
        return 0
    r = next((r for r in rows if r["brain"] == a.brain), None)
    why = ("no such diary" if r is None else "it is kept for life" if r["keep"] else "its brain still lives" if r["lives"] else
           "written to within the last day" if time.time() - r["last"] < 86400 else None if a.owner_agreed else "the owner has not agreed")
    if why:
        print(f"refused: {why}")
        return 2
    shutil.rmtree(os.path.join(a.root, a.brain))
    print(f"deleted {a.brain}: {r['moments']:,} moments, {r['gb']:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
