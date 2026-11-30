#!/usr/bin/env python3
"""GOV-030 AF-13 / ASS-034 Amendment 11: is the event store carried losslessly across legs (games, relaunches) by the real trainer?

Reads a tour's result.json (tools/brain_portability.py; each leg's "events" counters) and the store file it left:
  * every leg trained, and at least one carry is of a non-empty store (a leg may write no record: the first local run's hazard
    leg wrote none in 512 decisions, so "records after the first leg" was the wrong condition);
  * each later leg LOADED exactly what the previous leg saved: loaded == previous stored, loaded_digest == previous digest;
  * nothing was refused on the way (load_refused == 0 in every leg);
  * the final file is refused cleanly by a brain with another latent width (on a copy): nothing loaded, one refusal, the file
    moved aside, nothing raised.
Writes check.json; exit 0 only when all hold.

    python3 tools/event_carry_check.py --result RUN/result.json --store STORE.json --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def check(result: dict, store: str) -> dict:
    from developmental_ai.memory.event_store import EventStore
    legs = [x for x in result.get("legs", []) if "game" in x]
    ev = [x.get("events") or {} for x in legs]
    out = {"legs": len(legs), "trained": [x.get("trained") for x in legs],
           "stored": [e.get("stored") for e in ev], "loaded": [e.get("loaded") for e in ev],
           "load_refused": [e.get("load_refused") for e in ev]}
    carried = [ev[i].get("loaded") == ev[i - 1].get("stored") and ev[i].get("loaded_digest") == ev[i - 1].get("digest")
               for i in range(1, len(ev))]
    out["carried"] = carried
    width = ev[-1].get("latent_dim") if ev else None
    refuse = None
    if width is not None and os.path.exists(store):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "store.json")
            shutil.copy(store, p)
            try:
                s = EventStore(path=p, latent_dim=int(width) + 1)
                refuse = len(s) == 0 and s.load_refused == 1 and not os.path.exists(p) and os.path.exists(p + ".refused.0")
            except Exception as exc:   # a crash is a failure of the contract, recorded
                refuse = False
                out["refuse_error"] = repr(exc)
    out["other_width_refused"] = refuse
    out["pass"] = bool(len(legs) >= 2 and all(t is True for t in out["trained"]) and any((x or 0) > 0 for x in out["loaded"][1:])
                       and carried and all(carried) and all((r or 0) == 0 for r in out["load_refused"]) and refuse is True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        res = json.load(open(a.result))
    except (OSError, ValueError) as exc:
        print(f"CHECK FAIL: no result: {exc!r}")
        return 1
    out = check(res, a.store)
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "check.json"), "w"), indent=1)
    print(json.dumps(out))
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
