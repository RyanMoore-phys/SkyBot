#!/usr/bin/env python3
"""Reader for a dispatched request (tools/reftest/dispatch.py; OPS-012 section 11): print one result file, which must be a
JSON object under the reference-test runs folder, re-serialised (so only JSON reaches the dispatch folder and the log).

    python3 tools/reftest/dispatch_collect.py /srv/openmc/skybot/reftest_20261123/runs/<run>/<file>.json [--root ROOT]
Exit 0 when the file is a JSON object under ROOT, 1 otherwise (with {"complete": false, "error": ...}).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = "/srv/openmc/skybot/reftest_20261123/runs"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--root", default=ROOT)
    a = ap.parse_args(argv)
    p, root = Path(a.path).resolve(), Path(a.root).resolve()
    try:
        if root not in p.parents:
            raise ValueError("outside the runs folder")
        obj = json.loads(p.read_text())
        if not isinstance(obj, dict):
            raise ValueError("not a JSON object")
    except (OSError, ValueError) as e:
        print(json.dumps({"complete": False, "file": p.name, "error": str(e)}))
        return 1
    print(json.dumps({"complete": True, "file": p.name, "result": obj}, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
