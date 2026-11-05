#!/usr/bin/env python3
"""Write EXPERIMENT_MANIFEST.json for an immutable RSSM program snapshot (ASS-026 RX-20).

    python tools/rssm_snapshot_manifest.py SNAPSHOT_DIR --protocol TEXT --revision N [--parent OLD_SNAPSHOT_DIR]

Lists every file by SHA256. What the engine writes at run time is not code and is never listed: one such file on the list stopped
the whole program on 2026-10-31. The manifest's own digest is what tools/rssm_experiment_program.py verify() recomputes.
"""
from __future__ import annotations
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
RUNTIME_ARTIFACTS = {"_vizdoom.ini", "_vizdoom"}
SKIP_NAMES = {"EXPERIMENT_MANIFEST.json"}


def listed(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__" and not os.path.islink(os.path.join(dirpath, d))
                             and d not in RUNTIME_ARTIFACTS)
        for name in sorted(filenames):
            path = Path(dirpath, name)
            if name in RUNTIME_ARTIFACTS or name in SKIP_NAMES or name.endswith(".pyc") or path.is_symlink():
                continue
            yield path


def build(root, protocol, revision, parent=None):
    root = Path(root).resolve()
    files = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in listed(root)}
    snapshot = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    manifest = {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "files": files, "protocol": protocol,
                "revision": revision, "snapshot": snapshot}
    if parent:
        old = json.loads((Path(parent) / "EXPERIMENT_MANIFEST.json").read_text())
        manifest.update(parent=str(parent), parent_manifest=old["snapshot"])
    (root / "EXPERIMENT_MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root")
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--revision", type=int, required=True)
    ap.add_argument("--parent")
    a = ap.parse_args(argv)
    m = build(a.root, a.protocol, a.revision, a.parent)
    print(f"manifest {m['snapshot']} over {len(m['files'])} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
