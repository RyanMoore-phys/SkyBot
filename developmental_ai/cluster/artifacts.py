"""Immutable, hash-verified local generations. Not a claim of learner completeness."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from .contracts import NAME, canonical, fingerprint


def hash_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory(root):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("artifact root must be a real directory")
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("symlinks forbidden in generations")
        if path.is_file() and path != root / "manifest.json":
            files[path.relative_to(root).as_posix()] = hash_file(path)
        elif not path.is_dir() and path != root / "manifest.json":
            raise ValueError("special files forbidden")
    if not files:
        raise ValueError("empty generation")
    return files


def commit_generation(source, destination, metadata):
    if Path(source).is_symlink():
        raise ValueError("symlink source forbidden")
    source, destination = Path(source).resolve(), Path(destination).absolute()
    if source == destination or source in destination.parents:
        raise ValueError("destination must be outside source")
    if destination.exists():
        raise ValueError("generation already exists")
    original = inventory(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=destination.parent))
    try:
        shutil.copytree(source, staging, dirs_exist_ok=True, symlinks=True)
        if inventory(staging) != original or inventory(source) != original:
            raise ValueError("source changed during snapshot")
        manifest = {"schema": 1, "metadata": metadata, "files": original}
        (staging / "manifest.json").write_text(canonical(manifest))
        for path in staging.rglob("*"):
            if path.is_file():
                with path.open("rb") as stream:
                    os.fsync(stream.fileno())
        os.rename(staging, destination)
        fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        return fingerprint(manifest)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def verify_generation(root):
    root = Path(root)
    if (root / "manifest.json").is_symlink():
        raise ValueError("symlink manifest forbidden")
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("schema") != 1 or inventory(root) != manifest.get("files"):
        raise ValueError("generation verification failed")
    return fingerprint(manifest)


def prepare_world(root, mode, ident, run_id):
    if mode not in ("resume", "baseline_clone") or not all(NAME.fullmatch(x) for x in (ident, run_id)):
        raise ValueError("invalid world selection")
    root = Path(root).resolve()
    source = root / ("worlds" if mode == "resume" else "baselines") / ident
    if not source.resolve().is_relative_to(root):
        raise ValueError("world escapes storage")
    verify_generation(source)
    if mode == "resume":
        return source  # caller must hold the world writer lock before use
    destination = root / "worlds" / run_id
    meta = {"baseline": ident, "run_id": run_id}
    if destination.exists():
        # A retry after a crash that happened AFTER the commit must not become a permanent refusal (CL-19): accept the clone only if it
        # verifies and was made from this baseline for this run; anything else stays an error.
        verify_generation(destination)
        if json.loads((destination / "manifest.json").read_text()).get("metadata") != meta:
            raise ValueError("existing world belongs to another selection")
        return destination
    commit_generation(source, destination, meta)
    return destination
