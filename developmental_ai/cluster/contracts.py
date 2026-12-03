"""Small allowlisted run contract; see ARC-008 and ASS-022 for release limits."""
import hashlib
import json
import re

PRIORITIES = {"continuous": 0, "normal": 10, "urgent": 100}
NAME = re.compile(r"[a-z][a-z0-9-]{0,39}\Z")
DIGEST = re.compile(r"[a-z0-9][a-z0-9./:_-]*@sha256:[0-9a-f]{64}\Z")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def validate_run(value, urgent=False):
    fields = {"run_id", "image", "commit", "config_sha256", "seed", "environment",
              "priority", "mode", "steps", "segment_seconds", "brain", "world"}
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError("run fields must match the version-1 contract exactly")
    for key in ("run_id", "brain"):
        if not isinstance(value[key], str) or not NAME.fullmatch(value[key]):
            raise ValueError("invalid identifier")
    if not isinstance(value["image"], str) or not DIGEST.fullmatch(value["image"]):
        raise ValueError("image must be pinned by sha256 digest")
    for key, length in (("commit", 40), ("config_sha256", 64)):
        if not isinstance(value[key], str) or not re.fullmatch("[0-9a-f]{%d}" % length, value[key]):
            raise ValueError("invalid provenance hash")
    if value["environment"] not in ("canary", "doom", "minecraft"):
        raise ValueError("unknown environment")
    if value["priority"] not in PRIORITIES or (value["priority"] == "urgent" and not urgent):
        raise ValueError("priority not authorized")
    if value["mode"] not in ("finite", "continuous"):
        raise ValueError("unknown run mode")
    if (value["mode"] == "continuous") != (value["priority"] == "continuous"):
        raise ValueError("continuous mode requires continuous priority")
    for key, low, high in (("seed", 0, 2**31 - 1), ("steps", 1, 10**9),
                           ("segment_seconds", 1, 86400)):
        if type(value[key]) is not int or not low <= value[key] <= high:
            raise ValueError("invalid integer limit")
    world = value["world"]
    if value["environment"] == "minecraft":
        if (not isinstance(world, dict) or set(world) != {"mode", "id"}
                or world["mode"] not in ("resume", "baseline_clone")
                or not isinstance(world["id"], str) or not NAME.fullmatch(world["id"])):
            raise ValueError("Minecraft requires explicit world mode and identifier")
    elif world is not None:
        raise ValueError("world must be null for this environment")
    return json.loads(canonical(value))
