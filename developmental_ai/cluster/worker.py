"""Finite fresh-run wrapper and infrastructure canary; never silently resumes a brain."""
import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import signal
import sys
import time

from .artifacts import commit_generation, hash_file, verify_generation
from .contracts import canonical, validate_run
from .configuration import preflight_doom_assets


def execute(request, segment, generation, work, archive, config, termination):
    request = validate_run(request, urgent=True)
    if request["environment"] not in ("canary", "doom"):
        raise ValueError("environment runtime not yet accepted")
    if request["environment"] != "canary" and (request["mode"] != "finite" or segment != 0):
        raise ValueError("real continuous resume remains gated by checkpoint audit")
    destination = Path(archive) / request["run_id"] / str(segment)
    # After a coordinator restart, never retrain a generation already committed.
    if destination.exists():
        digest = verify_generation(destination)
        meta = json.loads((destination / "manifest.json").read_text())["metadata"]
        if meta != {"request": request, "generation": generation, "segment": segment}:
            raise ValueError("existing archive belongs to another execution")
    else:
        if hash_file(config) != request["config_sha256"]:
            raise ValueError("config digest mismatch")
        if request["environment"] == "doom":
            import yaml
            cfg = yaml.safe_load(Path(config).read_text())
            preflight_doom_assets(cfg)
            if cfg.get("lifelong", {}).get("forever"):
                raise ValueError("finite container cannot use forever config")
            if cfg.get("loop", {}).get("resume_components"):
                raise ValueError("first release accepts explicitly fresh configs only")
        root = Path(work) / request["run_id"] / str(segment)
        root.mkdir(parents=True, exist_ok=False)
        if request["environment"] == "canary":
            (root / "canary.json").write_text(canonical({"segment": segment, "seed": request["seed"]}))
            time.sleep(min(request["segment_seconds"], 30))
        else:
            # Reviewed config is unchanged: ROM paths point at the asset mount;
            # learner state paths remain relative to this isolated workspace.
            command = [sys.executable, "/app/scripts/run.py", "--config", str(config),
                       "--timesteps", str(request["steps"]), "--seed", str(request["seed"]),
                       "--out", str(root / "results")]
            process = subprocess.Popen(command, cwd=root)
            previous = {}
            interrupted = [False]
            def stop(signum, frame):
                interrupted[0] = True
                if process.poll() is None:
                    process.send_signal(signum)
            try:
                for number in (signal.SIGTERM, signal.SIGINT):
                    previous[number] = signal.signal(number, stop)
                code = process.wait()
                if code:
                    raise subprocess.CalledProcessError(code, command)
                if interrupted[0]:
                    raise RuntimeError("interrupted finite run requires recovery; not marked complete")
            finally:
                for number, previous_handler in previous.items():
                    signal.signal(number, previous_handler)
        digest = commit_generation(root, destination,
                                   {"request": request, "generation": generation, "segment": segment})
        if verify_generation(destination) != digest:
            raise ValueError("archive verification failed")
    result = {"verified": True, "run_id": request["run_id"], "segment": segment,
              "generation": generation, "artifact": digest,
              "scope": "artifact_integrity_not_learner_resume"}
    Path(termination).write_text(canonical(result))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--request", required=True)
    ap.add_argument("--segment", type=int, required=True)
    ap.add_argument("--generation", type=int, required=True)
    args = ap.parse_args()
    execute(json.loads(base64.b64decode(args.request, validate=True)), args.segment, args.generation,
            "/work", "/archive", "/config/run.yaml", "/dev/termination-log")


if __name__ == "__main__":
    main()
