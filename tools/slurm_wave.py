#!/usr/bin/env python3
"""Run a CPU harness wave of tools/portability_wave.py on the Slurm cluster (owner 2026-11-21: "use slurm for dividing these 40
jobs and any future jobs between main and this slurm cluster ... use all three machine"; owner 2026-11-23: "build it and queue it
after the seeds. Care not to schedule certain tasks to node2, just specific nontorch ones"; OPS-012, ASS-013 sections 40 and 41).

ONE SLURM JOB PER SEED GROUP. Every job of a wave that shares a seed (the arms and the A/A twin of that seed) runs inside ONE
Slurm job, so each paired comparison is made on one machine: the machines differ in CPU, Python (3.14 on the cluster nodes,
3.10 on `main`) and torch build, and a CPU tour is deterministic per machine, so mixing machines inside a pair would add a
machine effect to the difference. A retried group re-runs ALL its jobs on one machine (its earlier results are removed first),
so a seed's results always come from one machine; `campaign` checks that before it hands the results to the stage.

A group runs in node-local scratch (~/.skybot_slurm_scratch/<wave>_<seed>_<slurm job id>), from a LOCAL COPY of the code tree
(nothing during a run reads or writes NFS except a small progress mirror), with the tree's OWN job runner
(`portability_wave.run`, imported from the copy) on EXACTLY the group's jobs. (`portability_wave.py --only` matches by prefix:
`tour_s1` also selects `tour_s10`, so it is not used.) Its job folders, their stdout files and its progress file are then copied
to the run folder on the shared NFS storage (<root>/wave/...). The scratch is removed when every job folder was copied.

    python tools/slurm_wave.py plan      WAVE --code TREE --root RUNDIR                 # list the groups, submit nothing
    python tools/slurm_wave.py submit    WAVE --code TREE --root RUNDIR [--after JOBID] [--cpus 4] [--mem 5800] [--par 2]
    python tools/slurm_wave.py group     WAVE --code TREE --root RUNDIR --key SEED      # what one Slurm job runs
    python tools/slurm_wave.py preflight WAVE --code TREE --root RUNDIR                 # a short real job on this node
    python tools/slurm_wave.py status    --root RUNDIR
    python tools/slurm_wave.py campaign  WAVE --code SNAPSHOT --out STAGE/wave --name STAGE_ID   # a campaign wave stage, on main

`campaign` is what the campaign driver runs on `main` in place of `portability_wave.py WAVE --out ... --par 3`. It copies the
snapshot to the share (verified by digest, never overwritten), submits one Slurm job per seed group (each group first runs the
node's PRE-FLIGHT, a short real job of the wave, once per node and wave; a node that fails it is left out of the wave and the
group goes elsewhere without using up its retry; when every node fails, every group fails and so does the stage)
(node2 excluded: it lacks AVX2/FMA, ~2.7 x slower and SIGILL at start-up, owner 2026-11-22), retries a failed group once (the
node it failed on excluded; at one job at a time and less memory when it was killed for memory), keeps the stage's progress
file in the wave format the board reads, copies the results back into the stage's own wave folder, and exits as
portability_wave does: 0 when every job left a result, else 1. It resumes from its state file after a restart, and cancels its
Slurm jobs when the stage is stopped. Slurm commands go to the submit host (`skybot`) over ssh; `main` has no Slurm client.

The Python a group uses: SKYBOT_PY if set, else /workspace/devai/venv_mc/bin/python on `main`, else the shared environment
<nfs>/venv/bin/python. Contracts: tests/campaign/_slurm_wave_smoke.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

NFS = os.environ.get("SKYBOT_NFS", "/srv/openmc/skybot")
MAIN_PY = "/workspace/devai/venv_mc/bin/python"
MAX_TIME = "7-00:00:00"          # the partition's maximum; its DEFAULT (1 h) would kill a group (no task limits, owner 2026-11-04)
TORCH_EXCLUDE = ("node2",)       # owner 2026-11-22: node2 runs no torch wave (no AVX2/FMA; SIGILL at start-up)
TS = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ ")


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _pw(code):
    """The tree's own wave module (its jobs and its runner, never this tool's)."""
    sys.path.insert(0, os.path.join(code, "tools"))
    import portability_wave as PW   # noqa: E402
    return PW


def _jobs(code, wave):
    return _pw(code).jobs(wave)


def seed_of(job):
    """The pairing key: the job's seed, with the A/A twin's offset removed (the twin runs at seed + 1000 but pairs with seed)."""
    args = job[1]
    if "--seed" not in args:
        return "noseed"
    s = int(args[args.index("--seed") + 1])
    return str(s - 1000 if job[0].split("/", 1)[0].endswith("_aa") and s > 1000 else s)


def groups(jobs):
    out = {}
    for j in jobs:
        out.setdefault(seed_of(j), []).append(j[0])
    return out


def py_select_shell():
    """The batch script's choice of Python, in bash (the node decides at run time, not the submit host)."""
    return ("h=$(hostname); if [ -n \"${SKYBOT_PY:-}\" ]; then echo \"$SKYBOT_PY\"; elif [ \"$h\" = main ] && [ -x " + MAIN_PY + " ]; "
            "then echo " + MAIN_PY + "; else echo " + os.path.join(NFS, "venv", "bin", "python") + "; fi")


def batch_script(wave, code, root, key, par, tool=None, header=(), extra=""):
    me = tool or os.path.join(code, "tools", "slurm_wave.py")
    return "\n".join(["#!/bin/bash",
                      f"#SBATCH --job-name=sw_{wave}_{key}",
                      f"#SBATCH --output={root}/slurm/{wave}_{key}_%j.out"]
                     + [f"#SBATCH {h}" for h in header] + [
        "set -u",
        f"PY=$({py_select_shell()})",
        f"exec nice -n 10 \"$PY\" {shlex.quote(me)} group {shlex.quote(wave)} --code {shlex.quote(code)} --root {shlex.quote(root)} "
        f"--key {shlex.quote(key)} --par {par}{extra}",
        ""])


def cmd_plan(a):
    g = groups(_jobs(a.code, a.wave))
    for k, v in g.items():
        print(k, len(v), " ".join(v))
    print(len(g), "groups,", sum(len(v) for v in g.values()), "jobs")
    return 0


def cmd_submit(a, run=subprocess.run):
    g = groups(_jobs(a.code, a.wave))
    os.makedirs(os.path.join(a.root, "slurm"), exist_ok=True)
    os.makedirs(os.path.join(a.root, "wave"), exist_ok=True)
    ids = {}
    for key in g:
        sp = os.path.join(a.root, "slurm", f"{a.wave}_{key}.sbatch")
        # the request is ALSO written into the script, so a hand resubmission of it keeps it (2026-11-23: a bare
        # `sbatch <script>` got Slurm's 1 GB default and every job was killed for memory within 26 s; ASS-013 section 40)
        hdr = [f"--cpus-per-task={a.cpus}", f"--mem={a.mem}", "--nodes=1", "--ntasks=1", f"--time={a.time}"]
        open(sp, "w").write(batch_script(a.wave, a.code, a.root, key, a.par, header=hdr))
        cmd = ["sbatch", "--parsable"] + hdr
        if a.after:
            cmd.append(f"--dependency=afterok:{a.after}")
        r = run(cmd + [sp], capture_output=True, text=True)
        if r.returncode != 0:
            print(f"SUBMIT FAIL {key}: {r.stderr.strip()}")
            return 1
        ids[key] = r.stdout.strip().split(";")[0]
    rec = {"wave": a.wave, "code": a.code, "root": a.root, "submitted": utc(),
           "after": a.after, "cpus": a.cpus, "mem": a.mem, "par": a.par, "time": a.time, "groups": {k: {"jobs": g[k], "slurm": ids[k]} for k in g}}
    json.dump(rec, open(os.path.join(a.root, f"submitted_{a.wave}.json"), "w"), indent=1)
    print(json.dumps({k: v["slurm"] for k, v in rec["groups"].items()}))
    return 0


def nodename():
    """The Slurm node this runs on (Slurm sets SLURMD_NODENAME in every job; the host name otherwise)."""
    return os.environ.get("SLURMD_NODENAME") or socket.gethostname()


def _torch_version():
    try:                                               # never `import torch` here: it would add ~0.4 GB to the group's memory
        from importlib.metadata import version
        return version("torch")
    except Exception:                                  # noqa: BLE001
        return None


def _local_copy(code, scratch, on_share=False):
    if on_share:
        return code
    dst = os.path.join(scratch, "code")
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    shutil.copytree(code, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", ".git"))
    return dst


def _mirror(src, dst, stop, every=30.0):
    """Copy the group's progress file to the share every `every` s until `stop` is set (the stage's live progress)."""
    while not stop.wait(every):
        try:
            if os.path.exists(src):
                shutil.copy(src, dst + ".tmp")
                os.replace(dst + ".tmp", dst)
        except OSError:
            pass


def _run_one(PW, job, out):
    """One job; an exception in the runner counts as a missing result for THAT job only (the others are still copied)."""
    try:
        return bool(PW.run(job, out, sys.executable))
    except Exception as e:                             # noqa: BLE001
        with open(os.path.join(out, "progress.txt"), "a") as f:
            f.write(f"{utc()} {job[0]} rc=-1 result=NO runner error {type(e).__name__}: {e}\n")
        return False


def run_exact(code, wave, names, out, par, env_over=None):
    """Run EXACTLY `names` with the tree's own runner, as portability_wave's main does (START line, `par` at a time, DONE line)."""
    PW = _pw(code)
    want = set(names)
    js = [j for j in PW.jobs(wave) if j[0] in want]
    if env_over:
        js = [(n, args, dict(e, **{k: v for k, v in env_over.items() if k in e or k in ("PORT_SEGS", "PORT_SEG")})) for n, args, e in js]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "progress.txt"), "a") as f:
        f.write(f"{utc()} START {wave}: {len(js)} jobs, {par} at a time\n")
    with ThreadPoolExecutor(max(1, par)) as ex:
        got = list(ex.map(lambda j: _run_one(PW, j, out), js))
    with open(os.path.join(out, "progress.txt"), "a") as f:
        f.write(f"{utc()} DONE results={sum(got)} missing={len(got) - sum(got)}\n")
    return len(js), sum(got)


def cmd_group(a):
    jid = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    scratch = os.path.join(os.path.expanduser("~"), ".skybot_slurm_scratch", f"{a.wave}_{a.key}_{jid}")
    os.makedirs(scratch, exist_ok=True)
    t0 = time.time()
    host = {"host": nodename(), "python": sys.version.split()[0], "executable": sys.executable,
            "slurm_job": jid, "start": utc(), "torch": _torch_version(), "par": a.par}
    # the node's own disk, not NFS, during the run (owner 2026-11-21: "please don't limit the speeds through placing in the
    # NFS"): the code tree is copied to the scratch first; only the results (and a small progress mirror) go to the share
    code = _local_copy(a.code, scratch, a.code_on_share)
    host["code_local"] = code != a.code
    # the job list AND the runner come from the LOCAL copy: portability_wave is imported once per process and its ROOT (the tree
    # every job runs) is that module's own folder, so importing it from the share first would run every job from NFS (review
    # finding 4, 2026-11-23)
    names = groups(_jobs(code, a.wave))[a.key]
    host["jobs"] = names
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["PYTHONPATH"] = code
    scratch_out = os.path.join(scratch, "out")
    pdir = os.path.join(a.root, "progress")
    os.makedirs(pdir, exist_ok=True)
    if not getattr(a, "no_preflight", False):
        # THE NODE'S PRE-FLIGHT, once per node and wave, before any real job of the wave runs here: the wave's first job, one
        # 32-decision segment a leg (Python, torch build, CPU and tree all exercised; ~30 s). Run inside the group, not as a
        # separate step the wave waits on (2026-11-23: a separate pre-flight queued behind a busy node held the whole wave).
        pf = preflight_node(code, a.wave, a.root, scratch)
        host["preflight"] = pf.get("ok")
        if not pf.get("ok"):
            host.update(end=utc(), seconds=round(time.time() - t0), rc=4, copied=[], preflight_failed=True, error=pf.get("error"))
            json.dump(host, open(os.path.join(pdir, f"{a.wave}_{a.key}.host.json"), "w"), indent=1)
            print(json.dumps(host))
            return 4
    os.makedirs(scratch_out, exist_ok=True)
    stop = threading.Event()
    th = threading.Thread(target=_mirror, args=(os.path.join(scratch_out, "progress.txt"), os.path.join(pdir, f"{a.wave}_{a.key}.txt"), stop),
                          daemon=True)
    th.start()
    try:
        n, ok = run_exact(code, a.wave, names, scratch_out, a.par, env_over=SHORT if getattr(a, "short", False) else None)
        rc = 0 if n == ok == len(names) else 1
    finally:
        stop.set()
        th.join(timeout=120)
    dst = os.path.join(a.root, "wave")
    copied = []
    for nm in names:
        src = os.path.join(scratch_out, nm)
        if os.path.isfile(os.path.join(src, "result.json")):
            d = os.path.join(dst, nm)
            if os.path.isdir(d):
                shutil.rmtree(d)
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copytree(src, d, symlinks=True)
            if os.path.isfile(src + ".stdout"):
                shutil.copy(src + ".stdout", d + ".stdout")
            json.dump(host, open(os.path.join(d, "host.json"), "w"), indent=1)
            copied.append(nm)
    if os.path.exists(os.path.join(scratch_out, "progress.txt")):
        fin = os.path.join(pdir, f"{a.wave}_{a.key}.txt")
        shutil.copy(os.path.join(scratch_out, "progress.txt"), fin + ".final.tmp")
        os.replace(fin + ".final.tmp", fin)
    host.update(end=utc(), seconds=round(time.time() - t0), rc=rc, copied=copied)
    json.dump(host, open(os.path.join(pdir, f"{a.wave}_{a.key}.host.json"), "w"), indent=1)
    if len(copied) == len(names):
        shutil.rmtree(scratch, ignore_errors=True)       # kept when anything is missing, for the post-mortem
    print(json.dumps(host))
    return rc if len(copied) == len(names) else (rc or 3)


SHORT = {"PORT_SEGS": "1", "PORT_SEG": "32", "PORT_HELD_SEGS": "1"}


def preflight_node(code, wave, root, scratch):
    """Run the node's pre-flight unless <root>/preflight/<node>.json already says it passed; return that record."""
    host = nodename()
    p = os.path.join(root, "preflight", f"{host}.json")
    try:
        rec = json.load(open(p))
        if rec.get("ok"):
            return rec
    except (OSError, ValueError):
        pass
    t0 = time.time()
    rec = {"host": host, "python": sys.version.split()[0], "torch": _torch_version(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
           "start": utc()}
    ok = False
    out = os.path.join(scratch, "preflight_out")
    try:
        first = _pw(code).jobs(wave)[0][0]
        rec["job"] = first
        n, got = run_exact(code, wave, [first], out, 1, env_over=SHORT)
        ok = n == 1 and got == 1
        try:
            rec["progress"] = open(os.path.join(out, "progress.txt")).read().splitlines()[-2:]
        except OSError:
            pass
    except Exception as e:                             # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
    rec.update(ok=ok, seconds=round(time.time() - t0), end=utc())
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(rec, open(p + f".{os.getpid()}.tmp", "w"), indent=1)
    os.replace(p + f".{os.getpid()}.tmp", p)
    shutil.rmtree(out, ignore_errors=True)
    return rec


def cmd_preflight(a):
    """The node's pre-flight on its own (by hand): a short real job of the wave here. 0 when the job left a result."""
    jid = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    scratch = os.path.join(os.path.expanduser("~"), ".skybot_slurm_scratch", f"preflight_{a.wave}_{jid}")
    os.makedirs(scratch, exist_ok=True)
    code = _local_copy(a.code, scratch, a.code_on_share)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["PYTHONPATH"] = code
    p = os.path.join(a.root, "preflight", f"{nodename()}.json")
    if os.path.exists(p):
        os.remove(p)
    rec = preflight_node(code, a.wave, a.root, scratch)
    if rec.get("ok"):
        shutil.rmtree(scratch, ignore_errors=True)
    print(json.dumps(rec))
    return 0 if rec.get("ok") else 1


def cmd_status(a):
    sub = [json.load(open(os.path.join(a.root, f))) for f in sorted(os.listdir(a.root)) if f.startswith("submitted_")]
    done = {}
    pd = os.path.join(a.root, "progress")
    for f in (os.listdir(pd) if os.path.isdir(pd) else []):
        if f.endswith(".host.json"):
            h = json.load(open(os.path.join(pd, f)))
            done[f[:-len(".host.json")]] = (h.get("host"), h.get("rc"), h.get("seconds"))
    q = subprocess.run(["squeue", "-h", "-o", "%i %T %N %j"], capture_output=True, text=True).stdout if shutil.which("squeue") else ""
    for s in sub:
        for k, g in s["groups"].items():
            tag = f"{s['wave']}_{k}"
            line = next((ln for ln in q.splitlines() if ln.split()[0] == g["slurm"]), None)
            print(tag, g["slurm"], ("done " + str(done[tag])) if tag in done else (line or "not in queue, no result"))
    sp = os.path.join(a.root, "dispatch.json")
    if os.path.exists(sp):
        st = json.load(open(sp))
        for k, g in st.get("groups", {}).items():
            print(f"{st['wave']}_{k}", g.get("status"), "attempt", g.get("attempt"), "slurm", g.get("slurm"), "node", g.get("node"))
    return 0


# --------------------------------------------------------------------------------------------------------------------------
# campaign: a campaign wave stage, run on `main`, dispatched to the cluster


def tree_digest(path):
    """sha256 over the tree's relative paths and contents (symlinks by their target), __pycache__ and ._* left out."""
    if not os.path.isdir(path):                          # os.walk of a missing path yields nothing: never digest "nothing"
        raise FileNotFoundError(path)
    h = hashlib.sha256()
    for dp, dns, fns in os.walk(path):
        links = sorted(d for d in dns if os.path.islink(os.path.join(dp, d)))
        dns[:] = sorted(d for d in dns if d not in ("__pycache__", ".git") and d not in links)
        for fn in sorted(set(fns) | set(links)):
            if fn.startswith("._"):
                continue
            p = os.path.join(dp, fn)
            rel = os.path.relpath(p, path)
            h.update(rel.encode() + b"\0")
            if os.path.islink(p):
                h.update(b"L" + os.readlink(p).encode())
            else:
                with open(p, "rb") as f:
                    for b in iter(lambda: f.read(1 << 20), b""):
                        h.update(b)
            h.update(b"\0")
    return h.hexdigest()


class SshSlurm:
    """Slurm, and reads/writes of the share that must be authoritative, through the submit host: `main` has no Slurm client, and
    its NFS client can miss for up to a minute a file another node just wrote (found 2026-11-23), so anything a decision rests on
    (a group's host record, its results, its progress) is read through the host whose local disk the share is."""

    def __init__(self, host, log):
        self.host, self.log = host, log

    def _ssh(self, remote, stdin=subprocess.DEVNULL, timeout=600, text=True):
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "LogLevel=ERROR", self.host, remote]
        return subprocess.run(cmd, stdin=stdin, capture_output=True, text=text, timeout=timeout)

    def nodes(self):
        r = self._ssh("scontrol show node -o")
        if r.returncode != 0:
            raise RuntimeError(f"scontrol: {r.stderr.strip()}")
        out = {}
        for ln in r.stdout.splitlines():
            kv = dict(re.findall(r"(\w+)=(\S+)", ln))
            if "NodeName" in kv:
                out[kv["NodeName"]] = {"cpus": int(kv.get("CPUTot", 0)), "mem": int(kv.get("RealMemory", 0)),
                                       "spec": int(kv.get("MemSpecLimit", 0) or 0), "state": kv.get("State", "")}
        return out

    def sbatch(self, script_path, opts):
        r = self._ssh("sbatch --parsable " + " ".join(shlex.quote(o) for o in opts) + " " + shlex.quote(script_path))
        if r.returncode != 0:
            raise RuntimeError(f"sbatch: {r.stderr.strip()}")
        return r.stdout.strip().split(";")[0]

    def queue(self):
        r = self._ssh("squeue -h -u $(id -un) -o '%i %T %N'")
        if r.returncode != 0:
            raise RuntimeError(f"squeue: {r.stderr.strip()}")
        return {p[0]: (p[1], p[2] if len(p) > 2 else "") for p in (ln.split() for ln in r.stdout.splitlines()) if p}

    def read(self, path):
        r = self._ssh(f"cat {shlex.quote(path)}")
        if r.returncode != 0:
            raise RuntimeError(f"cat {path}: {r.stderr.strip()}")
        return r.stdout

    def read_json_many(self, paths):
        """{path: parsed JSON, or None when missing or unreadable}, in one round trip."""
        prog = ("import json,sys\nout={}\nfor p in sys.argv[1:]:\n    try:\n        out[p]=json.load(open(p))\n"
                "    except Exception:\n        out[p]=None\nprint(json.dumps(out))")
        r = self._ssh("python3 -c " + shlex.quote(prog) + " " + " ".join(shlex.quote(p) for p in paths))
        if r.returncode != 0:
            raise RuntimeError(f"read: {r.stderr.strip()}")
        return json.loads(r.stdout)

    def get_tree(self, root, names, dst):
        """Stream root/<name> (and root/<name>.stdout when present) for every name into dst, through the share's host."""
        sel = " ".join(shlex.quote(n) for n in names)
        remote = (f"cd {shlex.quote(root)} && for n in {sel}; do echo \"$n\"; [ -f \"$n.stdout\" ] && echo \"$n.stdout\"; done "
                  f"| tar -cf - -T -")
        os.makedirs(dst, exist_ok=True)
        ssh = subprocess.Popen(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "LogLevel=ERROR", self.host, remote],
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        untar = subprocess.run(["tar", "-C", dst, "-xf", "-"], stdin=ssh.stdout, capture_output=True)
        ssh.stdout.close()
        err = ssh.stderr.read().decode(errors="replace")
        ssh.wait()
        if ssh.returncode != 0 or untar.returncode != 0:
            raise RuntimeError(f"copy from the share failed: {err.strip()} {untar.stderr.decode(errors='replace').strip()}")

    def exclude(self, jid, nodes):
        self._ssh(f"scontrol update jobid={shlex.quote(jid)} ExcNodeList={shlex.quote(','.join(nodes))}")

    def scancel(self, ids):
        if ids:
            self._ssh("scancel " + " ".join(shlex.quote(i) for i in ids))

    def put_tree(self, src, dst):
        """Stream `src` to `dst` on the share (a temporary name, then a rename: never a half-written tree under `dst`)."""
        parent = os.path.dirname(dst)
        base = os.path.basename(os.path.normpath(src))
        tmp = os.path.join(parent, f".incoming_{os.path.basename(dst)}_{os.getpid()}")
        tar = subprocess.Popen(["tar", "--exclude=__pycache__", "--exclude=._*", "-C", os.path.dirname(os.path.normpath(src)), "-cf", "-",
                                base], stdout=subprocess.PIPE)
        try:
            r = self._ssh(f"set -e; rm -rf {shlex.quote(tmp)}; mkdir -p {shlex.quote(tmp)}; tar -C {shlex.quote(tmp)} -xf -; "
                          f"test ! -e {shlex.quote(dst)}; mv {shlex.quote(os.path.join(tmp, base))} {shlex.quote(dst)}; "
                          f"rmdir {shlex.quote(tmp)}", stdin=tar.stdout, timeout=3600)
        finally:
            tar.stdout.close()                            # a failed ssh must not leave tar blocked on a full pipe forever
            tar.wait()
        if r.returncode != 0 or tar.returncode != 0:
            raise RuntimeError(f"copy of {src} to the share failed: {r.stderr.strip()}")

    def put_file(self, src, dst):
        with open(src, "rb") as f:
            r = self._ssh(f"set -e; mkdir -p {shlex.quote(os.path.dirname(dst))}; cat > {shlex.quote(dst)}.tmp; "
                          f"mv {shlex.quote(dst)}.tmp {shlex.quote(dst)}", stdin=f, text=False)
        if r.returncode != 0:
            raise RuntimeError(f"copy of {src} failed")


HELD = ("REQUEUE_HOLD", "REQUEUED", "REQUEUE_FED", "SPECIAL_EXIT", "STOPPED", "SUSPENDED")


class Cancelled(Exception):
    pass


class Dispatch:
    """One campaign wave stage on the cluster. `sl` is the Slurm/share backend (SshSlurm, or a fake in the contracts)."""

    def __init__(self, a, sl, log=print, sleep=None):
        self.a, self.sl, self.log = a, sl, log
        self.nfs = a.nfs
        self.root = os.path.join(self.nfs, "runs", "campaign", a.name)
        self.state_path = os.path.join(self.root, "dispatch.json")
        self.cancelled = False
        self._sleep = sleep

    def sleep(self, s):
        """Wait up to `s` seconds, ending at once on a stop. The signal handler only sets a flag (review finding 14)."""
        if self._sleep is not None:
            self._sleep(s)
            return
        end = time.time() + s
        while not self.cancelled and time.time() < end:
            time.sleep(min(1.0, max(0.0, end - time.time())))

    def cancel(self, *_):
        self.cancelled = True

    # ---- state
    def load(self):
        if not os.path.exists(self.state_path):
            return None
        st = json.load(open(self.state_path))              # unreadable: an error, never a silent fresh start over live jobs
        if st.get("wave") != self.a.wave or st.get("code_digest") != self.digest:
            raise RuntimeError(f"{self.state_path} belongs to another wave or snapshot ({st.get('wave')}, "
                               f"{str(st.get('code_digest'))[:12]}); refusing to start over it")
        return st

    def save(self, st):
        os.makedirs(self.root, exist_ok=True)
        tmp = self.state_path + f".{os.getpid()}.tmp"
        json.dump(st, open(tmp, "w"), indent=1)
        os.replace(tmp, self.state_path)

    # ---- the code and this tool on the share
    def sync(self):
        self.digest = tree_digest(self.a.code)
        dst = os.path.join(self.nfs, "code", os.path.basename(os.path.normpath(self.a.code)))
        if os.path.isdir(dst):
            got = tree_digest(dst)
            if got != self.digest:
                raise RuntimeError(f"{dst} exists on the share and differs from {self.a.code} (digest {got[:12]} vs "
                                   f"{self.digest[:12]}); a snapshot is never overwritten")
        else:
            self.log(f"copying {self.a.code} to the share")
            self.sl.put_tree(self.a.code, dst)
            # the copy is written on the share's own host; this NFS client may not see it for up to a minute (its directory
            # cache; found 2026-11-23: the first read digested an empty tree), so it is read again until it appears
            got = None
            for _ in range(40):
                if self.cancelled:
                    raise Cancelled()
                try:
                    os.listdir(os.path.dirname(dst))
                    got = tree_digest(dst)
                    if got == self.digest:
                        break
                except OSError:
                    pass
                self.sleep(6)
            if got != self.digest:
                raise RuntimeError(f"the share's copy {dst} differs from the snapshot after the copy ({str(got)[:12]} vs {self.digest[:12]})")
        me = os.path.abspath(__file__)
        tdig = hashlib.sha256(open(me, "rb").read()).hexdigest()[:16]
        tool = os.path.join(self.nfs, "drivers", f"slurm_wave_{tdig}.py")
        if not os.path.exists(tool):
            self.sl.put_file(me, tool)
        self.code_nfs, self.tool = dst, tool

    # ---- the stage's progress file, in the wave format the board reads
    def write_progress(self, st, final=None):
        lines = []
        for k, g in st["groups"].items():
            if g.get("lines") is not None:                # a finished group: its lines as read through the share's own host
                lines += g["lines"]
                continue
            p = os.path.join(self.root, "progress", f"{self.a.wave}_{k}.txt")
            if g.get("attempt", 0) < 1 or g["status"] not in ("queued", "running"):
                continue
            try:
                for ln in open(p).read().splitlines():
                    if TS.match(ln) and " rc=" in ln:
                        lines.append(ln)
            except OSError:
                pass
        lines.sort()
        out = [st["start_line"]] + lines + ([final] if final else [])
        os.makedirs(self.a.out, exist_ok=True)
        pp = os.path.join(self.a.out, "progress.txt")
        open(pp + ".tmp", "w").write("\n".join(out) + "\n")
        os.replace(pp + ".tmp", pp)
        return len(lines)

    def eligible(self, nodes, exclude):
        return [n for n, v in sorted(nodes.items()) if n not in exclude and not re.search(r"DOWN|DRAIN|FAIL|NOT_RESPONDING", v["state"])]

    def capacity(self, nodes, names, cpus, mem, par):
        tot = 0
        for n in names:
            v = nodes[n]
            fit = min(v["cpus"] // max(1, cpus), (v["mem"] - v["spec"]) // max(1, mem))
            tot += max(0, fit) * par
        return max(1, tot)

    def script(self, key, opts, par):
        d = os.path.join(self.root, "slurm")
        os.makedirs(d, exist_ok=True)
        sp = os.path.join(d, f"{self.a.wave}_{key}.group.sbatch")
        body = batch_script(self.a.wave, self.code_nfs, self.root, key, par, tool=self.tool, header=opts,
                            extra=" --short" if getattr(self.a, "short", False) else "")
        open(sp, "w").write(body)
        return sp

    def queue_sure(self):
        """The queue, retried until it can be read (a failed read is NEVER taken as an empty queue: review finding 2)."""
        fails = 0
        while True:
            if self.cancelled:
                raise Cancelled()
            try:
                return self.sl.queue()
            except Exception as e:                        # noqa: BLE001
                fails += 1
                if fails in (1, 10) or fails % 60 == 0:
                    self.log(f"squeue unreachable ({fails}): {e}")
                self.sleep(self.a.poll if self.a.poll else 0)

    # ---- groups
    def submit(self, st, k):
        g = st["groups"][k]
        g["attempt"] = g.get("attempt", 0) + 1
        g.pop("lines", None)
        g.pop("ran_on", None)
        g.pop("was_cancelled", None)
        for nm in g["jobs"]:                               # a retry re-runs the WHOLE group on one machine
            d = os.path.join(self.root, "wave", nm)
            if os.path.isdir(d):
                shutil.rmtree(d)
            if os.path.exists(d + ".stdout"):
                os.remove(d + ".stdout")
        for f in (f"{self.a.wave}_{k}.txt", f"{self.a.wave}_{k}.host.json"):
            p = os.path.join(self.root, "progress", f)
            if os.path.exists(p):
                os.remove(p)
        opts = [f"--cpus-per-task={g['cpus']}", f"--mem={g['mem']}", "--nodes=1", "--ntasks=1", f"--time={MAX_TIME}",
                "--no-requeue"]                            # a requeue would restart the group on another machine (finding 5)
        excl = sorted(set(st["exclude"]) | set(g.get("exclude", [])))
        if excl:
            opts.append("--exclude=" + ",".join(excl))
        sp = self.script(k, opts, g["par"])
        jid, last = None, None
        for _ in range(5):                                 # a transient ssh failure is retried, never a permanent failure (finding 6)
            if self.cancelled:
                g["attempt"] -= 1
                g["status"] = "new"
                raise Cancelled()
            try:
                jid = self.sl.sbatch(sp, [])
                break
            except Exception as e:                        # noqa: BLE001
                last = e
                if "not available" in str(e) or "StopIteration" in type(e).__name__:   # no node may run it: final
                    break
                self.sleep(30 if self.a.poll else 0)
        if jid is None:
            g["status"], g["error"] = "failed", str(last)
            self.log(f"group {k}: not submitted: {last}")
            return
        g["slurm"] = jid
        g["status"], g["submitted"] = "queued", utc()
        self.log(f"group {k} attempt {g['attempt']}: Slurm job {g['slurm']} ({g['par']} at a time, {g['cpus']} CPUs, {g['mem']} MB"
                 f"{', excluding ' + ','.join(excl) if excl else ''})")

    def results(self, g):
        """(the group's host record, {job: its host.json or None when it has no result}) read through the share's host."""
        pr = os.path.join(self.root, "progress", f"{self.a.wave}_{g['key']}.host.json")
        paths = [pr] + [os.path.join(self.root, "wave", nm, f) for nm in g["jobs"] for f in ("result.json", "host.json")]
        got = self.sl.read_json_many(paths)
        jobs = {}
        for nm in g["jobs"]:
            res = got.get(os.path.join(self.root, "wave", nm, "result.json"))
            jobs[nm] = (got.get(os.path.join(self.root, "wave", nm, "host.json")) or {}) if res is not None else None
        return got.get(pr) or {}, jobs

    def finished(self, st, k):
        """A group left the queue: done, retried, or failed for good."""
        g = st["groups"][k]
        g["key"] = k
        host, jobs = self.results(g)
        node = host.get("host") or g.get("ran_on")         # no record (killed before writing it): the node squeue showed (finding 8)
        g["node"] = node
        have = [nm for nm, h in jobs.items() if h is not None]
        hosts = {(jobs[nm] or {}).get("host") for nm in have}
        if len(have) == len(g["jobs"]) and len(hosts) == 1 and None not in hosts:
            g["status"] = "done"
            try:
                txt = self.sl.read(os.path.join(self.root, "progress", f"{self.a.wave}_{k}.txt"))
                g["lines"] = [ln for ln in txt.splitlines() if TS.match(ln) and " rc=" in ln]
            except Exception:                              # noqa: BLE001
                g["lines"] = None
            self.log(f"group {k} done on {g['node']} ({len(have)} jobs)")
            return
        if host.get("preflight_failed"):
            self.log(f"group {k}: the pre-flight FAILED on {node} ({host.get('error') or 'see preflight/' + str(node) + '.json'}); "
                     f"{node} is left out of this wave")
            if node and node not in st["exclude"]:
                st["exclude"] = sorted(set(st["exclude"]) | {node})
                self.exclude_pending(st)
            g["attempt"] -= 1                              # no real job ran: the retry is not used up
            g["pf_retries"] = g.get("pf_retries", 0) + 1
            if g["pf_retries"] > 8:
                g["status"] = "failed"
                return
            self.submit(st, k)
            return
        if g.pop("was_cancelled", False):                  # stopped by the owner: re-run, the retry is not used up
            self.log(f"group {k}: stopped with {len(have)} of {len(g['jobs'])} results; re-submitted")
            g["attempt"] -= 1
            self.submit(st, k)
            return
        prog = ""
        try:
            prog = self.sl.read(os.path.join(self.root, "progress", f"{self.a.wave}_{k}.txt"))
        except Exception:                                  # noqa: BLE001
            pass
        oom = " rc=-9 " in prog or "oom_kill" in self._slurm_out(k, g.get("slurm"))
        self.log(f"group {k} attempt {g['attempt']} on {node}: {len(have)} of {len(g['jobs'])} results"
                 f"{' (killed for memory)' if oom else ''}")
        if g["attempt"] >= 2:
            g["status"] = "failed"
            return
        if oom:
            g["par"], g["cpus"], g["mem"] = 1, 2, 3500
        elif node:
            g.setdefault("exclude", []).append(node)
        self.submit(st, k)

    def exclude_pending(self, st):
        """Keep every waiting group of this wave off the nodes the wave has left out."""
        for g in st["groups"].values():
            if g.get("slurm") and g["status"] == "queued":
                try:
                    self.sl.exclude(g["slurm"], sorted(set(st["exclude"]) | set(g.get("exclude", []))))
                except Exception:                          # noqa: BLE001
                    pass

    def _slurm_out(self, k, jid):
        try:
            return self.sl.read(os.path.join(self.root, "slurm", f"{self.a.wave}_{k}_{jid}.out"))
        except Exception:                                  # noqa: BLE001
            return ""

    def _preflights(self):
        d = os.path.join(self.root, "preflight")
        out = {}
        for f in (sorted(os.listdir(d)) if os.path.isdir(d) else []):
            if f.endswith(".json"):
                try:
                    r = json.load(open(os.path.join(d, f)))
                    out[f[:-5]] = {k: r.get(k) for k in ("ok", "seconds", "python", "torch", "error")}
                except (OSError, ValueError):
                    pass
        return out

    def copy_back(self, st):
        """Every done group's job folders into the stage's own wave folder, streamed through the share's host; host.json stays on
        the share and in the stage's slurm_hosts.json, so no report sees a file a local wave never wrote."""
        hosts, names = {}, []
        for g in st["groups"].values():
            if g["status"] == "done":                      # a failed group's partial results stay on the share only
                for nm in g["jobs"]:
                    d = os.path.join(self.a.out, nm)
                    if os.path.isdir(d):
                        shutil.rmtree(d)
                    names.append(nm)
                    hosts[nm] = g.get("node")
        if names:
            self.sl.get_tree(os.path.join(self.root, "wave"), names, self.a.out)
            for nm in names:
                hj = os.path.join(self.a.out, nm, "host.json")
                if os.path.exists(hj):
                    os.remove(hj)
        have = [nm for nm in names if os.path.isfile(os.path.join(self.a.out, nm, "result.json"))]
        rec = {"wave": self.a.wave, "share": self.root,
               "groups": {k: {kk: g.get(kk) for kk in ("node", "attempt", "status", "slurm", "par")} for k, g in st["groups"].items()},
               "jobs": {nm: hosts[nm] for nm in have}, "excluded": st.get("exclude", []), "preflight": self._preflights()}
        json.dump(rec, open(os.path.join(os.path.dirname(os.path.normpath(self.a.out)), "slurm_hosts.json"), "w"), indent=1)
        return len(have)

    def poll_once(self, st, q):
        for k, g in st["groups"].items():
            if g["status"] not in ("queued", "running"):
                continue
            if g["slurm"] in q:
                state, node = q[g["slurm"]]
                if state in HELD:                          # never left waiting forever in a held state (finding 5)
                    self.log(f"group {k}: Slurm job {g['slurm']} is {state}; cancelled, judged when it leaves the queue")
                    self.sl.scancel([g["slurm"]])
                g["status"] = "running" if state == "RUNNING" else "queued"
                if state == "RUNNING" and node and node != "(null)":
                    g["ran_on"] = node
            else:
                self.finished(st, k)

    def run(self):
        try:
            self.sync()
        except Cancelled:
            self.log("stopped before anything was submitted")
            return 143
        st = self.load()
        nodes = {}
        for _ in range(3):
            try:
                nodes = self.sl.nodes()
                break
            except Exception as e:                        # noqa: BLE001  (only the START line's parallelism uses it)
                self.log(f"scontrol: {e}")
                self.sleep(10 if self.a.poll else 0)
        if st is None:
            js = _jobs(self.a.code, self.a.wave)
            gs = groups(js)
            st = {"wave": self.a.wave, "code": self.a.code, "code_nfs": self.code_nfs, "code_digest": self.digest, "tool": self.tool,
                  "name": self.a.name, "created": utc(), "exclude": sorted(set(self.a.exclude)),
                  "groups": {k: {"jobs": v, "key": k, "attempt": 0, "status": "new", "par": self.a.par, "cpus": self.a.cpus,
                                 "mem": self.a.mem} for k, v in gs.items()}}
            self.log(f"{self.a.wave}: {len(js)} jobs in {len(gs)} seed groups; excluded nodes: {','.join(st['exclude']) or 'none'}")
        elif st.get("finished"):
            # the driver runs the stage again after it ended: its failed groups get a fresh try, its done ones are kept
            again = [k for k, g in st["groups"].items() if g["status"] == "failed"]
            for k in again:
                st["groups"][k].update(status="new", attempt=0, pf_retries=0)
            st.pop("finished", None)
            self.log(f"run again: {len(again)} failed groups get a fresh try")
        st["tool"] = self.tool
        self.save(st)
        total = sum(len(g["jobs"]) for g in st["groups"].values())
        if "start_line" not in st:
            elig = self.eligible(nodes, set(st["exclude"]))
            par = self.capacity(nodes, elig, self.a.cpus, self.a.mem, self.a.par) if elig else 8
            st["start_line"] = f"{utc()} START {self.a.wave}: {total} jobs, {par} at a time"
            self.save(st)
        try:
            q = self.queue_sure()
            for k, g in st["groups"].items():             # resume: what is still queued is waited for, never submitted twice
                g["key"] = k
                if g["status"] in ("done", "failed"):
                    continue
                if g.get("slurm") and g["slurm"] in q:
                    if g["status"] == "cancelled":         # stopped, but its job has not left yet: wait for it (finding 3)
                        g["was_cancelled"] = True
                    g["status"] = "queued"
                elif g.get("slurm") and g["status"] in ("queued", "running", "cancelled"):
                    if g["status"] == "cancelled":
                        g["was_cancelled"] = True
                    self.finished(st, k)                   # it may have finished while nobody watched (finding 10)
                else:
                    self.submit(st, k)
                self.save(st)
            self.write_progress(st)
            errs = 0
            while True:
                active = [g for g in st["groups"].values() if g["status"] in ("queued", "running")]
                if not active:
                    break
                self.sleep(self.a.poll)
                if self.cancelled:
                    raise Cancelled()
                try:
                    q = self.sl.queue()
                except Exception as e:                    # noqa: BLE001
                    errs += 1
                    if errs in (1, 10) or errs % 60 == 0:
                        self.log(f"squeue unreachable ({errs}): {e}")
                    continue
                try:                                       # an I/O error on the share is logged and the wave goes on (finding 11)
                    self.poll_once(st, q)
                    self.save(st)
                    self.write_progress(st)
                    errs = 0
                except Cancelled:
                    raise
                except Exception as e:                    # noqa: BLE001
                    errs += 1
                    if errs in (1, 10) or errs % 60 == 0:
                        self.log(f"poll error ({errs}): {type(e).__name__}: {e}")
        except Cancelled:
            return self._stop(st)
        n = self.copy_back(st)
        self.write_progress(st, final=f"{utc()} DONE results={n} missing={total - n}")
        st["finished"] = utc()
        self.save(st)
        self.log(f"{self.a.wave}: {n} of {total} jobs have results")
        return 0 if n == total else 1

    def _stop(self, st):
        ids = [g["slurm"] for g in st["groups"].values() if g.get("slurm") and g["status"] in ("queued", "running")]
        try:
            self.sl.scancel(ids)
        except Exception:                                  # noqa: BLE001
            pass
        for g in st["groups"].values():
            if g["status"] in ("queued", "running"):
                g["status"] = "cancelled"
        self.save(st)
        self.log(f"stopped: cancelled Slurm jobs {' '.join(ids) or '(none)'}")
        return 143


def cmd_campaign(a, sl=None, sleep=None):
    log = lambda m: print(f"{utc()} [slurm] {m}", flush=True)   # noqa: E731
    d = Dispatch(a, sl or SshSlurm(a.submit_host, log), log=log, sleep=sleep)
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, d.cancel)
        signal.signal(signal.SIGINT, d.cancel)
    try:
        return d.run()
    except Exception as e:                                # noqa: BLE001
        log(f"FAILED: {type(e).__name__}: {e}")
        return 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("plan", "submit", "group", "preflight", "status", "campaign"))
    ap.add_argument("wave", nargs="?")
    ap.add_argument("--code")
    ap.add_argument("--root")
    ap.add_argument("--key")
    ap.add_argument("--after", default="")
    ap.add_argument("--cpus", type=int, default=4)
    ap.add_argument("--mem", type=int, default=5800, help="MB per group; two hazard jobs peak about 4.8 GB, two 4-leg tours 5.7 GB")
    ap.add_argument("--par", type=int, default=2)
    ap.add_argument("--time", default=MAX_TIME, help="the partition's maximum; never a task limit")
    ap.add_argument("--code-on-share", action="store_true", help="run the code from the share instead of a local copy")
    ap.add_argument("--out", help="campaign: the stage's wave folder on main")
    ap.add_argument("--name", help="campaign: the stage id (the run folder on the share)")
    ap.add_argument("--nfs", default=NFS)
    ap.add_argument("--submit-host", default=os.environ.get("SKYBOT_SLURM_HOST", "skybot"))
    ap.add_argument("--exclude", default=",".join(TORCH_EXCLUDE), help="nodes this wave never runs on (default: node2, torch)")
    ap.add_argument("--poll", type=float, default=60.0)
    ap.add_argument("--short", action="store_true", help="every job one 32-decision segment a leg: a check of the path, NEVER evidence")
    a = ap.parse_args(argv)
    a.exclude = [x for x in a.exclude.split(",") if x]
    if a.cmd != "status" and not (a.wave and a.code):
        ap.error("plan, submit, group, preflight and campaign need WAVE and --code")
    if a.cmd != "campaign" and not a.root:
        ap.error("--root is required")
    if a.cmd == "campaign" and not (a.out and a.name):
        ap.error("campaign needs --out and --name")
    if a.after and not re.fullmatch(r"\d+(:\d+)*", a.after):
        ap.error("--after takes Slurm job ids")
    return {"plan": cmd_plan, "submit": cmd_submit, "group": cmd_group, "preflight": cmd_preflight, "status": cmd_status,
            "campaign": cmd_campaign}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
