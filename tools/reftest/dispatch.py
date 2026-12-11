#!/usr/bin/env python3
"""Reference-test waves from a committed request file (OPS-012 section 11; owner 2026-12-07: "ok, build the run workflow
meanwhile").

Until now every wave was a hand-written queue script copied to the cluster (for example tools/reftest/m1fx_queue.sh), so a
run was tied to a commit only through notes. Here a wave is a JSON REQUEST committed under tools/reftest/requests/; the
`reftest` workflow (.github/workflows/reftest.yml) validates it, optionally builds the code tree from the dispatched
commit, and submits it. Every value that reaches a shell is checked against a pattern first; nothing free-form is run.

    python3 tools/reftest/dispatch.py plan     REQUEST.json                         # validate, print the plan
    python3 tools/reftest/dispatch.py submit   REQUEST.json --sha SHA [--run URL]   # bash for the submit host, on stdout
    python3 tools/reftest/dispatch.py snapshot REQUEST.json --sha SHA [--run URL]   # remote command: untar stdin as the tree
    python3 tools/reftest/dispatch.py status   REQUEST.json                         # bash: the dispatch's jobs and states
    python3 tools/reftest/dispatch.py collect  REQUEST.json                         # bash: print the readers' JSON outputs

REQUEST (every field checked by `load`):
  {"name": "fx5",                       dispatch folder /srv/openmc/skybot/runs/<name>_dispatch (refused if it exists)
   "tree": "fx_20261207b_code",         code tree under /srv/openmc/skybot/code
   "snapshot": false,                   true: build the tree from the dispatched commit (refused if the tree exists)
   "after_jobs": [584],                 optional: Slurm jobs everything waits for (afterany)
   "jobs": [                            in run order; "after" names EARLIER jobs only
     {"name": "tours", "sbatch": "fx_tour.sbatch", "array": "1-5", "mem": 6000,
      "export": {"SEGS": "128"}, "after": [], "dep": "afterok"},
     {"name": "read", "reader": "fx5_check.py", "args": ["{RUNS}"], "out": "fx5.json",
      "after": ["tours"], "dep": "afterany"}]}
The wave script and the reader are taken from the TREE (tools/reftest/ inside it), so what runs is what the tree holds.
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NFS = "/srv/openmc/skybot"
RUNS = f"{NFS}/reftest_20261123/runs"
PY = "/workspace/devai/venv_py315/bin/python"
EXCLUDE = "node1,node2,skybot"      # CLAUDE.md section 3: node1 and skybot are slow; node2 stays off torch jobs

NAME = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
TREE = re.compile(r"^[a-z][a-z0-9_]{1,60}_code$")
SBATCH = re.compile(r"^[a-z][a-z0-9_]*\.sbatch$")
READER = re.compile(r"^[a-z][a-z0-9_]*\.py$")
OUT = re.compile(r"^[a-z][a-z0-9_]*\.json$")
ARRAY = re.compile(r"^\d{1,3}(-\d{1,3})?(,\d{1,3}(-\d{1,3})?)*$")
KEY = re.compile(r"^[A-Z][A-Z0-9_]{0,40}$")
VALUE = re.compile(r"^[A-Za-z0-9_.:/=-]{0,120}$")       # no comma (it splits --export), no quote, no $ or `
ARG = re.compile(r"^(?!.*\.\.)(?=.)(\{RUNS\}|\{DISPATCH\})?[A-Za-z0-9_.=/-]{0,120}$")   # a placeholder may lead
SHA = re.compile(r"^[0-9a-f]{40}$")
RUN_URL = re.compile(r"^https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/actions/runs/\d+(/attempts/\d+)?$")
DEPS = ("afterok", "afterany")
RESERVED = {"CODE"}                 # set by the dispatcher from "tree"


class RequestError(ValueError):
    pass


def _need(cond, msg):
    if not cond:
        raise RequestError(msg)


def load(path) -> dict:
    """Read and validate a request; raise RequestError naming the first bad field."""
    try:
        r = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise RequestError(f"unreadable request: {e}") from None
    _need(isinstance(r, dict), "request is not an object")
    extra = set(r) - {"name", "tree", "snapshot", "after_jobs", "jobs", "note"}
    _need(not extra, f"unknown request fields {sorted(extra)}")
    _need(isinstance(r.get("name"), str) and NAME.match(r["name"]), "name: lower-case letters, digits, _ (2-41)")
    _need(isinstance(r.get("tree"), str) and TREE.match(r["tree"]), "tree: lower-case name ending in _code")
    _need(isinstance(r.get("snapshot", False), bool), "snapshot: true or false")
    aj = r.get("after_jobs", [])
    _need(isinstance(aj, list) and all(type(j) is int and 0 < j < 10**9 for j in aj), "after_jobs: Slurm job ids")
    jobs = r.get("jobs")
    _need(isinstance(jobs, list) and 0 < len(jobs) <= 40, "jobs: 1 to 40 entries")
    seen = set()
    for i, j in enumerate(jobs):
        w = f"jobs[{i}]"
        _need(isinstance(j, dict), f"{w}: not an object")
        _need(isinstance(j.get("name"), str) and NAME.match(j["name"]) and j["name"] not in seen,
              f"{w}.name: missing, malformed or repeated")
        after = j.get("after", [])
        _need(isinstance(after, list) and all(a in seen for a in after), f"{w}.after: names only EARLIER jobs")
        _need(j.get("dep", "afterok") in DEPS, f"{w}.dep: one of {DEPS}")
        if "sbatch" in j:
            extra = set(j) - {"name", "sbatch", "array", "mem", "export", "after", "dep"}
            _need(not extra, f"{w}: unknown fields {sorted(extra)}")
            _need(isinstance(j["sbatch"], str) and SBATCH.match(j["sbatch"])
                  and (HERE / j["sbatch"]).is_file(), f"{w}.sbatch: a wave script in tools/reftest/")
            _need("array" not in j or (isinstance(j["array"], str) and ARRAY.match(j["array"])), f"{w}.array: like 1-5 or 6,12")
            _need("mem" not in j or (type(j["mem"]) is int and 500 <= j["mem"] <= 12000), f"{w}.mem: MB, 500-12000")
            ex = j.get("export", {})
            _need(isinstance(ex, dict) and all(isinstance(k, str) and KEY.match(k) and k not in RESERVED
                                               and isinstance(v, str) and VALUE.match(v) for k, v in ex.items()),
                  f"{w}.export: KEY=value with safe characters only (CODE comes from tree)")
        elif "reader" in j:
            extra = set(j) - {"name", "reader", "args", "out", "after", "dep"}
            _need(not extra, f"{w}: unknown fields {sorted(extra)}")
            _need(isinstance(j["reader"], str) and READER.match(j["reader"])
                  and (HERE / j["reader"]).is_file(), f"{w}.reader: a tool in tools/reftest/")
            args = j.get("args", [])
            _need(isinstance(args, list) and len(args) <= 20 and all(isinstance(a, str) and ARG.match(a) for a in args),
                  f"{w}.args: safe tokens, {{RUNS}} or {{DISPATCH}}")
            _need(isinstance(j.get("out"), str) and OUT.match(j["out"]), f"{w}.out: a .json file name")
        else:
            raise RequestError(f"{w}: needs 'sbatch' or 'reader'")
        seen.add(j["name"])
    outs = [j["out"] for j in jobs if "reader" in j]
    _need(len(outs) == len(set(outs)), "two readers write the same out file")
    return r


def _paths(r):
    code = f"{NFS}/code/{r['tree']}"
    return code, f"{code}/tools/reftest", f"{NFS}/runs/{r['name']}_dispatch"


def _dep(j, ids, after_jobs):
    parts = []
    if j.get("after"):
        parts.append(f"{j.get('dep', 'afterok')}:" + ":".join(f"${ids[a]}" for a in j["after"]))
    if after_jobs:
        parts.append("afterany:" + ":".join(str(x) for x in after_jobs))
    return f"--dependency={','.join(parts)} " if parts else ""


def _check(sha, run):
    _need(sha is not None and SHA.match(sha), "--sha: a full 40-character commit id")
    _need(run is None or RUN_URL.match(run), "--run: a github.com Actions run URL")


def submit_script(r, sha, run=None) -> str:
    _check(sha, run)
    code, t, d = _paths(r)
    ids = {j["name"]: "j_" + j["name"] for j in r["jobs"]}
    L = ["set -euo pipefail", f"cd {NFS}",
         f"test -d {code} || {{ echo 'dispatch: tree {r['tree']} does not exist'; exit 3; }}",
         f"test ! -e {d} || {{ echo 'dispatch: {r['name']}_dispatch exists (rename the request to run again)'; exit 3; }}"]
    L += [f"test -f {t}/{j['sbatch']} || {{ echo 'dispatch: tree lacks {j['sbatch']}'; exit 3; }}"
          for j in r["jobs"] if "sbatch" in j]
    L += [f"test -f {t}/{j['reader']} || {{ echo 'dispatch: tree lacks {j['reader']}'; exit 3; }}"
          for j in r["jobs"] if "reader" in j]
    L += [f"mkdir -p {d}",
          f"printf '%s\\n' {shlex.quote(json.dumps({'request': r, 'commit': sha, 'run': run}, sort_keys=True))} "
          f"> {d}/receipt.json"]
    reader_env = f"cd {t} && PYTHONPATH={t}:{code}/tools:{code} {PY}"
    for j in r["jobs"]:
        dep = _dep(j, ids, r.get("after_jobs"))
        if "sbatch" in j:
            ex = ",".join(["ALL", f"CODE={r['tree']}"] + [f"{k}={v}" for k, v in j.get("export", {}).items()])
            arr = f"--array={j['array']} " if "array" in j else ""
            mem = f"--mem={j['mem']} " if "mem" in j else ""
            L.append(f"{ids[j['name']]}=$(sbatch --parsable {dep}{arr}{mem}--exclude={EXCLUDE} "
                     f"--export={ex} {t}/{j['sbatch']})")
        else:
            args = " ".join(a.replace("{RUNS}", RUNS).replace("{DISPATCH}", d) for a in j.get("args", []))
            wrap = f"{reader_env} {j['reader']} {args} > {d}/{j['out']}"
            L.append(f"{ids[j['name']]}=$(sbatch --parsable {dep}--job-name={r['name']}_{j['name']} --mem=2000 "
                     f"--cpus-per-task=1 --exclude={EXCLUDE} -o {d}/{j['name']}.err --wrap {shlex.quote(wrap)})")
        L.append(f"echo \"{j['name']} ${ids[j['name']]}\" | tee -a {d}/jobs.txt")
    return "\n".join(L) + "\n"


def snapshot_command(r, sha, run=None) -> str:
    """The command run on the submit host; the tree's tar arrives on stdin (git archive of the dispatched commit)."""
    _check(sha, run)
    _need(r.get("snapshot"), "request has snapshot false")
    code, _, _ = _paths(r)
    note = f"tree {r['tree']} built by the reftest workflow from commit {sha}" + (f" ({run})" if run else "")
    return (f"set -euo pipefail; test ! -e {code} || {{ echo 'snapshot: tree {r['tree']} exists'; exit 3; }}; "
            f"rm -rf {code}.partial; mkdir -p {code}.partial && tar -x -C {code}.partial && "
            f"printf '%s\\n' {shlex.quote(note)} > {code}.partial/SNAPSHOT_NOTE && mv {code}.partial {code} && "
            f"echo 'snapshot: {r['tree']} built from {sha[:12]}'")


def status_script(r) -> str:
    _, _, d = _paths(r)
    return (f"set -euo pipefail; test -f {d}/jobs.txt || {{ echo 'status: nothing submitted for {r['name']}'; exit 3; }}\n"
            f"cat {d}/jobs.txt\nIDS=$(awk '{{print $2}}' {d}/jobs.txt | paste -sd,)\n"
            f"echo '-- still queued or running (id name state elapsed):'\n"
            f"squeue -h -o '%i %j %T %M' -j \"$IDS\" 2>/dev/null || true\n"
            f"echo '-- outputs present:'; ls {d}\n")


def collect_script(r) -> str:
    _, _, d = _paths(r)
    L = ["set -uo pipefail"]
    for j in r["jobs"]:
        if "reader" in j:
            L.append(f"echo '== {j['out']}'; cat {d}/{j['out']} 2>/dev/null || echo '(not written yet)'")
    return "\n".join(L) + "\n"


def plan(r) -> str:
    L = [f"request {r['name']}: tree {r['tree']} ({'built from this commit' if r.get('snapshot') else 'existing'})"]
    if r.get("after_jobs"):
        L.append(f"  waits for Slurm jobs {r['after_jobs']}")
    for j in r["jobs"]:
        what = (f"wave {j['sbatch']} array {j.get('array', '-')} mem {j.get('mem', 'script default')} "
                f"export {j.get('export', {})}" if "sbatch" in j else f"reader {j['reader']} -> {j['out']}")
        after = f" after {j.get('dep', 'afterok')} {j['after']}" if j.get("after") else ""
        L.append(f"  {j['name']}: {what}{after}")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["plan", "submit", "snapshot", "status", "collect"])
    ap.add_argument("request")
    ap.add_argument("--sha")
    ap.add_argument("--run")
    a = ap.parse_args(argv)
    try:
        r = load(a.request)
        out = {"plan": lambda: plan(r), "submit": lambda: submit_script(r, a.sha, a.run),
               "snapshot": lambda: snapshot_command(r, a.sha, a.run),
               "status": lambda: status_script(r), "collect": lambda: collect_script(r)}[a.action]()
    except RequestError as e:
        print(f"dispatch: refused: {e}", file=sys.stderr)
        return 2
    sys.stdout.write(out if out.endswith("\n") else out + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
