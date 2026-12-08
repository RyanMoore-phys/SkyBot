"""Contracts for the reftest run workflow (tools/reftest/dispatch.py, tools/reftest/log_scrub.py,
.github/workflows/reftest.yml; OPS-012 section 11; owner 2026-12-07: "ok, build the run workflow meanwhile").

  A  Every committed request in tools/reftest/requests/ validates, and its submit script parses (bash -n).
  B  Falsifiers: shell injection through an export value, an arg, a tree or a request name; a wave script that is not in
     tools/reftest/; a dependency on a LATER job; CODE overridden through export; unknown fields; a bad --sha -> each refused.
  C  The submit script carries the commit in its receipt, excludes node1/node2/skybot on every sbatch, refuses an existing
     dispatch folder, and chains dependencies by job variable (afterok/afterany as asked; after_jobs as afterany).
  D  The scrubber masks LAN/tailnet addresses, e-mails, home folders, *.ts.net names and SCRUB_VALUES literals, and keeps
     version strings (0.4.5.1), loopback, job ids and plain numbers.
  E  The workflow: workflow_dispatch is its ONLY trigger; both jobs require the repository owner; the request name is read
     from the environment, never pasted into a script; every remote call is piped through log_scrub.py; only GitHub-owned
     actions. Falsifier: the same checks fail on a variant with a pull_request trigger or an unguarded job.
  F  dispatch_collect.py prints a JSON object under the runs folder and refuses a path outside it (exit 1).

Run:
    PYTHONPATH=. ./venv/bin/python tests/ops/_reftest_dispatch_smoke.py
"""
import contextlib
import copy
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "reftest"))
import dispatch as D  # noqa: E402
import dispatch_collect as C  # noqa: E402
import log_scrub as S  # noqa: E402

FAILS = []
SHA = "a" * 40
WF = ROOT / ".github" / "workflows" / "reftest.yml"
GOOD = {"name": "t_req", "tree": "tt_code", "snapshot": False, "after_jobs": [584],
        "jobs": [{"name": "wa", "sbatch": "posctl.sbatch", "array": "1-3", "mem": 6000, "export": {"SEGS": "128"}},
                 {"name": "wb", "sbatch": "fx_tour.sbatch", "after": ["wa"], "dep": "afterok"},
                 {"name": "rd", "reader": "dispatch_collect.py", "args": ["{RUNS}/x/posctl.json"], "out": "r.json",
                  "after": ["wa", "wb"], "dep": "afterany"}]}


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def write(obj):
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(obj, f)
    f.close()
    return f.name


def refused(obj, sha=SHA):
    try:
        D.submit_script(D.load(write(obj)), sha)
        return False
    except D.RequestError:
        return True


def bash_ok(text):
    return subprocess.run(["bash", "-n"], input=text, text=True, capture_output=True).returncode == 0


def main():
    reqs = sorted((ROOT / "tools" / "reftest" / "requests").glob("*.json"))
    ok = [bash_ok(D.submit_script(D.load(p), SHA)) and bash_ok(D.status_script(D.load(p)))
          and bash_ok(D.collect_script(D.load(p))) for p in reqs]
    check("A", reqs and all(ok), f"{len(reqs)} committed request(s) validate and their scripts parse")

    bad = {}
    def variant(fn):
        o = copy.deepcopy(GOOD); fn(o); return o
    bad["export ;"] = variant(lambda o: o["jobs"][0]["export"].update(SEGS="1;rm -rf /"))
    bad["export $()"] = variant(lambda o: o["jobs"][0]["export"].update(X="$(id)"))
    bad["export comma"] = variant(lambda o: o["jobs"][0]["export"].update(X="1,CODE=other"))
    bad["CODE override"] = variant(lambda o: o["jobs"][0]["export"].update(CODE="other_code"))
    bad["arg backtick"] = variant(lambda o: o["jobs"][2].update(args=["`id`"]))
    bad["arg dotdot"] = variant(lambda o: o["jobs"][2].update(args=["{RUNS}/../../etc/passwd"]))
    bad["tree space"] = variant(lambda o: o.update(tree="x_code; id"))
    bad["name upper"] = variant(lambda o: o.update(name="X"))
    bad["sbatch path"] = variant(lambda o: o["jobs"][0].update(sbatch="../evil.sbatch"))
    bad["sbatch absent"] = variant(lambda o: o["jobs"][0].update(sbatch="nope.sbatch"))
    bad["later dep"] = variant(lambda o: o["jobs"][0].update(after=["wb"]))
    bad["unknown field"] = variant(lambda o: o["jobs"][0].update(command="id"))
    bad["after_jobs str"] = variant(lambda o: o.update(after_jobs=["584;id"]))
    res = {k: refused(v) for k, v in bad.items()}
    res["bad sha"] = refused(GOOD, sha="HEAD")
    check("B", all(res.values()) and not refused(GOOD), f"refused: {sum(res.values())} of {len(res)}; the good request passes")

    s = D.submit_script(D.load(write(GOOD)), SHA, "https://github.com/o/r/actions/runs/7")
    sb = [ln for ln in s.splitlines() if "sbatch --parsable" in ln]
    check("C", SHA in s and "actions/runs/7" in s and len(sb) == 3
          and all("--exclude=node1,node2,skybot" in ln for ln in sb)
          and "test ! -e /srv/openmc/skybot/runs/t_req_dispatch" in s
          and "--dependency=afterany:584 " in sb[0]
          and "--dependency=afterok:$j_wa,afterany:584 " in sb[1]
          and "--dependency=afterany:$j_wa:$j_wb,afterany:584 " in sb[2]
          and "CODE=tt_code,SEGS=128" in sb[0] and bash_ok(s),
          "receipt has the commit; every job excludes the slow nodes; dependencies chain as asked")

    vals = ["secrethost", "someuser"]
    lan, ten, tail = ".".join(["192", "168", "7", "9"]), ".".join(["10", "1", "2", "3"]), ".".join(["100", "101", "5", "6"])
    probe = (f"addr {lan} and {ten} and {tail} mail a.b@example.com home /home/someone/x /Users/me/y "
             f"box.tail1234.ts.net secrethost someuser | keep 0.4.5.1 127.0.0.1 job 584 time 1:02:03 val 0.98")
    out = S.scrub(probe, vals)
    gone = [lan, ten, tail, "a.b@example.com", "/home/someone", "/Users/me", "ts.net",
            "secrethost", "someuser"]
    kept = ["0.4.5.1", "127.0.0.1", "job 584", "1:02:03", "0.98"]
    check("D", all(g not in out for g in gone) and all(k in out for k in kept), f"scrubbed: {out}")

    def wf_ok(text):
        on = re.search(r"^on:\n((?:  .*\n)+)", text, re.M)
        triggers = re.findall(r"^  ([a-z_]+):", on.group(1), re.M) if on else []
        jobs_part = text.split("\njobs:\n", 1)[1]
        jobs = re.split(r"\n  (?=[a-z_]+:\n)", "\n" + jobs_part)[1:]
        uses = re.findall(r"uses:\s*([^\s@]+)", text)
        runs = re.findall(r"run: \|\n((?:          .*\n|\n)+)", text)
        remote = [r for r in runs if "host_exec.sh" in r]
        return (triggers == ["workflow_dispatch"] and len(jobs) == 2
                and all("github.actor == github.repository_owner" in j for j in jobs)
                and all(u.startswith("actions/") for u in uses)
                and not any("${{ inputs" in r or "${{ github.event.inputs" in r for r in runs)
                and len(remote) == 2 and all("log_scrub.py" in r for r in remote))
    text = WF.read_text()
    f1 = text.replace("on:\n  workflow_dispatch:", "on:\n  pull_request:\n  workflow_dispatch:")
    f2 = text.replace("    if: inputs.action != 'plan' && github.actor == github.repository_owner\n",
                      "    if: inputs.action != 'plan'\n")
    f3 = text.replace('          F="tools/reftest/requests/$REQUEST.json"\n          case',
                      '          F="tools/reftest/requests/${{ inputs.request }}.json"\n          case', 1)
    check("E", wf_ok(text) and not wf_ok(f1) and not wf_ok(f2) and f3 != text and not wf_ok(f3),
          "dispatch only, owner only, input via env, remote output scrubbed; falsifiers (pull_request, unguarded job, "
          "input pasted into a script) fail")

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "run" / "posctl.json"
        p.parent.mkdir()
        p.write_text(json.dumps({"pass": True, "last_tenth": 77.0}))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = C.main([str(p), "--root", d])
        o = json.loads(buf.getvalue())
        with contextlib.redirect_stdout(io.StringIO()):
            rc2 = C.main([str(ROOT / "README.md"), "--root", d])
    check("F", rc == 0 and o["result"]["pass"] is True and rc2 == 1, "reads under the root; refuses outside it")

    print(f"[reftest-dispatch] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
