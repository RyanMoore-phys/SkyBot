"""Contracts for tools/slurm_wave.py, the Slurm runner of CPU harness waves (owner 2026-11-21: "use slurm for dividing these 40
jobs and any future jobs between main and this slurm cluster"; owner 2026-11-23: "build it and queue it after the seeds. Care not
to schedule certain tasks to node2, just specific nontorch ones"; OPS-012, ASS-013 sections 40 and 41).

  A  PAIRING: the `tagrpo` wave becomes 10 groups, one per seed, each holding that seed's four arms INCLUDING the A/A twin (which
     runs at seed + 1000 but pairs with seed). FALSIFIER: keyed on the raw --seed, the twins would form 10 groups of their own.
  B  SUBMIT: one sbatch script per group, a record of group -> Slurm id, the dependency passed when asked, and the partition's
     MAXIMUM time asked for (its default, 1 h, would kill a group mid-run; no task limits, owner 2026-11-04); the request (CPUs,
     memory, time) is ALSO in the script's header, so a hand resubmission keeps it (2026-11-23: a bare resubmission got 1 GB and
     every job was killed for memory); the script picks `main`'s own venv on main and the shared environment elsewhere.
  C  A GROUP RUN (stub wave tree), from a LOCAL copy of the code: its finished job folders (and their stdout) land in <root>/wave
     with host.json, its progress file and host record in <root>/progress, and the scratch is removed; a job that left no
     result.json is NOT copied, the scratch is kept and the group exits non-zero.
  D  THE REPORT refuses a seed whose arms ran on different machines (every arm of it INVALID) and reports each seed's machine.
  E  EXACT JOBS: group "1" runs exactly seed 1's three jobs. FALSIFIER: portability_wave's --only (a prefix match) would also take
     seed 10's (x_s1 is a prefix of x_s10).
  F  CAMPAIGN (fake cluster: main, skybot, node2): the snapshot is copied to the share and verified; every group script excludes
     node2 (owner: no torch wave there) and carries its request, and nothing runs on node2; the node's pre-flight ran (short legs)
     before the group's jobs and is recorded; the stage's wave folder gets every job (no host.json in it), slurm_hosts.json names
     each job's node, progress.txt is START + one rc line per job (none from the pre-flight) + DONE, rc 0.
  G  RETRY: a group that lost a job re-runs WHOLE on another node (its node excluded) and every job of the seed comes from that one
     node; a group killed for memory (rc=-9) re-runs at one job at a time with less memory; a group failing twice is failed, its
     partial results stay off the stage folder, and the stage exits 1.
  H  RESUME: a restarted stage waits for a group still in the queue and never re-submits a finished one.
  I  PRE-FLIGHT: a node that fails it is left out of the wave (waiting groups too) and its group re-runs elsewhere without using
     up its retry; when every node fails, no job runs at full length and the stage exits 1.
  J  STOP: a cancelled stage cancels its queued and running Slurm jobs and exits 143; a stop does not use up a group's retry.
  L  LOCAL CODE: a group's jobs run from the module in its node-local copy, never the share's tree (review finding 4: importing
     the share's copy first made every job run from NFS). FALSIFIER: the module path is checked against the code path given.
  M  RESUME AFTER A STOP OR AN OUTAGE: an unreadable queue at restart is retried, never read as empty (nothing re-submitted); a
     stopped group whose job is still leaving the queue is waited for; a stopped group whose results all arrived is kept, not
     re-run; a stopped group with missing results is re-run without using up its retry.
  K  NEVER OVERWRITE: a snapshot already on the share with different contents stops the stage (rc 2) before anything is submitted.

Run:
    PYTHONPATH=. python tests/campaign/_slurm_wave_smoke.py
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import slurm_wave as SW  # noqa: E402
import ta_grpo_report as TR  # noqa: E402

FAILS = []


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


STUB = '''import json, os, sys, time
def jobs(wave, seeds=None):
    out = []
    for s in (1, 10):
        out += [(f"a/x_s{s}", ["tour", "--seed", str(s)], {}), (f"a_aa/x_s{s}", ["tour", "--seed", str(1000 + s)], {}),
                (f"b/x_s{s}", ["tour", "--seed", str(s)], {})]
    return out
def run(job, out, py):
    name = job[0]
    ctrl = os.environ.get("STUB_CTRL")
    c = json.load(open(ctrl)) if ctrl and os.path.exists(ctrl) else {}
    rc, ok = 0, True
    for kind, code in (("fail_once", 1), ("oom_once", -9), ("fail_always", 1)):
        if name in c.get(kind, []):
            mark = ctrl + "." + kind + "." + name.replace("/", "_")
            if kind == "fail_always" or not os.path.exists(mark):
                open(mark, "w").write("x")
                rc, ok = code, False
    if job[2].get("PORT_SEGS") == "1" and os.environ.get("SLURMD_NODENAME") in c.get("pf_fail_nodes", []):
        rc, ok = 1, False
    if os.environ.get("STUB_FAIL_B") and name.startswith("b/"):
        rc, ok = 1, False
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    if ok:
        json.dump({"pass": True, "seconds": 1, "env": job[2], "module": os.path.abspath(__file__)}, open(os.path.join(d, "result.json"), "w"))
    open(d + ".stdout", "w").write("stub\\n")
    open(os.path.join(out, "progress.txt"), "a").write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + f" {name} rc={rc} result={'yes' if ok else 'NO'} 1s\\n")
    return ok
'''


class FakeCluster:
    """The Slurm/share backend in-process: a job runs at once (synchronously) on the node Slurm would pick."""

    def __init__(self, tmp, nodes, env):
        self.tmp, self.nodes_, self.env = tmp, nodes, env
        self.calls, self.cancelled, self.next, self.held = [], [], 500, {}

    def nodes(self):
        return self.nodes_

    def put_tree(self, src, dst):
        shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))

    def put_file(self, src, dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(src, dst)

    def sbatch(self, script, opts):
        self.next += 1
        jid = str(self.next)
        body = open(script).read()
        excl = set()
        for ln in body.splitlines():
            if ln.startswith("#SBATCH --exclude="):
                excl |= set(ln.split("=", 1)[1].split(","))
        node = opts[opts.index("-w") + 1] if "-w" in opts else next(n for n in sorted(self.nodes_) if n not in excl)
        self.calls.append({"script": script, "opts": list(opts), "body": body, "node": node, "id": jid})
        if self.held.get("hold"):
            self.held.setdefault("ids", []).append(jid)
            return jid
        out = [ln for ln in body.splitlines() if ln.startswith("#SBATCH --output=")][0].split("=", 1)[1].replace("%j", jid)
        r = subprocess.run(["bash", script], env=dict(self.env, SLURMD_NODENAME=node, SLURM_JOB_ID=jid), capture_output=True, text=True)
        open(out, "w").write(r.stdout + r.stderr)
        if getattr(self, "hide", False):                       # a file this NFS client cannot see yet (only the share's host can)
            for f in glob.glob(os.path.join(self.nfs, "runs", "campaign", "*", "progress", "*.txt")):
                os.replace(f, f + ".hidden")
        return jid

    def queue(self):
        return {i: ("RUNNING", "x") for i in self.held.get("ids", [])}

    def read_json_many(self, paths):
        out = {}
        for p in paths:
            try:
                out[p] = json.load(open(p))
            except (OSError, ValueError):
                out[p] = None
        return out

    def get_tree(self, root, names, dst):
        for nm in names:
            d = os.path.join(dst, nm)
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copytree(os.path.join(root, nm), d, symlinks=True)
            if os.path.exists(os.path.join(root, nm) + ".stdout"):
                shutil.copy(os.path.join(root, nm) + ".stdout", d + ".stdout")

    def read(self, path):
        return open(path + ".hidden" if os.path.exists(path + ".hidden") else path).read()

    def exclude(self, jid, nodes):
        self.excluded = getattr(self, "excluded", []) + [(jid, list(nodes))]

    def scancel(self, ids):
        self.cancelled += list(ids)
        self.held["ids"] = [i for i in self.held.get("ids", []) if i not in ids]


def make_code(tmp, name="snap_code"):
    code = os.path.join(tmp, name)
    os.makedirs(os.path.join(code, "tools"))
    open(os.path.join(code, "tools", "portability_wave.py"), "w").write(STUB)
    open(os.path.join(code, "SNAPSHOT_HASH"), "w").write("abc\n")
    return code


NODES = {"main": {"cpus": 12, "mem": 15000, "spec": 2048, "state": "IDLE"}, "skybot": {"cpus": 4, "mem": 6000, "spec": 0, "state": "IDLE"},
         "node2": {"cpus": 4, "mem": 6000, "spec": 0, "state": "IDLE"}}


def campaign(tmp, tag, code, ctrl=None, cluster=None, nodes=None, exclude="node2"):
    nfs = os.path.join(tmp, f"nfs_{tag}") if cluster is None else cluster.nfs
    home = os.path.join(tmp, f"home_{tag}")
    os.makedirs(home, exist_ok=True)
    env = dict(os.environ, HOME=home, SKYBOT_PY=sys.executable, PYTHONPATH="")
    if ctrl:
        env["STUB_CTRL"] = ctrl
    cl = cluster or FakeCluster(tmp, nodes or NODES, env)
    cl.nfs = nfs
    stage = os.path.join(tmp, f"stage_{tag}")
    a = types.SimpleNamespace(wave="w", code=code, out=os.path.join(stage, "wave"), name=f"st_{tag}", nfs=nfs, submit_host="x",
                              exclude=[x for x in exclude.split(",") if x], cpus=4, mem=5800, par=2, poll=0.0)
    old = SW.NFS
    SW.NFS = nfs
    try:
        rc = SW.cmd_campaign(a, sl=cl, sleep=lambda s: None)
    finally:
        SW.NFS = old
    return rc, cl, a, stage


def main() -> int:
    print("[slurm-wave] OPS-012")
    g = SW.groups(SW._jobs(ROOT, "tagrpo"))
    raw = {}
    for j in SW._jobs(ROOT, "tagrpo"):
        raw.setdefault(j[1][j[1].index("--seed") + 1], []).append(j[0])
    check("A", sorted(g) == [str(s) for s in range(21, 31)] and all(len(v) == 4 for v in g.values())
          and all(any(n.startswith("ppo_aa/") for n in v) for v in g.values()) and len(raw) == 20,
          f"{len(g)} groups of {sorted(set(len(v) for v in g.values()))} jobs, each with its twin; keyed on the raw seed: {len(raw)} groups")
    sys.modules.pop("portability_wave", None)

    tmp = tempfile.mkdtemp(prefix="slurm_wave_")
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return types.SimpleNamespace(returncode=0, stdout=f"{9000 + len(calls)}\n", stderr="")
    a = types.SimpleNamespace(wave="tagrpo", code=ROOT, root=os.path.join(tmp, "run"), after="4242", cpus=4, mem=5800, par=2,
                              time="7-00:00:00")
    rc = SW.cmd_submit(a, run=fake_run)
    sys.modules.pop("portability_wave", None)
    rec = json.load(open(os.path.join(a.root, "submitted_tagrpo.json")))
    script = open(os.path.join(a.root, "slurm", "tagrpo_21.sbatch")).read()
    check("B", rc == 0 and len(calls) == 10 and all("--dependency=afterok:4242" in c for c in calls)
          and all("--time=7-00:00:00" in c for c in calls)
          and rec["groups"]["21"]["slurm"] == "9001" and "venv_mc/bin/python" in script and "/venv/bin/python" in script
          and "group tagrpo" in script and "--key 21" in script and "#SBATCH --mem=5800" in script
          and "#SBATCH --cpus-per-task=4" in script and "#SBATCH --time=7-00:00:00" in script,
          f"{len(calls)} sbatch calls with the dependency; record {rec['groups']['21']}; the request is in the script's header")

    code = make_code(tmp, "code")
    shutil.copy(os.path.join(ROOT, "tools", "slurm_wave.py"), os.path.join(code, "tools", "slurm_wave.py"))
    home = os.path.join(tmp, "home")
    os.makedirs(home)
    env = dict(os.environ, HOME=home, SLURM_JOB_ID="77", PYTHONPATH=code)
    r1 = subprocess.run([sys.executable, os.path.join(code, "tools", "slurm_wave.py"), "group", "w", "--code", code,
                         "--root", os.path.join(tmp, "r1"), "--key", "1"], env=env, capture_output=True, text=True)
    hj = json.load(open(os.path.join(tmp, "r1", "wave", "a_aa", "x_s1", "host.json")))
    local_code = hj.get("code_local") is True
    scr = os.path.join(home, ".skybot_slurm_scratch")
    clean = not os.listdir(scr)
    r2 = subprocess.run([sys.executable, os.path.join(code, "tools", "slurm_wave.py"), "group", "w", "--code", code,
                         "--root", os.path.join(tmp, "r2"), "--key", "1"], env=dict(env, STUB_FAIL_B="1", SLURM_JOB_ID="78"),
                        capture_output=True, text=True)
    kept = os.path.isdir(os.path.join(scr, "w_1_78", "out"))
    mod = json.load(open(os.path.join(tmp, "r1", "wave", "a", "x_s1", "result.json")))["module"]
    check("L", ".skybot_slurm_scratch" in mod and not mod.startswith(os.path.realpath(code)) and not mod.startswith(code),
          f"the job ran the runner at {mod.replace(home, '~')}")
    check("C", r1.returncode == 0 and hj.get("slurm_job") == "77" and clean and local_code
          and os.path.exists(os.path.join(tmp, "r1", "progress", "w_1.txt"))
          and os.path.exists(os.path.join(tmp, "r1", "wave", "a", "x_s1.stdout"))
          and r2.returncode != 0 and kept and not os.path.exists(os.path.join(tmp, "r2", "wave", "b", "x_s1")),
          f"ok group rc {r1.returncode} {r1.stderr[-200:]}, host.json {hj.get('host')}, ran from a local code copy {local_code}, scratch removed {clean}; "
          f"a missing result: rc {r2.returncode}, scratch kept {kept}, nothing copied for it")

    wv = os.path.join(tmp, "rep")
    for arm, host in (("ppo", "node1"), ("ppo_aa", "node1"), ("tagrpo", "node2"), ("tagrpo_null", "node1")):
        d = os.path.join(wv, arm, "hazard_s21")
        os.makedirs(d)
        json.dump({"host": host}, open(os.path.join(d, "host.json"), "w"))
        json.dump({"legs": [{"game": "hazard", "life_value": {"pain_total": 1.0}}]}, open(os.path.join(d, "result.json"), "w"))
    rep = TR.build(wv)
    check("D", rep["mixed_seeds"] == [21] and all(21 in rep["invalid"].get(a, []) for a in ("ppo", "ppo_aa", "tagrpo", "tagrpo_null"))
          and rep["hosts"][21] == ["node1", "node2"],
          f"seed 21 on {rep['hosts'][21]}: mixed {rep['mixed_seeds']}, invalid in every arm")

    ran = sorted(os.listdir(os.path.join(tmp, "r1", "wave", "a")))
    prefix = [j[0] for j in SW._jobs(code, "w") if any(j[0].startswith(p) for p in ["a/x_s1", "a_aa/x_s1", "b/x_s1"])]
    check("E", ran == ["x_s1", "x_s1.stdout"] and len(prefix) == 6,
          f"group 1 ran {ran}; a prefix --only would take {len(prefix)} jobs (seed 10's too)")

    # F: the campaign dispatcher, end to end on a fake cluster
    rcF, cl, aF, stage = campaign(tmp, "F", code)
    grp = cl.calls
    share_code = os.path.join(cl.nfs, "code", "code")
    prog = open(os.path.join(aF.out, "progress.txt")).read().splitlines()
    sh = json.load(open(os.path.join(stage, "slurm_hosts.json")))
    files = [os.path.join(dp, f) for dp, _, fs in os.walk(aF.out) for f in fs]
    full = all(json.load(open(f)).get("env", {}).get("PORT_SEGS") != "1" for f in files if f.endswith("result.json"))
    check("F", rcF == 0 and len(grp) == 2
          and all("#SBATCH --exclude=node2" in c["body"] and "#SBATCH --mem=5800" in c["body"] and "#SBATCH --cpus-per-task=4" in c["body"]
                  for c in grp) and all(c["node"] != "node2" for c in cl.calls)
          and SW.tree_digest(share_code) == SW.tree_digest(code)
          and sum(1 for f in files if f.endswith("result.json")) == 6 and not any(f.endswith("host.json") for f in files) and full
          and len(sh["jobs"]) == 6 and set(sh["jobs"].values()) <= {"main", "skybot"} and sh["preflight"].get("main", {}).get("ok") is True
          and prog[0].split(" ", 1)[1].startswith("START w: 6 jobs, ") and sum(" rc=" in ln for ln in prog) == 6
          and prog[-1].split(" ", 1)[1] == "DONE results=6 missing=0",
          f"rc {rcF}; {len(grp)} groups on {[c['node'] for c in grp]}; pre-flight {sh['preflight']}; full-length results {full}; "
          f"progress {prog[0].split(' ', 1)[1]} ... {prog[-1].split(' ', 1)[1]}")

    clF2 = FakeCluster(tmp, NODES, dict(os.environ, HOME=os.path.join(tmp, "home_F"), SKYBOT_PY=sys.executable, PYTHONPATH=""))
    clF2.hide, clF2.nfs = True, os.path.join(tmp, "nfs_F2")
    rcF2, _, aF2, _ = campaign(tmp, "F2", code, cluster=clF2)
    progF2 = open(os.path.join(aF2.out, "progress.txt")).read()
    check("F2", rcF2 == 0 and progF2.count(" rc=") == 6,
          f"progress files invisible to this NFS client: rc {rcF2}, {progF2.count(' rc=')} of 6 job lines in the stage's progress "
          f"(read through the share's host)")

    # G: retries
    ctrl = os.path.join(tmp, "ctrlG.json")
    json.dump({"fail_once": ["b/x_s1"], "oom_once": ["a/x_s10"]}, open(ctrl, "w"))
    rcG, clG, aG, stageG = campaign(tmp, "G", code, ctrl=ctrl)
    stG = json.load(open(os.path.join(clG.nfs, "runs", "campaign", "st_G", "dispatch.json")))
    g1, g10 = stG["groups"]["1"], stG["groups"]["10"]
    hosts1 = {json.load(open(os.path.join(clG.nfs, "runs", "campaign", "st_G", "wave", n, "host.json")))["host"] for n in g1["jobs"]}
    ctrl2 = os.path.join(tmp, "ctrlG2.json")
    json.dump({"fail_always": ["b/x_s1"]}, open(ctrl2, "w"))
    rcG2, clG2, aG2, _ = campaign(tmp, "G2", code, ctrl=ctrl2)
    stG2 = json.load(open(os.path.join(clG2.nfs, "runs", "campaign", "st_G2", "dispatch.json")))
    left = os.path.exists(os.path.join(aG2.out, "a", "x_s1"))
    check("G", rcG == 0 and g1["attempt"] == 2 and g1["exclude"] == ["main"] and hosts1 == {"skybot"}
          and g10["attempt"] == 2 and (g10["par"], g10["mem"], g10["cpus"]) == (1, 3500, 2)
          and rcG2 == 1 and stG2["groups"]["1"]["status"] == "failed" and stG2["groups"]["10"]["status"] == "done" and not left,
          f"lost job: attempt {g1['attempt']}, excluded {g1.get('exclude')}, seed 1 from {hosts1}; memory kill: par {g10['par']} mem {g10['mem']}; "
          f"twice: rc {rcG2}, group 1 {stG2['groups']['1']['status']}, partial results in the stage {left}")

    # H: resume - group 1 still in the queue, group 10 done: neither is re-submitted
    stp = os.path.join(cl.nfs, "runs", "campaign", "st_F", "dispatch.json")
    st = json.load(open(stp))
    st["groups"]["1"]["status"] = "queued"
    st["groups"]["1"]["slurm"] = "4711"
    json.dump(st, open(stp, "w"))
    n_before = len(cl.calls)
    cl.held = {"ids": ["4711"]}
    seen = []

    def q():
        seen.append(1)
        if len(seen) > 2:
            cl.held["ids"] = []
        return {i: ("RUNNING", "main") for i in cl.held.get("ids", [])}
    cl.queue = q
    rcH, _, _, _ = campaign(tmp, "F", code, cluster=cl)
    check("H", rcH == 0 and len(cl.calls) == n_before and len(seen) >= 3,
          f"rc {rcH}; new submissions {len(cl.calls) - n_before} (expected 0) after {len(seen)} queue reads")

    # I: pre-flight failures
    ctrlI = os.path.join(tmp, "ctrlI.json")
    json.dump({"pf_fail_nodes": ["main"]}, open(ctrlI, "w"))
    rcI, clI, aI, stageI = campaign(tmp, "I", code, ctrl=ctrlI)
    stI = json.load(open(os.path.join(clI.nfs, "runs", "campaign", "st_I", "dispatch.json")))
    shI = json.load(open(os.path.join(stageI, "slurm_hosts.json")))
    ctrlI2 = os.path.join(tmp, "ctrlI2.json")
    json.dump({"pf_fail_nodes": ["main", "skybot"]}, open(ctrlI2, "w"))
    rcI2, clI2, aI2, _ = campaign(tmp, "I2", code, ctrl=ctrlI2)
    stI2 = json.load(open(os.path.join(clI2.nfs, "runs", "campaign", "st_I2", "dispatch.json")))
    anyres = os.path.isdir(aI2.out) and any(f.endswith("result.json") for _, _, fs in os.walk(aI2.out) for f in fs)
    check("I", rcI == 0 and "main" in stI["exclude"] and set(shI["jobs"].values()) == {"skybot"}
          and all(g["attempt"] == 1 for g in stI["groups"].values()) and shI["preflight"]["main"]["ok"] is False
          and rcI2 == 1 and all(g["status"] == "failed" for g in stI2["groups"].values()) and not anyres,
          f"main failed its pre-flight: excluded {stI['exclude']}, jobs on {set(shI['jobs'].values())}, attempts "
          f"{[g['attempt'] for g in stI['groups'].values()]}, rc {rcI}; every node failed: rc {rcI2}, groups "
          f"{[g['status'] for g in stI2['groups'].values()]}, results {anyres}")

    # J: stop
    clJ = FakeCluster(tmp, NODES, dict(os.environ, HOME=os.path.join(tmp, "home_F"), SKYBOT_PY=sys.executable, PYTHONPATH=""))
    clJ.nfs = os.path.join(tmp, "nfs_J")
    shutil.copytree(os.path.join(cl.nfs, "code"), os.path.join(clJ.nfs, "code"))
    stJdir = os.path.join(clJ.nfs, "runs", "campaign", "st_J")
    os.makedirs(stJdir)
    pfJ = {"main": {"ok": True}, "skybot": {"ok": True}}
    gJ = {k: {"jobs": v, "attempt": 0, "status": "new", "par": 2, "cpus": 4, "mem": 5800} for k, v in SW.groups(SW._jobs(code, "w")).items()}
    json.dump({"wave": "w", "code_digest": SW.tree_digest(code), "exclude": ["node2"], "groups": gJ, "preflight": pfJ}, open(os.path.join(stJdir, "dispatch.json"), "w"))
    clJ.held = {"hold": True}
    aJ = types.SimpleNamespace(wave="w", code=code, out=os.path.join(tmp, "stage_J", "wave"), name="st_J", nfs=clJ.nfs, submit_host="x",
                               exclude=["node2"], cpus=4, mem=5800, par=2, poll=0.0)
    dJ = SW.Dispatch(aJ, clJ, log=lambda m: None, sleep=lambda s: dJ.cancel())
    old = SW.NFS
    SW.NFS = clJ.nfs
    rcJ = dJ.run()
    SW.NFS = old
    stJ = json.load(open(os.path.join(stJdir, "dispatch.json")))
    check("J", rcJ == 143 and sorted(clJ.cancelled) == sorted(c["id"] for c in clJ.calls) and len(clJ.cancelled) == 2
          and all(g["status"] == "cancelled" for g in stJ["groups"].values()),
          f"rc {rcJ}; cancelled {clJ.cancelled}; groups {[g['status'] for g in stJ['groups'].values()]}")

    # M: resume after a stop or an outage
    clM = FakeCluster(tmp, NODES, dict(os.environ, HOME=os.path.join(tmp, "home_F"), SKYBOT_PY=sys.executable, PYTHONPATH=""))
    clM.nfs = os.path.join(tmp, "nfs_M")
    rcM0, _, aM, _ = campaign(tmp, "M", code, cluster=clM)            # a finished wave: both groups done
    stp = os.path.join(clM.nfs, "runs", "campaign", "st_M", "dispatch.json")
    st = json.load(open(stp))
    st.pop("finished")
    st["groups"]["1"].update(status="cancelled", slurm="7001")      # stopped, job still leaving the queue
    st["groups"]["10"].update(status="cancelled", slurm="7002")     # stopped, but its results had all arrived
    json.dump(st, open(stp, "w"))
    reads = {"n": 0}

    def qM():
        reads["n"] += 1
        if reads["n"] == 1:
            raise RuntimeError("ssh: connect timed out")             # the queue cannot be read at the restart
        return {"7001": ("COMPLETING", "main")} if reads["n"] < 4 else {}
    clM.queue = qM
    n0 = len(clM.calls)
    rcM, _, _, _ = campaign(tmp, "M", code, cluster=clM)
    stM = json.load(open(stp))
    resub_after_kept = len(clM.calls) - n0
    # and a stopped group with a lost result: re-run, attempt not used up
    st = json.loads(json.dumps(stM))                                  # a copy: stM is checked below
    st.pop("finished")
    shutil.rmtree(os.path.join(clM.nfs, "runs", "campaign", "st_M", "wave", "b", "x_s1"))
    st["groups"]["1"].update(status="cancelled", slurm="7003", attempt=1)
    json.dump(st, open(stp, "w"))
    clM.queue = lambda: {}
    n1 = len(clM.calls)
    rcM2, _, _, _ = campaign(tmp, "M", code, cluster=clM)
    stM2 = json.load(open(stp))
    check("M", rcM0 == 0 and rcM == 0 and reads["n"] >= 4 and resub_after_kept == 0
          and stM["groups"]["1"]["status"] == stM["groups"]["10"]["status"] == "done"
          and rcM2 == 0 and len(clM.calls) - n1 == 1 and stM2["groups"]["1"]["attempt"] == 1 and stM2["groups"]["1"]["status"] == "done",
          f"unreadable queue then a job leaving it: rc {rcM}, {reads['n']} reads, {resub_after_kept} re-submissions; a stopped group "
          f"missing a result: rc {rcM2}, {len(clM.calls) - n1} re-submission, attempt {stM2['groups']['1']['attempt']}")

    # K: never overwrite a different snapshot on the share
    clK = FakeCluster(tmp, NODES, {})
    clK.nfs = os.path.join(tmp, "nfs_K")
    os.makedirs(os.path.join(clK.nfs, "code"))
    shutil.copytree(code, os.path.join(clK.nfs, "code", "code"))
    open(os.path.join(clK.nfs, "code", "code", "SNAPSHOT_HASH"), "w").write("different\n")
    rcK, _, _, _ = campaign(tmp, "K", code, cluster=clK)
    check("K", rcK == 2 and not clK.calls and open(os.path.join(clK.nfs, "code", "code", "SNAPSHOT_HASH")).read() == "different\n",
          f"rc {rcK}; {len(clK.calls)} submissions; the share's copy untouched")

    shutil.rmtree(tmp, ignore_errors=True)
    print(f"[slurm-wave] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
