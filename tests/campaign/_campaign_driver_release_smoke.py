"""Campaign driver release contracts (owner request 2026-11-04: the driver's code in the repo, deployed automatically on
push, WITHOUT queuing tasks from CI/CD; tools/campaign_driver_release.py; ASS-013 section 21). A fake driver, a fake
systemctl and a fake tee in a temp root: nothing real is started, stopped or written outside it.

Its first dry run on `main` (2026-11-04) refused the repository's driver twice, both rightly: it needs configs/ (now part of
the release), and it would have added 6 stages and redefined 10 unfinished ones (the grouped test layout).

Contracts:
  A. A push that does not change the driver does nothing (same files -> exit 0, no directory, no restart).
  B. A scheduler-only change is staged in a new immutable directory and activated: drop-in rewritten, daemon-reload,
     restart only when the service is active and no pause/stop is pending; never a start.
  C. THE QUEUE CANNOT CHANGE: an added, removed, redefined or moved unfinished stage -> staged, NOT activated, exit 3. A
     change to a FINISHED stage is allowed (it never runs again).
  D. A driver whose build_stages fails, or that does not compile, is never activated.
  E. Immutability: an existing driver_git_<sha> with different content is refused; a dry run writes no directory.
  F. No task has a time limit (owner, 2026-11-04): in the REAL driver, a stage's estimate (est_hours) is only reported, never
     compared with elapsed time, and no stage field sets a timeout; the only kill paths are the owner's stop and stale
     supervisors.

Run: PYTHONPATH=. python tests/campaign/_campaign_driver_release_smoke.py
"""
import json
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import campaign_driver_release as R  # noqa: E402

N = [0]
TMP = tempfile.mkdtemp(prefix="drv_release_smoke_")
VENV = os.path.join(TMP, "venv")
os.makedirs(os.path.join(VENV, "bin"))
os.symlink(sys.executable, os.path.join(VENV, "bin", "python"))

CAMPAIGN = '''
VERSION = "{version}"
class Cfg:
    def __init__(self, a):
        self.root = a.root
def build_stages(c):
    {fail}
    return {stages!r}
class Campaign:
    pass
'''


def ok(msg):
    N[0] += 1
    print(f"  {N[0]}. ok    {msg}")


def make_driver(path, stages, version="1", fail=""):
    for f in R.DRIVER_FILES:
        os.makedirs(os.path.dirname(os.path.join(path, f)), exist_ok=True)
        open(os.path.join(path, f), "w").write("# stub\n")
    open(os.path.join(path, "tools/campaign.py"), "w").write(CAMPAIGN.format(version=version, stages=stages, fail=fail or "pass"))
    os.makedirs(os.path.join(path, "configs/games"), exist_ok=True)
    open(os.path.join(path, "configs/games/doom.yaml"), "w").write("game: {}\n")
    return path


def fakes(root, active=True):
    calls = os.path.join(root, "systemctl_calls.txt")
    sc = os.path.join(root, "systemctl")
    open(sc, "w").write(f'#!/bin/bash\necho "$*" >> {calls}\n[ "$1" = is-active ] && echo {"active" if active else "inactive"}\nexit 0\n')
    tee = os.path.join(root, "tee")
    open(tee, "w").write('#!/bin/bash\ncat > "$1"\n')
    os.chmod(sc, 0o755)
    os.chmod(tee, 0o755)
    return (sc,), (tee,), calls


def new_root(name, state):
    root = os.path.join(TMP, name)
    os.makedirs(root)
    json.dump({"stages": state}, open(os.path.join(root, "campaign_state.json"), "w"))
    return root


BASE = [{"id": "a_done", "cmd": "x"}, {"id": "b_run", "cmd": "y"}, {"id": "c_pending", "cmd": "z"}]
STATE = {"a_done": {"status": "done"}, "b_run": {"status": "running"}}
SHA = "0123456789abcdef0123456789abcdef01234567"


def run(root, src, active, active_service=True, **kw):
    sc, tee, calls = fakes(root, active_service)
    dropin = os.path.join(root, "dropin.conf")
    rc = R.release(src, SHA, root, VENV, systemctl=sc, tee=tee, active=active, dropin=dropin, **kw)
    return rc, (open(calls).read() if os.path.exists(calls) else ""), (open(dropin).read() if os.path.exists(dropin) else "")


def main():
    print("A. unchanged driver: nothing happens")
    root = new_root("a", STATE)
    act = make_driver(os.path.join(root, "driver_old"), BASE)
    src = make_driver(os.path.join(TMP, "src_a"), BASE)
    rc, calls, drop = run(root, src, act)
    assert rc == 0 and calls == "" and drop == "" and not any(d.startswith("driver_git_") for d in os.listdir(root))
    ok("same files: exit 0, no new directory, systemd untouched")

    print("B. scheduler-only change: staged and activated")
    src = make_driver(os.path.join(TMP, "src_b"), BASE, version="2")
    rc, calls, drop = run(root, src, act)
    dest = os.path.join(root, f"driver_git_{SHA[:12]}")
    rel = json.load(open(os.path.join(dest, "RELEASE.json")))
    assert rc == 0 and rel["commit"] == SHA and rel["previous_driver"] == act, (rc, calls)
    assert f"{dest}/scripts/campaign_start.sh {root}" in drop and "daemon-reload" in calls and "restart skybot-campaign" in calls
    assert os.path.isfile(os.path.join(dest, "configs/games/doom.yaml"))
    for name, stop, svc in (("b2", True, True), ("b3", False, False)):
        r = new_root(name, STATE)
        a = make_driver(os.path.join(r, "driver_old"), BASE)
        if stop:
            open(os.path.join(r, "CAMPAIGN_STOP"), "w").close()
        rc, calls, drop = run(r, src, a, active_service=svc)
        assert rc == 0 and drop and "daemon-reload" in calls and "restart" not in calls and "start skybot" not in calls, (name, calls)
    ok("new immutable driver_git_<sha> with RELEASE.json and configs; restarted only when running with no pause pending; never started")

    print("C. the queue cannot change")
    for name, stages in [("added", BASE + [{"id": "d_new", "cmd": "q"}]), ("removed", BASE[:2]),
                         ("changed_pending", BASE[:2] + [{"id": "c_pending", "cmd": "CHANGED"}]),
                         ("changed_running", [BASE[0], {"id": "b_run", "cmd": "CHANGED"}, BASE[2]]),
                         ("moved", [BASE[0], BASE[2], BASE[1]])]:
        r = new_root("c_" + name, STATE)
        a = make_driver(os.path.join(r, "driver_old"), BASE)
        s = make_driver(os.path.join(TMP, "src_c_" + name), stages, version="3")
        rc, calls, drop = run(r, s, a)
        assert rc == 3 and drop == "" and "restart" not in calls, (name, rc, calls)
        assert os.path.isdir(os.path.join(r, f"driver_git_{SHA[:12]}"))      # staged, for the owner to activate by hand
        line = json.loads(open(os.path.join(r, "driver_releases.log")).read().splitlines()[-1])
        assert line["event"] == "staged_not_activated" and line["diff"], line
    r = new_root("c_finished", STATE)
    a = make_driver(os.path.join(r, "driver_old"), BASE)
    s = make_driver(os.path.join(TMP, "src_c_fin"), [{"id": "a_done", "cmd": "EDITED"}] + BASE[1:], version="3")
    rc, _, drop = run(r, s, a)
    assert rc == 0 and drop
    ok("added, removed, redefined (pending or running) or moved stages: staged, not activated, exit 3; a finished stage may change")

    print("D. a broken driver is never activated")
    r = new_root("d", STATE)
    a = make_driver(os.path.join(r, "driver_old"), BASE)
    s = make_driver(os.path.join(TMP, "src_d"), BASE, version="4", fail="raise RuntimeError('boom')")
    rc, calls, drop = run(r, s, a)
    assert rc == 3 and drop == "" and "restart" not in calls
    s2 = make_driver(os.path.join(TMP, "src_d2"), BASE, version="5")
    open(os.path.join(s2, "tools/wm_followup.py"), "w").write("def (:\n")
    rc, calls, drop = run(new_root("d2", STATE), s2, a)
    assert rc == 2 and drop == ""
    ok("build_stages raising: exit 3, not activated; a file that does not compile: exit 2, nothing staged")

    print("E. immutability and dry run")
    r = new_root("e", STATE)
    a = make_driver(os.path.join(r, "driver_old"), BASE)
    s = make_driver(os.path.join(TMP, "src_e"), BASE, version="6")
    rc, calls, drop = run(r, s, a, dry_run=True)
    assert rc == 0 and drop == "" and calls == "" and not any(d.startswith("driver_git_") for d in os.listdir(r))
    assert run(r, s, a)[0] == 0
    s2 = make_driver(os.path.join(TMP, "src_e2"), BASE, version="7")
    assert run(r, s2, a)[0] == 2                           # the same commit id with different files
    ok("dry run: no directory, systemd untouched; the same commit id with different files is refused")


def contract_f():
    print("F. no task has a time limit")
    src = open(os.path.join(ROOT, "tools/campaign.py")).read()
    bad = [ln.strip() for ln in src.splitlines() if "est_hours" in ln and any(w in ln for w in ("time.time", "elapsed", "kill", "SIGTERM", "deadline"))]
    assert not bad, bad
    assert not any(k in src for k in ('"timeout_hours"', '"max_hours"', "'timeout_hours'", "'max_hours'", 's.get("timeout'))
    ok("tools/campaign.py: est_hours never meets elapsed time or a kill; no per-stage timeout field exists")


if __name__ == "__main__":
    try:
        main()
        contract_f()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print("[_campaign_driver_release_smoke] ALL PASS")
