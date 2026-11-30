"""Contracts for the CPU node's week of tests (GOV-027 section 4; owner, 2026-11-09: "Build all four node2 blocks and queue
them"): tools/portability_wave.py `--seeds` (block A), tools/lp_gate_sweep.py (B), tools/frame_set.py and
tools/snapshot_battery.py (C), tools/snapshot_transfer.py's seeding (D), tools/snapshot_watch.py and tools/node_queue.py (the
queue), tools/node2_program.py (the plan and the pool).

    PYTHONPATH=. python tests/campaign/_node2_blocks_smoke.py

A. `--seeds`: the default job lists of replaymix / newshare / xep are UNCHANGED (seeds 1-5, same names, same order); 6-15 gives
   the same jobs at seeds 6-15; one seed with `--only <held>_std` selects exactly one job.
B. The gate sweep's `live` candidate IS the live function (identical decisions on the same histories); every candidate refuses a
   rising history and a flat one (the absolute floor), and the recent-half test pays a fast learning curve the live gate cannot.
C. frame_set: no window holds an episode end before its last row or a rebuild splice; rows before the manifest's `start` and
   streams without a manifest are never read; `--newest` keeps to the newest rows; deterministic. snapshot_battery: a strictly
   loaded model is scored on every set; a snapshot whose weights do not load whole is REFUSED (exit 2), never half-read; the
   anchor distance is 0 for the same weights and > 0 for changed ones.
D. snapshot_transfer.seed_brain copies every name- and shape-matching world-model tensor into the new brain and saves it; a
   different brain matches only part (the count is recorded; the tool refuses when nothing matches).
E. snapshot_watch: a day still being written is not read; each day gets the battery (anchored to the first day and to the day
   before) and one transfer leg per game and seed; the fresh reference runs ONCE per game and seed; rc 3 until every day up to
   --until-day is in, then 0. Falsifier of the latch: a part that always fails is tried twice, given up, and the days after it are
   still scored.
F. node_queue: jobs run in order with their requirements; a job that fails twice is `failed` and the items that require it still
   run; a watch item runs until it reports complete; a runner that died mid-item leaves an interruption (not a failed attempt)
   and the item runs again; PAUSE starts nothing.
Review of 2026-11-09 (GOV-027 section 7.2), each with a falsifier here: the watch is not complete while a part of the last day
has attempts left; a frame set that is not there yet stays pending and is scored when it arrives; a battery measure that raises
leaves no final file; a re-pushed day is scored again; a partial tensor match is refused; a launch error is a counted, backed-off
attempt; an item running under a live pid is not started twice; a float replay is rescaled; a restarted sweep resumes.
G. node2_program: the plan has every block (frames, watch, B, 40 A items interleaved by seed, the report), each A item runs from
   its own tree; `pool` links both waves' seeds and refuses an overlap.
"""
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import numpy as np  # noqa: E402

FAILS = []
PY = sys.executable


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def raw_replay(root, streams=2, n=300, D=3 * 32 * 32, start=10, dones=(50, 51, 200), restarts=(120,), manifest=True):
    rng = np.random.default_rng(0)
    for s in range(streams):
        d = os.path.join(root, f"stream_{s}")
        os.makedirs(d)
        obs = rng.integers(0, 255, (n, D)).astype(np.uint8)
        obs[:, 0] = np.arange(n) % 256                       # the row id, to check where a window came from
        np.save(os.path.join(d, "observations.npy"), obs)
        a = np.zeros((n, 48), np.float32)
        a[np.arange(n), rng.integers(0, 16, n)] = 1
        np.save(os.path.join(d, "actions.npy"), a)
        dn = np.zeros(n, bool)
        dn[list(dones)] = True
        np.save(os.path.join(d, "dones.npy"), dn)
        rs = np.zeros(n, bool)
        rs[list(restarts)] = True
        np.save(os.path.join(d, "restarts.npy"), rs)
        if manifest or s == 0:
            json.dump({"n": n, "obs_dim": D, "action_dim": 48, "start": start}, open(os.path.join(d, "manifest.json"), "w"))


def small_arch():
    return {"action_dim": 48, "image_size": 32, "obs_dim": 3 * 32 * 32, "image_channels": 3, "deterministic_size": 32,
            "stochastic_size": 4, "stochastic_classes": 4, "hidden_dim": 32, "proprio_dim": 0, "pixel_obs": True,
            "flow_head": False, "inverse_dynamics": False, "learning_rate": 3e-4, "recon_reduction": "sum"}


def save_snapshot(d, arch, sd_mut=None):
    import torch
    from developmental_ai.world_model import growth
    ck = os.path.join(d, "logs", "checkpoints")
    os.makedirs(ck)
    torch.manual_seed(0)
    m = growth.build_from_arch(arch)
    sd = m.state_dict()
    if sd_mut:
        sd = sd_mut(sd)
    torch.save(sd, os.path.join(ck, "world_model.pt"))
    json.dump(arch, open(os.path.join(ck, "world_model_arch.json"), "w"))
    json.dump({"size": "tiny", "dims": {"det": 32, "stoch": 4, "classes": 4, "encoder": 32}}, open(os.path.join(d, "scale.json"), "w"))
    return m


def contract_a():
    print("[node2] A: --seeds")
    import portability_wave as W
    for wave in ("replaymix", "newshare", "xep"):
        base = W.jobs(wave)
        check(base == W.jobs(wave, None) and base == W.jobs(wave, range(1, 6)),
              f"A {wave}: the default list is seeds 1-5, unchanged ({len(base)} jobs)")
        later = W.jobs(wave, range(6, 16))
        moved = []
        for (n, a, e) in base:
            s = int(a[a.index("--seed") + 1])
            b = list(a)
            b[a.index("--seed") + 1] = str(s + 5)
            moved.append((n.replace(f"_s{s}", f"_s{s + 5}"), b, e))
        check(len(later) == 2 * len(base) and all(j in later for j in moved), f"A {wave}: seeds 6-15 are the same jobs at new seeds")
    out = subprocess.run([PY, os.path.join(ROOT, "tools/portability_wave.py"), "newshare", "--out", "/nonexistent", "--dry", "--seeds", "7",
                          "--only", "cliffwalking_std"], capture_output=True, text=True, cwd=ROOT)
    check(out.returncode == 0 and out.stdout.strip().endswith("1 jobs") and "ns_s7 " in out.stdout, f"A one seed, one held game: {out.stdout[-120:]!r}")


def contract_b():
    print("[node2] B: the gate sweep's candidates")
    import lp_gate_sweep as S
    import lp_gate_power as G
    live, ref = S.candidate("live"), G.gate(dict(G.LIVE, lp_detrend=False))
    rng = np.random.default_rng(3)
    hs = [G.history(rng, n, t, 0.2, 0.5) for n in (6, 12, 30) for t in (np.inf, 2.0, 8.0) for _ in range(30)]
    check(all(live(h) == ref(h) for h in hs), "B `live` decides exactly as the live function")
    up, flat = np.linspace(1.0, 2.0, 20), np.ones(20)
    check(all(S.candidate(c)(up) == 0.0 and S.candidate(c)(flat) == 0.0 for c in S.CANDIDATES), "B every candidate refuses a rise and a flat history")
    fast = G.history(np.random.default_rng(1), 20, 2.0, 0.05, 0.0)
    check(S.candidate("recent_p99")(fast) > 0.0 and live(fast) == 0.0, "B the recent-half test pays a fast curve the live gate cannot (GOV-024 7.10)")
    with tempfile.TemporaryDirectory() as t:
        rc = S.main(["--out", t, "--n", "40", "--par", "1", "--lengths", "6,12", "--candidates", "live,recent_p99"])
        res = json.load(open(os.path.join(t, "sweep.json")))
        check(rc == 0 and set(res["summary"]) == {"live", "recent_p99"} and os.path.isfile(os.path.join(t, "sweep.md")),
              "B a small sweep writes json and md for the asked candidates")
        lines = open(os.path.join(t, "rows.jsonl")).read().splitlines()
        with open(os.path.join(t, "rows.jsonl"), "w") as f:      # a restart: half the cells kept, the last line cut
            f.write("\n".join(lines[: len(lines) // 2]) + "\n" + lines[-1][:10])
        S.main(["--out", t, "--n", "40", "--par", "1", "--lengths", "6,12", "--candidates", "live,recent_p99"])
        res2 = json.load(open(os.path.join(t, "sweep.json")))
        check(sorted(r["_key"] for r in res2["rows"]) == sorted(r["_key"] for r in res["rows"])
              and {r["_key"]: r["pay_rate"] for r in res2["rows"]} == {r["_key"]: r["pay_rate"] for r in res["rows"]},
              "B a restarted sweep keeps finished cells and recomputes only the missing ones, to the same numbers")


def contract_c():
    print("[node2] C: frame sets and the battery")
    import frame_set as F
    import snapshot_battery as SB
    with tempfile.TemporaryDirectory() as t:
        raw = os.path.join(t, "raw")
        raw_replay(raw, manifest=False)
        d = F.build(raw, per_stream=50, T=32)
        meta = json.loads(d["meta"])
        rows = d["row"]
        D = np.load(os.path.join(raw, "stream_0", "dones.npy"))
        R = np.load(os.path.join(raw, "stream_0", "restarts.npy"))
        ok = all(not D[s:s + 31].any() and not R[s + 1:s + 32].any() and s >= 10 for s in rows)
        check(ok and len(rows) > 0, f"C windows avoid episode ends and splices, skip `start` ({len(rows)} windows)")
        check(set(d["stream"].tolist()) == {0} and meta["streams"] == 1, "C a stream without a manifest is not read")
        check(bool((d["obs"][:, :, 0] == (rows[:, None] + np.arange(32)) % 256).all()), "C each window is its rows, in order")
        check(all(s >= 200 for s in F.build(raw, per_stream=50, T=32, newest=100)["row"]), "C --newest keeps to the newest rows")
        check(np.array_equal(F.build(raw, per_stream=5, T=32)["row"], F.build(raw, per_stream=5, T=32)["row"]), "C deterministic")
        fs = os.path.join(t, "fs.npz")
        F.main([raw, "--out", fs, "--per-stream", "3"])
        snap = os.path.join(t, "day_01")
        save_snapshot(snap, small_arch())
        out = os.path.join(t, "c.json")
        rc = SB.main(["--snapshot", snap, "--frames", f"x={fs}", "--out", out, "--calib-windows", "3", "--plast-windows", "3", "--threads", "2"])
        r = json.load(open(out)) if rc == 0 else {}
        s = r.get("sets", {}).get("x", {})
        check(rc == 0 and "reconstruction" in (s.get("loss", {}).get("no_proprio") or {}) and "C1_rel_copy" in s.get("calibration", {})
              and "dormant_frac" in s.get("plasticity", {}), f"C a snapshot is scored on its set (rc {rc})")
        bad = os.path.join(t, "bad")
        save_snapshot(bad, small_arch(), sd_mut=lambda sd: {k: v for i, (k, v) in enumerate(sd.items()) if i % 2})
        rc = SB.main(["--snapshot", bad, "--frames", f"x={fs}", "--out", os.path.join(t, "bad.json")])
        check(rc == 2 and not os.path.exists(os.path.join(t, "bad.json")), f"C a snapshot that does not load whole is refused (rc {rc})")
        import developmental_ai.world_model.plasticity_keep as PK
        real = PK.measure
        PK.measure = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
        try:
            rc = SB.main(["--snapshot", snap, "--frames", f"x={fs}", "--out", os.path.join(t, "err.json"), "--calib-windows", "2"])
        finally:
            PK.measure = real
        check(rc == 1 and not os.path.exists(os.path.join(t, "err.json")) and os.path.isfile(os.path.join(t, "err.json.error.json")),
              f"C a measure that raises leaves NO final file (rc {rc}); the error is kept beside it")
        check(F.main([os.path.join(t, "nothing_yet"), "--out", os.path.join(t, "w.npz"), "--wait"]) == 3,
              "C --wait: no replay copy yet -> rc 3, not a failure")
        fl = os.path.join(t, "rawf")
        raw_replay(fl, streams=1)
        o_ = np.load(os.path.join(fl, "stream_0", "observations.npy"))
        np.save(os.path.join(fl, "stream_0", "observations.npy"), o_.astype(np.float32) / 255.0)
        dd = F.build(fl, per_stream=2, T=32)
        check(np.array_equal(dd["obs"], o_[dd["row"][:, None] + np.arange(32)]), "C a float replay is rescaled, never cast to black")
        m2 = os.path.join(t, "day_02")
        save_snapshot(m2, small_arch(), sd_mut=lambda sd: {k: (v + 0.01 if v.is_floating_point() else v) for k, v in sd.items()})
        me = SB.learner(SB.load(snap)[0])
        check(SB.rel_dist(me, me) == 0.0 and SB.rel_dist(SB.learner(SB.load(m2)[0]), me) > 0.0, "C weight distance: 0 to itself, > 0 when moved")


def contract_d():
    print("[node2] D: seeding a gym brain with a snapshot's world model")
    import types
    import torch
    import snapshot_transfer as T
    from developmental_ai.world_model import growth
    with tempfile.TemporaryDirectory() as t:
        snap = os.path.join(t, "day_01")
        save_snapshot(snap, small_arch(), sd_mut=lambda sd: {k: (v + 1.0 if v.is_floating_point() else v) for k, v in sd.items()})
        saved = {}

        def fake_bp(arch):
            def build(cfg):
                torch.manual_seed(1)
                ai = types.SimpleNamespace(world_model=growth.build_from_arch(arch))
                ai._save_checkpoint = lambda: saved.update(sd={k: v.clone() for k, v in ai.world_model.state_dict().items()})
                return ai
            return types.SimpleNamespace(build=build, runnable=lambda *a, **k: {}, _close=lambda ai: None)

        info = T.seed_brain(fake_bp(small_arch()), "cartpole", t, snap, 1)
        want = torch.load(os.path.join(snap, "logs/checkpoints/world_model.pt"), weights_only=False)
        same = all(torch.equal(saved["sd"][k], want[k]) for k in want)
        check(info["matched"] == info["tensors"] and same and info["snapshot_arch_same"] is True,
              f"D every matching tensor is copied and saved ({info['matched']}/{info['tensors']})")
        other = dict(small_arch(), deterministic_size=48, stochastic_size=6, hidden_dim=40, image_size=16, obs_dim=768)
        info2 = T.seed_brain(fake_bp(other), "cartpole", t, snap, 1)
        check(info2["matched"] < info2["tensors"], f"D a different brain matches only part ({info2['matched']}/{info2['tensors']})")
        check(T.accept(info) and not T.accept(info2), "D a partial match is refused (it would read a mostly fresh brain as the snapshot)")


FAKE_PY = r"""
import json, os, sys
args = sys.argv[1:]
tool = os.path.basename(args[0])
def arg(k):
    return args[args.index(k) + 1] if k in args else None
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps({"tool": tool, "args": args}) + "\n")
fail = os.environ.get("FAKE_FAIL", "")
if fail and fail in " ".join(args):
    sys.exit(2)
if tool == "snapshot_battery.py":
    json.dump({"seconds": 1, "sets": {}}, open(arg("--out"), "w"))
else:
    o = arg("--out"); os.makedirs(o, exist_ok=True)
    json.dump({"seconds": 1, "first": 1.0, "end": 0.5, "size_key": arg("--size-key")}, open(os.path.join(o, "result.json"), "w"))
"""


def contract_e():
    print("[node2] E: the snapshot watcher")
    import snapshot_watch as SW
    with tempfile.TemporaryDirectory() as t:
        snaps, out = os.path.join(t, "snaps"), os.path.join(t, "out")
        fake = os.path.join(t, "fake.py")
        open(fake, "w").write(f"#!{PY}\n" + FAKE_PY)
        os.chmod(fake, 0o755)
        fs = os.path.join(t, "fs.npz")
        np.savez(fs, x=np.zeros(1))
        late = os.path.join(t, "late.npz")              # a frame set that arrives later
        log = os.path.join(t, "calls.jsonl")
        os.environ["FAKE_LOG"] = log
        now = [1000.0]
        clock = lambda: now[0]                           # noqa: E731

        def day(n, content="x"):
            d = os.path.join(snaps, f"day_{n:02d}")
            os.makedirs(os.path.join(d, "logs", "checkpoints"), exist_ok=True)
            for f in SW.NEED:
                open(os.path.join(d, f), "w").write(json.dumps({"dims": {"det": 32}}) if f == "scale.json" else content)

        def calls():
            return [json.loads(x) for x in open(log)] if os.path.isfile(log) else []

        def snap_of(x):
            return x["args"][x["args"].index("--snapshot") + 1] if "--snapshot" in x["args"] else ""

        def run():
            return SW.main(args, clock=clock)

        args = ["--snapshots", snaps, "--out", out, "--frames", f"source={fs}", "--frames", f"target={late}", "--until-day", "3",
                "--games", "cartpole,frozenlake", "--seeds", "1", "--settle", "100", "--py", fake]
        day(1)
        rc0 = run()
        check(rc0 == 3 and not calls(), "E a day first seen is not read until it has been stable for --settle (watcher's clock)")
        now[0] += 200
        rc = run()
        c = calls()
        bat = [x for x in c if x["tool"] == "snapshot_battery.py"]
        tr = [x for x in c if x["tool"] == "snapshot_transfer.py"]
        check(rc == 3 and len(bat) == 1 and "source=" in " ".join(bat[0]["args"]), "E only the frame set that exists is scored; the other stays pending")
        check(len(tr) == 4 and sum("--snapshot" in x["args"] for x in tr) == 2, "E one fresh reference and one snapshot leg per game")
        np.savez(late, x=np.zeros(1))
        open(log, "w").close()
        run()
        check([x for x in calls() if x["tool"] == "snapshot_battery.py" and "target=" in " ".join(x["args"])],
              "E a frame set that arrives later is scored for the days already in")
        day(2)
        day(3)
        now[0] += 200
        run()
        now[0] += 200
        os.environ["FAKE_FAIL"] = "day_03"                # every part of the LAST day fails
        open(log, "w").close()
        rc1 = run()
        check(rc1 == 3, f"E with all days in, the watch is NOT complete while a part has attempts left (rc {rc1})")
        rc2 = run()
        c = calls()
        tries = [x for x in c if x["tool"] == "snapshot_battery.py" and "day_03" in snap_of(x) and "source=" in " ".join(x["args"])]
        check(len(tries) == 2 and rc2 == 0, f"E a failing part of the last day gets both attempts, then the watch completes (rc {rc2}, {len(tries)} tries)")
        b2 = [x for x in c if x["tool"] == "snapshot_battery.py" and "day_02" in snap_of(x)]
        check(all("--anchor" in x["args"] and "--prev" in x["args"] for x in b2), "E later days are anchored to day 1 and chained to the day before")
        check(not [x for x in c if x["tool"] == "snapshot_transfer.py" and "--snapshot" not in x["args"]], "E the fresh reference is run once per size")
        del os.environ["FAKE_FAIL"]
        open(log, "w").close()
        day(2, content="re-pushed")                     # day 2 changes after it was scored
        run()
        now[0] += 200
        run()
        stale = glob_stale = [p for p in os.listdir(os.path.join(out, "C")) if p.startswith("day_02") and ".stale_" in p]
        again = [x for x in calls() if x["tool"] == "snapshot_battery.py" and "day_02" in snap_of(x)]
        check(stale and len(again) == 2, f"E a re-pushed day's results are set aside and it is scored again ({len(stale)} set aside)")
        check(os.path.isfile(os.path.join(out, "series.md")) and os.path.isfile(os.path.join(out, "series.json")), "E the series is written")


def contract_f():
    print("[node2] F: the node queue")
    import node_queue as NQ
    with tempfile.TemporaryDirectory() as t:
        mark = os.path.join(t, "marks")
        os.makedirs(mark)

        def py(code):
            return [PY, "-c", code]

        def touch(name):
            return py(f"open({os.path.join(mark, name)!r}, 'a').write('x')")

        watch_code = (f"import os,sys; p={os.path.join(mark, 'w')!r}; n=len(open(p).read()) if os.path.exists(p) else 0; "
                      f"open(p,'a').write('x'); sys.exit(0 if n >= 2 else 3)")
        plan = {"items": [
            {"id": "a", "kind": "job", "cmd": touch("a"), "requires": []},
            {"id": "w", "kind": "watch", "cmd": py(watch_code), "requires": ["a"]},
            {"id": "bad", "kind": "job", "cmd": py("import sys; sys.exit(5)"), "requires": []},
            {"id": "after_bad", "kind": "job", "cmd": touch("after_bad"), "requires": ["bad"]},
        ]}
        json.dump(plan, open(os.path.join(t, "plan.json"), "w"))
        rc = NQ.Queue(t, max_attempts=2, backoff=0.0).loop(idle=0.0, sleep=lambda s: None)
        st = json.load(open(os.path.join(t, "state.json")))["items"]
        check(rc == 0 and st["a"]["status"] == "done" and st["w"]["status"] == "done", f"F jobs and the watch complete (rc {rc})")
        check(st["bad"]["status"] == "failed" and st["bad"]["attempts"] == 2, "F a job failing twice is `failed`")
        check(st["after_bad"]["status"] == "done", "F an item requiring a failed one still runs (no latch)")
        check(len(open(os.path.join(mark, "w")).read()) == 3, "F the watch ran until it reported complete")
        s2 = json.load(open(os.path.join(t, "state.json")))
        s2["items"]["a"].update(status="running", pid=999999, attempts=0)
        json.dump(s2, open(os.path.join(t, "state.json"), "w"))
        q = NQ.Queue(t)
        q.recover()
        check(q.st("a")["status"] == "pending" and q.st("a")["attempts"] == 0 and q.st("a")["interrupted"] == 1,
              "F a dead runner's item is an interruption, not a failed attempt, and runs again")
        s3 = json.load(open(os.path.join(t, "state.json")))
        s3["items"]["a"].update(status="running", pid=os.getpid())     # a child that outlived its runner: alive
        json.dump(s3, open(os.path.join(t, "state.json"), "w"))
        before = len(open(os.path.join(mark, "a")).read())
        q = NQ.Queue(t)
        q.loop(idle=0.0, once=True)
        check(len(open(os.path.join(mark, "a")).read()) == before, "F an item running under a live pid is never started twice")
        with tempfile.TemporaryDirectory() as t2:
            json.dump({"items": [{"id": "x", "kind": "job", "cmd": ["true"], "cwd": os.path.join(t2, "missing_dir")}]},
                      open(os.path.join(t2, "plan.json"), "w"))
            now = [0.0]
            q2 = NQ.Queue(t2, max_attempts=3, backoff=100.0, clock=lambda: now[0])
            q2.loop(idle=0.0, once=True)
            a1 = q2.st("x").get("attempts")
            q2.loop(idle=0.0, once=True)              # inside the back-off: not tried again
            a2 = q2.st("x").get("attempts")
            now[0] = 150.0
            q2.loop(idle=0.0, once=True)
            check(a1 == 1 and a2 == 1 and q2.st("x")["attempts"] == 2, f"F a launch error is a counted attempt, retried only after the back-off ({a1},{a2},{q2.st('x')['attempts']})")
        open(os.path.join(t, "PAUSE"), "w").close()
        before = len(open(os.path.join(mark, "a")).read())
        NQ.Queue(t).loop(idle=0.0, sleep=lambda s: None)
        check(len(open(os.path.join(mark, "a")).read()) == before, "F PAUSE starts nothing")


def contract_g():
    print("[node2] G: the plan and the pool")
    import node2_program as P
    d = P.plan("/h", "rev")
    ids = [i["id"] for i in d["items"]]
    a = [i for i in d["items"] if i["id"].startswith("A_") and i["id"] != "A_report"]
    check(ids[:4] == ["frames_source", "frames_target", "watch", "B_lp_sweep"] and ids[-1] == "A_report" and len(a) == 40,
          f"G the plan: frames, watch, B, 40 A items, the report ({len(ids)} items)")
    fr = [i for i in d["items"] if i["id"].startswith("frames_")]
    w = [i for i in d["items"] if i["id"] == "watch"][0]
    check(all(i["kind"] == "watch" and "--wait" in i["cmd"] for i in fr) and not w["requires"],
          "G frame sets wait for their copy (watch, --wait) and the watcher does not depend on them")
    seeds = [int(i["id"].rsplit("_s", 1)[1]) for i in a]
    check(seeds == sorted(seeds) and all(("newshare" in i["id"]) == ("/rev_newshare/" in i["cmd"][1]) for i in a),
          "G A items are interleaved by seed and each runs from its own tree")
    with tempfile.TemporaryDirectory() as t:
        for src, s in (("main", 1), ("node", 6)):
            p = os.path.join(t, src, "cliffwalking_std", f"ns_s{s}")
            os.makedirs(p)
            open(os.path.join(p, "result.json"), "w").write("{}")
        n = P.pool(os.path.join(t, "main"), os.path.join(t, "node"), os.path.join(t, "pooled"))
        check(n == 2 and os.path.islink(os.path.join(t, "pooled", "cliffwalking_std", "ns_s6")), "G pool links both waves' seeds")
        os.makedirs(os.path.join(t, "node", "cliffwalking_std", "ns_s1"))
        open(os.path.join(t, "node", "cliffwalking_std", "ns_s1", "result.json"), "w").write("{}")
        try:
            P.pool(os.path.join(t, "main"), os.path.join(t, "node"), os.path.join(t, "pooled2"))
            refused = False
        except SystemExit:
            refused = True
        check(refused, "G an overlapping seed is refused")


def main():
    for c in (contract_a, contract_b, contract_c, contract_d, contract_e, contract_f, contract_g):
        c()
    if FAILS:
        print(f"[node2] {len(FAILS)} FAILED")
        sys.exit(1)
    print("[node2] ALL PASS")


if __name__ == "__main__":
    main()
