"""The gate before the birth, G1 to G3 (GOV-040 section 4), on throwaway brains: is a pause whole, is it quick, and does a kill ever cost the brain?

  g1  one brain lives, saves and goes on (the twin that was never paused); another process wakes from the save. Both are then given the same thing to do: STUDY lessons from
      their own memory, then DECISIONS movements over the same pictures. Every weight, momentum and movement must be the same. FALSIFIER: the ordinary save, without
      whole.pt, must NOT pass. Not compared: the world itself, which starts a new episode after any pause (so the twin's own
      episode is closed at that moment too).
  g2  20 pauses at random moments (the stop file), every second one while a save is being written. Each: how long until it is saved and gone, and is the last movement it
      made in the save.
  g3  20 kills (SIGKILL) at random moments, every second one while a save is being written. Each time it must wake from a save whose every fingerprint holds.

    PYTHONPATH=.:tools MUJOCO_GL=egl python tools/ready_gate.py g1|g2|g3 --home DIR [--n 20] [--seed 1]
"""
import argparse
import copy
import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]
os.environ.setdefault("PORT_IMAGE", "64")
os.environ.setdefault("PORT_GAMES_DIR", os.path.join(ROOT, "configs/games/body"))
for k, v in dict(PORT_SEG="64", PORT_STREAMS="2", PORT_WM_EVERY="32", PORT_ASYNC_WM="0", PORT_TRAIN_ITERS="2", PORT_THREADS="2", PORT_LOG_LEVEL="INFO").items():
    os.environ.setdefault(k, v)
STUDY, DECISIONS, TARGET_S = 6, 24, 60.0
GAME = "reach_seen"


def build(home, seed, whole=True):
    import brain_portability as BP
    from developmental_ai.infra.stack import InfraStack  # noqa: F401  (the loop's own imports, before threads)
    cfg = BP.runnable(GAME, home, seed=seed)
    cfg["loop"]["whole_save"] = {"enabled": whole, "keep": 3}
    cfg["loop"]["checkpoint_interval"] = 128                       # one save a segment: a kill during a save has to be likely
    cfg["diagnostic"] = {"enabled": True, "label": "ready_gate"}
    cfg["body_planner"] = dict(cfg.get("body_planner") or {}, birth=64)          # it plans within a segment
    cfg["world_model"]["batch_size"] = 2
    return BP.build(cfg)


def _hash(o, h=None):
    """Every number inside, in a fixed order."""
    import numpy as np
    import torch
    top = h is None
    h = h or hashlib.sha256()
    if isinstance(o, torch.Tensor):
        h.update(o.detach().cpu().contiguous().numpy().tobytes())
    elif isinstance(o, np.ndarray):
        h.update(np.ascontiguousarray(o).tobytes())
    elif isinstance(o, dict):
        for k in sorted(o, key=str):
            h.update(str(k).encode())
            _hash(o[k], h)
    elif isinstance(o, (list, tuple)):
        for x in o:
            _hash(x, h)
    else:
        h.update(repr(o).encode())
    return h.hexdigest()[:16] if top else None


def do_the_same(ai, randoms) -> dict:
    """What a brain does next, as fingerprints: the replay it draws from, its lessons, its movements."""
    import numpy as np
    import torch
    from developmental_ai.infra.whole_save import set_random
    out = {"before": {"wm": {k: _hash(v) for k, v in ai.world_model.state_dict().items()}, "wm_opt": _hash(ai.world_model.optimizer.state_dict()), "updates": int(ai.world_model.updates),
                      "policy": _hash(ai.policy.get_state_dict()), "planner": _hash(ai._planner.state_dict()), "lived": int(ai._planner.lived)}}
    set_random(randoms)
    for s in ai.replay_buffer.streams:                            # a pause ends the episode it falls in (the world starts anew): the twin's is closed too
        s._current_episode_start = s.position
        s._starts_cache.clear()
    b = ai.replay_buffer.sample_sequences(batch_size=2, seq_len=int(ai.config["world_model"]["sequence_length"]), device=ai.device)
    out["memory_drawn"] = {k: _hash(v) for k, v in b.items() if isinstance(v, (torch.Tensor, np.ndarray))}
    ai._wm_train_iters = STUDY
    ai._train_world_model()
    out["studied"] = {"wm": _hash(ai.world_model.state_dict()), "wm_opt": _hash(ai.world_model.optimizer.state_dict()), "planner": _hash(ai._planner.state_dict())}
    core, moves = ai.world_model.rssm, []
    state = core.initial_state(ai._num_envs, ai.device)
    for _ in range(DECISIONS):
        moves.append(ai._planner.act(core, state).copy())
        ai._planner.left -= 1
    out["moves"] = _hash(moves)
    return out


def lived_log(ai, home):
    """One line for every decision made (the harness reads; the brain is not told): what a pause must not lose."""
    ai._body_plan(ai._num_envs)
    p, f = ai._planner, open(os.path.join(home, "lived.txt"), "a", buffering=1)
    act = p.act

    def told(*a, **k):
        f.write(f"{int(p.lived)}\n")
        return act(*a, **k)
    p.act = told
    return lambda: p.__dict__.pop("act", None)


def life(home, seed, segs, mark):
    ai = build(home, seed)
    if mark:
        import developmental_ai.infra.whole_save as W
        off, rest = lived_log(ai, home), W.rest_of

        def clean(loop):                                          # the harness's own hook must not be saved inside the brain
            hook = loop._planner.__dict__.pop("act", None)
            try:
                d = rest(loop)
                d["planner"] = copy.deepcopy(d["planner"])
                return d
            finally:
                if hook:
                    loop._planner.act = hook
        W.rest_of = clean
    ai.run(total_timesteps=segs * 128, verbose=0, log_interval=10 ** 9)
    if mark:
        off()
    return ai


def child(home, seed, segs):
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.path.join(ROOT, "tools"))
    log = open(os.path.join(home, "life.log"), "a")
    return subprocess.Popen([sys.executable, os.path.abspath(__file__), "life", "--home", home, "--seed", str(seed), "--segs", str(segs)], env=env, cwd=ROOT,
                            stdout=log, stderr=log)


def last_lived(home):
    try:
        with open(os.path.join(home, "lived.txt")) as f:
            x = f.read().split("\n")
        return int(x[-2]) if len(x) > 1 else 0
    except (OSError, ValueError):
        return 0


def saved_lived(save):
    import torch
    return int(torch.load(os.path.join(save, "whole.pt"), map_location="cpu", weights_only=False)["planner"].lived)


def g1(a):
    import torch
    from developmental_ai.infra import whole_save as W
    os.makedirs(a.home, exist_ok=True)
    twin = life(a.home, a.seed, a.segs, False)
    save, bad = W.newest_whole(os.path.join(a.home, "logs", "saves"))
    assert save and not bad, (save, bad)
    r = torch.load(os.path.join(save, "whole.pt"), map_location="cpu", weights_only=False)["random"]
    out = {"never_paused": do_the_same(twin, copy.deepcopy(r))}
    twin.close()
    for name in ("woken", "ordinary_save"):
        env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.path.join(ROOT, "tools"))
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "wake", "--home", a.home, "--seed", str(a.seed), "--way", name], env=env, cwd=ROOT, capture_output=True, text=True)
        lines = [x for x in p.stdout.splitlines() if x.startswith("SAME ")]
        if not lines:
            raise RuntimeError(p.stderr[-1500:])
        out[name] = json.loads(lines[-1][5:])
    flat = lambda d, pre="": {k2: v2 for k, v in d.items() for k2, v2 in (flat(v, pre + k + ".") if isinstance(v, dict) else {pre + k: v}).items()}
    t = flat(out["never_paused"])
    out["differs"] = {n: [k for k in t if flat(out[n]).get(k) != t[k]] for n in ("woken", "ordinary_save")}
    out["falsifier_holds"] = bool(out["differs"]["ordinary_save"])
    out["passes"] = not out["differs"]["woken"] and out["falsifier_holds"]
    return out


def wake(a):
    import torch
    from developmental_ai.infra import whole_save as W
    save, _ = W.newest_whole(os.path.join(a.home, "logs", "saves"))
    r = torch.load(os.path.join(save, "whole.pt"), map_location="cpu", weights_only=False)["random"]
    home = a.home
    if a.way == "ordinary_save":                                  # the same folder as the old save would have left it
        import shutil
        home = os.path.join(a.home, "ordinary")
        shutil.rmtree(home, ignore_errors=True)
        shutil.copytree(save, os.path.join(home, "logs", "checkpoints"), ignore=shutil.ignore_patterns("whole.pt", W.LIST))
    ai = build(home, a.seed, whole=a.way == "woken")
    ai._body_plan(ai._num_envs)
    print("SAME " + json.dumps(do_the_same(ai, r)))
    ai.close()


def many(a, kill):
    from developmental_ai.infra import whole_save as W
    os.makedirs(a.home, exist_ok=True)
    saves, stop, rng, rows = os.path.join(a.home, "logs", "saves"), os.path.join(a.home, "STOP"), random.Random(a.seed), []
    for i in range(a.n):
        before, kept = last_lived(a.home), len(W._named(saves))
        newest = (W._named(saves) or [""])[-1]
        p = child(a.home, a.seed, 100000)
        t0 = time.time()
        while p.poll() is None and (last_lived(a.home) <= before or (W._named(saves) or [""])[-1] == newest) and time.time() - t0 < 900:
            time.sleep(0.2)                                       # awake, living, and one save of its own made
        time.sleep(rng.uniform(0, a.wait))
        during = False
        if i % 2:
            t1 = time.time()
            while not during and p.poll() is None and time.time() - t1 < 300:
                during = any(x.startswith(".new_") for x in os.listdir(saves))
                time.sleep(0 if during else 0.001)
        row = {"i": i, "alive": p.poll() is None, "during_save": during, "lived": last_lived(a.home)}
        t2 = time.time()
        if kill:
            p.send_signal(signal.SIGKILL)
        else:
            open(stop, "w").close()
            during = row["during_save"] = during and any(x.startswith(".new_") for x in os.listdir(saves))      # still half made once the pause was asked for
        p.wait()
        row["seconds"], row["exit"] = round(time.time() - t2, 1), p.returncode
        if not kill:
            os.remove(stop)
        row["lived"] = last_lived(a.home)
        save, bad = W.newest_whole(saves)
        row.update(save=save and os.path.basename(save), damaged=bad, saved=save and saved_lived(save), left_half_made=[x for x in os.listdir(saves) if x.startswith(".new_")])
        if kill:
            row["during_save"] = bool(row["left_half_made"])      # the proof is what the kill left behind, not what was seen before it (waking clears it away)
        row["lost"] = None if save is None else row["lived"] + (0 if kill else 2) - row["saved"]      # two streams: the last line was written before that movement counted
        rows.append(row)
        print(json.dumps(row), flush=True)
    last = child(a.home, a.seed, 1).wait()                        # the last one must wake too: a short life, to its own end
    good = [r["alive"] and r["save"] and not r["damaged"] and (r["lost"] <= 2 * 128 if kill else r["lost"] == 0 and r["exit"] == 0 and r["seconds"] <= TARGET_S) for r in rows]
    log = open(os.path.join(a.home, "life.log")).read()
    return {"rows": rows, "good": sum(map(bool, good)), "of": a.n, "slowest_s": max(r["seconds"] for r in rows), "during_saves": sum(r["during_save"] for r in rows),
            "woke": log.count("woke from"), "last_wake_exit": last, "tracebacks": log.count("Traceback"),
            "passes": all(good) and "Traceback" not in log and log.count("woke from") >= a.n and last == 0 and sum(r["during_save"] for r in rows) >= a.n // 2}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("g1", "g2", "g3", "life", "wake"))
    ap.add_argument("--home", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--segs", type=int, default=4)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--wait", type=float, default=20.0, help="up to this many seconds more before each pause or kill")
    ap.add_argument("--way", default="woken")
    a = ap.parse_args()
    a.home = os.path.abspath(a.home)
    import logging
    logging.basicConfig(level=logging.INFO)
    if a.what == "life":
        life(a.home, a.seed, a.segs, True).close()
        return 0
    if a.what == "wake":
        wake(a)
        return 0
    r = g1(a) if a.what == "g1" else many(a, a.what == "g3")
    with open(os.path.join(a.home, f"{a.what}.json"), "w") as f:
        json.dump(r, f, indent=1)
    print("GATE " + json.dumps({"test": a.what, **{k: v for k, v in r.items() if k != "rows"}}))
    return 0 if r["passes"] else 1


if __name__ == "__main__":
    sys.exit(main())
