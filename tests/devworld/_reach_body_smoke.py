"""GOV-037 5.6 A2, step 2: SkyBot's own loop acting through joints instead of buttons.

  A  The body world: two joints in [-1, 1], the brain's canonical 3 x 64 x 64 frame, stepped from a pool of threads without stalling
     (a renderer belongs to one thread; the first run in the loop hung on its first step). A new target every episode although the
     loop resets with one fixed seed. FALSIFIER: an action of the wrong size is refused, and one outside [-1, 1] is counted.
  B  A game without `body: true` is still refused joints, and a body must use exactly [-1, 1]. The refused world was built and
     dropped without close(): it must not hang (it did, 2026-12-22: its renderer was collected on the wrong thread).
  C  The monitors' action code: a button is itself; a body's joints give 9 codes, all inside the drift monitor's bins.
  D  Imagined movements are what the body would receive: inside [-1, 1], and spread as the head's own spread says.
  E  Touch (GOV-038 3.9): the skin says 1 exactly when hand and ball meet; the exam only says "touch"; a glass ball is felt but not seen, and
     nothing else in the picture changes. Without the switches the body vector is as before. FALSIFIER: asking for touch without a skin is refused.
  F  Lamps (GOV-038 3.5, 3.11): both streams live in the same play world, the zone of every moment is logged and never told; in the rich one the law holds in a
     tenth of the directions and the other lamp flickers. Without `game.toys` nothing changes (E's red pixels).
  G  A changed world (GOV-038 3.12): another ball, another table or another forearm, and nothing else: the unchanged world's picture is as it was, a colour changes only its
     own pixels, a longer forearm puts the hand where its own geometry says. FALSIFIER: solved with the old arm's length the hand misses the ball.
  life (slow, about 2 minutes on a laptop): the REAL loop (tools/brain_portability.py tour), 2 streams, joints throughout: finishes,
     every action inside the range, the world model trained on them, no traceback anywhere at DEBUG level.

Run: PYTHONPATH=. python tests/devworld/_reach_body_smoke.py [quick|life]      (MuJoCo; MUJOCO_GL=egl on a headless host)
"""
import json
import os
import subprocess
import sys
import tempfile
import types
from concurrent.futures import ThreadPoolExecutor

import gymnasium as gym
import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from developmental_ai.core.developmental_loop import DevelopmentalAI  # noqa: E402
from developmental_ai.environments.universal import UniversalBodyWrapper  # noqa: E402
from developmental_ai.environments.wrappers import make_env  # noqa: E402
from developmental_ai.infra.stack import InfraStack  # noqa: E402
from developmental_ai.policy.actor_critic import StandaloneActorCritic  # noqa: E402

FAILS = []
CFG = yaml.safe_load(open(os.path.join(ROOT, "configs/games/body/reach_body.yaml")))["game"]


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}", flush=True)
    if not cond:
        FAILS.append(name)


def make(i=0, **kw):
    return make_env(env_name=CFG["env_name"], curriculum=False, image_size=64, stream_index=i, seed=1, game_cfg=dict(CFG, **kw),
                    universal={"enabled": True, "action_slots": 48, "image_size": 64})[0]


def quick():
    envs = [make(i) for i in range(2)]
    first, starts = [e.reset(seed=5)[0] for e in envs], []
    g, ends = np.random.default_rng(0), 0
    with ThreadPoolExecutor(4) as pool:
        for _ in range(110):
            out = [f.result(timeout=30) for f in [pool.submit(e.step, g.uniform(-1, 1, 2)) for e in envs]]
            for e, o in zip(envs, out):
                if o[2]:
                    ends += 1
                    starts.append(e.reset(seed=5)[0])
    body = envs[0].unwrapped
    try:
        envs[0].step(np.zeros(3))
        refused = False
    except ValueError:
        refused = True
    before = body._out_ep
    envs[0].step(np.array([2.0, 0.0]))
    check("A", envs[0].action_dim == 2 and not envs[0].is_discrete and first[0].size == 3 * 64 * 64 and ends == 4
          and np.abs(starts[0] - starts[2]).max() > 0.05 and refused and before == 0 and body._out_ep == 1,
          f"2 worlds x 110 steps from 4 threads, {ends} episodes; a new target each; wrong size refused {refused}; out-of-range counted")
    [e.close() for e in envs]

    class Wide(gym.Env):
        action_space = gym.spaces.Box(-2.0, 2.0, (2,), np.float32)
        observation_space = gym.spaces.Box(0.0, 1.0, (3 * 64 * 64,), np.float32)

    n = 0
    for build in (lambda: make(body=False), lambda: UniversalBodyWrapper(Wide(), 64)):
        try:
            build()
        except ValueError:
            n += 1
    check("B", n == 2, f"{n} of 2 refused: joints without `body: true`, and a range other than [-1, 1]")

    def code(d, a):
        return DevelopmentalAI._action_code(types.SimpleNamespace(is_discrete=d), a)

    grid = {code(False, np.array([x, y])) for x in (-1, -0.5, 0, 0.5, 1) for y in (-1, -0.5, 0, 0.5, 1)}
    with tempfile.TemporaryDirectory() as d:
        bins = InfraStack({"log_dir": d}, action_dim=2, continuous=True).drift.n_bins
        bins_b = InfraStack({"log_dir": d}, action_dim=48).drift.n_bins
    check("C", grid == set(range(9)) and bins == 9 and bins_b == 48 and code(True, 7) == 7, f"codes {sorted(grid)}, bins {bins}; buttons {bins_b}")

    torch.manual_seed(0)
    p = StandaloneActorCritic(obs_dim=8, action_dim=2, hidden_dim=32, continuous=True, continuous_draw="tanh", device="cpu")
    with torch.no_grad():
        p.actor.log_std[:] = torch.log(torch.tensor([0.1, 3.0]))
        a = p.imagined_action(p._augment(p._encode(torch.zeros(4000, 8)), None, None))
    sd = torch.atanh(a.clamp(-0.9999, 0.9999)).std(0)
    check("D", tuple(a.shape) == (4000, 2) and float(a.abs().max()) <= 1.0 and abs(float(sd[0]) - 0.1) < 0.01 and float(sd[1]) > 1.5,
          f"4,000 imagined movements, largest {float(a.abs().max()):.3f}, spread before the squash {sd.tolist()} (head: 0.1, 3.0)")


    e, glass, plain = (make(0, body_sense=True, exam_every=1, **k) for k in (dict(touch=True, exam="touch"), dict(touch=True, exam="touch", ball="glass"), {}))
    from tools.devworld import reach_world as W
    seen = [x.reset(seed=5)[0] for x in (e, glass, plain)]
    w, skins, told, hits = e.unwrapped.world, [], set(), 0
    red = lambda f: int(((f.reshape(3, -1)[0] > 0.45) & (f.reshape(3, -1)[1] < 0.3)).sum())
    first, where = [red(np.asarray(x)) for x in seen], []
    for t in range(120):
        q = W.ik(w.target())
        a = np.array([(q[0] - W.J1[0]) / (W.J1[1] - W.J1[0]), (q[1] - W.J2[0]) / (W.J2[1] - W.J2[0])]) * 2 - 1 if t % 50 > 20 else g.uniform(-1, 1, 2)
        for x in (e, glass, plain):
            o, _, te, tr, info = x.step(a)
            v = info["proprio"]
            if x is plain:
                where.append(float(np.abs(v[6:]).max()))
            else:
                d = x.unwrapped.world.distance()
                skins.append(v[6] == float(d <= W.TOUCH))
                hits += int(v[6])
            if not (te or tr) and x is not plain:
                told.add(str(info["told_goal"]))
            if te or tr:
                x.reset(seed=5)
    try:
        make(0, exam="touch")
        refused = False
    except ValueError:
        refused = True
    check("E", all(skins) and 20 < hits < 200 and told == {"touch"} and first[0] >= 8 and first[1] == 0 and first[2] == first[0] and max(where) == 0 and refused,
          f"the skin is right in {sum(skins)} of {len(skins)} moments ({hits} touches); told {told}; red pixels: seen {first[0]}, glass {first[1]}; refused without a skin {refused}")
    [x.close() for x in (e, glass, plain)]

    base, same, blue, dark = (W.ReachWorld(seed=3, **k) for k in ({}, dict(forearm=0.2), dict(ball_rgb=(0.1, 0.2, 0.9)), dict(table_rgb=(0.35, 0.4, 0.5))))
    f0, f1, f2, f3 = (x.reset(seed=8)[0].astype(int) for x in (base, same, blue, dark))
    moved = {n: np.abs(f - f0).max(-1) > 8 for n, f in (("ball", f2), ("table", f3))}
    ball = (f0[..., 0] > 115) & (f0[..., 1] < 77)
    long, off = W.ReachWorld(seed=3, render=False, forearm=0.26), {}
    for how in ("own", "old"):
        miss = []
        for k in range(20):
            long.reset(seed=k)
            q = W.ik(long.target(), 0.26 if how == "own" else W.L2)
            if q is not None:
                long.data.qpos[:2] = q
                long._mj.mj_forward(long.model, long.data)
                miss.append(long.distance())
        off[how] = float(np.mean(miss))
    check("G", np.abs(f0 - f1).max() <= 1 and moved["ball"].sum() < 40 and moved["ball"][ball].all() and moved["table"].mean() > 0.5 and moved["table"][ball].mean() < 0.34 and off["own"] < 1e-3
          and off["old"] > 0.03, f"unchanged {np.array_equal(f0, f1)}; pixels changed: ball {int(moved['ball'].sum())}, table {float(moved['table'].mean()):.2f} (of the ball's own, its rim: {float(moved['table'][ball].mean()):.2f}); the longer arm misses by {off}")
    [x.close() for x in (base, same, blue, dark, long)]

    from tools.devworld import play_world as V
    from tools.devworld.reach_body import world_of
    with tempfile.TemporaryDirectory() as d:
        two = [make(i, body_sense=True, toys="rich", world_seed=7, return_log=os.path.join(d, "r.jsonl")) for i in range(2)]
        infos = []
        for x in two:
            x.reset(seed=5)
            for _ in range(50):
                infos.append(x.step(g.uniform(-1, 1, 2))[4])
        rows = [json.loads(r) for r in open(os.path.join(d, "r.jsonl"))]
        same = two[0].unwrapped.world.sectors == two[1].unwrapped.world.sectors == V.rich_zones(world_of("rich", 7)["lawful_sector"])
        w, seen = two[0].unwrapped.world, {}
        for z in V.ZONES:
            hand = next(h for h in (0.3 * np.array([np.sin(a), np.cos(a)]) for a in np.linspace(-1.5, 1.5, 200)) if w.zone(h) == z)
            w.hand, cols = (lambda h=hand: h), []
            for _ in range(5):
                w._set_lamps()
                cols.append(np.concatenate([w.model.geom_rgba[w.lamp[s], :3] for s in (-1, 1)]))
            seen[z] = (float(np.std(cols, 0).max()), float(np.max(cols)))
            del w.hand
        [x.close() for x in two]
    check("F", same and len(rows) == 2 and all(sum(r["zones"].values()) == 50 for r in rows) and not any("zone" in str(sorted(i)) for i in infos)
          and [V.rich_zones(3).count(z) for z in V.ZONES] == [1, 4, 5] and seen["lawful"][0] < 1e-6 and seen["lawful"][1] > 0.5 and seen["noisy"][0] > 0.05
          and seen["between"] == (0.0, 0.25), f"zones an episode {rows[0]['zones'] if rows else None}; colour (spread, brightest) by zone {seen}")


def life():
    with tempfile.TemporaryDirectory() as d:
        games = os.path.join(d, "games")
        os.makedirs(games)
        doc = yaml.safe_load(open(os.path.join(ROOT, "configs/games/body/reach_body.yaml")))
        doc["game"]["return_log"] = os.path.join(d, "returns.jsonl")
        yaml.safe_dump(doc, open(os.path.join(games, "reach_body.yaml"), "w"))
        ovl = {"diagnostic": {"enabled": True, "label": "reach_body_smoke"},
               "policy": {"extrinsic_reward_weight": 1.0, "intrinsic_reward_weight": 0.0, "min_rows_per_update": 64, "minibatch_size": 32}}
        env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.path.join(ROOT, "tools"), PORT_GAMES_DIR=games, PORT_IMAGE="64", PORT_SEG="64",
                   PORT_SEGS="2", PORT_STREAMS="2", PORT_TRAIN_ITERS="2", PORT_WM_EVERY="32", PORT_ASYNC_WM="0", PORT_THREADS="4",
                   PORT_LOG_LEVEL="DEBUG", PORT_OVERLAY=json.dumps(ovl))
        out = os.path.join(d, "out")
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools/brain_portability.py"), "tour", "--order", "reach_body", "--seed", "1",
                            "--out", out], env=env, cwd=ROOT, capture_output=True, text=True, timeout=1500)
        res = json.load(open(os.path.join(out, "result.json"))) if os.path.isfile(os.path.join(out, "result.json")) else {}
        leg = (res.get("legs") or [{}])[0]
        log = open(os.path.join(out, "run.log")).read() + r.stderr
        rows = [json.loads(x) for x in open(doc["game"]["return_log"])]
        body = leg.get("body") or {}
        check("life", r.returncode == 0 and leg.get("steps") == 256 and leg.get("finite") and body.get("draw") == "tanh"
              and body.get("joints") == 2 and body.get("std") != [1.0, 1.0] and leg.get("wm_frames_trained", 0) > 0
              and len(rows) == 4 and all(x["out_of_range"] == 0 for x in rows) and "Traceback" not in log,
              f"exit {r.returncode}, {leg.get('steps')} decisions, head {body}, world-model frames {leg.get('wm_frames_trained')}, "
              f"{len(rows)} episodes, tracebacks {log.count('Traceback')}, last line {r.stdout.strip()[-160:]}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "quick"):
        quick()
    if what in ("all", "life"):
        life()
    print("[reach_body_smoke] " + ("ALL PASS" if not FAILS else f"FAILED: {FAILS}"))
    sys.exit(1 if FAILS else 0)
