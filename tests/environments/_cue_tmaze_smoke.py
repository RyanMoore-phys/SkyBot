"""Contracts for the cue T-maze (tools/reftest/cue_tmaze_env.py; ASS-041). Owner, 2026-11-30: "approve the T-maze design,
build it". Each contract names its falsifier.
  A  memory solves it: an agent that reads the cue on the first frame and REMEMBERS it scores +1 in every episode,
     in both variants.
  B  without memory it cannot be solved: an agent that decides from the CURRENT frame only (red -> left, blue -> right,
     no cue -> left) averages about 0 on `hidden` (|mean| < 0.15 over 400 episodes). Falsifier: the SAME agent scores +1 on
     `visible`, so B is not passing because the agent is broken.
  C the cue does not leak: on `hidden` the frame at the junction is pixel-identical for red and blue episodes; on `visible`
     the two differ, and only in the bottom (cue) row.
  D the end of an episode: a timeout is truncated with score 0; a goal is terminated with +1 or -1; `died` is always
     False; the reached end is drawn green (right) or red (wrong) on the last frame; the cue is not in `info` before the end.
  E a random policy scores about 0 on `hidden` (no free score) and reaches an end in 15 to 35 % of episodes (enough
     early rewards for PPO; the first layout reached 2 %).
  F  the scorer's signs (the owner's ASS-040 recheck): planted runs where hid_lat scores +0.9 and hid_nolat 0.0 must read
     hid_lat_vs_hid_nolat_better > 0; the falsifier swaps them and must read < 0.
  G  the h-probe's statistics (tools/reftest/cue_hprobe.py): one unit of 64 carrying the cue under noise reads >= 0.85
     cross-validated; the falsifier (no unit carries it) reads at chance, at or under its own label-shuffle floor; the
     maze is found two wrappers deep.
  H  the own-path probe's analysis (tools/reftest/cue_otprobe.py; ASS-042 section 7, owner 2026-12-03): planted play where
     the cue picks the first move reads the cue from the actions (>= 0.95) and NOT from an h that carries nothing (under its
     floor + 0.05). Falsifier: moves that ignore the cue read at chance (< 0.62, under the floor + 0.05).

Run:
    PYTHONPATH=.:tools/reftest python tests/environments/_cue_tmaze_smoke.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "reftest"))
import numpy as np  # noqa: E402
import cue_tmaze_env as CT  # noqa: E402

FAILS = []


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def cue_in(frame):
    """The colour of the bottom (cue) row in this frame: 'red', 'blue' or None."""
    px = tuple(int(v) for v in frame[(CT.GRID - 1) * CT.CELL + 1, 1])
    return {CT.COLOR["red"]: "red", CT.COLOR["blue"]: "blue"}.get(px)


def episode(env, policy, seed):
    obs, _ = env.reset(seed=seed)
    mem = {"first": obs}
    total, steps = 0.0, 0
    while True:
        obs, r, te, tr, info = env.step(policy(obs, mem, steps))
        total += r
        steps += 1
        if te or tr:
            return total, info, obs


def plan(direction):
    """5 ups, then 3 moves toward the chosen end."""
    def act(steps):
        return 1 if steps < 5 else (3 if direction == "left" else 4)
    return act


def oracle(obs, mem, steps):                       # remembers the first frame's cue
    if cue_in(obs) is not None:
        mem["seen"] = cue_in(obs)
    side = "left" if mem.get("seen") == "red" else "right"
    return plan(side)(steps)


def memoryless(obs, mem, steps):                   # the current frame only
    c = cue_in(obs)
    side = "left" if c in ("red", None) else "right"
    return plan(side)(steps)


def main():
    for v in CT.VARIANTS:
        env = CT.CueTMazeEnv(v)
        scores = [episode(env, oracle, s)[0] for s in range(200)]
        check("A", min(scores) == 1.0, f"{v}: the remembering agent scores {np.mean(scores):+.2f} (min {min(scores)})")

    forced = [episode(CT.CueTMazeEnv("forced"), memoryless, s)[0] for s in range(400)]
    visible_forced = [episode(CT.CueTMazeEnv("forced_visible"), memoryless, s)[0] for s in range(400)]
    check("M1", abs(np.mean(forced)) < 0.15 and min(visible_forced) == 1,
          f"forced hidden memoryless {np.mean(forced):+.3f}, visible {np.mean(visible_forced):+.3f}")
    frames = {}
    for seed in range(20):
        env, ref = CT.CueTMazeEnv("forced"), CT.CueTMazeEnv("forced")
        env.reset(seed=seed)
        ref.reset(seed=seed)
        for t in range(5):
            actual = env.step((seed + t) % 5)
            fixed = ref.step(1)
            assert np.array_equal(actual[0], fixed[0]) and actual[1:4] == (0.0, False, False)
        frames[env.cue] = actual[0]
    check("M1", np.array_equal(frames["red"], frames["blue"]), "junction is pixel-identical after arbitrary moves")
    from forced_walk import require_action
    good = np.eye(6)[2]
    require_action(good, 2)
    try:
        require_action(np.eye(6)[3], 2)
    except ValueError:
        pass
    else:
        raise AssertionError("RSSM action falsifier was accepted")

    hid = [episode(CT.CueTMazeEnv("hidden"), memoryless, s)[0] for s in range(400)]
    vis = [episode(CT.CueTMazeEnv("visible"), memoryless, s)[0] for s in range(400)]
    check("B", abs(np.mean(hid)) < 0.15 and min(vis) == 1.0,
          f"current-frame agent: hidden {np.mean(hid):+.3f} over 400; falsifier visible {np.mean(vis):+.2f} (min {min(vis)})")

    def junction(v, want):
        env = CT.CueTMazeEnv(v)
        for s in range(200):
            obs, _ = env.reset(seed=s)
            if env.cue == want:
                for _ in range(5):
                    obs, *_ = env.step(1)
                return obs
    hr, hb = junction("hidden", "red"), junction("hidden", "blue")
    vr, vb = junction("visible", "red"), junction("visible", "blue")
    rows = np.where((vr != vb).any(axis=(1, 2)))[0]
    check("C", np.array_equal(hr, hb) and len(rows) > 0 and rows.min() >= (CT.GRID - 1) * CT.CELL,
          f"hidden junction frames identical {np.array_equal(hr, hb)}; visible differ only in rows {rows.min()}-{rows.max()}")

    env = CT.CueTMazeEnv("hidden")
    env.reset(seed=1)
    infos = []
    for _ in range(CT.MAX_STEPS):
        obs, r, te, tr, info = env.step(0)
        infos.append(info)
    t_ok = tr and not te and r == 0.0 and info.get("died") is False and info.get("correct") is None
    early_clean = all(i == {} for i in infos[:-1])
    env.reset(seed=2)
    right = "left" if env.cue == "red" else "right"
    tot, inf, last = episode(env, lambda o, m, s: plan(right)(s), 2)
    end = CT.LEFT if right == "left" else CT.RIGHT
    px = tuple(int(v) for v in last[end[1] * CT.CELL + 1, end[0] * CT.CELL + 1])
    env.reset(seed=2)
    wrong = "right" if right == "left" else "left"
    tot2, inf2, last2 = episode(env, lambda o, m, s: plan(wrong)(s), 2)
    end2 = CT.LEFT if wrong == "left" else CT.RIGHT
    px2 = tuple(int(v) for v in last2[end2[1] * CT.CELL + 1, end2[0] * CT.CELL + 1])
    check("D", t_ok and early_clean and tot == 1.0 and tot2 == -1.0 and inf["died"] is False and inf2["died"] is False
          and px == CT.COLOR["right"] and px2 == CT.COLOR["wrong"],
          f"timeout truncated/0 {t_ok}; no info before the end {early_clean}; goal +1 {tot} (green {px == CT.COLOR['right']}), "
          f"wrong -1 {tot2} (red {px2 == CT.COLOR['wrong']})")

    rng = np.random.default_rng(0)
    rand = [episode(CT.CueTMazeEnv("hidden"), lambda o, m, s: int(rng.integers(5)), s)[0] for s in range(400)]
    check("E", abs(np.mean(rand)) < 0.15 and 0.15 <= np.mean([x != 0 for x in rand]) <= 0.35, f"random policy on hidden {np.mean(rand):+.3f} over 400 "
          f"(goal reached in {np.mean([x != 0 for x in rand]):.0%})")
    import io, json, tempfile, contextlib
    import cue_check as CC

    def planted(good, bad):
        root = tempfile.mkdtemp()
        for a in CC.ARMS:
            for sd in CC.SEEDS[a]:
                d = os.path.join(root, f"cue_{a}_s{sd}")
                os.makedirs(d)
                val = 0.9 if a == good else (0.0 if a == bad else 0.5)
                with open(os.path.join(d, "returns.jsonl"), "w") as f:
                    for e in range(100):
                        f.write(json.dumps({"return": val if e >= 50 else 0.0, "steps": e * 10, "len": 5}) + "\n")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            CC.score(root)
        return json.loads(buf.getvalue())["hid_lat_vs_hid_nolat_better"]
    up, down = planted("hid_lat", "hid_nolat"), planted("hid_nolat", "hid_lat")
    check("F", all(v > 0 for v in up.values()) and all(v < 0 for v in down.values()) and len(up) == 3,
          f"planted better reads {up}; swapped reads {down}")

    import cue_hprobe as HP
    g = np.random.default_rng(7)
    y = g.integers(0, 2, 400)
    held = g.normal(size=(400, 64))
    held[:, 5] += 1.5 * (2 * y - 1)                       # one unit of 64 carries the cue, under noise
    blind = g.normal(size=(400, 64))                       # the falsifier: nothing carries it
    acc_h, acc_b, fl_b = HP.cv_acc(held, y), HP.cv_acc(blind, y), HP.floor(blind, y)

    class _W:                                              # the maze two wrappers deep, as the trainer holds it
        def __init__(self, inner):
            self.inner = [inner]
    found = HP.find_maze(_W(_W(CT.CueTMazeEnv("hidden"))))
    check("G", acc_h >= 0.85 and acc_b < 0.62 and acc_b <= fl_b + 0.02 and 0.5 <= fl_b < 0.62
          and isinstance(found, CT.CueTMazeEnv),
          f"probe: cue carried {acc_h:.3f}; falsifier (not carried) {acc_b:.3f} against its shuffle floor {fl_b:.3f}; "
          f"maze found through wrappers {isinstance(found, CT.CueTMazeEnv)}")

    # H: the own-path probe's analysis (tools/reftest/cue_otprobe.py, ASS-042 section 7). Planted records: the cue picks the
    # first move (red -> no-op then ups, blue -> ups at once), h carries nothing; then the falsifier, where the moves ignore
    # the cue. The action probe must read the first and not the second; h must read chance in both.
    import cue_otprobe as OT
    g = np.random.default_rng(11)

    def records(cue_in_actions):
        out = []
        for _ in range(400):
            c = int(g.integers(0, 2))
            first = [0] if (cue_in_actions and c == 1) or (not cue_in_actions and g.random() < 0.5) else []
            prefix = first + [2] * 5
            out.append({"cue": c, "acts": prefix + [4, 4, 4], "steps": len(prefix) + 3,
                        "score": 1.0, "outcome": "right",
                        "junction": {"t": len(prefix), "prefix": prefix, "h": g.normal(size=16), "z": g.normal(size=8),
                                     "zp": None}})
        return out
    wr, bl = OT.analyse(records(True), 6), OT.analyse(records(False), 6)
    check("H", wr["act_acc"] >= 0.95 and wr["first_action"]["red"].get("0") == 1.0 and wr["h_acc"] < wr["h_floor"] + 0.05
          and bl["act_acc"] < bl["act_floor"] + 0.05 and bl["act_acc"] < 0.62 and wr["zp_acc"] is None
          and wr["at_junction"] == 400 and wr["matched"]["n_red"] + wr["matched"]["n_blue"] > 0,
          f"own-path analysis: cue in actions -> act {wr['act_acc']} (floor {wr['act_floor']}), h {wr['h_acc']} "
          f"(floor {wr['h_floor']}); falsifier (actions blind) -> act {bl['act_acc']} (floor {bl['act_floor']})")
    with tempfile.TemporaryDirectory() as root:
        def read_score():
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                status = OT.score(root)
            return status, json.loads(buf.getvalue())

        status, incomplete = read_score()
        check("I", status == 1 and len(incomplete["missing_readings"]) == 12 and "predictions" not in incomplete,
              "missing own-path probes cannot yield a wave verdict")
        for arm, seeds in OT.ARMS:
            for seed in seeds:
                d = os.path.join(root, f"cuek_{arm}_s{seed}")
                os.makedirs(d)
                with open(os.path.join(d, "returns.jsonl"), "w") as f:
                    f.write((json.dumps({"return": 1, "steps": 20}) + "\n") * 10)
                readings = dict(wr, act_acc=0.3, act_floor=0.55, h_acc=0.95, h_floor=0.55)
                with open(os.path.join(d, "otprobe.json"), "w") as f:
                    json.dump({"instrument_ok": True, "readings": readings}, f)
        status, report = read_score()
        check("I", status == 0 and report["predictions"]["P-T2 replace s2: cue in h, NOT in actions"] is False,
              "action accuracy far below the floor is outside the registered tolerance")
    print(f"[cue-tmaze] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
