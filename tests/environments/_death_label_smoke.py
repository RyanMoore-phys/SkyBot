"""A success that ends an episode is not a death (owner 2026-11-29: "yes, fix the death label"; ASS-038 section 4.3).

The live defect. `environments/gym_pixels.py` emitted "died" for EVERY terminated gym episode, and the loop's `_life_events`
counts a finished episode as a death when the game reports no `world.died` flag. So every game whose SUCCESS ends the episode
reported the success as a death. ASS-038 section 4.2 (Slurm jobs 161 and 172): in ViZDoom `basic` a kill ends the episode, and
life value recorded 133 to 300 "deaths" per run; channel C was paid NEGATIVELY at each kill, and the `emo` arm unlearned killing
(gain -115 to -141 in every seed, last tenth -287 against `rf0`'s +71; episode length rose from about 45 to 74 decisions, the
timeout: it stopped killing). In `my_way_home` the 6 to 15 "deaths" per run were goal reaches. Death prediction in `basic` was at
chance (AUC 0.35 to 0.60), as expected when the "deaths" are kills. The minimal worlds (hazard, chaser) and real Doom label deaths
from the world itself and were never affected.

The fix is in the game interface only (WP-16: the only per-game code), never a declared meaning:
    - `game.death` in a gym game's YAML: `terminal` | `info` | `never` | `{reward_below: X}`; absent = `terminal`, except that an
      env whose finished step carries `info["died"]` is read by it. A non-death termination emits "exit" (a break).
    - `tools/reftest/vizdoom_scenario_env.py` puts ViZDoom's own `is_player_dead()` in `info["died"]` on every finished step,
      and `RefGymAdapter` reads it (`info`) unless the YAML says otherwise.
    - `life_value.death_without_flag: death|break` (default death): a finished episode without any death flag is a break.

Contracts:
    1. `parse_death`: absent -> auto; the three names and `{reward_below: X}` parse; a typo and an unknown mapping key are refused.
    2. DEFAULT UNCHANGED. No `game.death`, an env with no flag: the event of every step over a random 400-step drive equals the
       OLD rule's (`["died"] if term else ["life_end"]`), and a success still reads world.died True (the witness).
    3. FALSIFIER. The old rule counts the success as a death; `info`, `{reward_below: 0}` and `never` do not. If the fix were
       absent (every mode equal to the old rule), this contract fails.
    4. MODES. A failure is a death under `info`, `{reward_below: 0}` and `terminal`; a success is a death only under `terminal`;
       `never` has no deaths. Through `_life_events` a non-death termination is a break.
    5. TRUNCATION is never a death in any mode (world.died False, `_life_events` a break).
    6. AUTO reads an env's own `info["died"]` when present; `info` without the key counts a death and warns once.
    7. `_life_events` switch: `break` makes a flagless finished episode a break; a flag is read as it is under both settings; the
       default `death` is the old rule. Source: both callers pass the switch (count 2) and the LifeValue build pops the key.
    8. The gym YAMLs: each has a valid `game.death`, pinned to the gymnasium termination semantics (and stated in a comment);
       FrozenLake (not slippery) through the real env: the hole is a death, the goal is an exit (skipped without pygame).
    9. The reference adapter defaults to `info`; the ViZDoom scenario env reports `is_player_dead()` (source), and, only if
       `vizdoom` imports, in real `basic` no finished episode is ever a death (the player cannot die there; a kill and a
       timeout are not deaths).
   11. NO-TIMEOUT SCENARIOS (ASS-013 section 46): in `take_cover` and `defend_the_line` (no episode_timeout) a death is a
       termination with died True, not a truncation; `defend_the_center` (timeout 2100) reads as before. Needs vizdoom.
   10. MINIMAL WORLDS UNCHANGED: hazard's death is a death, its step limit is not; `minimal_worlds.py` names no `game.death`
       and does not use gym_pixels.

Run:  PYTHONPATH=. python tests/environments/_death_label_smoke.py      (CPU; contract 9's real path needs vizdoom)
"""
from __future__ import annotations

import importlib.util
import logging
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from developmental_ai.environments import gym_pixels as GP  # noqa: E402

NAME = "_death_label_smoke"
CTRL = [{}, {"A0": 1}, {"A1": 1}, {"A2": 1}]
NOOP, SUCCEED, FAIL = 1, 2, 3            # slot k >= 1 presses native k - 1


def ok(msg):
    print(f"  PASS  {msg}")


class FakeGame(gym.Env):
    """Native 0 continues (reward 0), native 1 SUCCEEDS and ends the episode (reward +1), native 2 FAILS and ends it (reward -1)."""
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, render_mode=None, flag=False):
        self.render_mode = render_mode
        self.flag = bool(flag)
        self.action_space = gym.spaces.Discrete(3)
        self.observation_space = gym.spaces.Box(0.0, 1.0, (1,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(1, np.float32), {}

    def step(self, a):
        a = int(a)
        term = a in (1, 2)
        r = {0: 0.0, 1: 1.0, 2: -1.0}[a]
        info = {"died": a == 2} if (term and self.flag) else {}
        return np.zeros(1, np.float32), r, term, False, info

    def render(self):
        return np.zeros((8, 8, 3), np.uint8)


for _id, _flag in (("DeathLabelFake-v0", False), ("DeathLabelFakeFlag-v0", True)):
    if _id not in gym.registry:
        gym.register(id=_id, entry_point=FakeGame, kwargs={"flag": _flag})


def make(death=None, flag=False, max_steps=None, cls=GP.GymPixelsAdapter):
    g = {"name": "fake", "gym_id": "DeathLabelFakeFlag-v0" if flag else "DeathLabelFake-v0", "controller": CTRL,
         "timing": "synchronous"}
    if death is not None:
        g["death"] = death
    if max_steps:
        g["max_episode_steps"] = int(max_steps)
    e = cls(g, image_size=16)
    e.reset(seed=0)
    return e


def end_with(e, slot):
    """One step that ends the episode; returns (terminated, truncated, world.died or None)."""
    _, _, te, tr, info = e.step(slot)
    d = (info.get("world") or {}).get("died")
    e.reset(seed=0)
    return te, tr, d


def life_events():
    from developmental_ai.core.developmental_loop import DevelopmentalAI as DL
    return DL._life_events


def main():
    # 1 ---------------------------------------------------------------------------------------------------------------------
    assert GP.parse_death(None) == ("auto", None)
    for m in ("terminal", "info", "never", "Never "):
        assert GP.parse_death(m) == (m.strip().lower(), None)
    assert GP.parse_death({"reward_below": 0.5}) == ("reward_below", 0.5)
    for bad in ("termnal", {"reward_above": 1}, {"reward_below": 1, "x": 2}):
        try:
            GP.parse_death(bad)
        except ValueError:
            continue
        raise AssertionError(f"game.death {bad!r} must be refused")
    ok("1: parse_death reads absent/terminal/info/never/{reward_below}; a typo and an unknown key are refused")

    # 2 ---------------------------------------------------------------------------------------------------------------------
    rng = np.random.default_rng(0)
    e = make()
    new_ev, old_ev = [], []
    orig = e.env.step
    seen = {}

    def spy(a):
        out = orig(a)
        seen["out"] = out
        return out
    e.env.step = spy
    adv = e._engine_advance
    for _ in range(400):
        slot = int(rng.integers(0, 4))
        out = adv(slot)
        _, _, term, trunc, _ = seen["out"]
        new_ev.append(tuple(out["events"]))
        old_ev.append(tuple((["died"] if term else ["life_end"]) if (term or trunc) else []))
        if term or trunc:
            e.env.reset(seed=0)
    assert new_ev == old_ev, "absent game.death with no env flag must be byte-identical to the old rule"
    assert any(ev == ("died",) for ev in new_ev)
    te, tr, d = end_with(make(), SUCCEED)
    assert te and d is True, "witness: with no setting, a success is still a death (today's rule)"
    ok(f"2: default unchanged: {len(new_ev)} steps' events equal the old rule's; a flagless success still reads as a death")

    # 3 ---------------------------------------------------------------------------------------------------------------------
    old_success_is_death = True                         # the old rule: ["died"] if term (a success terminates)
    fixed = {"info": end_with(make("info", flag=True), SUCCEED)[2], "never": end_with(make("never"), SUCCEED)[2],
             "reward_below": end_with(make({"reward_below": 0.0}), SUCCEED)[2]}
    assert old_success_is_death and all(v is False for v in fixed.values()), fixed
    ok(f"3: FALSIFIER: the old rule counts the success as a death; the fixed modes do not ({fixed})")

    # 4 ---------------------------------------------------------------------------------------------------------------------
    ev = life_events()
    table = {}
    for label, kw in (("terminal", dict(death="terminal")), ("info", dict(death="info", flag=True)),
                      ("reward_below", dict(death={"reward_below": 0.0})), ("never", dict(death="never"))):
        s = end_with(make(**kw), SUCCEED)
        f = end_with(make(**kw), FAIL)
        table[label] = (s[2], f[2])
        for te, tr, d in (s, f):
            died, broke = ev([te or tr], [False], [{"world": {"died": d}}], 1)
            assert died == [bool(d)] and broke == [not d], (label, d, died, broke)
    assert table == {"terminal": (True, True), "info": (False, True), "reward_below": (False, True), "never": (False, False)}, table
    ok(f"4: (success, failure) deaths per mode {table}; a non-death termination is a break in _life_events")

    # 5 ---------------------------------------------------------------------------------------------------------------------
    for kw in (dict(), dict(death="terminal"), dict(death="info", flag=True), dict(death={"reward_below": 0.0}), dict(death="never")):
        e = make(max_steps=3, **kw)
        outs = [e.step(NOOP) for _ in range(3)]
        _, _, te, tr, info = outs[-1]
        assert te and info["world"]["died"] is False, (kw, te, tr, info["world"])
        died, broke = ev([True], [False], [info], 1)
        assert died == [False] and broke == [True]
    ok("5: a time-limit truncation is never a death in any mode (a break)")

    # 6 ---------------------------------------------------------------------------------------------------------------------
    assert end_with(make(flag=True), SUCCEED)[2] is False and end_with(make(flag=True), FAIL)[2] is True
    rec = []
    h = logging.Handler()
    h.emit = lambda r: rec.append(r.getMessage())
    GP.logger.addHandler(h)
    try:
        e = make("info", flag=False)
        d1 = end_with(e, SUCCEED)[2]
        d2 = end_with(e, SUCCEED)[2]
    finally:
        GP.logger.removeHandler(h)
    assert d1 is True and d2 is True and len([m for m in rec if "info['died']" in m]) == 1, (d1, d2, rec)
    ok("6: absent setting reads an env's own info['died']; `info` without the key counts a death and warns once")

    # 7 ---------------------------------------------------------------------------------------------------------------------
    infos = [{}, {"world": {"died": True}}, {"world": {"died": False}}, {"rewind": True}]
    d0, b0 = ev([True, True, True, True], [False] * 4, infos, 4)
    d1, b1 = ev([True, True, True, True], [False] * 4, infos, 4, "death")
    d2, b2 = ev([True, True, True, True], [False] * 4, infos, 4, "break")
    assert (d0, b0) == (d1, b1) == ([True, True, False, False], [False, False, True, True]), (d0, b0)
    assert (d2, b2) == ([False, True, False, False], [True, False, True, True]), (d2, b2)
    loop = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    assert loop.count("self._life_events(dones, restarted, step_infos, n, self._death_without_flag())") == 2
    assert loop.count('_c.pop("death_without_flag", None)') == 1
    ok("7: death_without_flag: default = old rule; `break` makes only a flagless end a break; both callers pass it; LifeValue pops it")

    # 8 ---------------------------------------------------------------------------------------------------------------------
    want = {"cartpole": "terminal", "acrobot": "never", "mountaincar": "never", "cliffwalking": "never", "taxi": "never",
            "frozenlake": {"reward_below": 0.5}}
    gdir = os.path.join(ROOT, "configs", "games", "gym")
    for name, w in want.items():
        path = os.path.join(gdir, name + ".yaml")
        g = yaml.safe_load(open(path))["game"]
        assert g.get("death") == w, (name, g.get("death"))
        GP.parse_death(g["death"])
        assert "game.death (ASS-038 section 4.3)" in open(path).read(), f"{name}: the reason is stated in a comment"
    msg = "skipped (pygame absent)"
    if importlib.util.find_spec("pygame") is not None:
        g = dict(yaml.safe_load(open(os.path.join(gdir, "frozenlake.yaml")))["game"])
        g["gym_kwargs"] = {"is_slippery": False}
        e = GP.GymPixelsAdapter(g, image_size=16)
        # FrozenLake 4x4 "SFFF/FHFH/FFFH/HFFG"; native 0 left, 1 down, 2 right, 3 up; slot = native + 1
        e.reset(seed=0)
        for s in (3, 2):                     # right, down -> the hole at (1, 1)
            _, _, te, _, info = e.step(s)
        assert te and info["world"]["died"] is True, info["world"]
        e.reset(seed=0)
        for s in (2, 2, 3, 3, 2, 3):          # down, down, right, right, down, right -> the goal
            _, _, te, _, info = e.step(s)
        assert te and info["world"]["died"] is False, info["world"]
        e.close()
        msg = "FrozenLake: the hole is a death, the goal is not"
    ok(f"8: every gym YAML sets game.death as gymnasium terminates it, with its reason; {msg}")

    # 9 ---------------------------------------------------------------------------------------------------------------------
    sys.path.insert(0, os.path.join(ROOT, "tools", "reftest"))       # how the harness loads them (not a package)
    from ref_gym_adapter import RefGymAdapter
    r = make(cls=RefGymAdapter, flag=True)
    assert r.death_mode == "info" and end_with(r, SUCCEED)[2] is False and end_with(r, FAIL)[2] is True
    assert make(death="never", cls=RefGymAdapter).death_mode == "never", "an explicit YAML setting wins"
    src = open(os.path.join(ROOT, "tools", "reftest", "vizdoom_scenario_env.py")).read()
    assert '"died": bool(self.game.is_player_dead())' in src
    msg = "real ViZDoom skipped (vizdoom absent)"
    if importlib.util.find_spec("vizdoom") is not None:
        from vizdoom_scenario_env import VizdoomScenarioEnv
        env = VizdoomScenarioEnv("basic", seed=1)
        rng = np.random.default_rng(1)
        ends = {"term": 0, "trunc": 0, "died": 0}
        try:
            for _ in range(4):
                env.reset(seed=int(rng.integers(1 << 30)))
                while True:
                    _, _, te, tr, info = env.step(int(rng.integers(env.action_space.n)))
                    if te or tr:
                        assert isinstance(info.get("died"), bool), info
                        ends["term"] += int(te)
                        ends["trunc"] += int(tr)
                        ends["died"] += int(info["died"])
                        break
        finally:
            env.close()
        assert ends["died"] == 0, f"basic: the player cannot die, so no end may be a death: {ends}"
        msg = f"real basic, 4 episodes {ends}: no death"
    ok(f"9: the reference adapter reads info['died']; the scenario env reports is_player_dead(); {msg}")

    # 11 --------------------------------------------------------------------------------------------------------------------
    # ASS-013 section 46 / ASS-038 4.11: scenarios with no episode_timeout (get_episode_timeout() == 0). Before the fix every
    # death there came back truncated=True, terminated=False (take_cover, defend_the_line, one random episode each), so the
    # adapter never saw a death. A death must be a TERMINATION with died True; a scenario WITH a timeout keeps its reading.
    try:
        import vizdoom  # noqa: F401
        have_vzd = True
    except Exception:
        have_vzd = False
    if have_vzd:
        from vizdoom_scenario_env import VizdoomScenarioEnv
        for scen in ("take_cover", "defend_the_line", "defend_the_center"):
            env = VizdoomScenarioEnv(scen, seed=3)
            try:
                env.reset(seed=3)
                for _ in range(20000):
                    _, _, te, tr, info = env.step(env.action_space.sample())
                    if te or tr:
                        break
                timeout_set = env.game.get_episode_timeout() > 0
                if info["died"]:
                    assert te and not tr, f"{scen}: a death must be a termination, got terminated={te} truncated={tr}"
                else:
                    assert timeout_set and tr, f"{scen}: a non-death end needs a set timeout: {te} {tr} {info}"
            finally:
                env.close()
        assert "T > 0" in open(os.path.join(ROOT, "tools", "reftest", "vizdoom_scenario_env.py")).read()
        msg11 = "take_cover, defend_the_line: deaths are terminations; defend_the_center unchanged"
    else:
        msg11 = "vizdoom not importable: real path skipped"
    ok(f"11: no-timeout scenarios: {msg11}")

    # 10 --------------------------------------------------------------------------------------------------------------------
    from developmental_ai.environments import minimal_worlds as MW
    mdir = os.path.join(ROOT, "configs", "games", "minimal")
    g = yaml.safe_load(open(os.path.join(mdir, "hazard.yaml")))["game"]
    m = MW.MinimalWorldAdapter(dict(g), image_size=64, seed=0)
    m.reset(seed=0)
    m.agent = (4, 5)
    _, _, te, _, info = m.step(4)
    assert te and info["world"]["died"] is True and ev([True], [False], [info], 1)[0] == [True]
    m = MW.MinimalWorldAdapter(dict(g, max_episode_steps=2), image_size=64, seed=0)
    m.reset(seed=0)
    m.agent = (1, 1)
    for _ in range(2):
        _, _, te, _, info = m.step(0)                                   # slot 0, the no-op: the step limit ends the life
    assert te and info["world"]["died"] is False and ev([True], [False], [info], 1)[0] == [False], info["world"]
    msrc = open(os.path.join(ROOT, "developmental_ai", "environments", "minimal_worlds.py")).read()
    assert "gym_pixels" not in msrc and "game.death" not in msrc and '"death"' not in msrc
    ok("10: minimal worlds unchanged: hazard's death is a death, its step limit is not; no game.death, no gym_pixels")

    print(f"[{NAME}] ALL PASS")


if __name__ == "__main__":
    main()
