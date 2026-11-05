"""RES-015 IMP-46 (owner, 2026-11-04): how close each life comes to the map's exit, for analysis only.

The owner asked: "track the location of the agent relative to the exit button (don't feed it to the agent), track this for analysis".
environments/doom_map.py reads the map from the game file; the Doom adapter puts the distances on its evaluator `doom life:` line.

The first build said MAP01's start could not walk to its exit at all (2026-11-04, local). The exit switch is on a pillar inside a
platform ringed by deep strips, one of them 8 units wide; a point-sized walker fell in. The engine puts the 32-unit player on the
HIGHEST floor its square touches, so a player walks over a strip that narrow. Contract B pins both sides of that rule.

    A. MAP01, from the real game file: the start walks to the exit (about 38 cells, against 4.5 in a straight line), most of the
       floor can, and USE reaches the exit switch only from its front, facing it.
    B. A built map: a strip narrower than the player is walked over, a wide pit is not; a step of 24 is climbed and 40 is not; a
       manual door counts as open.
    C. Evaluation only: nothing in the learning code imports the geometry or reads the exit fields.
    D. The life line carries the fields: closest walk, whether USE could reach the switch, and whether USE was held then.

Run: PYTHONPATH=. python tests/environments/_doom_exit_track_smoke.py
"""
import ast
import glob
import logging
import os
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from developmental_ai.environments import doom_map as dm

PASS = []


def ok(name):
    PASS.append(name)
    print(f"  PASS {name}")


def wad_path():
    """The Freedoom 2 game file: the repo's verified copy (gitignored, so absent from a staged tree), else the one vizdoom ships."""
    p = os.path.join(ROOT, "roms", "doom", "freedoom2.wad")
    if os.path.exists(p):
        return p
    try:
        import vizdoom
        q = os.path.join(os.path.dirname(vizdoom.__file__), "freedoom2.wad")
        if os.path.exists(q):
            return q
    except Exception:
        pass
    raise SystemExit("no freedoom2.wad: neither roms/doom/ nor the vizdoom package has one")


def test_a_map01():
    g = dm.geometry(wad_path(), "MAP01")
    assert g is not None and len(g.exits) == 1 and g.exits[0][4] == 11, "MAP01 has one exit, a switch"
    s = g.start_straight / 128.0
    w = g.start_walk / 128.0 if g.start_walk is not None else None
    assert w is not None, "the start must be able to walk to the exit"
    assert 3.5 < s < 5.5 and 25.0 < w < 60.0 and w > 4 * s, (s, w)
    reach = int((g.walk_steps >= 0).sum()) / int(g.inside.sum())
    assert reach > 0.5, reach
    assert g.usable(216, -660, 90.0), "from the front, facing it"
    assert not g.usable(216, -660, 270.0) and not g.usable(216, -660, 0.0), "facing away or along it"
    assert not g.usable(216, -760, 90.0), "out of reach"
    ok(f"A: MAP01's start walks {w:.1f} cells to the exit against {s:.1f} straight; {reach:.0%} of the floor can; USE only from the front, facing it")


def build_wad(rooms, door_at=None, exit_special=11):
    """A PWAD with one map: rooms side by side along x, each (x0, x1, floor, ceiling), y from 0 to 256. The last room's east wall is
    the exit; the line between room k-1 and room k is a manual door (special 1) when k == door_at."""
    xs = [r[0] for r in rooms] + [rooms[-1][1]]
    V = [(x, 0) for x in xs] + [(x, 256) for x in xs]
    n = len(xs)
    sectors = [(f, c, b"FLOOR0_1", b"CEIL1_1", 160, 0, 0) for (_, _, f, c) in rooms]
    sides, lines = [], []

    def side(sec):
        sides.append((0, 0, b"-", b"-", b"STARTAN3", sec))
        return len(sides) - 1
    for k in range(len(rooms)):
        lines.append((k + 1, k, 1, 0, 0, side(k), 0xFFFF))                  # south wall, its front faces north (inside)
        lines.append((n + k, n + k + 1, 1, 0, 0, side(k), 0xFFFF))          # north wall
    lines.append((0, n, 1, 0, 0, side(0), 0xFFFF))                          # west wall
    last = len(rooms) - 1
    lines.append((n + last + 1, last + 1, 1, exit_special, 0, side(last), 0xFFFF))   # east wall: the exit, its front faces west
    for k in range(1, len(rooms)):
        lines.append((n + k, k, 4, 1 if k == door_at else 0, 0, side(k - 1), side(k)))   # front = the west room, back = the east one
    things = [(32, 128, 0, 1, 7)]
    lumps = [("MAP01", b""), ("THINGS", b"".join(struct.pack("<hhHHH", *t) for t in things)),
             ("LINEDEFS", b"".join(struct.pack("<HHHHHHH", *l) for l in lines)),
             ("SIDEDEFS", b"".join(struct.pack("<hh8s8s8sH", *s) for s in sides)),
             ("VERTEXES", b"".join(struct.pack("<hh", *v) for v in V)),
             ("SECTORS", b"".join(struct.pack("<hh8s8shHH", *s) for s in sectors))]
    body, dirs = b"", b""
    for name, data in lumps:
        dirs += struct.pack("<ii8s", 12 + len(body), len(data), name.encode())
        body += data
    return struct.pack("<4sii", b"PWAD", len(lumps), 12 + len(body)) + body + dirs


def walk(rooms, **kw):
    return dm.DoomMapGeometry(build_wad(rooms, **kw), "MAP01").start_walk


def test_b_rules():
    flat = walk([(0, 256, 0, 128), (256, 512, 0, 128)])
    assert flat is not None and 380 <= flat <= 480, flat
    assert walk([(0, 256, 0, 128), (256, 264, -480, 128), (264, 512, 0, 128)]) is not None, "an 8-unit strip is walked over"
    assert walk([(0, 256, 0, 128), (256, 320, -480, 128), (320, 512, 0, 128)]) is None, "a 64-unit pit is not"
    assert walk([(0, 256, 0, 128), (256, 512, 24, 152)]) is not None, "a step of 24 is climbed"
    assert walk([(0, 256, 0, 128), (256, 512, 40, 168)]) is None, "a step of 40 is not"
    assert walk([(0, 256, 0, 128), (256, 288, 0, 0), (288, 512, 0, 128)], door_at=1) is not None, "a closed manual door counts as open"
    assert walk([(0, 256, 0, 128), (256, 288, 0, 0), (288, 512, 0, 128)]) is None, "the same closed sector with no door is a wall"
    ok(f"B: flat walk {flat:.0f} units; a strip narrower than the player is crossed, a pit is not; 24 is climbed, 40 is not; a manual door is open")


def test_c_evaluation_only():
    learning = [p for p in glob.glob(os.path.join(ROOT, "developmental_ai", "**", "*.py"), recursive=True)
                if os.sep + "environments" + os.sep not in p]
    for p in learning:
        src = open(p).read()
        assert "doom_map" not in src and "exit_walk" not in src and "exit_usable" not in src, f"{p} reads the evaluator's exit geometry"
    env = open(os.path.join(ROOT, "developmental_ai", "environments", "vizdoom_env.py")).read()
    assert env.count("from developmental_ai.environments.doom_map import geometry") == 2, "the adapter's two evaluator sites only"
    i = env.index("    def _world(")                    # the body sense is built from this dict (_proprio is borrowed from the MineRL adapter)
    assert "exit_" not in env[i:env.index("\n    def ", i + 10)], "never a body sense"
    ok(f"C: none of {len(learning)} learning modules imports the geometry or reads an exit field; the body sense never does")


def test_d_life_line():
    from developmental_ai.environments.vizdoom_env import ViZDoomEnvAdapter
    e = object.__new__(ViZDoomEnvAdapter)
    e.deaths, e.exits, e._lt, e._lt_life_n, e.maps, e._map_i, e._lt_run_cells, e.stream_index = 0, 0, {}, 0, ["MAP01"], 0, set(), 0
    e._ev_exit_on, e._rom_path, e.controller, e._held_pair = True, wad_path(), [{}, {"USE": 1}], (None, 1)
    rec = []

    class H(logging.Handler):
        def emit(self, r):
            rec.append(r.getMessage())
    lg = logging.getLogger("developmental_ai.environments.vizdoom_env")
    h = H()
    lg.addHandler(h)
    old = lg.level
    lg.setLevel(logging.INFO)
    try:
        e._life_track({"POSITION_X": -192.0, "POSITION_Y": -192.0, "ANGLE": 0.0}, 4)
        e._life_track({"POSITION_X": 216.0, "POSITION_Y": -660.0, "ANGLE": 90.0}, 4)
        e.deaths = 1
        e._life_track({"POSITION_X": -192.0, "POSITION_Y": -192.0, "ANGLE": 0.0}, 4)
    finally:
        lg.removeHandler(h)
        lg.setLevel(old)
    line = next(m for m in rec if m.startswith("doom life:"))
    d = ast.literal_eval(line[len("doom life: "):])
    assert d["exit_usable"] == 1 and d["exit_used"] == 1, d
    assert d["exit_walk_start"] > 25 and d["exit_walk_min"] < 1.0 and d["exit_min"] < 1.0, d
    ok(f"D: the life line says walk {d['exit_walk_start']} cells at the start, {d['exit_walk_min']} at best; USE could reach the switch once, and was held")


if __name__ == "__main__":
    for t in (test_a_map01, test_b_rules, test_c_evaluation_only, test_d_life_line):
        t()
    print(f"[_doom_exit_track_smoke] ALL PASS ({len(PASS)})")
