"""D0 scene generator: paired violation-of-expectation clips in MuJoCo (GOV-035 stage D0; ADR-015; owner 2026-12-06:
"We should honestly build worlds on how infants learn ... Please follow my choices and make this happen").

Each EVENT has a POSSIBLE clip (MuJoCo physics, unaltered) and a matched IMPOSSIBLE clip built from the same model and the
same start, identical frame for frame until the event's ONSET, then changed by ONE minimal violation:

    permanence   a ball rolls behind a screen ...           possible: comes out the far side   impossible: vanishes
    solidity     a ball rolls at a wall ...                  possible: bounces back             impossible: passes through
    support      a block is let go beyond a table's edge     possible: falls to the floor       impossible: floats
    continuity   a ball rolls behind two screens with a gap  possible: crosses the gap          impossible: never seen in the gap
    gravity      a ball is let go in mid-air                 possible: falls                    impossible: rises

The violations:
- solidity turns the wall's collision off (it looks the same);
- support and gravity set the object's gravity compensation (1: weightless; 1.25: a gentle upward pull, so it stays
  in view for about 10 frames, measured);
- permanence and continuity move the ball while it is hidden (away / across the gap).

FIRST PERSON ONLY (owner 2026-12-06; ADR-015 item 6): the camera is SkyBot's own eyes. One eye, at a seated infant's eye
height (0.45 m), 2.2 m from the stage, watching. No view ever shows SkyBot from outside: third-person views are allowed
only after SkyBot has passed first-person self-recognition (the mirror and mark tests, GOV-035 stage D4b).

Pixels only: 64 x 64 RGB, 10 frames a second (FRAME_STEPS physics steps of 0.005 s apart). Each clip also returns the
object's true position per frame. That is evaluator truth, never an input to the learner (ADR-006).

Needs MuJoCo (pylib_bench, GOV-035 section 3) and MUJOCO_GL=egl on a headless host. Outside the live package by design
(CLAUDE.md R-4): the D0 watch env and probe will import it from here.

    clip = make_clip("permanence", "impossible", seed=3)   # dict: frames [T,64,64,3] uint8, onset, pos [T,3], event, ...
"""
from __future__ import annotations

import numpy as np

EVENTS = ("permanence", "solidity", "support", "continuity", "gravity")
VARIANTS = ("possible", "impossible", "novel")
# D0b, the content-matched control (ASS-044 section 6 option (b); owner 2026-12-15: "follow you recommended 1-5", step 4).
# A NOVEL clip is physically possible but never watched in training, and ends looking like its impossible twin, so a
# world model surprised only by the never-seen is as surprised by it as by the impossible one; one that expects physics
# is not. Same random draws as the pair (colour, start):
#   permanence  the ball rolls on a carpet-like floor (rolling resistance), visibly slows, reaches the screen's centre on
#               the SAME frame the impossible ball vanishes there, and stops hidden behind it: after that frame both
#               clips show the same empty stage
#   support     the block rests ON the table near its edge (training only ever shows it let go beyond the edge)
#   gravity     the ball is thrown upward from the same point (training only ever shows it let go at rest)
NOVEL_EVENTS = ("permanence", "support", "gravity")
# D0c (ASS-046 9.7; owner 2026-12-17: "Yes please do this, follow your recommended"): a novel twin for solidity, kept
# apart from NOVEL_EVENTS so the D0b set and the bench's readouts are unchanged:
#   solidity    the wall is a light FLAP hung from a hinge along its top edge; the ball, pushed exactly as in the pair,
#               swings it open, passes under it and rolls on beyond the wall, as the impossible ball does through the
#               solid wall: possible, never watched (training only ever shows a fixed wall), the same onset, and the
#               same look until the ball reaches the wall. (Tried first and dropped before any model read them, ASS-046
#               9.7: a throw over the wall leaves the top of the view at the rolling ball's speed; a ball-sized hole is
#               about 14 of 4,096 pixels from SkyBot's eye, which sees the wall nearly edge-on.) Continuity has no such twin: any possible clip that shows what the
#               impossible one shows (in behind screen 1, out of screen 2, never in the gap) is pixel-identical to it,
#               so its violation is a hidden-object test, read with permanence in P5 (GOV-037 5.1).
D0C_EVENTS = ("solidity",)
FLAP_MASS = 0.03                   # kg: the novel solidity flap (the ball is 0.5 kg)
NOVEL_STOP_X = 0.07                # where the novel permanence ball comes to rest (hidden: |x| <= 0.15)
NOVEL_THROW_VZ = 1.5               # m/s upward for the novel gravity ball
SIZE = 64
T = 40                     # frames per clip (4 s)
DT = 0.005
FRAME_STEPS = 20           # 0.1 s between frames
HIDE = np.array([0.0, 3.0, -2.0])   # where a vanished ball is parked (out of view, below the floor)

_COLOURS = [(0.9, 0.15, 0.15), (0.15, 0.35, 0.9), (0.95, 0.8, 0.1), (0.2, 0.75, 0.3)]


def _wall(rgba: str, flap: bool, extra: str = "") -> str:
    """The solidity wall: x 0.36-0.44, y -0.4..0.4, z 0-0.6. With `flap` the same box hangs from a hinge along its top
    edge (axis y at z 0.6), free to swing; it never touches the floor (excluded in _xml), and _xml places it AFTER the
    ball's body so the ball keeps qpos[0:7] / qvel[0:6] (make_clip indexes them)."""
    if not flap:
        return f'<geom name="wall" type="box" pos="0.4 0 0.3" size="0.04 0.4 0.3" rgba="{rgba}" {extra}/>'
    return (f'<body name="flap" pos="0.4 0 0.6"><joint name="hinge" type="hinge" axis="0 1 0" damping="0.02"/>'
            f'<geom name="wall" type="box" pos="0 0 -0.3" size="0.04 0.4 0.3" rgba="{rgba}" mass="{FLAP_MASS}"/></body>')


def _xml(event: str, rng: np.random.Generator, impossible: bool, rolling: float | None = None,
         novel: bool = False) -> tuple[str, dict]:
    c = _COLOURS[int(rng.integers(len(_COLOURS)))]
    rgba = f"{c[0]} {c[1]} {c[2]} 1"
    p = {"colour": c}
    walls, excl, after = "", "", ""
    obj_pos, grav = "0 0 0.1", 0.0
    if event in ("permanence", "continuity"):
        x0 = float(rng.uniform(-1.3, -1.1))
        p["vx"] = float(rng.uniform(1.0, 1.3))
        p["x0"] = x0
        obj_pos = f"{x0} 0 0.1"
        if event == "permanence":
            walls = ('<geom name="screen" type="box" pos="0 -0.25 0.35" size="0.25 0.02 0.35" '
                     'rgba="0.55 0.4 0.3 1" contype="0" conaffinity="0"/>')
            p["screens"] = [(-0.25, 0.25)]
        else:
            walls = ('<geom name="screen1" type="box" pos="-0.45 -0.25 0.35" size="0.2 0.02 0.35" '
                     'rgba="0.55 0.4 0.3 1" contype="0" conaffinity="0"/>'
                     '<geom name="screen2" type="box" pos="0.45 -0.25 0.35" size="0.2 0.02 0.35" '
                     'rgba="0.55 0.4 0.3 1" contype="0" conaffinity="0"/>')
            p["screens"] = [(-0.65, -0.25), (0.25, 0.65)]
        # rolling resistance (condim 6) only for the novel permanence ball; every other clip keeps the original geom
        fr = (f'friction="0.3 0.005 {rolling}" condim="6"' if rolling is not None else 'friction="0.3 0.005 0.0001"')
        shape = f'<geom name="obj" type="sphere" size="0.1" rgba="{rgba}" mass="0.5" {fr}/>'
    elif event == "solidity":
        x0 = float(rng.uniform(-1.0, -0.8))
        p["vx"] = float(rng.uniform(1.3, 1.6))
        obj_pos = f"{x0} 0 0.1"
        col = 'contype="0" conaffinity="0"' if impossible else ""
        walls = _wall("0.5 0.5 0.55 1", novel, col)
        if novel:            # after the ball's body, so the ball's free joint keeps qpos[0:7] / qvel[0:6]
            walls, after = "", walls
            excl = '<contact><exclude body1="world" body2="flap"/></contact>'
        p["wall_x"] = 0.36
        shape = f'<geom name="obj" type="sphere" size="0.1" rgba="{rgba}" mass="0.5" friction="0.3 0.005 0.0001"/>'
    elif event == "support":
        edge = float(rng.uniform(0.05, 0.15))
        walls = f'<geom name="table" type="box" pos="{edge - 0.6} 0 0.3" size="0.6 0.4 0.3" rgba="0.6 0.45 0.3 1"/>'
        # novel: resting ON the table (fully supported, 0.1 in from the edge); otherwise let go beyond the edge
        obj_pos = f"{edge - 0.2} 0 0.7" if novel else f"{edge + 0.25} 0 0.75"
        grav = 1.0 if impossible else 0.0
        shape = f'<geom name="obj" type="box" size="0.1 0.1 0.1" rgba="{rgba}" mass="0.5"/>'
    elif event == "gravity":
        obj_pos = f"{float(rng.uniform(-0.3, 0.3))} 0 {float(rng.uniform(0.5, 0.7))}"
        grav = 1.25 if impossible else 0.0     # net upward a quarter of g: it rises slowly, in view about 10 frames
        shape = f'<geom name="obj" type="sphere" size="0.1" rgba="{rgba}" mass="0.5"/>'
    else:
        raise ValueError(f"unknown event {event!r}")
    xml = f"""<mujoco><option timestep="{DT}" gravity="0 0 -9.81"/>
<visual><global offwidth="{SIZE}" offheight="{SIZE}"/></visual>
<worldbody><light pos="0 -2 3" dir="0 1 -1.2" diffuse="0.8 0.8 0.8"/><light pos="0 0 4" diffuse="0.4 0.4 0.4"/>
<geom name="floor" type="plane" size="3 3 0.1" rgba="0.85 0.85 0.8 1"/>
<geom name="back" type="box" pos="0 0.6 1" size="3 0.02 1" rgba="0.7 0.78 0.85 1" contype="0" conaffinity="0"/>
{walls}
<body name="obj" pos="{obj_pos}" gravcomp="{grav}"><freejoint/>{shape}</body>{after}
<camera name="eyes" pos="0 -2.2 0.45" xyaxes="1 0 0 0 0.12 1" fovy="60"/>
</worldbody>{excl}</mujoco>"""
    return xml, p


def _roll_x(x0: float, vx: float, rolling: float | None) -> np.ndarray:
    """The permanence ball's x per frame (no rendering): a ball on the floor alone, which is the permanence scene's whole
    physics (the screen and back wall have collisions off)."""
    import mujoco
    fr = f'friction="0.3 0.005 {rolling}" condim="6"' if rolling is not None else 'friction="0.3 0.005 0.0001"'
    m = mujoco.MjModel.from_xml_string(
        f'<mujoco><option timestep="{DT}" gravity="0 0 -9.81"/><worldbody><geom type="plane" size="3 3 0.1"/>'
        f'<body pos="{x0} 0 0.1"><freejoint/><geom type="sphere" size="0.1" mass="0.5" {fr}/></body></worldbody></mujoco>')
    d = mujoco.MjData(m)
    d.qvel[0] = vx
    mujoco.mj_forward(m, d)
    xs = []
    for _ in range(T):
        for _ in range(FRAME_STEPS):
            mujoco.mj_step(m, d)
        xs.append(float(d.qpos[0]))
    return np.asarray(xs)


def _first_at(xs: np.ndarray, x: float):
    hit = np.nonzero(xs >= x)[0]
    return int(hit[0]) + 1 if len(hit) else None


def novel_rolling(x0: float, vx: float) -> tuple[float, float]:
    """(rolling friction, start speed) for the novel permanence ball: from the pair's start it stops at NOVEL_STOP_X and
    crosses x = 0 on the frame the fast ball does (its onset). Searched in simulation (measured 2026-12-15 on main: about
    0.012-0.013, 1.9 m/s); raises if no setting matches."""
    onset = _first_at(_roll_x(x0, vx, None), 0.0)
    best = None
    for mur in np.round(np.arange(0.006, 0.030, 0.0005), 4):
        lo, hi = 0.2, 6.0
        for _ in range(30):                     # speed that stops the ball at NOVEL_STOP_X
            mid = (lo + hi) / 2
            if _roll_x(x0, mid, float(mur))[-1] < NOVEL_STOP_X:
                lo = mid
            else:
                hi = mid
        xs = _roll_x(x0, hi, float(mur))
        if _first_at(xs, 0.0) == onset and abs(xs[-1] - NOVEL_STOP_X) < 0.01:
            if best is None or abs(xs[-1] - NOVEL_STOP_X) < best[2]:
                best = (float(mur), float(hi), abs(xs[-1] - NOVEL_STOP_X))
    if best is None:
        raise RuntimeError(f"no rolling friction matches onset {onset} from x0 {x0:.3f}")
    return best[0], best[1]


def make_clip(event: str, variant: str, seed: int, render: bool = True) -> dict:
    """Render one clip. The possible, impossible and novel clips of one (event, seed) share every random draw.
    render=False runs the same physics loop without the renderer (frames stay zero): the object's true position per frame
    for an evaluator probe (GOV-037 P1, ASS-046), never a learner input."""
    import mujoco
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    if variant == "novel" and event not in NOVEL_EVENTS + D0C_EVENTS:
        raise ValueError(f"no novel control for {event!r}")
    imp, nov = variant == "impossible", variant == "novel"
    rng = np.random.default_rng(seed)
    rolling = None
    if nov and event == "permanence":
        probe = np.random.default_rng(seed)     # the same draws, read once to tune the novel ball from the pair's start
        _, pp = _xml(event, probe, False)
        rolling, vx_novel = novel_rolling(pp["x0"], pp["vx"])
    xml, p = _xml(event, rng, imp, rolling=rolling, novel=nov)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    if "vx" in p:
        d.qvel[0] = p["vx"]
    if rolling is not None:
        d.qvel[0] = vx_novel
        p.update(rolling=rolling, vx_novel=vx_novel)
    if nov and event == "gravity":
        d.qvel[2] = NOVEL_THROW_VZ
        p["vz"] = NOVEL_THROW_VZ
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, SIZE, SIZE) if render else None
    frames, pos = np.zeros((T, SIZE, SIZE, 3), np.uint8), np.zeros((T, 3))
    onset, hidden, jumped = None, False, False
    try:
        for t in range(T):
            if r is not None:
                r.update_scene(d, camera="eyes")
                frames[t] = r.render()
            pos[t] = d.qpos[:3]
            for _ in range(FRAME_STEPS):
                mujoco.mj_step(m, d)
                x = float(d.qpos[0])
                if event == "permanence" and onset is None and x >= 0.0:
                    onset = t + 1
                    hidden = imp
                if event == "continuity" and onset is None and x >= -0.45:
                    onset = t + 1
                    if imp:                      # cross the gap unseen: from behind screen 1 to behind screen 2
                        d.qpos[0] = 0.45
                        jumped = True
                if event == "solidity" and onset is None and x >= p["wall_x"] - 0.1:
                    onset = t + 1
                if hidden:
                    d.qpos[:3] = HIDE
                    d.qvel[:] = 0.0
            if event in ("support", "gravity") and onset is None:
                onset = 1                       # the object is let go at the start: the clips differ from frame 1
    finally:
        if r is not None:
            r.close()
    return {"event": event, "variant": variant, "seed": int(seed), "frames": frames, "pos": pos,
            "onset": onset, "params": {k: v for k, v in p.items() if k != "colour"}, "jumped": jumped}


def make_pair(event: str, seed: int) -> tuple[dict, dict]:
    return make_clip(event, "possible", seed), make_clip(event, "impossible", seed)
