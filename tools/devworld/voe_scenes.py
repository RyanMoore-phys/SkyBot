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
VARIANTS = ("possible", "impossible")
SIZE = 64
T = 40                     # frames per clip (4 s)
DT = 0.005
FRAME_STEPS = 20           # 0.1 s between frames
HIDE = np.array([0.0, 3.0, -2.0])   # where a vanished ball is parked (out of view, below the floor)

_COLOURS = [(0.9, 0.15, 0.15), (0.15, 0.35, 0.9), (0.95, 0.8, 0.1), (0.2, 0.75, 0.3)]


def _xml(event: str, rng: np.random.Generator, impossible: bool) -> tuple[str, dict]:
    c = _COLOURS[int(rng.integers(len(_COLOURS)))]
    rgba = f"{c[0]} {c[1]} {c[2]} 1"
    p = {"colour": c}
    walls = ""
    obj_pos, grav = "0 0 0.1", 0.0
    if event in ("permanence", "continuity"):
        x0 = float(rng.uniform(-1.3, -1.1))
        p["vx"] = float(rng.uniform(1.0, 1.3))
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
        shape = f'<geom name="obj" type="sphere" size="0.1" rgba="{rgba}" mass="0.5" friction="0.3 0.005 0.0001"/>'
    elif event == "solidity":
        x0 = float(rng.uniform(-1.0, -0.8))
        p["vx"] = float(rng.uniform(1.3, 1.6))
        obj_pos = f"{x0} 0 0.1"
        col = 'contype="0" conaffinity="0"' if impossible else ""
        walls = f'<geom name="wall" type="box" pos="0.4 0 0.3" size="0.04 0.4 0.3" rgba="0.5 0.5 0.55 1" {col}/>'
        p["wall_x"] = 0.36
        shape = f'<geom name="obj" type="sphere" size="0.1" rgba="{rgba}" mass="0.5" friction="0.3 0.005 0.0001"/>'
    elif event == "support":
        edge = float(rng.uniform(0.05, 0.15))
        walls = f'<geom name="table" type="box" pos="{edge - 0.6} 0 0.3" size="0.6 0.4 0.3" rgba="0.6 0.45 0.3 1"/>'
        obj_pos = f"{edge + 0.25} 0 0.75"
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
<body name="obj" pos="{obj_pos}" gravcomp="{grav}"><freejoint/>{shape}</body>
<camera name="eyes" pos="0 -2.2 0.45" xyaxes="1 0 0 0 0.12 1" fovy="60"/>
</worldbody></mujoco>"""
    return xml, p


def make_clip(event: str, variant: str, seed: int) -> dict:
    """Render one clip. The possible and impossible clips of one (event, seed) share every random draw."""
    import mujoco
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    imp = variant == "impossible"
    rng = np.random.default_rng(seed)
    xml, p = _xml(event, rng, imp)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    if "vx" in p:
        d.qvel[0] = p["vx"]
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, SIZE, SIZE)
    frames, pos = np.zeros((T, SIZE, SIZE, 3), np.uint8), np.zeros((T, 3))
    onset, hidden, jumped = None, False, False
    try:
        for t in range(T):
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
        r.close()
    return {"event": event, "variant": variant, "seed": int(seed), "frames": frames, "pos": pos,
            "onset": onset, "params": {k: v for k, v in p.items() if k != "colour"}, "jumped": jumped}


def make_pair(event: str, seed: int) -> tuple[dict, dict]:
    return make_clip(event, "possible", seed), make_clip(event, "impossible", seed)
