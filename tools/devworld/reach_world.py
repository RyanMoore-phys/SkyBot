"""A0, the reach world (GOV-037 5.6; owner 2026-12-17: "I like your recommended plan, please continue").

The first rung of SkyBot's action interface: a two-joint arm on a table, seen from its own shoulder camera (FIRST
PERSON ONLY, ADR-015: the camera sits above the shoulder and looks down at the arm's own workspace; nothing shows the
arm from outside). Continuous actions in [-1, 1]^2 set the two joints' position targets. A target ball lies within
reach. It tests the LEARNER (continuous control from pixels), with the reference PPO beside it (A1); its diagnostic
reward, minus the hand-to-target distance, is never used in the continuing brain (ADR-011). No reflexes (GOV-037 5.5):
nothing moves the arm but the action.

Pixels only: 64 x 64 RGB, 20 actions a second (FRAME_SKIP physics steps of DT). `info` carries the hand-to-target
distance and whether it is within REACHED: evaluator truth, never a learner input (ADR-006).

    env = ReachWorld(seed=1); obs, info = env.reset(); obs, r, term, trunc, info = env.step(np.zeros(2))

Needs MuJoCo (venv_py315 has 4.1.0) and MUJOCO_GL=egl on a headless host.
"""
from __future__ import annotations

import numpy as np

SIZE = 64
DT = 0.005
FRAME_SKIP = 10                     # 0.05 s an action
T = 50                              # actions an episode (2.5 s)
L1 = L2 = 0.2                       # link lengths (m)
J1 = (-2.0, 2.0)                    # shoulder range (rad; 0 = the upper arm points straight ahead, +y)
J2 = (-2.4, 2.4)                    # elbow range (rad; 0 = straight)
R_MIN, R_MAX = 0.16, 0.36           # target distance from the shoulder (inside the reachable annulus)
ANGLE = (-1.1, 1.1)                 # target bearing from straight ahead (rad)
REACHED = 0.04                      # hand within 4 cm of the target's centre
TOUCH = 0.06                        # the hand (3 cm) and the ball (3 cm) meet: what a skin there would feel
TABLE_Z = 0.05                      # the arm moves in the plane z = TABLE_Z
DELTA_STEP = 0.05                   # action_mode "delta": the largest change of a joint target a step (5 % of its range)

XML = f"""<mujoco><compiler angle="radian"/><option timestep="{DT}" gravity="0 0 -9.81"/>
<visual><global offwidth="{SIZE}" offheight="{SIZE}"/></visual>
<default><joint damping="0.5" armature="0.01"/></default>
<worldbody><light pos="0 -0.3 1.2" dir="0 0.3 -1" diffuse="0.8 0.8 0.8"/><light pos="0 0 2" diffuse="0.3 0.3 0.3"/>
<geom name="table" type="plane" size="4 4 0.1" rgba="0.82 0.78 0.7 1"/>
<body name="upper" pos="0 0 {TABLE_Z}"><joint name="shoulder" type="hinge" axis="0 0 1" range="{J1[0]} {J1[1]}"/>
  <geom type="capsule" fromto="0 0 0 0 {L1} 0" size="0.022" rgba="0.95 0.78 0.66 1" mass="0.3" contype="0" conaffinity="0"/>
  <body name="fore" pos="0 {L1} 0"><joint name="elbow" type="hinge" axis="0 0 1" range="{J2[0]} {J2[1]}"/>
    <geom type="capsule" fromto="0 0 0 0 {L2} 0" size="0.02" rgba="0.95 0.78 0.66 1" mass="0.2" contype="0" conaffinity="0"/>
    <site name="hand" pos="0 {L2} 0" size="0.03" rgba="0.92 0.72 0.6 1" type="sphere"/>
  </body></body>
<body name="target" pos="0 0.25 {TABLE_Z}" mocap="true">
  <geom name="ball" type="sphere" size="0.03" rgba="0.9 0.15 0.15 1" contype="0" conaffinity="0"/></body>
<camera name="eye" pos="0 -0.12 0.42" xyaxes="1 0 0 0 0.757 0.654" fovy="75"/>
</worldbody>
<actuator><position joint="shoulder" kp="8" ctrlrange="{J1[0]} {J1[1]}"/>
<position joint="elbow" kp="6" ctrlrange="{J2[0]} {J2[1]}"/></actuator>
</mujoco>"""


def to_ctrl(action) -> np.ndarray:
    """Actions in [-1, 1]^2 -> joint position targets (clipped: a learner's out-of-range action is the range's edge)."""
    a = np.clip(np.asarray(action, np.float64).reshape(2), -1.0, 1.0)
    lo, hi = np.array([J1[0], J2[0]]), np.array([J1[1], J2[1]])
    return lo + (a + 1.0) * 0.5 * (hi - lo)


def ik(target_xy, l2: float = L2):
    """Joint angles that put the hand on (x, y) inside the joint ranges (either elbow posture), or None if neither fits;
    for the CONTRACTS and target placement only (reachability), never a learner's skill (learned, not declared)."""
    x, y = float(target_xy[0]), float(target_xy[1])
    r2 = x * x + y * y
    c2 = (r2 - L1 * L1 - l2 * l2) / (2 * L1 * l2)
    if abs(c2) > 1.0:
        return None
    phi = np.arctan2(-x, y)                 # angles from +y, positive towards -x (a hinge about +z)
    for q2 in (np.arccos(c2), -np.arccos(c2)):
        q1 = phi - np.arctan2(l2 * np.sin(q2), L1 + l2 * np.cos(q2))
        if J1[0] + 0.05 <= q1 <= J1[1] - 0.05 and J2[0] + 0.05 <= q2 <= J2[1] - 0.05:
            return np.array([q1, q2])
    return None


class ReachWorld:
    """A gymnasium-style env (reset / step), continuous actions, uint8 64 x 64 RGB observations."""

    action_dim = 2

    def __init__(self, seed: int = 0, render: bool = True, obs: str = "pixels", size: int = SIZE,
                 action_mode: str = "target", forearm: float = L2, ball_rgb=None, table_rgb=None):
        """obs "pixels" (the rung: first-person frames) | "state" (a DIAGNOSTIC only, A1b scrutiny 2026-12-18: joint
        cos/sin, joint speeds and the target's x, y as numbers, to tell a vision limit from a control limit; never a
        SkyBot input, ADR-006). size: the frame's side (64 the rung; 128 the resolution diagnostic). forearm (m), ball_rgb,
        table_rgb: a world that differs in one thing (GOV-038 3.12); the defaults are the world as it always was."""
        import mujoco
        self._mj = mujoco
        if obs not in ("pixels", "state") or action_mode not in ("target", "delta"):
            raise ValueError((obs, action_mode))
        # action_mode "target" (the rung): the action IS the joint targets; "delta" (A1b scrutiny diagnostic): the action
        # CHANGES the targets by up to DELTA_STEP of each joint's range a step, so holding still is action 0
        self.action_mode = action_mode
        self.obs_mode, self.size = obs, int(size)
        xml = XML if self.size == SIZE else XML.replace(f'offwidth="{SIZE}" offheight="{SIZE}"',
                                                         f'offwidth="{self.size}" offheight="{self.size}"')
        self.forearm = float(forearm)
        if not 0.1 <= self.forearm <= 0.3:
            raise ValueError(f"forearm {forearm} m: 0.1 to 0.3")
        if self.forearm != L2:
            cut = xml.index('<body name="fore"')              # the forearm's own bone and hand, nothing before it
            rest = xml[cut:].replace(f'fromto="0 0 0 0 {L2} 0"', f'fromto="0 0 0 0 {self.forearm} 0"').replace(f'pos="0 {L2} 0" size="0.03"', f'pos="0 {self.forearm} 0" size="0.03"')
            xml = xml[:cut] + rest
        self.model = mujoco.MjModel.from_xml_string(xml)
        for name, rgb in (("ball", ball_rgb), ("table", table_rgb)):
            if rgb is not None:
                self.model.geom(name).rgba[:3] = rgb
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        self.renderer = mujoco.Renderer(self.model, self.size, self.size) if (render and obs == "pixels") else None
        self.hand_id = self.model.site("hand").id
        self.t = 0

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    # ------------------------------------------------------------------ helpers
    def hand(self) -> np.ndarray:
        return self.data.site_xpos[self.hand_id][:2].copy()

    def target(self) -> np.ndarray:
        return self.data.mocap_pos[0][:2].copy()

    def distance(self) -> float:
        return float(np.linalg.norm(self.hand() - self.target()))

    def touching(self) -> bool:
        return self.distance() <= TOUCH

    def hide_target(self):
        """A glass ball: there, and it can be felt, but not seen."""
        self.model.geom("ball").rgba[3] = 0.0

    def _obs(self) -> np.ndarray:
        if self.obs_mode == "state":
            q, qd = self.data.qpos[:2], self.data.qvel[:2]
            return np.concatenate([np.cos(q), np.sin(q), qd * 0.1, self.target() * 3.0]).astype(np.float32)
        if self.renderer is None:
            return np.zeros((self.size, self.size, 3), np.uint8)
        self.renderer.update_scene(self.data, camera="eye")
        return self.renderer.render().copy()

    def _info(self) -> dict:
        d = self.distance()
        return {"dist": d, "reached": bool(d <= REACHED), "t": self.t}

    # ------------------------------------------------------------------ gym API
    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        m, d = self.model, self.data
        self._mj.mj_resetData(m, d)
        q0 = np.array([self.rng.uniform(*J1), self.rng.uniform(*J2)]) * 0.5     # a relaxed start
        d.qpos[:2] = q0
        d.ctrl[:2] = q0
        while True:                                  # a target the arm can truly reach (inside its joint ranges)
            r, a = self.rng.uniform(R_MIN, R_MAX), self.rng.uniform(*ANGLE)
            xy = np.array([-r * np.sin(a), r * np.cos(a)])
            if ik(xy, self.forearm) is not None:
                break
        d.mocap_pos[0] = [xy[0], xy[1], TABLE_Z]
        self._mj.mj_forward(m, d)
        self.t = 0
        return self._obs(), self._info()

    def step(self, action):
        if self.action_mode == "delta":
            a = np.clip(np.asarray(action, np.float64).reshape(2), -1.0, 1.0)
            span = np.array([J1[1] - J1[0], J2[1] - J2[0]])
            lo, hi = np.array([J1[0], J2[0]]), np.array([J1[1], J2[1]])
            self.data.ctrl[:2] = np.clip(self.data.ctrl[:2] + a * DELTA_STEP * span, lo, hi)
        else:
            self.data.ctrl[:2] = to_ctrl(action)
        for _ in range(FRAME_SKIP):
            self._mj.mj_step(self.model, self.data)
        self.t += 1
        info = self._info()
        reward = -info["dist"]                       # DIAGNOSTIC only (ADR-011): tests the learner
        return self._obs(), reward, False, self.t >= T, info
