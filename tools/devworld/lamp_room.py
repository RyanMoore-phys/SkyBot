"""The button-and-lamps room (GOV-039 5.1): a cause and its effect, seconds or minutes apart, beside things that only look like it.

First person, 64 x 64, 20 moments a second, one unbroken life (no episodes: a restart would cut the long delays). SkyBot's arm, and:
  the BUTTON      a spring button. Whenever it is pushed down, by anything, the LAWFUL LAMP lights exactly `delay` moments later;
  the RANDOM LAMP lights just as often, as long and as brightly, by a clock of its own that nothing in the room touches;
  the DECOY       a second button, wired to nothing, that is often (not always) pushed shortly before the real one, and sometimes alone.
Two sticks push the buttons at times drawn at random (`sticks=True`: LB-2 to LB-4, the arm at rest). `sticks=False`: only SkyBot's own
hand can (LB-5). Which side and which colour is which changes with `layout` (0-7), so that no place or colour means "cause".

The law never changes (GOV-039 section 3, rule 6). `info["truth"]` says what really happened: for the evaluator only (ADR-006); `live` keeps
it in a file of its own, never in the diary.

    python tools/devworld/lamp_room.py live --seed 1 --delay 100 --moments 20000 --diary ROOT --truth FILE [--brain NAME]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import reach_world as R  # noqa: E402

DELAYS = (16, 100, 600, 2400)        # inside one lesson (the positive control), 5 s, 30 s, 2 minutes
LIT = 6                              # a lamp stays on 0.3 s
REST = np.array([0.95, 0.92])        # the arm folded back, away from both buttons
BUTTON_XY, LAMP_XY = (0.13, 0.30), (0.25, 0.52)
SUNK = 0.010                         # pushed: the button is 1 cm down
UP, DOWN = 0.17, 0.022               # the stick's lower end (m)
PUSH = (3, 2, 3)                     # moments down, held, up
COLOURS = ("0.15 0.65 0.3 1", "0.2 0.35 0.85 1")
DARK, BRIGHT = (0.25, 0.25, 0.25), (1.0, 0.86, 0.25)
FOLLOWS, LEAD, ALONE = 0.8, (10, 20), 0.35     # the decoy comes before a press this often, this long before; and alone, this often a round


def _xml(layout: int) -> str:
    side, col = 1 if layout & 1 else -1, layout >> 1 & 1
    lamp = 1 if layout >> 2 & 1 else -1
    out = ""
    for name, s, c in (("button", side, col), ("decoy", -side, 1 - col)):
        x, y = s * BUTTON_XY[0], BUTTON_XY[1]
        out += (f'<geom type="cylinder" size="0.048 0.004" pos="{x} {y} 0.004" rgba="0.45 0.43 0.4 1" contype="0" conaffinity="0"/>'
                f'<body name="{name}" pos="{x} {y} 0.015" gravcomp="1"><joint name="{name}" type="slide" axis="0 0 1" range="-0.03 0" limited="true" '
                f'stiffness="30" damping="0.6" armature="0.001"/>'
                f'<geom type="ellipsoid" size="0.036 0.036 0.03" rgba="{COLOURS[c]}" mass="0.02" contype="0" conaffinity="1"/></body>'
                f'<body name="stick_{name}" pos="{x} {y} {UP + 0.1}" mocap="true">'
                f'<geom type="cylinder" size="0.011 0.1" rgba="0.55 0.4 0.3 1" contype="1" conaffinity="0"/></body>')
    for name, s in (("lawful", lamp), ("random", -lamp)):
        out += (f'<geom name="{name}" type="cylinder" size="0.07 0.012" pos="{s * LAMP_XY[0]} {LAMP_XY[1]} 0.012" rgba="0.25 0.25 0.25 1" '
                f'contype="0" conaffinity="0"/>')
    x = R.XML
    a, b = x.index('<body name="target"'), x.index('<camera name="eye"')
    x = x[:a] + out + x[b:]
    x = x.replace('contype="0" conaffinity="0"/>\n  <body name="fore"', 'contype="1" conaffinity="0"/>\n  <body name="fore"')
    x = x.replace('contype="0" conaffinity="0"/>\n    <site', 'contype="1" conaffinity="0"/>\n    <site')
    return x.replace('type="plane" size="4 4 0.1"', 'type="plane" size="4 4 0.1" contype="0" conaffinity="0"')


class Clock:
    """Times drawn at random: at least `least` moments apart, then as long again as chance has it. It looks at nothing in the room."""

    def __init__(self, rng, mean: float, least: int = 40):
        self.rng, self.mean, self.least, self.at = rng, float(mean), int(least), 0
        self.next()

    def next(self) -> int:
        self.at += self.least + int(self.rng.exponential(self.mean))
        return self.at


class LampRoom:
    action_dim = 2

    def __init__(self, seed: int = 0, delay: int = 100, layout: int | None = None, sticks: bool = True, render: bool = True):
        import mujoco
        self._mj, self.delay, self.sticks = mujoco, int(delay), bool(sticks)
        if self.delay < 1:
            raise ValueError("the lamp lights after the press, not with it")
        self.layout = int(seed) % 8 if layout is None else int(layout)
        self.model = mujoco.MjModel.from_xml_string(_xml(self.layout))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.renderer = mujoco.Renderer(m, R.SIZE, R.SIZE) if render else None
        self.adr = {n: m.joint(n).qposadr[0] for n in ("button", "decoy")}
        self.moc = {n: m.body(f"stick_{n}").mocapid[0] for n in ("button", "decoy")}
        self.lamp = {n: m.geom(n).id for n in ("lawful", "random")}
        self.hand_id = m.site("hand").id
        self.reset(seed)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def reset(self, seed: int = 0):
        """The life begins. It is called once a life: nothing in this room ends one."""
        r = [np.random.default_rng([int(seed), k]) for k in range(4)]                 # the presses, the random lamp, the decoy: clocks of their own
        self.t, self.due, self.lit = 0, [], {"lawful": False, "random": False}
        rest = max(100, self.delay)
        self.presses, self.clock, self.alone, self.decoy_rng = Clock(r[0], rest), Clock(r[1], rest), Clock(r[3], (40 + rest) / ALONE), r[2]
        self.flash = []                                           # when the random lamp lights: as far behind its clock as the other behind a press
        self.down = {"button": False, "decoy": False}
        self.plan = {"button": [], "decoy": []}
        self._mj.mj_resetData(self.model, self.data)
        self.data.qpos[:2] = self.data.ctrl[:2] = R.to_ctrl(REST)
        for n in self.moc:
            self.data.mocap_pos[self.moc[n]][2] = (UP if self.sticks else 0.6) + 0.1
        self._arrange()
        self._mj.mj_forward(self.model, self.data)
        return self._obs(), {"truth": self._truth({})}

    # ------------------------------------------------------------------------------------------------------- what the sticks do
    def _arrange(self):
        """The next press, and whether the decoy goes before it. Presses come when their own clock says, whatever the lamps do."""
        if not self.sticks:
            return
        push, r = self.presses.at, self.decoy_rng
        self.plan["button"].append(push)
        if r.random() < FOLLOWS:
            self.plan["decoy"].append(push - int(r.integers(*LEAD)))

    def _clocks(self):
        """What the clocks say for the moment that begins now."""
        t, long = self.t, sum(PUSH)
        if t >= self.presses.at:                                  # the press begins: the one after it is drawn
            self.presses.next()
            self._arrange()
        if t >= self.alone.at:                                    # the decoy alone, unless it is being pushed or about to be
            if self.sticks and all(abs(t - s) > long + 2 for s in self.plan["decoy"]):
                self.plan["decoy"].append(t)
            self.alone.next()
        for k in self.plan:
            self.plan[k] = [s for s in self.plan[k] if s + long + 2 >= t]
        if t + 1 >= self.clock.at:
            self.flash.append(self.clock.at + self.delay)
            self.clock.next()

    def _stick_z(self, name: str, t: float) -> float:
        for s in self.plan[name]:
            a, h, u = PUSH
            if s <= t < s + a + h + u:
                k = min(1.0, (t - s) / a) if t < s + a + h else 1.0 - (t - s - a - h) / u
                return UP + k * (DOWN - UP)
        return UP

    # ------------------------------------------------------------------------------------------------------- one moment
    def step(self, action):
        self.data.ctrl[:2] = R.to_ctrl(action)
        self._clocks()
        for i in range(R.FRAME_SKIP):
            if self.sticks:
                for n, k in self.moc.items():
                    self.data.mocap_pos[k][2] = self._stick_z(n, self.t + (i + 1) / R.FRAME_SKIP) + 0.1
            self._mj.mj_step(self.model, self.data)
        self.t += 1
        now = {}
        for n in ("button", "decoy"):
            deep = -float(self.data.qpos[self.adr[n]])
            if not self.down[n] and deep > SUNK:
                self.down[n], now[n] = True, True
            elif self.down[n] and deep < SUNK / 2:
                self.down[n] = False
        if now.get("button"):
            self.due.append(self.t + self.delay)                  # the law
        self.due, self.flash = ([d for d in q if self.t < d + LIT] for q in (self.due, self.flash))
        law, rnd = (any(d <= self.t for d in q) for q in (self.due, self.flash))
        for n, on in (("lawful", law), ("random", rnd)):
            if on and not self.lit[n]:
                now[n] = True
            self.lit[n] = on
        return self._obs(), 0.0, False, False, {"truth": self._truth(now)}

    def _truth(self, now: dict) -> dict:
        return {"t": self.t, "begins": sorted(now), "lit": sorted(n for n, on in self.lit.items() if on)}

    def _obs(self) -> np.ndarray:
        for n, g in self.lamp.items():
            self.model.geom_rgba[g, :3] = BRIGHT if self.lit[n] else DARK
        if self.renderer is None:
            return np.zeros((R.SIZE, R.SIZE, 3), np.uint8)
        self.renderer.update_scene(self.data, camera="eye")
        return self.renderer.render().copy()

    def feel(self) -> np.ndarray:
        """The body sense, as game.body_sense gives it in the reach world: joint cosines, sines, speeds x 0.1."""
        q, v = self.data.qpos[:2], self.data.qvel[:2]
        return np.concatenate([np.cos(q), np.sin(q), 0.1 * v]).astype(np.float32)

    def hand(self) -> np.ndarray:
        return self.data.site_xpos[self.hand_id][:2].copy()


def live(room: LampRoom, moments: int, diary=None, truth=None, seed: int = 0) -> dict:
    """A life with the arm at rest. The diary gets what SkyBot sees, does and feels; the truth file gets what really happened."""
    obs, info = room.reset(seed)
    n = dict(button=0, decoy=0, lawful=0, random=0)
    for _ in range(moments):
        if truth is not None and (info["truth"]["begins"] or room.t == 0):
            truth.write(json.dumps(info["truth"]) + "\n")
        for b in info["truth"]["begins"]:
            n[b] += 1
        if diary is not None:
            diary.observe(0, np.transpose(obs, (2, 0, 1)), REST, 0.0, False, proprio=room.feel())
            while diary._q.full():                                # this life can wait for the disk, so none of it is lost
                time.sleep(0.002)
        obs, _, _, _, info = room.step(REST)
    return n


def main():
    from developmental_ai.world_model.diary import Diary, new_brain_id
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("live",))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--delay", type=int, required=True)
    ap.add_argument("--moments", type=int, required=True)
    ap.add_argument("--diary", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--brain", default=None)
    ap.add_argument("--layout", type=int, default=None)          # the same room again, with new clocks
    ap.add_argument("--min-free-gb", type=float, default=200.0)
    a = ap.parse_args()
    if os.path.exists(a.truth):
        raise SystemExit(f"{a.truth} exists")
    room, t0 = LampRoom(a.seed, a.delay, a.layout), time.time()
    d = Diary(a.diary, a.brain or new_brain_id(), 1, min_free_gb=a.min_free_gb)
    with open(a.truth, "w") as f:
        f.write(json.dumps({"brain": d.brain, "session": d.session, "seed": a.seed, "delay": a.delay, "layout": room.layout, "moments": a.moments}) + "\n")
        n = live(room, a.moments, d, f, a.seed)
    d.close()
    room.close()
    print(json.dumps({"brain": d.brain, "session": d.session, "seconds": round(time.time() - t0, 1), "began": n, **d.count}))


if __name__ == "__main__":
    main()
