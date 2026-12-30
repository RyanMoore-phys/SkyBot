"""The play world (GOV-038 3.5, P-E): the reach world plus two lamps, so that WHAT SkyBot practises matters.

Everywhere in the plain reach world is about equally learnable, so choosing goals could not beat picking them at random. Here
the hand's place decides what the world does:
  one side     the LAWFUL lamp lights, its colour a fixed smooth function of where the hand is (learnable);
  other side   the NOISY lamp lights, its colour drawn at random every step from the SAME colours (never learnable);
  between      both lamps are dark (only the arm to learn).
`toys="rich"` (GOV-038 3.11; default "lamps" = the above) is a world in which choosing can matter: the place the hand is in, seen from the shoulder, is one of ten
sectors. ONE of them holds the lawful lamp's law, four light the noisy lamp and five are dark. Random play spends a tenth of its time where there is something to
learn. Which sector is the lawful one is drawn from the world's `lawful_sector`; nothing marks it.

Which side is which is set by `lawful_side` (swapped between seeds). The two lamps show the same colours equally brightly, so
nothing but predictability tells them apart. First person only; nothing pays; the lamps teach no skill (GOV-037 5.5).
`info["zone"]` is evaluator truth ("lawful" | "noisy" | "between"), never a learner input (ADR-006).
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reach_world as R  # noqa: E402

EDGE = 0.08                          # the hand is on a side when |x| > EDGE (m)
LAMP_XY, LAMP_R = (0.24, 0.40), 0.075  # beyond the arm's reach (0.40 m) once the radius is counted
DARK = np.array([0.25, 0.25, 0.25])
ZONES = ("lawful", "noisy", "between")


SECTORS, FAN = 10, (-1.6, 1.6)        # equal parts of the hand's direction from the shoulder (rad, 0 = straight ahead)


def rich_zones(lawful: int) -> tuple:
    """What each sector does: one lawful, every second one of the others noisy, the rest dark."""
    others = [k for k in range(SECTORS) if k != lawful]
    return tuple("lawful" if k == lawful else ("noisy" if others.index(k) % 2 else "between") for k in range(SECTORS))


def colour(u) -> np.ndarray:
    """A closed loop of bright colours, u in [0, 1)."""
    return 0.5 + 0.45 * np.cos(2 * np.pi * (np.asarray(u, float)[..., None] + np.array([0.0, 1 / 3, 2 / 3])))


def lawful_u(hand) -> float:
    """The lawful lamp's place on the colour loop: the hand's distance from the shoulder, one loop per 0.4 m."""
    return float(np.hypot(hand[0], hand[1]) / 0.4) % 1.0


class PlayWorld(R.ReachWorld):
    def __init__(self, seed: int = 0, lawful_side: int = 1, render: bool = True, toys: str = "lamps", lawful_sector: int = 0, **kw):
        if lawful_side not in (-1, 1) or toys not in ("lamps", "rich") or not 0 <= lawful_sector < SECTORS:
            raise ValueError(f"lawful_side must be -1 (left) or 1 (right), toys lamps|rich, lawful_sector 0..{SECTORS - 1}")
        self.lawful_side, self.sectors = lawful_side, rich_zones(lawful_sector) if toys == "rich" else None
        lamps = "".join(f'<geom name="lamp{n}" type="cylinder" size="{LAMP_R} 0.01" pos="{s * LAMP_XY[0]} {LAMP_XY[1]} 0.012" '
                        f'rgba="0.25 0.25 0.25 1" contype="0" conaffinity="0"/>' for n, s in (("L", -1), ("R", 1)))
        base = R.XML
        try:                                                  # the parent builds its model from the module's XML
            R.XML = base.replace('<body name="target"', lamps + '<body name="target"')
            super().__init__(seed=seed, render=render, **kw)
        finally:
            R.XML = base
        self.lamp = {-1: self.model.geom("lampL").id, 1: self.model.geom("lampR").id}
        self.noise = np.random.default_rng(seed)

    def zone(self, hand=None) -> str:
        hand = self.hand() if hand is None else hand
        if self.sectors:
            a = np.arctan2(hand[0], hand[1])                  # past the fan's edge counts as its last sector
            return self.sectors[int(np.clip((a - FAN[0]) / (FAN[1] - FAN[0]) * SECTORS, 0, SECTORS - 1))]
        x = hand[0]
        return "between" if abs(x) <= EDGE else ("lawful" if np.sign(x) == self.lawful_side else "noisy")

    def _set_lamps(self):
        z, rgb = self.zone(), self.model.geom_rgba
        rgb[self.lamp[self.lawful_side], :3] = colour(lawful_u(self.hand())) if z == "lawful" else DARK
        rgb[self.lamp[-self.lawful_side], :3] = colour(self.noise.uniform()) if z == "noisy" else DARK

    def _obs(self) -> np.ndarray:
        self._set_lamps()
        return super()._obs()

    def _info(self) -> dict:
        return {**super()._info(), "zone": self.zone()}

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.noise = np.random.default_rng([seed, 1])     # its own stream: the arm's start and target match ReachWorld's
        return super().reset(seed)
