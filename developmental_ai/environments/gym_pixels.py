"""Any discrete-action gymnasium environment, played from its PICTURE only (ASS-029, owner 2026-11-04).

Added for the brain-portability tests: one brain carried, unchanged, across small gym games. It is a game interface and
nothing else, built on `GameAdapterTemplate` exactly as WP-16 asks of a new game (files only, no learning module edited).

What the brain gets is what a player gets:
    - the rendered frame (`render_mode="rgb_array"`), resized by the template to the brain's canonical square;
    - buttons: slot k >= 1 presses the game's native action k - 1; slot 0, the no-op of every game, keeps the input that
      is already held (games such as CartPole have no idle input, so "press nothing new" is the closest a player has);
    - no reward (the template pays exactly 0.0) and no body sense (the state vector a gym game returns is the engine's
      own state, so it is never fed: proprio stays the template's neutral zeros).
A life ends when the game terminates or is truncated by its time limit ("life_end", never a death). Whether a
termination is a DEATH is the game's own signal, read by this interface (WP-16: the game interface is the only per-game
code), set by `game.death` (owner 2026-11-29, ASS-038 section 4.3):
    terminal          every termination is a death (CartPole: the pole fell);
    info              the env's own `info["died"]` on the finished step (the reference ViZDoom scenarios read
                      `is_player_dead()`); a termination without the key counts as a death, with one warning;
    never             no termination is a death (the episode ends only at the goal: Acrobot, MountainCar, Taxi, ...);
    {reward_below: X} a termination whose step reward is below X is a death (FrozenLake: hole 0, goal 1).
    absent            `terminal`, EXCEPT that an env whose finished step carries `info["died"]` is read by it (byte-identical
                      to the old rule for every env that reports no such key).
A termination that is not a death emits "exit": the loop reads it as a break (a life boundary), not a death. Before this
setting existed every termination was "died", so a game whose SUCCESS ends the episode reported its success as a death
(133 to 300 "deaths" per ViZDoom `basic` run, each a kill: ASS-038 section 4.2 finding 1). The game's own return, length and
episode count go on the evaluator (RED) channel for analysis only.

Game YAML keys (`game:`): `gym_id`, optional `gym_kwargs`, optional `max_episode_steps`, optional `death`, `controller`
(slot 0 `{}` plus one entry per native action).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np

from developmental_ai.game_template.adapter_template import GameAdapterTemplate

logger = logging.getLogger(__name__)

DEATH_MODES = ("terminal", "info", "never")


def parse_death(spec: Any) -> Tuple[str, Optional[float]]:
    """`game.death` -> (mode, threshold). Absent -> ("auto", None). Anything else unknown is refused at build time: a typo
    must not silently fall back to "every termination is a death"."""
    if spec is None:
        return "auto", None
    if isinstance(spec, dict):
        if set(spec) != {"reward_below"}:
            raise ValueError(f"game.death: a mapping takes only reward_below, got {sorted(spec)}")
        return "reward_below", float(spec["reward_below"])
    m = str(spec).strip().lower()
    if m not in DEATH_MODES:
        raise ValueError(f"game.death must be one of {DEATH_MODES} or {{reward_below: X}}, got {spec!r}")
    return m, None


def is_death(mode: str, threshold: Optional[float], reward: float, info: Optional[Dict[str, Any]]) -> Optional[bool]:
    """Is a TERMINATED step a death? None = `info` mode without the key (the caller warns and counts it as a death)."""
    info = info if isinstance(info, dict) else {}
    if mode == "terminal":
        return True
    if mode == "never":
        return False
    if mode == "reward_below":
        return float(reward) < float(threshold)
    if mode == "info":
        return bool(info["died"]) if "died" in info else None
    return bool(info["died"]) if "died" in info else True          # auto: the env's own flag if it has one, else terminal


class GymPixelsAdapter(GameAdapterTemplate):
    GAME_NAME = "gym"

    def __init__(self, game, image_size=128, sensors_cfg=None, stream_index=0, seed=0, action_slots=None):
        super().__init__(game, image_size, sensors_cfg, stream_index, seed, action_slots)
        import gymnasium as gym
        self.GAME_NAME = str(self.game_cfg.get("name", "gym"))
        kw = dict(self.game_cfg.get("gym_kwargs") or {})
        if self.game_cfg.get("max_episode_steps"):
            kw["max_episode_steps"] = int(self.game_cfg["max_episode_steps"])
        self.death_mode, self.death_below = parse_death(self.game_cfg.get("death"))
        self._death_warned = False
        self.env = gym.make(str(self.game_cfg["gym_id"]), render_mode="rgb_array", **kw)
        self.native_n = int(self.env.action_space.n)
        if len(self.controller) != self.native_n + 1:
            raise ValueError(f"{self.GAME_NAME}: controller needs slot 0 plus {self.native_n} native actions, has {len(self.controller)}")
        self._native = 0
        self._resets = 0
        self.episodes = 0
        self.ep_return = 0.0
        self.ep_len = 0
        self.last_return = 0.0
        self.last_len = 0
        self.returns: list = []

    def _engine_reset(self, seed: Optional[int]) -> None:
        self._resets += 1
        s = None if seed is None else int(seed) + 7919 * self._resets
        self.env.reset(seed=s)
        self._native = 0
        self.ep_return, self.ep_len = 0.0, 0

    def _engine_advance(self, slot: int) -> Dict[str, Any]:
        if slot >= 1:
            self._native = slot - 1
        _, r, term, trunc, info = self.env.step(self._native)
        self.ep_return += float(r)
        self.ep_len += 1
        events = []
        if term or trunc:
            if term:
                d = is_death(self.death_mode, self.death_below, r, info)
                if d is None:
                    d = True
                    if not self._death_warned:
                        self._death_warned = True
                        logger.warning("%s: game.death is 'info' but the env's finished step has no info['died']; "
                                       "counting the termination as a death", self.GAME_NAME)
                events = ["died"] if d else ["exit"]
            else:
                events = ["life_end"]
            self.episodes += 1
            self.last_return, self.last_len = self.ep_return, self.ep_len
            self.returns.append(self.ep_return)
        return {"events": events}

    def _engine_frame(self) -> np.ndarray:
        return np.ascontiguousarray(self.env.render())

    def _engine_evaluator(self) -> Dict[str, Any]:       # RED: analysis only
        return {"episodes": self.episodes, "ep_return": self.ep_return, "ep_len": self.ep_len,
                "last_return": self.last_return, "last_len": self.last_len}

    def _engine_close(self) -> None:
        try:
            self.env.close()
        except Exception:
            pass
