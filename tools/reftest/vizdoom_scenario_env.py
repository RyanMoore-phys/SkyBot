"""A ViZDoom training scenario as a plain gymnasium environment, for the reference test.

Owner, 2026-11-23: "do the reference test and the code audit and then go back to the
reward ... place it before everything else". The reference test asks one question:
does SkyBot's learning code learn a standard ViZDoom scenario about as well as a
known-good PPO (Stable-Baselines3) does, given the same frames and the scenario's
own reward? The scenario reward is a DIAGNOSTIC reward (ADR-011 clause 3): it
exists to test the learner, never to teach SkyBot the game.

This one environment is used by both arms, so they see the same game:
  * the scenario's own .cfg (buttons, episode timeout, living reward, map);
  * one discrete action per button, plus no-op;
  * `frame_skip` tics per action (4, the common setting);
  * observation: RGB uint8 (H, W, 3), area-averaged from 160x120.

Nothing here reads engine state for the agent: the observation is the screen, and
the reward is the scenario's score delta, as any player would see it.
"""
from __future__ import annotations

import os

import gymnasium as gym
import numpy as np

SCENARIOS = ("basic", "defend_the_center", "health_gathering",
             # owner 2026-11-27 (reward A/B, ASS-038): the sparse-reward maze, the standard curiosity test (+1 at the goal only)
             "my_way_home",
             # owner 2026-12-05 (ASS-038 4.11, the reward-rung survey): success does not end these episodes; death does
             "take_cover", "defend_the_line")


def _resize(img: np.ndarray, h: int, w: int) -> np.ndarray:
    """Exact box-mean resize of an (H, W, 3) uint8 image, no OpenCV needed."""
    H, W, _ = img.shape
    if (H, W) == (h, w):
        return img
    ys = (np.arange(h + 1) * H) // h
    xs = (np.arange(w + 1) * W) // w
    c = np.zeros((H + 1, W + 1, 3), dtype=np.float64)
    c[1:, 1:] = img.astype(np.float64).cumsum(0).cumsum(1)
    y0, y1 = ys[:-1], np.maximum(ys[1:], ys[:-1] + 1)
    x0, x1 = xs[:-1], np.maximum(xs[1:], xs[:-1] + 1)
    s = (c[y1][:, x1] - c[y0][:, x1] - c[y1][:, x0] + c[y0][:, x0])
    area = ((y1 - y0)[:, None] * (x1 - x0)[None, :])[..., None]
    return (s / area).round().clip(0, 255).astype(np.uint8)


class VizdoomScenarioEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, scenario: str = "basic", frame_skip: int = 4,
                 size: tuple[int, int] = (64, 64), seed: int | None = None,
                 render_mode: str | None = None):
        # SkyBot's gym-pixels adapter makes every env with render_mode="rgb_array" and reads
        # env.render(); it then sees exactly the frame SB3 sees as its observation.
        import vizdoom as vzd

        self.render_mode = render_mode

        if scenario not in SCENARIOS:
            raise ValueError(f"scenario {scenario!r} not in {SCENARIOS}")
        self.scenario = scenario
        self.frame_skip = int(frame_skip)
        self.size = (int(size[0]), int(size[1]))
        g = vzd.DoomGame()
        g.load_config(os.path.join(os.path.dirname(vzd.__file__), "scenarios", scenario + ".cfg"))
        g.set_window_visible(False)
        g.set_mode(vzd.Mode.PLAYER)
        g.set_screen_format(vzd.ScreenFormat.RGB24)
        g.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
        g.set_sound_enabled(False)
        if seed is not None:
            g.set_seed(int(seed) % (2 ** 31))
        g.init()
        self.game = g
        nb = g.get_available_buttons_size()
        self._actions = [[0] * nb] + [[int(i == k) for i in range(nb)] for k in range(nb)]
        self.action_space = gym.spaces.Discrete(len(self._actions))
        self.observation_space = gym.spaces.Box(0, 255, (*self.size, 3), dtype=np.uint8)
        self._last = np.zeros((*self.size, 3), dtype=np.uint8)
        self.episode_return = 0.0

    def _obs(self) -> np.ndarray:
        st = self.game.get_state()
        if st is None or st.screen_buffer is None:
            return self._last
        buf = st.screen_buffer
        if buf.ndim == 3 and buf.shape[0] == 3:  # CHW -> HWC
            buf = np.transpose(buf, (1, 2, 0))
        self._last = _resize(np.ascontiguousarray(buf), *self.size)
        return self._last

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.game.set_seed(int(seed) % (2 ** 31))
        self.game.new_episode()
        self.episode_return = 0.0
        return self._obs(), {}

    def step(self, action):
        r = float(self.game.make_action(self._actions[int(action)], self.frame_skip))
        self.episode_return += r
        done = bool(self.game.is_episode_finished())
        obs = self._last if done else self._obs()
        # A timeout ends an episode without a terminal state: a truncation (the value
        # of the last state is not zero). Death, or basic's kill, is a real terminal.
        # A scenario without episode_timeout reports 0 (take_cover, defend_the_line): then nothing is a timeout. Without this
        # guard every death there read as a truncation (ASS-013 section 46, caught by review before the survey ran).
        T = self.game.get_episode_timeout()
        timeout = done and T > 0 and self.game.get_episode_time() >= T - 1
        terminated = done and not timeout
        truncated = done and timeout
        # The game's own death flag on every finished step (owner 2026-11-29, ASS-038 section 4.3): a kill that ends `basic`,
        # reaching `my_way_home`'s goal and a timeout are not deaths; only the player dying is. SkyBot's gym-pixels adapter reads
        # it (`game.death: info`); SB3 ignores it.
        info = {"episode_return": self.episode_return, "died": bool(self.game.is_player_dead())} if done else {}
        return obs, r, terminated, truncated, info

    def render(self):
        return self._last

    def close(self):
        try:
            self.game.close()
        except Exception:
            pass


# Registered so SkyBot's gym-pixels adapter can make the SAME environment SB3 trains on:
# gym_id "vizdoom_scenario_env:RefDoom-<scenario>-v0".
for _s in SCENARIOS:
    _id = f"RefDoom-{_s}-v0"
    if _id not in gym.registry:
        gym.register(id=_id, entry_point=f"{__name__}:VizdoomScenarioEnv", kwargs={"scenario": _s})
