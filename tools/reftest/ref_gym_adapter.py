"""Reference test, SkyBot arm (owner 2026-11-23; ASS-037 section 3): GymPixelsAdapter that pays the gym env's own reward
x game.diagnostic_reward.native as extrinsic reward (a diagnostic reward, ADR-011 clause 3; core/diagnostic.py guards it) and
logs one JSON line per episode to game.return_log. A termination is a death only when the env's own info["died"] says so
(`game.death: info` unless the game YAML sets another; ASS-038 section 4.3). Kept out of developmental_ai/: nothing live imports it."""
import json, os, time
from developmental_ai.environments.gym_pixels import GymPixelsAdapter


class RefGymAdapter(GymPixelsAdapter):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        if self.game_cfg.get("death") is None:     # ASS-038 4.3: the reference envs report their own info["died"]; read it
            self.death_mode, self.death_below = "info", None
        self._native_w = float((self.game_cfg.get("diagnostic_reward") or {}).get("native", 0.0))
        self._ret_log = self.game_cfg.get("return_log")
        self._step_r = 0.0

    def _engine_advance(self, slot):
        before = self.ep_return
        n0 = self.episodes
        out = super()._engine_advance(slot)
        self._step_r = (self.last_return if self.episodes > n0 else self.ep_return) - (before if self.episodes > n0 else before)
        if self.episodes > n0 and self._ret_log:
            os.makedirs(os.path.dirname(self._ret_log) or ".", exist_ok=True)
            with open(self._ret_log, "a") as f:
                f.write(json.dumps({"t": time.time(), "stream": self.stream_index, "episode": self.episodes,
                                    "return": self.last_return, "len": self.last_len, "steps": self.steps + 1,
                                    # ASS-038 4.12 (R3 measured): the end event the loop is handed (died | exit | life_end)
                                    "end": ((out or {}).get("events") or ["none"])[0]}) + "\n")
        return out

    def step(self, action):
        self._step_r = 0.0
        obs, r, te, tr, info = super().step(action)
        return obs, r + self._native_w * self._step_r, te, tr, info
