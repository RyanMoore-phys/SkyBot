"""SB3 PPO on the forced-visible cue maze (ASS-043 section 6.6; owner 2026-12-06: "go ahead with the SB3 PPO run on the
maze"). The known-good learner on the task SkyBot's PPO keeps breaking on (M-1, M-1a, M-1d: 1 of 9 seeds held the cue).

The PPO recipe is tools/reftest/sb3_reference.py's, unchanged (NatureCNN, 4 stacked frames, 8 environments, n_steps 128,
batch 256, 4 epochs, lr 2.5e-4, clip 0.1, entropy 0.01, gamma 0.99, GAE 0.95, reward normalisation, CPU). Only the env
differs: `JunctionOnly` wraps cue_tmaze_env's `forced_visible` variant and plays the five forced up-moves inside reset (the
env overrides any action there anyway, and SkyBot's mask leaves them one choice), so PPO sees only the junction frame and
chooses only between the two moves SkyBot's mask allows there: 0 = left (native 3), 1 = right (native 4). Every trial is
one decision ending at +1 (the cue's side) or -1. Frames are resized to 64 x 64 by the reference env's exact box mean.
No action mask library is installed (sb3-contrib absent); this wrapper is the standard-library equivalent of the mask.

Writes <out>/episodes.csv (timesteps, return, cue) and <out>/summary.json.
Run: PYTHONPATH=<pylib>:<dir of this file> python sb3_maze.py --steps 32768 --seed 1 --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402

from cue_tmaze_env import CueTMazeEnv  # noqa: E402
from vizdoom_scenario_env import _resize  # noqa: E402

FORCED = 5
NATIVE = (3, 4)


class JunctionOnly(gym.Env):
    """The forced-visible maze with the forced walk played inside reset: one decision per trial, at the junction."""

    def __init__(self, size=64, seed=None):
        self.maze = CueTMazeEnv("forced_visible")
        self.size = size
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Box(0, 255, (size, size, 3), dtype=np.uint8)
        self._seed = seed

    def _obs(self, img):
        return _resize(np.ascontiguousarray(img), self.size, self.size)

    def reset(self, *, seed=None, options=None):
        if seed is None and self._seed is not None:
            seed, self._seed = self._seed, None
        img, _ = self.maze.reset(seed=seed)
        for _ in range(FORCED):
            img, r, term, trunc, _ = self.maze.step(1)
            if term or trunc or r != 0:
                raise RuntimeError("forced walk ended a trial")
        if self.maze.t != FORCED:
            raise RuntimeError("not at the junction")
        return self._obs(img), {}

    def step(self, action):
        cue = self.maze.cue
        img, r, term, trunc, _ = self.maze.step(NATIVE[int(action)])
        if not term or abs(r) != 1:
            raise RuntimeError("a junction choice did not end the trial at an end")
        return self._obs(img), float(r), True, False, {"episode_return": float(r), "cue": cue}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=32768, help="junction decisions (= trials)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecNormalize

    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)

    def make(i):
        return lambda: JunctionOnly(seed=a.seed * 1000 + i)

    venv = DummyVecEnv([make(i) for i in range(a.envs)])
    venv = VecFrameStack(venv, 4, channels_order="last")
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=0.99)

    f = open(os.path.join(a.out, "episodes.csv"), "w", newline="")
    w = csv.writer(f)
    w.writerow(["timesteps", "return", "cue"])
    n = [0]

    class Log(BaseCallback):
        def _on_step(self) -> bool:
            for info in self.locals["infos"]:
                if "episode_return" in info:
                    w.writerow((int(self.num_timesteps), float(info["episode_return"]), info["cue"]))
                    n[0] += 1
            return True

    model = PPO("CnnPolicy", venv, n_steps=128, batch_size=256, n_epochs=4,
                learning_rate=2.5e-4, clip_range=0.1, ent_coef=0.01, vf_coef=0.5,
                gamma=0.99, gae_lambda=0.95, max_grad_norm=0.5, seed=a.seed,
                device="cpu", verbose=0)
    t0 = time.time()
    model.learn(total_timesteps=a.steps, callback=Log())
    f.close()
    summary = {"arm": "sb3_maze_forced_visible", "seed": a.seed, "steps": a.steps, "envs": a.envs,
               "episodes": n[0], "seconds": round(time.time() - t0), "host": os.uname().nodename,
               "recipe": "sb3_reference (NatureCNN, stack 4, 8 envs, n_steps 128, batch 256, 4 epochs, lr 2.5e-4, "
                         "clip 0.1, ent 0.01, gamma 0.99, gae 0.95, reward norm)"}
    with open(os.path.join(a.out, "summary.json"), "w") as g:
        json.dump(summary, g, indent=1)
    print(json.dumps(summary))
    venv.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
