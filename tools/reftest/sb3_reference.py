"""Reference arm of the reference test: Stable-Baselines3 PPO on a ViZDoom scenario.

Owner, 2026-11-23: "do the reference test ... place it before everything else". This is
the known-good learner. Its recipe is the standard Atari PPO recipe (NatureCNN, 4
stacked frames, 8 environments, 128-step rollouts, 4 epochs, clip 0.1, entropy 0.01,
reward normalisation), not tuned for Doom, so a learning curve here shows what an
ordinary, correct PPO does with these frames and this reward.

Writes <out>/episodes.csv (timesteps, return, length) and <out>/summary.json.
Run: PYTHONPATH=<pylib>:<repo> python tools/reftest/sb3_reference.py --scenario basic
     --steps 300000 --seed 1 --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="basic")
    ap.add_argument("--steps", type=int, default=300_000, help="agent decisions (each = frame_skip tics)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frozen-cnn", action="store_true", help="freeze the CNN at its random init (ASS-037 section 3.5)")
    a = ap.parse_args()

    import numpy as np
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecNormalize

    from vizdoom_scenario_env import VizdoomScenarioEnv

    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)

    def make(i):
        return lambda: VizdoomScenarioEnv(a.scenario, size=(a.size, a.size), seed=a.seed * 1000 + i)

    venv = DummyVecEnv([make(i) for i in range(a.envs)])
    venv = VecFrameStack(venv, 4, channels_order="last")
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=0.99)

    rows: list[tuple[int, float, int]] = []
    lengths = np.zeros(a.envs, dtype=int)
    f = open(os.path.join(a.out, "episodes.csv"), "w", newline="")
    w = csv.writer(f)
    w.writerow(["timesteps", "return", "length"])

    class Log(BaseCallback):
        def _on_step(self) -> bool:
            lengths[:] += 1
            for i, info in enumerate(self.locals["infos"]):
                if "episode_return" in info:
                    row = (int(self.num_timesteps), float(info["episode_return"]), int(lengths[i]))
                    rows.append(row)
                    w.writerow(row)
                    lengths[i] = 0
            return True

    model = PPO("CnnPolicy", venv, n_steps=128, batch_size=256, n_epochs=4,
                learning_rate=2.5e-4, clip_range=0.1, ent_coef=0.01, vf_coef=0.5,
                gamma=0.99, gae_lambda=0.95, max_grad_norm=0.5, seed=a.seed,
                device="cpu", verbose=0)
    if a.frozen_cnn:
        # ASS-037 section 3.5 (owner 2026-11-26): the CNN stays at its random init; only the actor and critic heads learn.
        # Asks whether FIXED features can carry `basic` at all, outside SkyBot's loop. Default off: the reference unchanged.
        for p in model.policy.features_extractor.parameters():
            p.requires_grad_(False)
    t0 = time.time()
    model.learn(total_timesteps=a.steps, callback=Log())
    f.close()
    secs = time.time() - t0

    def mean_ret(lo, hi):
        v = [r for t, r, _ in rows if lo <= t < hi]
        return (float(np.mean(v)), len(v)) if v else (None, 0)

    tenth = a.steps // 10
    first, n_first = mean_ret(0, tenth)
    last, n_last = mean_ret(a.steps - tenth, a.steps + a.envs)
    summary = {"arm": "sb3_ppo", "scenario": a.scenario, "seed": a.seed, "steps": a.steps,
               "episodes": len(rows), "first_tenth_mean_return": first, "first_n": n_first,
               "last_tenth_mean_return": last, "last_n": n_last, "seconds": round(secs),
               "steps_per_second": round(a.steps / secs, 1),
               "host": os.uname().nodename}
    with open(os.path.join(a.out, "summary.json"), "w") as g:
        json.dump(summary, g, indent=1)
    print(json.dumps(summary))
    venv.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
