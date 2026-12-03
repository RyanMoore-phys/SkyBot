"""RES-015: the diagnostic switches inside the REAL loop, not only on a policy object. A held-back policy returns a thin metrics dict through every consumer of `train_step`; the PC core's first boot taught that a part can pass alone and die in the trainer.

CartPole with a body, the harness of `_pc_loop_smoke`, no game engine. Real-time rows do not exist here, so the input forms are covered by `_policy_bench_smoke` and by the dry run on `main`.

CONTRACTS
  A. WARMUP: for N segment-end updates nothing trains, the rollout is dropped and the actor does not move; update N+1 trains (the latch opens by itself).
  B. SHUFFLE: an update runs on shuffled advantages and the repaired telemetry is logged beside it.
  C. WEIGHTS: a removed slot is never chosen across a real segment.
  D. AN ORDINARY RUN carries none of it: warmup 0, no shuffle, no weights.

Run: PYTHONPATH=. python tests/policy/_policy_bench_loop_smoke.py
"""
import logging
import os
import shutil
import sys
import tempfile

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

NAME = "policy-bench-loop"
N = [0]


def check(cond, msg):
    N[0] += 1
    if not cond:
        print(f"  {N[0]}. FAIL  {msg}")
        raise SystemExit(f"[{NAME}] FAIL: {msg}")
    print(f"  {N[0]}. ok    {msg}")


def build_env(idx):
    import gymnasium as gym

    class Sensed(gym.Wrapper):
        def __init__(self, i):
            super().__init__(gym.make("CartPole-v1", max_episode_steps=200))
            self.idx, self.resets, self.T = i, -1, 0

        def _aug(self, o, info):
            info = dict(info)
            p = np.asarray(o, np.float32)
            fx = np.tanh(np.array([p[0], p[1], p[2], p[3], p[0] * p[2], 0.5], np.float32))
            info.update(proprio=p, sensors=np.concatenate([p, fx]).astype(np.float32), world={"moved": 0.3, "yaw": float(self.T % 360), "pitch": 0.0}, gui_open=False, events=[])
            return info

        def reset(self, **kw):
            self.resets += 1
            kw["seed"] = 1000 * self.idx + self.resets
            o, i = self.env.reset(**kw)
            return o, self._aug(o, i)

        def step(self, a):
            o, r, te, tr, i = self.env.step(a)
            self.T += 1
            return o, r, te, tr, self._aug(o, i)
    return Sensed(idx)


def make(tmp, diagnostic=None, telemetry=True, envs=2):
    import developmental_ai.core.developmental_loop as dl
    from developmental_ai.environments.wrappers import DevelopmentalEnvWrapper
    state = {"n": 0}

    def fake(*a, **k):
        idx = state["n"]
        state["n"] += 1
        return DevelopmentalEnvWrapper(build_env(idx), normalize_obs=False), None
    dl.make_env = fake
    cfg = yaml.safe_load(open("configs/default.yaml"))
    cfg["seed"] = 0
    cfg["world_model"].update({"stochastic_size": 8, "stochastic_classes": 8, "deterministic_size": 64, "encoder_hidden": 64, "decoder_hidden": 64, "batch_size": 4, "sequence_length": 8,
                               "train_iters": 1, "buffer_capacity": 4000, "proprio": True})
    cfg["sensors"] = {"enabled": ["proprio", "screen_fx"]}
    cfg["parallel_envs"] = {"enabled": True, "num_envs": envs}
    cfg["lifelong"] = {"enabled": True, "forever": False, "segment_len": 40, "wm_train_every": 10 ** 9, "goal_horizon": 10 ** 9, "state_decay": 1.0, "reset_on_death_only": True, "stop_file": os.path.join(tmp, "STOP")}
    cfg["policy"].update({"n_steps": 40, "minibatch_size": 8, "n_epochs": 1, "telemetry": {"split_half": telemetry}})
    cfg.setdefault("skill_bank", {})["storage_dir"] = os.path.join(tmp, "sb")
    cfg.setdefault("loop", {})["verbose"] = 0
    cfg["loop"]["log_dir"] = os.path.join(tmp, "logs")
    cfg.setdefault("llm", {})["enabled"] = False
    if diagnostic:
        cfg["diagnostic"] = {"enabled": True, "label": "test", **diagnostic}
    return dl.DevelopmentalAI(config=cfg)


def actor_copy(ai):
    return {k: v.detach().clone() for k, v in ai.policy.actor.state_dict().items()}


def main():
    import torch
    tmp = tempfile.mkdtemp(prefix="policy_bench_loop_")
    try:
        ai = make(os.path.join(tmp, "a"), {"warmup_updates": 2})
        a0 = actor_copy(ai)
        check(ai.policy.diagnostic_warmup_left == 2, "A. the config reached the policy")
        for left in (1, 0):
            ai._collect_segment()
            check(ai.policy.diagnostic_warmup_left == left, f"A. a real segment end used one held-back update, {left} left")
            check(all(torch.equal(v, a0[k]) for k, v in ai.policy.actor.state_dict().items()), "A. the actor did not move")
        ai._collect_segment()
        check(any(not torch.equal(v, a0[k]) for k, v in ai.policy.actor.state_dict().items()), "A. the next update trained: the latch opens by itself")

        ai = make(os.path.join(tmp, "b"), {"shuffle_advantages": True}, envs=3)
        check(ai.policy.diagnostic_shuffle_advantages, "B. the switch reached the policy")
        ai._collect_segment()
        sh = ai.policy.last_split_half
        check("sh_state_r" in sh and "sh_null_state_r" in sh, f"B. an update ran on shuffled advantages with the repaired telemetry beside it: {sorted(sh)}")

        ai = make(os.path.join(tmp, "c"), {"random_policy": True, "action_weights": {1: 0.0}})
        seen = []
        real = ai.policy.select_action

        def spy(*a, **k):
            out = real(*a, **k)
            seen.append(int(out[0]))
            return out
        ai.policy.select_action = spy
        ai._collect_segment()
        check(len(seen) > 20 and set(seen) == {0}, f"C. over {len(seen)} real decisions the removed slot was never chosen (CartPole has two)")

        ai = make(os.path.join(tmp, "d"), None, telemetry=False)
        p = ai.policy
        check(p.diagnostic_warmup_left == 0 and not p.diagnostic_shuffle_advantages and not p.diagnostic_action_weights and not p.diagnostic_random and ai._policy_input == "sample", "D. an ordinary run carries none of it")
    finally:
        logging.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"[{NAME}] ALL PASS")


if __name__ == "__main__":
    main()
