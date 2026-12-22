"""P-A plan-to-reach (tools/devworld/reach_plan.py; GOV-038 step 1). CPU, needs MuJoCo.

A  babbling: frames [E, T+1, 64, 64, 3] uint8, actions [E, T, 2] in [-1, 1] covering both signs of both joints, body sense
   [E, T+1, 6]; held targets (consecutive actions repeat) as motor babbling
B  the goal frame shows the arm elsewhere than now (it differs from the current frame) and does NOT move the episode
   (qpos, qvel, ctrl restored exactly)
C  the planner plans: on a stub world model whose imagined frame brightness is the running sum of action[0], CEM drives
   the imagined frame to the goal's brightness (first action > 0 for a brighter goal, < 0 for a darker one).
   FALSIFIER: random sequences of the same budget score a higher cost than CEM's refined mean
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "devworld"))
sys.path.insert(0, str(ROOT))
import reach_plan as RP  # noqa: E402
import reach_world as R  # noqa: E402


class _StubCore:
    deterministic_size = 1

    def imagine_step(self, st, a):
        return {"h": st["h"], "z": st["z"] + 0.1 * a[:, :1]}

    def slots_of(self, st):
        return st["z"].view(-1, 1, 1)

    def decode(self, sl):
        return sl.view(-1, 1, 1, 1).expand(-1, 3, 32, 32)


class _StubWM:
    rssm = _StubCore()


def main():
    F, A, P = RP.babble(400, seed=3)
    assert F.dtype == np.uint8 and F.shape[1:] == (R.T + 1, 64, 64, 3) and A.shape[1:] == (R.T, 2) and P.shape[2] == 6
    flat = A.reshape(-1, 2)
    assert np.abs(flat).max() <= 1.0 and (flat > 0.5).any(0).all() and (flat < -0.5).any(0).all()
    assert float((A[:, 1:] == A[:, :-1]).all(-1).mean()) > 0.5          # targets are held for several steps
    print(f"[A] babbling: {F.shape[0]} episodes, actions cover both joints both ways, held targets: PASS")

    env = R.ReachWorld(seed=0)
    o, _ = env.reset(seed=11)
    for _ in range(5):
        o, *_ = env.step(np.array([0.6, -0.4]))
    q, v, c = env.data.qpos.copy(), env.data.qvel.copy(), env.data.ctrl.copy()
    g = RP.goal_frame(env)
    assert np.array_equal(q, env.data.qpos) and np.array_equal(v, env.data.qvel) and np.array_equal(c, env.data.ctrl)
    assert np.abs(g.astype(int) - o.astype(int)).max() > 30
    env.close()
    print("[B] the goal frame shows the hand on the target and leaves the episode untouched: PASS")

    wm = _StubWM()
    st = {"h": torch.zeros(1, 1), "z": torch.zeros(1, 1)}
    for goal, sign in ((0.6, 1), (-0.6, -1)):
        g32 = torch.full((3, 32, 32), goal)
        a0, mu = RP.cem_plan(wm, st, g32, "cpu", horizon=8, candidates=128, elite=16, iters=4,
                             rng=np.random.default_rng(0))
        assert np.sign(a0[0]) == sign, (goal, a0)

        def cost(seq):
            z, c = 0.0, 0.0
            for t in range(8):
                z += 0.1 * seq[t, 0]
                if t >= 4:
                    c += (z - goal) ** 2
            return c
        planned = cost(np.concatenate([[a0], mu[:-1]], 0))
        rand = np.mean([cost(np.random.default_rng(i).uniform(-1, 1, (8, 2))) for i in range(64)])
        assert planned < rand, (planned, rand)
    print("[C] CEM drives the imagined frame to the goal (sign right both ways); random sequences cost more: PASS")
    print("[reach-plan] ALL PASS")


if __name__ == "__main__":
    main()
