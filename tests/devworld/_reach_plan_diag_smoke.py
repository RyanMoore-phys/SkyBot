"""P-A diagnosis (tools/devworld/reach_plan_diag.py; GOV-038 3.1.2). CPU, needs MuJoCo.

A  pool32 equals WM2's own 32 x 32 colour target (WM2WorldModel._frames) on a real frame
B  cost: the goal pose costs exactly its own goal frame (cost 0); FALSIFIER: scored against another target's goal frame,
   the cheapest pose lands farther from the target than with the real goal. (A first version asked the cost-distance
   rank correlation to fall instead; it did not: 0.23 real vs 0.40 shuffled on 4 targets, 0.38 vs 0.34 on 16, because
   the cost is local and nearly flat far from the goal. Recorded in GOV-038 3.1.2; rho stays a reported number.)
C  model check runs at the wave's shape (untrained WM2, fresh babbling, every context): finite errors, moving pixels found,
   copy-last error 0 nowhere it should not be; the shuffled actions are a derangement (no episode keeps its own)
D  oracle: CEM with the true simulator brings the hand closer to the target than it started (a short episode)
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "devworld"))
sys.path.insert(0, str(ROOT))
import reach_plan as RP  # noqa: E402
import reach_plan_diag as D  # noqa: E402
import reach_world as R  # noqa: E402


def main():
    # A
    from developmental_ai.world_model.wm2 import WM2WorldModel
    env = R.ReachWorld(seed=0)
    o, _ = env.reset(seed=7)
    wm = WM2WorldModel(obs_dim=3 * R.SIZE * R.SIZE, action_dim=2, image_size=R.SIZE, proprio_dim=RP.P_DIM)
    _, t32 = wm._frames(RP.to_rows(o[None]))
    diff = float(np.abs(t32[0].numpy() - D.pool32(o)).max())
    assert diff < 1e-6, diff
    env.close()
    print(f"[A] pool32 equals WM2's colour target (max diff {diff:.1e})")

    # B
    real = D.cost_check(episodes=16, poses=200)
    fals = D.cost_check(episodes=16, poses=200, goal_shuffle=True)
    # one grey level on a few pixels is the renderer's own precision (3.6e-8 on main's EGL, 2026-12-22); a wrong goal is far above
    e, pics = R.ReachWorld(seed=0), []
    for k in range(2):
        e.reset(seed=50 + k)
        pics.append(D.pool32(RP.goal_frame(e)))
    e.close()
    wrong = float(((pics[0] - pics[1]) ** 2).mean())
    assert real["goal_pose_cost_max"] < 1e-6 < 1e-4 < wrong, (real["goal_pose_cost_max"], wrong)
    assert real["cheapest_pose_dist_mean"] < fals["cheapest_pose_dist_mean"], (real, fals)
    print(f"[B] goal pose cost {real['goal_pose_cost_max']:.1e}; cheapest pose {real['cheapest_pose_dist_mean']:.3f} m "
          f"< shuffled goal {fals['cheapest_pose_dist_mean']:.3f} m (rho {real['rho_median']:+.2f} / "
          f"{fals['rho_median']:+.2f}, reported only)")

    # C
    F, A, P = RP.babble(6 * R.T, D.FRESH_SEED0)
    torch.manual_seed(0)
    res = D.model_check(wm.eval(), "cpu", F, A, P)
    s = res["summary"]
    assert all(np.isfinite(v) for v in s.values()), s
    for c in D.CONTEXTS:
        for n in ("true", "shuffled", "copy_last"):
            m = res["per_context"][str(c)][n]
            assert len(m["all"]) == D.HORIZON and len(m["moving"]) == D.HORIZON
            assert np.isfinite(m["moving"]).all(), (c, n)
        assert res["per_context"][str(c)]["copy_last"]["moving"][-1] > 0
    p = D.derangement(6, np.random.default_rng(0))
    assert not np.any(p == np.arange(6))
    try:
        D.model_check(wm, "cpu", F, A, P, contexts=(45,))
        raise AssertionError("a context past the episode must be refused")
    except ValueError:
        pass
    print(f"[C] model check: true {s['true_h']:.4f} shuffled {s['shuffled_h']:.4f} copy-last {s['copy_last_h']:.4f} "
          f"(untrained, ratio {s['action_ratio']:.2f}); derangement; overlong context refused")

    # D
    orc = D.oracle_check(episodes=2, candidates=24, steps=12)
    assert orc["final_dist_mean"] < orc["start_dist_mean"], orc
    print(f"[D] oracle: {orc['start_dist_mean']:.3f} m -> {orc['final_dist_mean']:.3f} m in 12 steps")

    # E (GOV-038 3.1.4): same perfect physics, same score (true distance), same search size; only the plan's shape differs
    kw = dict(episodes=4, candidates=64, elite=8, first=0, score="distance")
    held, free = D.oracle_check(plan="held", **kw), D.oracle_check(plan="free", **kw)
    assert held["final_dist_mean"] <= 0.05 < free["final_dist_mean"], (held, free)      # falsifier: "free" fails the bar
    try:
        RP.plan_steps("both", 8)
        raise AssertionError("an unknown plan must be refused")
    except ValueError:
        pass
    print(f"[E] one held action {held['final_dist_mean']:.3f} m; a new action every step {free['final_dist_mean']:.3f} m")
    # F (GOV-038 3.1.5)
    z = torch.randn(3, 5, 64)
    assert D.slot_distance(z[:, torch.randperm(5)], z[0])[0] < 1e-12 < 0.1 < D.slot_distance(z[1:], z[0]).min()
    fr = F[0, :3]
    assert torch.equal(D.slot_states(wm, fr, "cpu"), D.slot_states(wm, fr, "cpu", chunk=3))
    print("[F] slot distance ignores the slots' order")
    print("[reach_plan_diag_smoke] ALL PASS")


if __name__ == "__main__":
    main()
