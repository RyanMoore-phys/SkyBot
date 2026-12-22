"""Contracts of tools/devworld/body_match.py (GOV-038 3.1.6): the learned see-and-feel score.
A the slot reader ignores the slots' order; B angle error wraps; C the readers learn a readable world and, FALSIFIER, learn
nothing from shuffled pairs; D the "picture" score scores as reach_plan's planner does; E distance never enters the planner."""
import inspect
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools" / "devworld"), str(ROOT)]
import body_match as B  # noqa: E402
import reach_plan as RP  # noqa: E402
import reach_world as R  # noqa: E402


def main():
    torch.manual_seed(0)
    h, z = B.make_head(), torch.randn(4, 5, 64)
    assert torch.allclose(h(z), h(z[:, torch.randperm(5)]), atol=1e-5)
    print("[A] the slot reader ignores the slots' order")

    cs = lambda a: np.concatenate([np.cos(a), np.sin(a)], 1)
    e = B.angle_error(cs(np.array([[3.1, 0.0]])), cs(np.array([[-3.1, 0.5]])))[0]
    assert abs(e[0] - (2 * np.pi - 6.2)) < 1e-6 and abs(e[1] - 0.5) < 1e-6, e
    print("[B] angle error wraps around")

    q = torch.rand(2000, 2) * 3 - 1.5
    Y = torch.cat([torch.cos(q), torch.sin(q)], 1)
    X = (Y @ torch.randn(4, 64))[:, None].repeat(1, 5, 1) + 0.05 * torch.randn(2000, 5, 64)
    err = {}
    for name, T in (("true", Y), ("shuffled", Y[torch.randperm(2000)])):
        n = B.fit(B.make_head(), X[:1500], T[:1500], "cpu", 300)
        err[name] = float(np.median(B.angle_error(n(X[1500:]).detach().numpy(), Y[1500:].numpy())))
    assert err["true"] < 0.15 < 0.4 < err["shuffled"], err
    print(f"[C] true pairs {err['true']:.3f} rad; FALSIFIER shuffled pairs {err['shuffled']:.3f} rad")

    faint = 0.36 + 0.01 * torch.randn(1, 64, 64) + 3e-5 * ((Y @ torch.randn(4, 4096)).view(-1, 64, 64) + torch.randn(2000, 64, 64))
    got = {}
    for name, x, net in (("full", faint, B.make_look(faint[:1500])), ("half", faint.half().float(), B.make_look())):
        torch.manual_seed(1)
        n = B.fit(net, x[:1500], Y[:1500], "cpu", 300)
        with torch.no_grad():
            got[name] = float(np.median(B.angle_error(n(x[1500:]).numpy(), Y[1500:].numpy())))
    assert got["full"] < 0.15 < 0.3 < got["half"], got
    print(f"[C2] a faint picture on a large constant is read: {got['full']:.3f} rad; FALSIFIER the old reader {got['half']:.3f} rad")

    from developmental_ai.world_model.wm2 import WM2WorldModel
    wm = WM2WorldModel(obs_dim=3 * R.SIZE * R.SIZE, action_dim=2, image_size=R.SIZE, proprio_dim=RP.P_DIM).eval()
    r = B.evaluate(wm, (B.make_head(), B.make_look()), "cpu", 1, 7, "picture", candidates=8, elite=2, iters=1, horizon=2)
    env = R.ReachWorld(seed=0)                                    # the same episode through reach_plan.cem_plan
    o, _ = env.reset(seed=10 ** 6 + 7000)
    g = wm._frames(RP.to_rows(RP.goal_frame(env)[None]))[1][0]
    st, prev, m0, rng = wm.rssm.initial_state(1, "cpu"), torch.zeros(1, 2), None, np.random.default_rng([7, 0])
    for _ in range(R.T):
        with torch.no_grad():
            st, _ = wm.rssm.observe_step(st, prev, wm.embed(RP.to_rows(o[None]), torch.as_tensor(RP.body_sense(env)[None])))
        a, m0 = RP.cem_plan(wm, st, g, "cpu", horizon=2, candidates=8, elite=2, iters=1, rng=rng, mean0=m0, plan="held")
        o, *_ = env.step(a)
        prev = torch.as_tensor(np.clip(a, -1, 1)[None], dtype=torch.float32)
    assert abs(env.distance() - r["all"][0]) < 1e-4, (env.distance(), r["all"])
    print("[D] the picture arm plays the same episode as reach_plan's planner")

    src = inspect.getsource(B.evaluate)
    loop = src[src.index("for _ in range(R.T)"):src.index("res.append")]
    assert "distance" not in loop and "ik(" not in loop and "target()" not in loop
    print("[E] no distance, joint solution or target position inside the planning loop")
    print("[body_match_smoke] ALL PASS")


if __name__ == "__main__":
    main()
