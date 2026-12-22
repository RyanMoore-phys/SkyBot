"""P-A diagnosis (GOV-038 3.1's fail branch: "is the model or the planner short? Read the model's prediction error on
held-out babbling before any change"). Read-only on P-A's saved runs; nothing here trains or changes a brain.

Three checks, each answering one question:
  model   Does WM2 know what its actions do? On FRESH babbling (seeds 900000+, never trained on), observe CONTEXT frames,
          then imagine HORIZON steps open loop three ways: with the TRUE actions, with another episode's actions
          (SHUFFLED), and the COPY-LAST frame (no model). Error is the 32 x 32 decoded frame against the true one, on all
          pixels and on the MOVING pixels (where the true frame changed since the last seen frame: the arm). A model that
          uses its actions has true-action error well below shuffled-action error on the moving pixels.
  cost    Does the planner's cost point at the target? For each evaluation target (the same env seeds as P-A's
          evaluation), POSES random arm poses: the cost (32 x 32 MSE to the goal frame) against the true hand-to-target
          distance (Spearman rho), and the distance of the cheapest pose. Uses the simulator; evaluator truth is read
          here because this checks the INSTRUMENT, not the learner.
  oracle  Does the planner reach when its model is PERFECT? The same CEM (candidates, horizon, iterations, cost) with
          the true simulator in place of WM2. If the oracle does not reach, the cost or the planner is short, whatever the
          model; if it does, the model is short.

    python tools/devworld/reach_plan_diag.py model RUN_DIR [RUN_DIR ...] --out model.json
    python tools/devworld/reach_plan_diag.py cost --out cost.json [--episodes 40 --poses 200]
    python tools/devworld/reach_plan_diag.py oracle --out oracle.json [--episodes 10 --candidates 256]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import reach_plan as RP  # noqa: E402
import reach_world as R  # noqa: E402

FRESH_SEED0 = 900000                 # held-out babbling seed (P-A babbled with seeds 1-3)
CONTEXTS = (8, 24, 40)               # frames observed before imagining (context - 1 + horizon <= T)
HORIZON = 8                          # P-A's planning horizon
MOVE_EPS = 0.05                      # a pixel "moves" when its summed RGB change on the 32 x 32 frame exceeds this
EVAL_SEED = 1                        # P-A's evaluation targets for seed 1 (reset seeds 10**6 + 1000 + i)


def pool32(img_u8: np.ndarray) -> np.ndarray:
    """uint8 [..., 64, 64, 3] -> float [..., 3, 32, 32] in [0, 1], as WM2's colour target (2 x 2 average)."""
    x = img_u8.astype(np.float32) / 255.0
    x = x.reshape(*x.shape[:-3], 32, 2, 32, 2, 3).mean((-4, -2))
    return np.moveaxis(x, -1, -3)


# --------------------------------------------------------------------------- model
def load_wm(run_dir: str, dev):
    import torch
    from developmental_ai.world_model.wm2 import WM2WorldModel
    wm = WM2WorldModel(obs_dim=3 * R.SIZE * R.SIZE, action_dim=2, image_size=R.SIZE, proprio_dim=RP.P_DIM).to(dev)
    wm.load_state_dict(torch.load(os.path.join(run_dir, "wm.pt"), map_location=dev))
    wm.eval()
    return wm


def derangement(n: int, rng) -> np.ndarray:
    while True:
        p = rng.permutation(n)
        if n < 2 or not np.any(p == np.arange(n)):
            return p


def _moving(truth, last):
    return np.broadcast_to(np.abs(truth - last).sum(-3, keepdims=True) > MOVE_EPS, truth.shape)


def model_check(wm, dev, F, A, P, contexts=CONTEXTS, horizon=HORIZON, seed=0) -> dict:
    """Open-loop imagination error on held-out babbling (F, A, P as reach_plan.babble returns). Per context c and per
    imagined step k = 1..horizon: MSE of the decoded frame to the true frame t = c - 1 + k, all pixels and moving
    pixels, for true actions, shuffled actions and copy-last. Alignment as reach_plan.train_wm: A[:, t] is taken after
    frame t, so imagining frame c - 1 + k uses A[:, c - 2 + k]."""
    import torch
    E = F.shape[0]
    if E < 2:                       # one episode cannot be shuffled: true == shuffled, ratio 1 (ASS-013 section 51)
        raise ValueError(f"the action-shuffle check needs at least 2 episodes, got {E}")
    perm = derangement(E, np.random.default_rng(seed))
    T32 = pool32(F)                                              # [E, T+1, 3, 32, 32]
    out = {}
    for c in contexts:
        if c - 1 + horizon > R.T:
            raise ValueError(f"context {c} + horizon {horizon} runs past the episode ({R.T})")
        with torch.no_grad():
            st = wm.rssm.initial_state(E, dev)
            prev = torch.zeros(E, 2, device=dev)
            for t in range(c):
                e = wm.embed(RP.to_rows(F[:, t]).to(dev), torch.as_tensor(P[:, t], device=dev))
                st, _ = wm.rssm.observe_step(st, prev, e)
                prev = torch.as_tensor(A[:, t], device=dev)
            last = T32[:, c - 1]
            rows = []
            for name, acts in (("true", A), ("shuffled", A[perm])):
                s = {k: v.clone() for k, v in st.items()}
                errs_all, errs_mov = [], []
                for k in range(1, horizon + 1):
                    s = wm.rssm.imagine_step(s, torch.as_tensor(acts[:, c - 2 + k], device=dev))
                    img = wm.rssm.decode(wm.rssm.slots_of(s)).cpu().numpy()
                    truth = T32[:, c - 1 + k]
                    mov = _moving(truth, last)
                    errs_all.append(float(((img - truth) ** 2).mean()))
                    errs_mov.append(float(((img - truth) ** 2)[mov].mean()) if mov.any() else float("nan"))
                rows.append((name, errs_all, errs_mov))
        ca, cm = [], []
        for k in range(1, horizon + 1):
            truth = T32[:, c - 1 + k]
            mov = _moving(truth, last)
            ca.append(float(((last - truth) ** 2).mean()))
            cm.append(float(((last - truth) ** 2)[mov].mean()) if mov.any() else float("nan"))
        rows.append(("copy_last", ca, cm))
        out[str(c)] = {n: {"all": a, "moving": m} for n, a, m in rows}

    def at_h(name):                       # the rule reads step-HORIZON moving-pixel error, averaged over contexts
        return float(np.nanmean([out[str(c)][name]["moving"][-1] for c in contexts]))
    summ = {"true_h": at_h("true"), "shuffled_h": at_h("shuffled"), "copy_last_h": at_h("copy_last")}
    summ["action_ratio"] = summ["true_h"] / summ["shuffled_h"] if summ["shuffled_h"] > 0 else float("nan")
    summ["vs_copy_ratio"] = summ["true_h"] / summ["copy_last_h"] if summ["copy_last_h"] > 0 else float("nan")
    return {"per_context": out, "summary": summ}


# --------------------------------------------------------------------------- cost
def set_pose(env, q):
    import mujoco
    env.data.qpos[:2] = q
    env.data.qvel[:] = 0
    mujoco.mj_forward(env.model, env.data)


def spearman(x, y) -> float:
    rx, ry = np.argsort(np.argsort(x)).astype(float), np.argsort(np.argsort(y)).astype(float)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else float("nan")


def cost_check(episodes: int, poses: int, seed: int = EVAL_SEED, goal_shuffle: bool = False) -> dict:
    """goal_shuffle (the FALSIFIER): score every pose against ANOTHER target's goal frame; rho must then fall."""
    rng = np.random.default_rng(12345)
    env = R.ReachWorld(seed=0)
    goals, targets = [], []
    for i in range(episodes):
        env.reset(seed=10 ** 6 + seed * 1000 + i)
        goals.append(pool32(RP.goal_frame(env)))
        targets.append(env.target())
    order = np.roll(np.arange(episodes), 1) if goal_shuffle else np.arange(episodes)
    rhos, best_d, goal_cost = [], [], []
    for i in range(episodes):
        env.reset(seed=10 ** 6 + seed * 1000 + i)
        g = goals[order[i]]
        qs = np.stack([rng.uniform(*R.J1, poses), rng.uniform(*R.J2, poses)], 1)
        cost, dist = np.zeros(poses), np.zeros(poses)
        for j, q in enumerate(qs):
            set_pose(env, q)
            cost[j] = ((pool32(env._obs()) - g) ** 2).mean()
            dist[j] = env.distance()
        rhos.append(spearman(cost, dist))
        best_d.append(float(dist[np.argmin(cost)]))
        set_pose(env, R.ik(targets[i]))
        goal_cost.append(float(((pool32(env._obs()) - goals[i]) ** 2).mean()))
    env.close()
    return {"episodes": episodes, "poses": poses, "goal_shuffle": goal_shuffle,
            "rho_median": float(np.median(rhos)), "rho_all": rhos,
            "cheapest_pose_dist_mean": float(np.mean(best_d)),
            "cheapest_within_010": float(np.mean(np.array(best_d) <= 0.10)),
            "goal_pose_cost_max": float(np.max(goal_cost))}


# --------------------------------------------------------------------------- a distance in WM2's own terms
def slot_states(wm, frames, dev, settle: int = 3, chunk: int = 256):
    """WM2's slots after looking at each still picture for `settle` steps from a fresh start, no action, no body sense
    (a goal picture has none). uint8 [N, 64, 64, 3] -> [N, K, D]."""
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(frames), chunk):
            x = RP.to_rows(frames[i:i + chunk]).to(dev)
            e = wm.embed(x, torch.zeros(len(x), RP.P_DIM, device=dev))
            st, a = wm.rssm.initial_state(len(x), dev), torch.zeros(len(x), 2, device=dev)
            for _ in range(settle):
                st, _ = wm.rssm.observe_step(st, a, e)
            out.append(wm.rssm.slots_of(st).cpu())
    return torch.cat(out)


def slot_distance(a, b) -> np.ndarray:
    """Mean squared distance between slot sets [N, K, D] and [K, D] under the BEST pairing: slots carry no fixed order."""
    import itertools
    import torch
    c = ((a[:, :, None] - b[None, None]) ** 2).mean(-1)                              # [N, K, K]
    k = c.shape[1]
    perms = torch.tensor(list(itertools.permutations(range(k))))                      # 120 for 5 slots
    return c[:, torch.arange(k)[None], perms].mean(-1).min(1).values.numpy()


def latent_check(runs, dev, episodes: int, poses: int, seed: int = EVAL_SEED) -> dict:
    """cost_check with WM2's slots in place of the picture; same targets and poses (GOV-038 3.1.5)."""
    rng, env = np.random.default_rng(12345), R.ReachWorld(seed=0)
    goals, frames, dist = [], [], np.zeros((episodes, poses))
    for i in range(episodes):
        env.reset(seed=10 ** 6 + seed * 1000 + i)
        goals.append(RP.goal_frame(env))
        qs = np.stack([rng.uniform(*R.J1, poses), rng.uniform(*R.J2, poses)], 1)
        for j, q in enumerate(qs):
            set_pose(env, q)
            frames.append(env._obs())
            dist[i, j] = env.distance()
    env.close()
    goals, frames = np.stack(goals), np.stack(frames)
    g32, f32 = pool32(goals), pool32(frames).reshape(episodes, poses, 3, 32, 32)

    def table(score):
        out = {}
        for name, order in (("goal", np.arange(episodes)), ("other_goal", np.roll(np.arange(episodes), 1))):
            c = np.stack([score(i, order[i]) for i in range(episodes)])
            far = [spearman(c[i][dist[i] > 0.15], dist[i][dist[i] > 0.15]) for i in range(episodes)]
            best = dist[np.arange(episodes), c.argmin(1)]
            out[name] = {"rho": float(np.median([spearman(c[i], dist[i]) for i in range(episodes)])),
                         "rho_far": float(np.median(far)), "cheapest_dist": float(best.mean()),
                         "cheapest_within_010": float((best <= 0.10).mean())}
        return out

    res = {"picture": table(lambda i, g: ((f32[i] - g32[g]) ** 2).mean((1, 2, 3)))}
    for run in runs:
        wm = load_wm(run, dev)
        z = slot_states(wm, frames, dev).view(episodes, poses, wm.rssm.K, wm.rssm.D)
        zg = slot_states(wm, goals, dev)
        res[os.path.basename(os.path.normpath(run))] = table(lambda i, g: slot_distance(z[i], zg[g]))
    return res


# --------------------------------------------------------------------------- oracle
def oracle_plan(env, scratch, goal32, horizon, candidates, elite, iters, rng, mean0, init_std=0.6, score="picture", plan="free"):
    """reach_plan.cem_plan with the TRUE simulator as the model (same sampling, clipping, cost, elite refit). `score`
    "distance" replaces the picture cost by the true hand-to-target distance: a DIAGNOSTIC only (GOV-038 3.1.3), to tell a
    short cost from a short search; it reads the simulator, so nothing in SkyBot may ever use it."""
    import mujoco
    m = env.model
    k = RP.plan_steps(plan, horizon)
    mu = np.zeros((k, 2)) if mean0 is None else mean0.copy()
    sd = np.full((k, 2), init_std)
    for _ in range(iters):
        seqs = np.clip(mu[None] + sd[None] * rng.standard_normal((candidates, k, 2)), -1, 1)
        cost = np.zeros(candidates)
        for n in range(candidates):
            mujoco.mj_copyData(scratch.data, m, env.data)
            for t in range(horizon):
                scratch.data.ctrl[:2] = R.to_ctrl(seqs[n, min(t, k - 1)])
                for _ in range(R.FRAME_SKIP):
                    mujoco.mj_step(m, scratch.data)
                if t >= horizon // 2:
                    cost[n] += (scratch.distance() if score == "distance"
                                else ((pool32(scratch._obs()) - goal32) ** 2).mean())
        best = np.argsort(cost)[:elite]
        mu, sd = seqs[best].mean(0), seqs[best].std(0) + 0.05
    return mu[0], np.concatenate([mu[1:], mu[-1:]], 0)


def oracle_check(episodes: int, candidates: int, horizon: int = HORIZON, elite: int = 32, iters: int = 3,
                 seed: int = EVAL_SEED, steps: int = R.T, score: str = "picture", first: int | None = None, plan: str = "free") -> dict:
    """`first` runs targets first..first+episodes-1, each with its own search noise, so parts can run side by side; None is
    the original single stream (job 959)."""
    rng = np.random.default_rng(seed)
    env, scratch = R.ReachWorld(seed=0), R.ReachWorld(seed=0)
    res, start = [], []
    for i in range(first or 0, (first or 0) + episodes):
        if first is not None:
            rng = np.random.default_rng([seed, i])
        env.reset(seed=10 ** 6 + seed * 1000 + i)
        start.append(env.distance())
        g32 = pool32(RP.goal_frame(env))
        mean0, info = None, {"dist": env.distance(), "reached": False}
        for _ in range(steps):
            act, mean0 = oracle_plan(env, scratch, g32, horizon, candidates, min(elite, candidates), iters, rng, mean0, score=score, plan=plan)
            _, _, _, _, info = env.step(act)
        res.append((info["dist"], info["reached"]))
    env.close()
    scratch.close()
    d = np.array([r[0] for r in res])
    return {"plan": plan, "score": score, "first": first, "episodes": episodes, "candidates": candidates, "horizon": horizon, "steps": steps,
            "final_dist_mean": float(d.mean()), "final_dist_median": float(np.median(d)),
            "reached_share": float(np.mean([r[1] for r in res])), "start_dist_mean": float(np.mean(start)),
            "final_dist_all": d.tolist()}


# --------------------------------------------------------------------------- command line
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pm = sub.add_parser("model")
    pm.add_argument("runs", nargs="+")
    pm.add_argument("--episodes", type=int, default=32)
    pm.add_argument("--out", required=True)
    pm.add_argument("--cpu", action="store_true")
    pc = sub.add_parser("cost")
    pc.add_argument("--episodes", type=int, default=40)
    pc.add_argument("--poses", type=int, default=200)
    pc.add_argument("--out", required=True)
    pl = sub.add_parser("latent", help="does the distance between WM2's slots point at the target? (GOV-038 3.1.5)")
    pl.add_argument("runs", nargs="+")
    pl.add_argument("--episodes", type=int, default=40)
    pl.add_argument("--poses", type=int, default=200)
    pl.add_argument("--out", required=True)
    po = sub.add_parser("oracle")
    po.add_argument("--episodes", type=int, default=10)
    po.add_argument("--candidates", type=int, default=256)
    po.add_argument("--elite", type=int, default=32, help="keep it well under --candidates, or the search barely selects")
    po.add_argument("--steps", type=int, default=R.T)
    po.add_argument("--first", type=int)
    po.add_argument("--plan", choices=("free", "held"), default="free")
    pr = sub.add_parser("replan", help="P-A's evaluation of a SAVED model, on fresh targets, with either plan")
    pr.add_argument("run")
    pr.add_argument("--episodes", type=int, default=40)
    pr.add_argument("--target-seed", type=int, required=True)
    pr.add_argument("--plan", choices=("free", "held"), required=True)
    pr.add_argument("--gpu-share", type=float, default=0.15, help="hard cap, so a full card fails THIS job and no other")
    pr.add_argument("--out", required=True)
    po.add_argument("--score", choices=("picture", "distance"), default="picture")
    po.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    if a.cmd == "model":
        import torch
        dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
        F, A, P = RP.babble(a.episodes * R.T, FRESH_SEED0)
        res = {}
        for run in a.runs:
            name = os.path.basename(os.path.normpath(run))
            res[name] = model_check(load_wm(run, dev), dev, F, A, P)
            print(json.dumps({name: res[name]["summary"]}), flush=True)
        out = {"check": "model", "fresh_seed": FRESH_SEED0, "episodes": int(F.shape[0]), "runs": res}
    elif a.cmd == "replan":
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if dev == "cuda":
            torch.cuda.set_per_process_memory_fraction(a.gpu_share)
        out = {"check": "replan", "run": os.path.basename(os.path.normpath(a.run)), "plan": a.plan,
               "target_seed": a.target_seed, **RP.evaluate(load_wm(a.run, dev), dev, a.episodes, a.target_seed, {"plan": a.plan})}
    elif a.cmd == "latent":
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        out = {"check": "latent", "scores": latent_check(a.runs, dev, a.episodes, a.poses)}
        for k, v in out["scores"].items():
            print(k, json.dumps({n: {q: round(x, 3) for q, x in t.items()} for n, t in v.items()}), flush=True)
    elif a.cmd == "cost":
        out = {"check": "cost", "real": cost_check(a.episodes, a.poses),
               "falsifier_goal_shuffle": cost_check(a.episodes, a.poses, goal_shuffle=True)}
        print(json.dumps({k: out[k]["rho_median"] for k in ("real", "falsifier_goal_shuffle")}), flush=True)
    else:
        out = {"check": "oracle", **oracle_check(a.episodes, a.candidates, elite=a.elite, steps=a.steps, score=a.score, first=a.first, plan=a.plan)}
    out["seconds"] = round(time.time() - t0)
    out["host"] = os.uname().nodename
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("runs", "real", "falsifier_goal_shuffle", "scores")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
