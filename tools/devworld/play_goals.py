"""P-E, SkyBot chooses its own goals (GOV-038 3.5; owner 2026-12-22: "Start with SkyBot choosing its own goals").

In the play world (play_world.py: one lamp that obeys the hand, one that flickers at random) SkyBot
  1. is born     moves at random for a short while; WM2 and the see-and-feel reader learn from it;
  2. chooses     a posture it has FELT before, as its goal;
  3. acts        plans there inside WM2 (one held action, scored by imagined feeling: body_match.py), twice an episode;
  4. learns      WM2 trains on everything lived so far; then back to 2.
No goal picture, target, distance or reward is ever given. The arms differ ONLY in step 2 and start from the same newborn:
  curiosity   postures around which WM2 has lately got BETTER (curiosity/wm_progress.py, the approved drive)
  random      any posture it has felt (the control)
  flipped     as curiosity, with the SIGN of the pay turned round: where WM2 has lately got worse. The control for the way of
              choosing itself: the doubt rule avoids flicker, so on its own it already favours the lawful lamp
  surprise    postures around which WM2 is most WRONG (the noisy-TV trap; a control, never a drive)
The pay of single moments is averaged over the NEIGHBOURING postures, and a place counts only when that average is larger
than luck explains (DOUBT standard errors): picking the best moments, or the best averages, picks lucky flickers. One goal
in five is random whatever the arm, so no place is ever closed off for good.

    python tools/devworld/play_goals.py --seed 1 --out OUT_DIR [--arms curiosity,random,flipped,surprise]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import body_match as B  # noqa: E402
import play_world as W  # noqa: E402
import reach_plan as RP  # noqa: E402
import reach_world as R  # noqa: E402

ARMS = ("curiosity", "random", "flipped", "surprise")
EXPLORE, NEAR, BEST = 0.2, 100, 0.2     # share of random goals; neighbours averaged; share of candidates counted as best
DOUBT = 2.0
WARM = 8                                # first moments of an episode are not scored (WM2 is still settling)
TEST_SEED0 = 940_000


# ---------------------------------------------------------------------------------------------- choosing
def smooth(at: np.ndarray, feel: np.ndarray, value: np.ndarray, near: int = NEAR, doubt: float = 0.0, tries=None) -> np.ndarray:
    """The mean `value` of the `near` lived moments whose posture is closest to each posture in `at`, less `doubt` standard
    errors of that mean. Moments of one try (one goal pursued: `tries`, an id a moment) rise and fall together, so the error is
    counted over TRIES, not moments; a place known from fewer than 3 tries is worth -inf when doubt is on."""
    d = ((at[:, None] - feel[None]) ** 2).sum(-1)
    near = min(near, len(feel))
    ix = np.argpartition(d, near - 1, axis=1)[:, :near]
    mean = value[ix].mean(1)
    if doubt <= 0:
        return mean
    out = np.full(len(at), -np.inf)
    for i, row in enumerate(ix):
        _, g = np.unique(tries[row], return_inverse=True)
        n = g.max() + 1
        if n >= 3:
            off = np.bincount(g, value[row] - mean[i])
            out[i] = mean[i] - doubt * np.sqrt((off ** 2).sum() * n / (n - 1)) / near
    return out


def choose(arm: str, born: np.ndarray, feel: np.ndarray, pay: np.ndarray, err: np.ndarray, tries: np.ndarray, n: int,
           rng) -> np.ndarray:
    """`n` goal feelings [n, 4] out of the postures felt while newborn (`born`: the same menu for every arm)."""
    goals = born[rng.integers(len(born), size=n)].copy()
    if arm == "random" or len(feel) == 0:
        return goals
    menu = born[rng.integers(len(born), size=256)]
    sign = {"curiosity": 1.0, "flipped": -1.0}.get(arm)
    v = smooth(menu, feel, err) if sign is None else smooth(menu, feel, sign * pay, doubt=DOUBT, tries=tries)
    best = np.argsort(-v)[:int(BEST * len(menu))]
    best = best[v[best] > 0]                                  # nothing is paying: keep the random goals
    use = rng.random(n) >= EXPLORE
    if len(best) and use.any():
        goals[use] = menu[best[rng.integers(len(best), size=int(use.sum()))]]
    return goals


# ---------------------------------------------------------------------------------------------- acting
def plan(wm, head, state, goal, mu, rng, dev, candidates=128, elite=16, iters=3, horizon=8, init_std=0.6):
    """One held action per row [N, 2]: the cross-entropy method on imagined feeling (body_match.evaluate's, for N rows)."""
    import torch
    n, sd = len(goal), np.full((len(goal), 2), init_std)
    st0 = {k: v.repeat_interleave(candidates, 0) for k, v in state.items()}
    g = goal.repeat_interleave(candidates, 0)
    with torch.no_grad():
        for _ in range(iters):
            a = np.clip(mu[:, None] + sd[:, None] * rng.standard_normal((1, candidates, 2)), -1, 1)
            act = torch.as_tensor(a.reshape(-1, 2), dtype=torch.float32, device=dev)
            st, cost = st0, torch.zeros(n * candidates, device=dev)
            for t in range(horizon):
                st = wm.rssm.imagine_step(st, act)
                if t >= horizon // 2:
                    cost = cost + ((head(wm.rssm.slots_of(st)) - g) ** 2).mean(-1)
            best = torch.argsort(cost.view(n, candidates), 1)[:, :elite].cpu().numpy()
            top = np.take_along_axis(a, best[..., None], 1)
            mu, sd = top.mean(1), top.std(1) + 0.05
    return mu


def live(wm, head, envs, seeds, goals, rng, dev, drive=None, candidates=128):
    """One episode in each env, pursuing goals[:, 0] then goals[:, 1] (feelings, [N, G, 4]). Returns frames, actions and
    body sense as reach_plan.babble does, plus each moment's WM2 error, drive pay and zone (evaluator truth), and `info`."""
    import torch
    n, G = len(envs), goals.shape[1]
    F, A = np.zeros((n, R.T + 1, R.SIZE, R.SIZE, 3), np.uint8), np.zeros((n, R.T, 2), np.float32)
    P = np.zeros((n, R.T + 1, RP.P_DIM), np.float32)
    err, pay, zone = np.zeros((n, R.T + 1)), np.zeros((n, R.T + 1)), np.full((n, R.T + 1), "between", object)
    for i, e in enumerate(envs):
        F[i, 0], _ = e.reset(seed=int(seeds[i]))
        P[i, 0], zone[i, 0] = RP.body_sense(e), e.zone()
    if drive is not None:
        drive.reset()
    st, prev, mu, info = wm.rssm.initial_state(n, dev), torch.zeros(n, 2, device=dev), np.zeros((n, 2)), None
    g = torch.as_tensor(goals, dtype=torch.float32, device=dev)
    for t in range(R.T + 1):
        rows = RP.to_rows(F[:, t]).to(dev)
        with torch.no_grad():
            st, o = wm.rssm.observe_step(st, prev, wm.embed(rows, torch.as_tensor(P[:, t], device=dev)))
        err[:, t] = o["surprise"].cpu().numpy()
        if drive is not None:
            pay[:, t] = drive.pay(wm, o["surprise"], prev, rows).cpu().numpy()
        if t == R.T:
            break
        k = min(t * G // R.T, G - 1)
        if t and k != min((t - 1) * G // R.T, G - 1):
            mu = np.zeros((n, 2))                             # a new goal: plan afresh
        mu = plan(wm, head, st, g[:, k], mu, rng, dev, candidates, max(1, candidates // 8))
        A[:, t] = np.clip(mu, -1, 1)
        for i, e in enumerate(envs):
            F[i, t + 1], _, _, _, inf = e.step(A[i, t])
            P[i, t + 1], zone[i, t + 1] = RP.body_sense(e), inf["zone"]
        prev = torch.as_tensor(A[:, t], device=dev)
    return {"F": F, "A": A, "P": P, "err": err, "pay": pay, "zone": zone}


# ---------------------------------------------------------------------------------------------- learning
def babble(n_ep: int, seed: int, side: int, **toys):
    """reach_plan.babble in the play world, with each moment's zone."""
    rng, env = np.random.default_rng(seed), W.PlayWorld(seed=seed, lawful_side=side, **toys)
    F, A = np.zeros((n_ep, R.T + 1, R.SIZE, R.SIZE, 3), np.uint8), np.zeros((n_ep, R.T, 2), np.float32)
    P, Z = np.zeros((n_ep, R.T + 1, RP.P_DIM), np.float32), np.full((n_ep, R.T + 1), "between", object)
    for e in range(n_ep):
        F[e, 0], _ = env.reset(seed=int(rng.integers(1 << 30)))
        P[e, 0], Z[e, 0], left = RP.body_sense(env), env.zone(), 0
        for t in range(R.T):
            if left <= 0:
                a, left = rng.uniform(-1, 1, 2), int(rng.integers(RP.HOLD[0], RP.HOLD[1] + 1))
            left -= 1
            A[e, t] = a
            F[e, t + 1], _, _, _, inf = env.step(a)
            P[e, t + 1], Z[e, t + 1] = RP.body_sense(env), inf["zone"]
    env.close()
    return {"F": F, "A": A, "P": P, "zone": Z}


def train(wm, mem, steps: int, seed, dev, batch: int = 16):
    import torch
    rng = np.random.default_rng(seed)
    np.random.seed(int(rng.integers(2 ** 32)))                # WM2 draws its open-loop starts from NumPy's global generator
    tot = []
    for _ in range(steps):
        ep, t0 = rng.integers(0, len(mem["F"]), batch), rng.integers(0, R.T + 2 - RP.SEQ, batch)
        ix = t0[:, None] + np.arange(RP.SEQ)[None]
        m = wm.train_step(RP.to_rows(mem["F"][ep[:, None], ix]).to(dev),
                          torch.as_tensor(mem["A"][ep[:, None], np.minimum(ix, R.T - 1)]).to(dev),
                          torch.zeros(batch, RP.SEQ, device=dev), torch.ones(batch, RP.SEQ, device=dev),
                          proprio=torch.as_tensor(mem["P"][ep[:, None], ix]).to(dev))
        tot.append(m["total"] - wm.inverse_weight * m["inverse"])   # comparable between models with and without the lesson
    wm.eval()
    return float(np.mean(tot[-100:])) if tot else float("nan")


def read_body(wm, mem, seed, dev, steps: int, look: bool = False):
    """The see-and-feel readers (body_match.py), learned from what it has lived: its own feeling against its own sight."""
    import torch
    torch.manual_seed(seed)
    y = torch.as_tensor(mem["P"][..., :B.FEEL])
    X = B.slots_of_babble(wm, mem["F"], mem["A"], dev)[:, 3:].flatten(0, 1).cpu()
    head = B.fit(B.make_head(wm.rssm.D), X, y[:, 3:].flatten(0, 1), dev, steps)
    if not look:
        return head, None
    F = mem["F"]
    L = B.looks(wm, F.reshape(-1, *F.shape[2:]), dev)
    return head, B.fit(B.make_look(L), L, y.flatten(0, 1), dev, steps)


# ---------------------------------------------------------------------------------------------- measuring (evaluator only)
def lamp_mask(side: int):
    """The pixels of both lamps in WM2's 32 x 32 target: {zone: bool [32, 32]}."""
    import mujoco
    env, out = W.PlayWorld(seed=0, lawful_side=side), {}
    env.reset(seed=0)
    env.data.qpos[:2] = [np.pi / 2 * 1.2, 0.0]                # the arm out of the way
    mujoco.mj_forward(env.model, env.data)
    for zone, s in (("lawful", side), ("noisy", -side)):
        im = []
        for v in (0.0, 1.0):
            env.model.geom_rgba[env.lamp[s], :3] = v
            env.renderer.update_scene(env.data, camera="eye")
            im.append(env.renderer.render().astype(float))
        out[zone] = np.abs(im[1] - im[0]).mean(-1).reshape(32, 2, 32, 2).mean((1, 3)) > 60
    env.close()
    return out


def knows_lamps(wm, test, mask, dev, ahead: int = 4) -> dict:
    """How much of each lamp's colour WM2 foresees `ahead` steps on, on babbling it never lived: 1 = all of it, 0 = no
    better than always saying that lamp's average colour."""
    import torch
    F, A, out = test["F"], torch.as_tensor(test["A"], device=dev), {}
    with torch.no_grad():
        sl = B.slots_of_babble(wm, F, test["A"], dev)
        pred, true, zone = [], [], []
        for t in range(WARM, R.T - ahead, 3):
            s = sl[:, t]
            for j in range(ahead):
                s = wm.rssm.step(s, A[:, t + j])
            pred.append(wm.rssm.decode(s).cpu().numpy())
            true.append(wm._frames(RP.to_rows(F[:, t + ahead]))[1].numpy())
            zone.append(test["zone"][:, t + ahead])
    pred, true, zone = np.concatenate(pred), np.concatenate(true), np.concatenate(zone)
    for z in ("lawful", "noisy"):
        p, y = (x[zone == z][:, :, mask[z]] for x in (pred, true))
        out[z] = float(1 - ((p - y) ** 2).mean() / ((y - y.mean(0)) ** 2).mean())
    return out


def reach_test(wm, head, look, dev, side: int, episodes: int, target_seed: int, at_once: int = 10, candidates: int = 128) -> dict:
    """What practice on its own goals has taught, on fresh targets, the goal given two ways: as the FEELING of the arm with its hand
    on the target (can it get there?) and as a PICTURE of it (P-A2's test: can it also read a posture off one still picture?)."""
    import torch
    out, start = {}, []
    for how in ("felt", "picture"):
        final, misread = [], []
        for i0 in range(0, episodes, at_once):
            envs = [W.PlayWorld(seed=0, lawful_side=side) for _ in range(min(at_once, episodes - i0))]
            seeds, pics, q = [10 ** 6 + target_seed * 1000 + i0 + i for i in range(len(envs))], [], []
            for e, s in zip(envs, seeds):
                e.reset(seed=s)
                pics.append(RP.goal_frame(e))
                q.append(R.ik(e.target()))
                if how == "felt":
                    start.append(e.distance())
            true = np.concatenate([np.cos(q), np.sin(q)], 1).astype(np.float32)
            if how == "picture":
                with torch.no_grad():
                    g = look(B.looks(wm, np.stack(pics), dev).to(dev).float()).cpu().numpy()
                misread.append(B.angle_error(g, true))
            live(wm, head, envs, seeds, (true if how == "felt" else g)[:, None], np.random.default_rng([target_seed, i0]), dev,
                 candidates=candidates)
            final += [e.distance() for e in envs]
            [e.close() for e in envs]
        d = np.array(final)
        out[how] = {"final": float(d.mean()), "within_010": float((d <= .1).mean()), "reached": float((d <= R.REACHED).mean())}
        if misread:
            out[how]["misread_rad"] = np.round(np.median(np.concatenate(misread), 0), 3).tolist()
    return {"start": float(np.mean(start)), **out}


def shares(zones) -> dict:
    z = np.asarray(zones).ravel()
    return {k: round(float((z == k).mean()), 4) for k in W.ZONES}


def zone_of_feel(feel: np.ndarray, side: int) -> list:
    """Evaluator: the zone a posture's hand is in."""
    q1, q2 = np.arctan2(feel[:, 2], feel[:, 0]), np.arctan2(feel[:, 3], feel[:, 1])
    x = -R.L1 * np.sin(q1) - R.L2 * np.sin(q1 + q2)
    return ["between" if abs(v) <= W.EDGE else ("lawful" if np.sign(v) == side else "noisy") for v in x]


# ---------------------------------------------------------------------------------------------- the life of one arm
def practise(arm: str, wm, mem, a, side: int, dev, log):
    from developmental_ai.curiosity.wm_progress import WMProgress
    rng = np.random.default_rng([a.seed, ARMS.index(arm) + 1])
    drive, born = WMProgress(lag=max(1, a.updates // 2), warmup=WARM), mem["P"][:, WARM:, :B.FEEL].reshape(-1, B.FEEL)
    # one snapshot a round (half the lag, so a skipped optimizer step cannot silence a round)
    mem, lived, rounds, per = dict(mem), [], [], a.episodes // a.streams
    envs = [W.PlayWorld(seed=0, lawful_side=side) for _ in range(a.streams)]
    for r in range(a.rounds):
        head, _ = read_body(wm, mem, a.seed * 100 + r, dev, a.reader_steps)
        drive.sync(wm.rssm, wm.updates)
        new, picked = [], []
        for _ in range(per):
            recent = lived[per:][-2 * per:]                   # about the last two rounds; round 0 has no older copy to pay it
            cat = lambda k: (np.concatenate([x[k][:, WARM:].reshape(-1, *x[k].shape[2:]) for x in recent]) if recent
                             else np.zeros((0, 4)))
            goals = choose(arm, born, cat("P")[:, :B.FEEL], cat("pay"), cat("err"), cat("try"), a.streams * 2, rng)
            ep = live(wm, head, envs, rng.integers(1 << 30, size=a.streams), goals.reshape(a.streams, 2, B.FEEL), rng, dev, drive,
                      a.candidates)
            half = (np.arange(R.T + 1) >= R.T // 2).astype(int)  # two goals an episode: two tries
            ep["try"] = 2 * (len(lived) * a.streams + np.arange(a.streams))[:, None] + half[None]
            lived.append(ep)
            new.append(ep)
            picked.append(goals)
        picked = np.concatenate(picked)
        z, pay, err = (np.concatenate([x[k][:, WARM:] for x in new]).ravel() for k in ("zone", "pay", "err"))
        end = np.concatenate([x["P"][:, (R.T // 2, R.T), :B.FEEL].reshape(-1, B.FEEL) for x in new])
        by = lambda v: {k: round(float(v[z == k].mean()), 6) if (z == k).any() else None for k in W.ZONES}
        for k in ("F", "A", "P", "zone"):
            mem[k] = np.concatenate([mem[k]] + [x[k] for x in new])
        loss = train(wm, mem, a.updates, [a.seed, r, 7], dev)
        rounds.append({"round": r, "goals": shares(zone_of_feel(picked, side)), "time": shares(z), "pay": by(pay),
                       "err": by(err), "goal_missed_rad": round(float(np.median(B.angle_error(end, picked))), 3), "loss": round(loss, 4)})
        log(json.dumps({"arm": arm, **rounds[-1]}))
    [e.close() for e in envs]
    return wm, mem, rounds, drive.lines()


def main() -> int:
    import torch
    from developmental_ai.world_model.wm2 import WM2WorldModel
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--birth-episodes", type=int, default=40)
    ap.add_argument("--birth-updates", type=int, default=1500)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=20, help="episodes (of 50 decisions) lived between two rounds of learning")
    ap.add_argument("--updates", type=int, default=400, help="WM2 updates a round; also the age of the drive's older copy")
    ap.add_argument("--streams", type=int, default=10)
    ap.add_argument("--candidates", type=int, default=128)
    ap.add_argument("--reader-steps", type=int, default=1000)
    ap.add_argument("--eval", type=int, default=40)
    ap.add_argument("--test-episodes", type=int, default=40)
    ap.add_argument("--gpu-share", type=float, default=0.3)
    a = ap.parse_args()
    arms = [x for x in a.arms.split(",") if x]
    if not set(arms) <= set(ARMS) or a.episodes % a.streams:
        raise SystemExit(f"arms are {ARMS}; episodes must be a multiple of streams")
    os.makedirs(a.out, exist_ok=False)
    dev, t0, side = "cuda" if torch.cuda.is_available() else "cpu", time.time(), 1 if a.seed % 2 else -1
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.gpu_share)
    log = lambda s: print(s, round(time.time() - t0), "s", flush=True)
    torch.manual_seed(a.seed)
    mem = babble(a.birth_episodes, 930_000 + a.seed, side)
    test, mask = babble(a.test_episodes, TEST_SEED0 + a.seed, side), lamp_mask(side)
    wm = WM2WorldModel(obs_dim=3 * R.SIZE * R.SIZE, action_dim=2, image_size=R.SIZE, proprio_dim=RP.P_DIM).to(dev)
    train(wm, mem, a.birth_updates, [a.seed, 999], dev)
    log("born")

    def measure(wm, mem):
        head, look = read_body(wm, mem, a.seed, dev, 3 * a.reader_steps, look=True)
        return {"lamps": knows_lamps(wm, test, mask, dev),
                "reach": reach_test(wm, head, look, dev, side, a.eval, 200 + a.seed, candidates=a.candidates)}

    out = {"experiment": "P-E own goals (GOV-038 3.5)", "args": vars(a), "lawful_side": side, "host": os.uname().nodename,
           "newborn": measure(wm, mem), "arms": {}}
    log(json.dumps({"newborn": out["newborn"]}))
    for arm in arms:
        w, m, rounds, lines = practise(arm, copy.deepcopy(wm), mem, a, side, dev, log)
        out["arms"][arm] = {**measure(w, m), "decisions": int(m["A"].shape[0] * R.T), "goals": {
            k: round(float(np.mean([x["goals"][k] for x in rounds[2:]])), 4) for k in W.ZONES}, "rounds": rounds, "drive": lines}
        log(json.dumps({"arm": arm, **{k: out["arms"][arm][k] for k in ("lamps", "reach", "goals")}}))
        torch.save(w.state_dict(), os.path.join(a.out, f"wm_{arm}.pt"))
        with open(os.path.join(a.out, "summary.json"), "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
