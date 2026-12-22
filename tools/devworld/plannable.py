"""P-G, is WM2 plannable? (GOV-038 3.6; arXiv 2610.03137, "Keeping JEPA World Models Plannable When Little of the Frame Moves").

That paper: a world model can predict well while ignoring what the body does, when little of the picture moves; then planning
fails. Its cheap check asks how far apart the futures of 32 different actions lie, against how far a future lies from now
(about 0.05 was the least any plannable model had). Its cure is an extra lesson, reading the action back from two moments
(world_model.wm2.inverse_weight, default off).

    python tools/devworld/plannable.py probe RUN_DIR [RUN_DIR ...]                  the check on saved models, nothing trained
    python tools/devworld/plannable.py train --seed 1 --out OUT_DIR [--arms off,on,shuffled]   the cure, in the play world
All arms of `train` start from the same weights and learn from the same babbling; `shuffled` is the paper's control.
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
import body_match as B  # noqa: E402
import play_goals as G  # noqa: E402
import reach_plan as RP  # noqa: E402
import reach_plan_diag as D  # noqa: E402
import reach_world as R  # noqa: E402

ARMS = {"off": {}, "on": {"inverse_weight": 1.0}, "shuffled": {"inverse_weight": 1.0, "inverse_shuffle": True}}
LEAST = 0.05


def action_sensitivity(wm, slots, k: int = 32, seed: int = 0) -> float:
    """The paper's spread / motion: the variance of the next slots over `k` random actions, over their mean squared distance
    from the present slots; averaged over the moments [N, K, D]. 0 = imagination ignores the action."""
    import torch
    n = len(slots)
    a = torch.as_tensor(np.random.default_rng(seed).uniform(-1, 1, (n * k, 2)), dtype=torch.float32, device=slots.device)
    with torch.no_grad():
        nxt = wm.rssm.step(slots.repeat_interleave(k, 0), a).view(n, k, -1)
        spread = nxt.var(1, unbiased=False).mean(-1)
        motion = ((nxt - slots.reshape(n, 1, -1)) ** 2).mean((1, 2))
    return float((spread / (motion + 1e-12)).mean())


def seen_sensitivity(wm, slots, k: int = 32, seed: int = 0) -> float:
    """The same ratio in the imagined PICTURES. The lesson trains the slots to carry the action, so on a model that had it
    the slots' ratio is high by construction (0.87 from that term alone on random slots); a picture is not trained by it."""
    import torch
    n, a = len(slots), torch.as_tensor(np.random.default_rng(seed).uniform(-1, 1, (len(slots), k, 2)), dtype=torch.float32)
    out = []
    with torch.no_grad():
        for i in range(n):
            s = slots[i:i + 1]
            y = wm.rssm.decode(wm.rssm.step(s.expand(k, -1, -1), a[i].to(s.device)))
            m = ((y - wm.rssm.decode(s)) ** 2).mean()
            out.append(float(y.var(0, unbiased=False).mean() / (m + 1e-12)))
    return float(np.mean(out))


def moving_share(F) -> float:
    """The share of the picture's pixels that change visibly (over 5 % of full scale) from one moment to the next."""
    d = np.abs(F[:, 1:].astype(np.int16) - F[:, :-1]).max(-1)
    return float((d > 13).mean())


def eye_signal(wm, F, dev) -> float:
    """How strongly WM2's visual features answer to WHICH picture it is: their spread over pictures, over their size."""
    f = B.looks(wm, F.reshape(-1, *F.shape[2:])[::7], dev)
    return float(f.std(0).mean() / f.abs().mean())


def probe(wm, F, A, dev) -> dict:
    sl = B.slots_of_babble(wm, F, A, dev)[:, 5::5].flatten(0, 1)
    return {"sensitivity": action_sensitivity(wm, sl), "seen_sensitivity": seen_sensitivity(wm, sl[::max(1, len(sl) // 60)]),
            "eye_signal": eye_signal(wm, F, dev), "moving_share": moving_share(F)}


def main() -> int:
    import torch
    from developmental_ai.world_model.wm2 import WM2WorldModel
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("runs", nargs="+")
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--arms", default=",".join(ARMS))
    t.add_argument("--episodes", type=int, default=40, help="babbling episodes (of 50 decisions)")
    t.add_argument("--updates", type=int, default=4000)
    t.add_argument("--reader-steps", type=int, default=3000)
    t.add_argument("--eval", type=int, default=40)
    t.add_argument("--test-episodes", type=int, default=40)
    t.add_argument("--candidates", type=int, default=128)
    for q in (p, t):
        q.add_argument("--gpu-share", type=float, default=0.3)
    a = ap.parse_args()
    dev, t0 = "cuda" if torch.cuda.is_available() else "cpu", time.time()
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.gpu_share)
    if a.cmd == "probe":
        F, A, _ = RP.babble(1_000, 950_000)
        for run in a.runs:
            print(json.dumps({"run": os.path.basename(os.path.normpath(run)), **probe(D.load_wm(run, dev), F, A, dev)}), flush=True)
        return 0
    arms = [x for x in a.arms.split(",") if x]
    if not set(arms) <= set(ARMS):
        raise SystemExit(f"arms are {tuple(ARMS)}")
    os.makedirs(a.out, exist_ok=False)
    side = 1 if a.seed % 2 else -1
    mem, test, mask = G.babble(a.episodes, 960_000 + a.seed, side), G.babble(a.test_episodes, 970_000 + a.seed, side), G.lamp_mask(side)
    out = {"experiment": "P-G inverse-dynamics lesson (GOV-038 3.6)", "args": vars(a), "lawful_side": side, "arms": {}}
    for arm in arms:
        torch.manual_seed(a.seed)
        wm = WM2WorldModel(obs_dim=3 * R.SIZE * R.SIZE, action_dim=2, image_size=R.SIZE, proprio_dim=RP.P_DIM, **ARMS[arm]).to(dev)
        loss = G.train(wm, mem, a.updates, [a.seed, 999], dev)
        head, look = G.read_body(wm, mem, a.seed, dev, a.reader_steps, look=True)
        tr = B.slots_of_babble(wm, test["F"], test["A"], dev)[:, 3:].flatten(0, 1)
        with torch.no_grad():
            e = B.angle_error(head(tr).cpu().numpy(), test["P"][:, 3:, :B.FEEL].reshape(-1, B.FEEL))
        out["arms"][arm] = {**probe(wm, test["F"], test["A"], dev), "loss": loss, "inverse": wm.last_step_stats["loss_inverse"],
                            "posture_error_rad": np.round(np.median(e, 0), 4).tolist(), "lamps": G.knows_lamps(wm, test, mask, dev),
                            "reach": G.reach_test(wm, head, look, dev, side, a.eval, 300 + a.seed, candidates=a.candidates)}
        print(json.dumps({"arm": arm, **out["arms"][arm]}), round(time.time() - t0), "s", flush=True)
        with open(os.path.join(a.out, "summary.json"), "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
