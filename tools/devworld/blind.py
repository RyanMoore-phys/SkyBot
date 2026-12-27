"""Does a brain still SEE a small thing? (GOV-038 3.9.20, GOV-039 8.19). Asked from outside; nothing in the brain is changed.

  ball LIFE        a see-it-and-reach life (games/ and out/brain): the same movements beside a ball and beside a glass one. How far apart are the pictures, what the
                   eye makes of them, and what WM2 HOLDS (its slots)? A brain whose slots do not part is blind to the ball. Also: how wrong it draws the ball's place,
                   beside a drawing without any ball; and what share of the picture each slot holds.
  lamp DIR SEED    LB-4's brains of one seed: the share of the lamp's light that is in the brain's own drawing once the lamp IS lit (1 = sees it, 0 = blind).

    MUJOCO_GL=egl CUDA_VISIBLE_DEVICES= PYTHONPATH=.:tools:tools/devworld python tools/devworld/blind.py ball LIFE
"""
import json
import os
import sys

import numpy as np
import torch


@torch.no_grad()
def ball(life, moments=75, seed=900):
    import reach_seen_probe as P
    wm, _ = P.load(life, "cpu")
    pair = [P.Watch(wm, P.worlds(life, 1, seed, glass), "cpu") for glass in (False, True)]
    rng, rows, held = np.random.default_rng(0), [], []
    for t in range(moments):
        if t % 25 == 0:
            [w.reset() for w in pair]
        if t % 6 == 0:
            act = rng.uniform(-1, 1, (1, 2)).astype(np.float32)
        before = pair[0].slots.clone()
        [w.step(act) for w in pair]
        x = [torch.as_tensor(w.x) for w in pair]
        (_, seen), (_, bare) = (wm._frames(v) for v in x)
        eye = [wm.rssm.features(wm._frames(v)[0]) for v in x]
        held.append(wm.rssm.attend(eye[0], before)[1][0].numpy())
        there = ((seen - bare).abs().sum(1, keepdim=True) > 0.05).float()
        off = lambda a: float(((a - seen).abs() * there).sum() / (there.sum() * 3).clamp(min=1))
        rows.append([float((x[0] - x[1]).abs().max()), float((eye[0] - eye[1]).abs().max()), float((pair[0].slots - pair[1].slots).abs().max()),
                     float(there.sum()), off(wm.rssm.decode(pair[0].slots)), off(bare)])
    [w.close() for w in pair]
    r = dict(zip(("picture_gap", "eye_gap", "held_gap", "ball_pixels", "drawn_wrong", "drawn_wrong_without_ball"), np.round(np.mean(rows, 0), 5).tolist()))
    return {"life": life, **r, "slot_shares": np.round(np.mean(held, 0), 3).tolist()}


@torch.no_grad()
def lamp(folder, seed, files, diary="/mnt/temp_drive/skybot_diary_dev", moments=20000, cases=40):
    import look_back as K
    import open_questions as Q
    d = os.path.join(folder, f"s{seed}_d100")
    b = json.loads(open(os.path.join(d, "truth_1.json")).read().splitlines()[-1])["brain"]
    c, on = Q.pages(diary, b, 2, moments), Q.truth_of(os.path.join(d, "truth_2.jsonl"), moments)["lawful"]
    at = [t for t in on if 40 < t < moments - 100][:cases]
    ix = np.array([np.arange(t - 20, t + 4) for t in at])
    for f in files or [os.path.join(d, f"wm{n}.pt") for n in ("", "_ordinary", "_right", "_wrong", "_own")]:
        if not os.path.exists(f):
            continue
        wm = K.brain(f, "cpu", gap_token=True, record=False)[0].eval()
        u = wm._unroll(torch.as_tensor(c["observations"][ix]).float() / 255.0, torch.as_tensor(c["actions"][ix]), torch.as_tensor(c["feel"][ix]))
        light = u["tgt"][:, 20] - u["tgt"][:, 19]
        drawn = wm.rssm.decode(u["post"][:, 20]) - wm.rssm.decode(u["post"][:, 19])
        yield {"brain": f, "cases": len(at), "lamp_seen": round(float((drawn * light).sum() / (light ** 2).sum()), 4),
               "slot_shares": np.round(u["mass"].mean((0, 1)).numpy(), 3).tolist()}


def main() -> int:
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    if sys.argv[1] == "ball":
        print(json.dumps(ball(sys.argv[2])))
    else:
        for r in lamp(sys.argv[2], int(sys.argv[3]), sys.argv[4:]):
            print(json.dumps(r), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
