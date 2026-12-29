"""What tells a play brain the lamp's colour (tools/devworld/lamp_trace.py, GOV-038 3.19): each picture differs by its own thing alone, and the reading names the true source for made-up brains whose source is known."""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools"), os.path.join(ROOT, "tools", "devworld")]
import lamp_trace as T  # noqa: E402
import play_goals as G  # noqa: E402

torch.set_num_threads(2)
F, A, P, Z = T.film(6, 5, 1, toys="lamps")
mask = {z: np.kron(m, np.ones((2, 2), bool)) for z, m in G.lamp_mask(1).items()}
changed = {k: (F[k] != F["intact"]).any(-1) for k in ("dark", "no_arm", "patch")}
lit = Z == "lawful"
assert changed["dark"][lit][:, mask["lawful"]].mean() > 0.85 and not changed["dark"][~lit].any() and changed["dark"][lit].any((1, 2)).all()
assert not (changed["no_arm"] & changed["patch"]).any() and not changed["patch"][:, :, mask["lawful"] | mask["noisy"]].any()
n = [int(changed[k].sum()) for k in ("no_arm", "patch")]
assert n[0] > 1000 and abs(n[0] - n[1]) < 0.02 * n[0], n
base = G.babble(6, 5, 1, toys="lamps")
assert np.array_equal(base["F"], F["intact"]) and np.array_equal(base["A"], A) and np.array_equal(base["P"], P) and (base["zone"] == Z).all()
print("A  the intact film is play_goals.babble to the last pixel; the dark lamp, the missing arm and the patch each change their own place alone")

w = T.ways(F, A, 0)
assert not np.array_equal(w["past"][1], A) and np.array_equal(w["past"][2], A) and np.array_equal(w["ahead"][1], A) and not np.array_equal(w["ahead"][2], A) and w["felt"][3] and not w["both"][3]
assert sorted(map(bytes, w["shuffled"][0].reshape(-1, 64 * 64 * 3))) == sorted(map(bytes, F["intact"].reshape(-1, 64 * 64 * 3))) and w["grey"][0].std() == 0
print("B  each way changes what it is named for")

rng = np.random.default_rng(0)
y = rng.uniform(size=(20, 8, 3, 5)); on = rng.random((20, 8)) < 0.5
ok, none, half = (T.share(p, y, on, np.random.default_rng(0)) for p in (y, np.broadcast_to(y[on].mean(0), y.shape), 0.5 * (y + y[on].mean(0))))
assert ok["share"] == 1 and abs(none["share"]) < 1e-9 and abs(half["share"] - 0.75) < 1e-9 and ok["moments"] == on.sum() and half["range"][0] <= half["share"] + 0.02
row = lambda x: {"4": {"lawful": {"share": x}}}
say = lambda **k: T.verdict({"intact": row(.9), **{n: row(v) for n, v in k.items()}})
assert say(grey=.85, both=.0) == "the movements alone" and say(grey=.0, both=.85) == "the pictures alone" and say(grey=.5, both=.5).startswith("both") and T.verdict({"intact": row(.3), "grey": row(.3), "both": row(0)}).startswith("it does not")
print("C  the share is right on known answers, and each source is told by its own name")

from developmental_ai.world_model.wm2 import WM2WorldModel  # noqa: E402
from developmental_ai.policy.body_planner import SlotReader  # noqa: E402

for token in (False, True):                                       # the audit's routing check: the body sense reaches the slots only through the scene token
    torch.manual_seed(7)
    wm = WM2WorldModel(obs_dim=3 * 64 * 64, action_dim=2, image_size=64, proprio_dim=50, scene_token=token).eval()
    reader = SlotReader(wm.rssm.D, 4).eval()
    small = G.lamp_mask(1)
    for m in (wm.rssm.dyn_out, wm.rssm.act_tok) + ((wm.rssm.scene_tok,) if token else ()):      # born at or near zero: opened by hand, or nothing could show
        torch.nn.init.normal_(m.weight, std=0.3)
    go = lambda k: T.follow(wm, reader, *w[k][:3], P if w[k][3] else None, small, "cpu", 8, 51)[0]
    intact, again, felt, dark, ahead = (go(k) for k in ("intact", "again", "felt", "dark", "ahead"))
    d = lambda a, b, h: float(np.abs(a[h][2] - b[h][2]).max())
    assert all(d(intact, again, h) == 0 for h in T.AHEAD) and d(intact, dark, 0) > 0 and d(intact, ahead, 0) == 0 and d(intact, ahead, 4) > 0
    assert (d(intact, felt, 8) > 0) == token, (token, d(intact, felt, 8))
print("D  asked twice it answers the same; movements to come change only what is to come; the feeling of the body reaches the slots only with the scene token")
print("[lamp_trace] ALL PASS")
