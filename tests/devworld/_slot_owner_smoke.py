"""GOV-038 3.18.1: the measure of whether slots divide a picture. A: copies read 1 / slots and no distance. B: slots that own places read near 1. C: no ball in sight = no number, never 0.
D (3.20.1): `divided` tells a shared-out scene from one slot that holds all and from five that each hold all; `needs` could not. E: a thing never shown, or broken numbers, stop it."""
import math
import os
import sys

import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), *p) for p in (("..", ".."), ("..", "..", "tools", "devworld"))]
from developmental_ai.world_model.wm2 import WM2Core  # noqa: E402
from slot_owner import owners, two, verdict  # noqa: E402

torch.manual_seed(0)
r = WM2Core(2).eval()
f = r.mlp_in(r.norm_in(torch.randn(1, 64, 64))).detach()
a = owners(r, f, torch.randn(1, 1, 64).expand(1, r.K, 64))
assert all(abs(v - 1 / r.K) < 1e-5 for v in a[:2]) and a[3] < 1e-5, a
print("A copies read as copies PASS", a)

r.k = r.q = r.norm_s = torch.nn.Identity()                         # places and slots that belong together by construction
sl = torch.eye(64)[:r.K][None] * 100.0
b = owners(r, sl[0][torch.arange(64) % r.K][None], sl)
assert b[0] > 0.99 and b[3] > 1, b
print("B owners read as owners PASS", b)

assert math.isnan(a[2]) and math.isnan(owners(r, f, sl, torch.zeros(32, 32, dtype=torch.bool))[2])
print("C no ball, no number PASS")


def draw(z):                                                       # a slot's first two numbers = it holds the ball, the arm; a place shows what any slot holds there
    p = torch.zeros(z.shape[0], 3, 4, 4)
    p[:, 0, :2], p[:, 1, 2:] = (z[:, :, i].max(1)[0][:, None, None].expand(-1, 2, 4) for i in (0, 1))
    return p


def scene(hold):
    z = torch.zeros(1, 5, 8)
    z[0, :, :2] = torch.tensor(hold, dtype=torch.float)
    z[0, :, 3:] = torch.eye(5)                                     # and each wears its own name
    s = [z.clone() for _ in range(3)]
    s[1][..., 0], s[2][..., 1] = 0, 0
    full = torch.tensor([[[1.0, 1.0]]]).expand(1, 5, 2)
    pics = [draw(full * torch.tensor(m))[0] for m in ([1.0, 1.0], [0.0, 1.0], [1.0, 0.0])]
    return verdict(two(draw, s, pics))


none = [0, 0]
assert scene([[1, 0], [0, 1], none, none, none])["divided"] == 1.0
assert scene([[1, 1], none, none, none, none])["divided"] == 0.0 and scene([[1, 1]] * 5)["divided"] == 0.0
blind = scene([[0, 1], none, none, none, none])
assert blind["divided"] == 0.0 and blind["seen_arm"] == 1.0
print("D shared out = 1; one holder, five holders and a brain blind to the ball = 0 PASS")
for bad in ([[1.0] * 6 + [0.0]] * 2, [[math.nan] * 6 + [1.0]] * 2):
    try:
        verdict(torch.tensor(bad).numpy())
    except SystemExit:
        continue
    raise AssertionError("a broken record was read")
print("E a broken record is refused PASS")
print("[slot_owner_smoke] ALL PASS")
