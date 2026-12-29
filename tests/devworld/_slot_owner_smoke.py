"""GOV-038 3.18.1: the measure of whether slots divide a picture. A: copies read 1 / slots and no distance. B: slots that own places read near 1. C: no ball in sight = no number, never 0."""
import math
import os
import sys

import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), *p) for p in (("..", ".."), ("..", "..", "tools", "devworld"))]
from developmental_ai.world_model.wm2 import WM2Core  # noqa: E402
from slot_owner import owners  # noqa: E402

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
print("[slot_owner_smoke] ALL PASS")
