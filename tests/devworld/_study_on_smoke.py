"""study_on.py (GOV-038 3.10.7): a lesson is a lived window, whole, and none runs over a ball's end."""
import os
import sys

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "devworld")]
import study_on as S  # noqa: E402

n = 150
dones = np.zeros(n); dones[[49, 99, 149]] = 1                     # three balls of 50 moments, as a life has them
at = S.starts(dones)
assert len(at) == 3 * (50 - S.WINDOW + 1), len(at)
assert all(i // 50 == (i + S.WINDOW - 1) // 50 for i in at)
assert len(S.starts(np.zeros(n))) == n - S.WINDOW + 1 > len(at)    # falsifier: without ends every start would do
print("A  no window runs over a ball's end, and every window that does not is there")
stream = {"observations": np.arange(n)[:, None].repeat(12, 1).astype(np.uint8), "actions": np.arange(n)[:, None].repeat(2, 1) / 1.0, "rewards": np.arange(n) / 1.0, "dones": dones, "proprio": np.arange(n)[:, None].repeat(50, 1) / 1.0}
b = S.batch([stream], [(0, int(i)) for i in at], np.random.default_rng(0), "cpu")
t = b["rewards"]
assert b["observations"].shape == (S.BATCH, S.WINDOW, 12) and b["proprio"].shape == (S.BATCH, S.WINDOW, 50)
assert (t[:, 1:] - t[:, :-1] == 1).all() and (b["actions"][..., 0] == t).all() and (b["proprio"][..., 0] == t).all() and ((b["observations"][..., 0] * 255).round() == t).all()
assert ((b["continues"] == 0) == ((t % 50) == 49)).all()
print("B  picture, movement, reward and body of a window are the same moments, in order; a ball's last moment is told as its end")
last = S.newest(stream, 50)
assert (last["rewards"] == np.arange(100, 150)).all() and len(S.starts(last["dones"])) == 50 - S.WINDOW + 1 and S.newest(stream, 0) is stream
try:
    S.newest(stream, n + 1)
    raise AssertionError("more moments than were kept were given")
except SystemExit:
    print("C  --newest gives the last moments alone, and never fewer than it was asked for")
print("[study_on] ALL PASS")
