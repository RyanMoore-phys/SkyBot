"""LB-1's live checker (tools/devworld/diary_live.py): it says PASS only for a life it really compared.

Job 1005 (2026-12-23): a life crashed before its first page, and the checker printed "LB1 PASS" for the empty diary, because with no session
there was nothing that could differ (GOV-039 8.8).

  A  a life kept exactly passes, with one waking and with two.
  B  FALSIFIERS: an empty diary, a stream the diary does not hold, a waking that is missing, an empty world record one wrong movement and a lost end
     (one page kept of 130 moments: in one stretch, and exact) all fail.
"""
import hashlib
import json
import os
import sys
import tempfile

import numpy as np

sys.path[:0] = [".", "tools"]
from developmental_ai.world_model.diary import Diary  # noqa: E402
from tools.devworld.diary_live import check  # noqa: E402

D, N = 64 * 64 * 3, 130


def life(tmp, name, keep=(0, 1), wakings=1, lie=False, log=True, cut=None):
    """The world's record of N moments a waking in two streams, and the diary of the streams in `keep`."""
    root, path, rng = os.path.join(tmp, name), os.path.join(tmp, name + ".jsonl"), np.random.default_rng(0)
    with open(path, "w") as f:
        for w in range(wakings):
            d = Diary(root, "brain-one", 2, min_free_gb=0)
            for e in (0, 1):
                X, A, Q = rng.integers(0, 256, (N, D), dtype=np.uint8), rng.normal(size=(N, 2)), rng.normal(size=(N, 2))
                for t in range(N):
                    if log:
                        f.write(json.dumps([e, hashlib.sha1(X[t].tobytes()).hexdigest(), A[t - 1].tolist() if t else None, Q[t].tolist()]) + "\n")
                    if e in keep and not (cut == w and e == 1 and t >= 64):      # `cut`: in that waking the disk was full after stream 1's first page
                        a = A[t] + (1.0 if lie and t == 70 else 0.0)
                        d.observe(e, X[t], a.astype(np.float32), 0.0, False,
                                  proprio=np.concatenate([np.cos(Q[t]), np.sin(Q[t]), np.zeros(46)]).astype(np.float32))
            d.close()
    return root, path


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="diary_live_") as tmp:
        assert check(*life(tmp, "one")) and check(*life(tmp, "two", wakings=2), sessions=2)
        print("[A] a life kept exactly passes, with one waking and with two: PASS")
        bad = {"empty": check(*life(tmp, "empty", keep=())), "stream": check(*life(tmp, "stream", keep=(0,))),
               "waking": check(*life(tmp, "waking"), sessions=2), "no record": check(*life(tmp, "norecord", log=False)),
               "movement": check(*life(tmp, "movement", lie=True)), "lost end": check(*life(tmp, "end", cut=0)),
               "lost end of the first waking": check(*life(tmp, "end1", wakings=2, cut=0), sessions=2)}
        assert not any(bad.values()), bad
        print(f"[B] each of these fails: {', '.join(bad)}: PASS")
    print("[diary_live] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
