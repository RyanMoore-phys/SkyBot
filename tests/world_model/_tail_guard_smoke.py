"""Contracts for the replay's tail guard (GOV-025 section 18; owner, 2026-11-08: "Build the tail guard and queue its A/B. Follow what
you think is best").

THE DEFECT (GOV-025 section 17.2, found by `_seam_margin_smoke` C). The start cache is reused for up to `_starts_refresh_after`
(64) writes. The seam margin protects the HEAD of the seam; nothing protected the TAIL: a cached start among the OLDEST rows
that the writes since the scan have overwritten. Its window then glues the newest rows onto old ones, and the world model
learns a splice as if it were dynamics. `world_model.replay_tail_guard` (default null: nothing) false = measure only, true =
also refuse, on a full ring, starts within `_starts_refresh_after + TAIL_GATHER_ROWS` rows ahead of the write head.

    PYTHONPATH=. python tests/world_model/_tail_guard_smoke.py

A. false is a MEASUREMENT: sampling is byte-identical to a buffer whose setter was never called.
B. The counter is exact: after w writes on a cached scan, `stale_spliced` equals the spliced windows found row by row.
C. On: the same procedure yields NO spliced window, the counter reads 0, and `guarded` counts the starts it refused.
D. On, under a concurrent writer hundreds of times faster than live: no spliced window (falsifier: off, the same writer
   splices some, which is the defect).
E. With the 256-row seam margin as well: no splice at the head or the tail.
F. A ring that is not full is unchanged (the guard and the margin both apply only once the ring has wrapped).
G. Every stream of a multi-stream buffer; the trainer reads the key once, sets it only when not null, prints its counter only
   then; the universal config declares it null.
"""
import os
import sys
import threading
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from developmental_ai.world_model.replay_buffer import MultiStreamReplayBuffer, ReplayBuffer  # noqa: E402

FAILS = []
L = 32


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def ring(cap=6000, rows=9000):
    b = ReplayBuffer(capacity=cap, obs_dim=4, action_dim=3)
    for i in range(rows):
        b.add(np.array([float(i), 0, 0, 0], np.float32), i % 3, 0.0, False)
    return b


def spliced(out):
    ids = out["observations"].numpy()[:, :, 0]
    return int((np.diff(ids, axis=1) != 1.0).any(axis=1).sum())


def stale_round(guard, margin=None, w=60, n=400):
    b = ring()
    b.set_tail_guard(guard)
    if margin is not None:
        b.set_seam_margin(margin)
    b.sample_sequences(8, L, terminal_fraction=0.0)              # builds the start cache
    start = 9000
    for k in range(w):
        b.add(np.array([float(start + k), 0, 0, 0], np.float32), 0, 0.0, False)
    b.tail_stats.update(calls=0, windows=0, stale_spliced=0)
    np.random.seed(11)
    bad = sum(spliced(b.sample_sequences(64, L, terminal_fraction=0.0)) for _ in range(n))
    return b, bad


def main():
    print("[tail-guard] A: false only measures")
    a1, a2 = ring(), ring()
    a2.set_tail_guard(False)
    same = True
    for seed in range(5):
        np.random.seed(seed)
        x = a1.sample_sequences(32, L, terminal_fraction=0.0)["start_indices"]
        np.random.seed(seed)
        y = a2.sample_sequences(32, L, terminal_fraction=0.0)["start_indices"]
        same = same and np.array_equal(x, y)
    check(same and a2.tail_stats["windows"] == 160 and getattr(a1, "tail_stats", None) is None,
          "A identical starts over 5 seeds; the counter counted 160 windows; nothing on the untouched buffer")

    print("[tail-guard] B: the counter is exact")
    b, bad = stale_round(False)
    st = b.tail_stats
    check(bad > 0 and st["stale_spliced"] == bad, f"B {bad} spliced windows found row by row; counter {st['stale_spliced']}")

    print("[tail-guard] C: on, nothing is spliced")
    c, bad = stale_round(True)
    st = c.tail_stats
    check(bad == 0 and st["stale_spliced"] == 0 and st["guarded"] > 0,
          f"C spliced {bad}; counter {st['stale_spliced']}; starts refused {st['guarded']}")

    print("[tail-guard] D: on, under a writer far faster than live (falsifier: off splices)")
    res = {}
    for guard in (False, True):
        d = ring()
        d.set_tail_guard(guard)
        nxt = [9000]
        stop = threading.Event()

        def writer(d=d, nxt=nxt, stop=stop):
            while not stop.is_set():
                for _ in range(50):
                    d.add(np.array([float(nxt[0]), 0, 0, 0], np.float32), 0, 0.0, False)
                    nxt[0] += 1
                time.sleep(0.01)
        t = threading.Thread(target=writer, daemon=True)
        t.start()
        bad, n, t0 = 0, 0, time.time()
        while time.time() - t0 < 2.0:
            out = d.sample_sequences(32, L, terminal_fraction=0.0)
            bad += spliced(out)
            n += len(out["start_indices"])
        stop.set()
        t.join()
        res[guard] = (bad, n, nxt[0] - 9000)
    check(res[True][0] == 0 and res[True][1] > 1000, f"D on: {res[True][0]} of {res[True][1]} spliced ({res[True][2]} rows written)")
    check(res[False][0] > 0, f"D falsifier, off: {res[False][0]} of {res[False][1]} spliced ({res[False][2]} rows written)")

    print("[tail-guard] E: with the 256-row seam margin as well")
    e, bad = stale_round(True, margin=256)
    check(bad == 0 and e._seam_margin == 256, f"E spliced {bad} with margin 256 and the guard on")

    print("[tail-guard] F: a ring that has not wrapped is unchanged")
    f1, f2 = ring(cap=6000, rows=3000), ring(cap=6000, rows=3000)
    f2.set_tail_guard(True)
    np.random.seed(3)
    x = f1.sample_sequences(32, L, terminal_fraction=0.0)["start_indices"]
    np.random.seed(3)
    y = f2.sample_sequences(32, L, terminal_fraction=0.0)["start_indices"]
    check(np.array_equal(x, y) and f2.tail_stats["guarded"] == 0, "F same starts, nothing refused before the ring is full")

    print("[tail-guard] G: every stream; wiring")
    m = MultiStreamReplayBuffer(num_streams=3, capacity=1500, obs_dim=4, action_dim=3)
    m.set_tail_guard(True)
    check(all(s._tail_guard is True and s.tail_stats["windows"] == 0 for s in m.streams), "G 3 streams guarded, counters started")
    loop = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    cfg = open(os.path.join(ROOT, "configs", "universal.yaml")).read()
    check(loop.count('wm_cfg.get("replay_tail_guard")') == 1 and loop.count("self.replay_buffer.set_tail_guard(") == 1,
          "G the trainer reads the key once and calls the setter once")
    i = loop.index("self.replay_buffer.set_tail_guard(")
    check("if self._tail_guard_set:" in loop[i - 200:i], "G the setter runs only when the key is not null")
    j = loop.index('"  replay/tail_guard: calls=')
    check('if getattr(self, "_tail_guard_set", False):' in loop[j - 400:j], "G the counter line prints only when set")
    check("  replay_tail_guard: null" in cfg, "G configs/universal.yaml declares replay_tail_guard: null")

    if FAILS:
        print(f"[tail-guard] {len(FAILS)} FAILED")
        sys.exit(1)
    print("[tail-guard] ALL PASS")


if __name__ == "__main__":
    main()
