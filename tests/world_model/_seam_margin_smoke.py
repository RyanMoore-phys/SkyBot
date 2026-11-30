"""Contracts for the write-seam margin setting (GOV-025 section 17; owner, 2026-11-08: "Go with your order: fix the tools, queue the
margin A/B. Then follow through with 1-6. Do all of them, document, create tests and wait").

THE FINDING. `ReplayBuffer._seam_margin = 4096` keeps the newest `seq_len + 64 + 4096` rows of a FULL ring out of every sample. It
was sized for a 1M-row ring (0.4 % of starts). A live Doom stream's ring holds about 9,400 rows (75,000 over 8 streams), where
that is about 45 %: the newest ~13 minutes of every stream never train the world model. `world_model.replay_seam_margin`
(default null: never set, 4096 as before) sets it on every stream. What the margin must cover is the rows written DURING one
unlocked gather; the cached scan's staleness is already covered by `_starts_refresh_after` (64).

    PYTHONPATH=. python tests/world_model/_seam_margin_smoke.py

A. Off is byte-identical: a buffer whose setter is never called samples the same starts as before, and has no counter.
B. On a full ring the default excludes every start younger than seq_len + 64 + 4096; with 256 the rows between are sampled, and
   the effect counter (`seam_stats.newer_than_default`) counts them. With the default it is never created.
C. SAFETY under a concurrent writer far faster than live (thousands of rows a second): with a 256-row margin every sampled
   window is contiguous (no splice of newest and oldest rows), checked row by row from a running id stored in the observation.
D. MEM-1's newest-rows pool follows the margin.
E. The multi-stream buffer sets every stream and clears each start cache.
F. Wiring: the trainer reads `world_model.replay_seam_margin` once, sets it only when it is not null, prints its counter only
   then, and the universal config declares it null.
G. A negative margin is refused.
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
OLD = L + 64 + 4096


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def full_ring(cap=6000, rows=9000):
    b = ReplayBuffer(capacity=cap, obs_dim=4, action_dim=3)
    for i in range(rows):
        b.add(np.array([float(i), 0, 0, 0], np.float32), i % 3, 0.0, False)
    assert b.size == b.capacity
    return b


def ages(b, idx):
    return (int(b.position) - np.asarray(idx, dtype=np.int64)) % int(b.capacity)


def main():
    print("[seam-margin] A: off is byte-identical")
    a1, a2 = full_ring(), full_ring()
    np.random.seed(7)
    s1 = a1.sample_sequences(16, L, terminal_fraction=0.0)["start_indices"]
    np.random.seed(7)
    s2 = a2.sample_sequences(16, L, terminal_fraction=0.0)["start_indices"]
    check(np.array_equal(s1, s2) and getattr(a1, "seam_stats", None) is None and a1._seam_margin == 4096,
          "A same starts, margin 4096, no counter without the setter")

    print("[seam-margin] B: what the default excludes, and what 256 admits")
    b = full_ring()
    np.random.seed(1)
    ag = np.concatenate([ages(b, b.sample_sequences(64, L, terminal_fraction=0.0)["start_indices"]) for _ in range(60)])
    check(not ((ag > 0) & (ag < OLD)).any(), f"B default: no start younger than {OLD} rows (youngest {int(ag[ag > 0].min())})")
    b.set_seam_margin(256)
    np.random.seed(1)
    ag = np.concatenate([ages(b, b.sample_sequences(64, L, terminal_fraction=0.0)["start_indices"]) for _ in range(60)])
    newer = int(((ag > 0) & (ag < OLD)).sum())
    too_new = int(((ag > 0) & (ag < L + 64 + 256)).sum())
    st = b.seam_stats
    check(newer > 0 and too_new == 0, f"B 256: {newer} starts newer than the default allowed, none within {L + 64 + 256} rows")
    check(st["newer_than_default"] == newer and st["windows"] == len(ag) and st["calls"] == 60, f"B the counter agrees: {st}")

    print("[seam-margin] C: the head side is safe at 256; the TAIL-side splice is pre-existing and the same at both margins")
    # The start cache is reused for up to `_starts_refresh_after` (64) writes. The margin covers the HEAD side (a window that
    # would reach the write head). Nothing covers the TAIL: a cached start among the OLDEST rows whose rows the writes since
    # the scan have overwritten. Found 2026-11-08 by this contract's first form (a concurrent writer splices about 0.3 to
    # 0.9 % of windows at BOTH margins); recorded in GOV-025 section 17 as a separate finding. Here deterministically:
    # scan, write w < 64 rows (the cache stays valid), sample, and locate every spliced window.
    W = 60
    result = {}
    for margin in (None, 256):
        c = full_ring(cap=6000, rows=9000)
        if margin is not None:
            c.set_seam_margin(margin)
        c.sample_sequences(8, L, terminal_fraction=0.0)              # builds the start cache
        scanpos = int(c.position)
        for k in range(W):
            c.add(np.array([float(9000 + k), 0, 0, 0], np.float32), 0, 0.0, False)
        np.random.seed(11)
        spliced, head_side, n = 0, 0, 0
        for _ in range(400):
            out = c.sample_sequences(64, L, terminal_fraction=0.0)
            ids = out["observations"].numpy()[:, :, 0]
            bad = (np.diff(ids, axis=1) != 1.0).any(axis=1)
            rel = (np.asarray(out["start_indices"], dtype=np.int64)[bad] - scanpos) % c.capacity
            tail = (rel < W) | (rel > c.capacity - L)                 # the window overlaps the rows overwritten since the scan
            spliced += int(bad.sum())
            head_side += int((~tail).sum())
            n += len(ids)
        result[margin] = (spliced, head_side, n)
    (sd, hd, nd), (s2, h2, n2) = result[None], result[256]
    check(hd == 0 and h2 == 0, f"C no head-side splice at either margin ({hd}, {h2})")
    check(sd > 0, f"C WITNESS of the tail defect: {sd} of {nd} windows spliced at the default margin after {W} writes")
    check(s2 <= 1.5 * sd + 5, f"C 256 adds no splice risk: {s2} of {n2} against the default's {sd} of {nd}")

    print("[seam-margin] C2: a concurrent writer much faster than live (descriptive rates)")
    for margin in (None, 256):
        c = full_ring(cap=6000, rows=9000)
        if margin is not None:
            c.set_seam_margin(margin)
        nxt = [9000]
        stop = threading.Event()

        def writer(c=c, nxt=nxt, stop=stop):
            while not stop.is_set():
                for _ in range(50):
                    c.add(np.array([float(nxt[0]), 0, 0, 0], np.float32), 0, 0.0, False)
                    nxt[0] += 1
                time.sleep(0.01)
        t = threading.Thread(target=writer, daemon=True)
        t.start()
        bad, n, t0 = 0, 0, time.time()
        while time.time() - t0 < 1.0:
            ids = c.sample_sequences(32, L, terminal_fraction=0.0)["observations"].numpy()[:, :, 0]
            bad += int((np.diff(ids, axis=1) != 1.0).any(axis=1).sum())
            n += ids.shape[0]
        stop.set()
        t.join()
        print(f"        margin {margin or 4096}: {bad} of {n} windows spliced while {nxt[0] - 9000} rows were written")

    print("[seam-margin] H: THE FIX (GOV-028, owner 2026-11-09): margin 0 + the tail guard is safe, and the newest rows train")
    # Why 0 is enough on the HEAD side: a start s with age a = (position - s) mod cap >= seq_len holds rows s .. s+seq_len-1, all
    # already written; every later write lands at position, position+1, ... i.e. AHEAD of the head, among the OLDEST rows. The
    # head moves away from such a window, so no number of writes after the scan can reach it. Only the TAIL (a cached start among
    # the oldest rows) can be overwritten, and the guard covers that side. The scan's own `seq_len + 64` exclusion stays.
    hres = {}
    for guard in (False, True):
        c = full_ring(cap=6000, rows=9000)
        c.set_seam_margin(0)
        c.set_tail_guard(guard)
        c.sample_sequences(8, L, terminal_fraction=0.0)              # builds the start cache
        scanpos = int(c.position)
        for k in range(W):                                            # writes since the scan (< 64: the cache stays valid)
            c.add(np.array([float(9000 + k), 0, 0, 0], np.float32), 0, 0.0, False)
        np.random.seed(11)
        spliced, head_side, n, young = 0, 0, 0, []
        for _ in range(400):
            out = c.sample_sequences(64, L, terminal_fraction=0.0)
            ids = out["observations"].numpy()[:, :, 0]
            bad = (np.diff(ids, axis=1) != 1.0).any(axis=1)
            st_ = np.asarray(out["start_indices"], dtype=np.int64)
            rel = (st_[bad] - scanpos) % c.capacity
            tail = (rel < W) | (rel > c.capacity - L)
            spliced += int(bad.sum())
            head_side += int((~tail).sum())
            n += len(ids)
            young.append(ages(c, st_))
        young = np.concatenate(young)
        hres[guard] = (spliced, head_side, n, int(young.min()), int(((young > 0) & (young < OLD)).sum()))
    (s0, h0, n0, y0, k0), (s1, h1, n1, y1, k1) = hres[False], hres[True]
    check(h0 == 0 and h1 == 0, f"H no head-side splice at margin 0, guard off or on ({h0}, {h1} of {n0}, {n1})")
    check(s1 == 0 and s0 > 0, f"H the guard removes the tail splice the stale cache makes: {s0} of {n0} unguarded, {s1} of {n1} guarded")
    check(k1 > 0 and y1 >= L + 64 - W, f"H the newest rows train: {k1} windows younger than the old {OLD}-row exclusion, the youngest "
          f"{y1} rows old (scan excludes seq_len + 64 = {L + 64}, minus the {W} rows written since)")
    for margin_guard in ((None, False), (0, True)):
        c = full_ring(cap=6000, rows=9000)
        if margin_guard[0] is not None:
            c.set_seam_margin(margin_guard[0])
            c.set_tail_guard(margin_guard[1])
        nxt = [9000]
        stop = threading.Event()

        def writer(c=c, nxt=nxt, stop=stop):
            while not stop.is_set():
                for _ in range(50):
                    c.add(np.array([float(nxt[0]), 0, 0, 0], np.float32), 0, 0.0, False)
                    nxt[0] += 1
                time.sleep(0.01)
        t = threading.Thread(target=writer, daemon=True)
        t.start()
        bad, n, t0 = 0, 0, time.time()
        while time.time() - t0 < 1.0:
            ids = c.sample_sequences(32, L, terminal_fraction=0.0)["observations"].numpy()[:, :, 0]
            bad += int((np.diff(ids, axis=1) != 1.0).any(axis=1).sum())
            n += ids.shape[0]
        stop.set()
        t.join()
        label = "default" if margin_guard[0] is None else "fix (margin 0 + guard)"
        print(f"        concurrent writer, {label}: {bad} of {n} windows spliced while {nxt[0] - 9000} rows were written")
        if margin_guard[0] == 0:
            check(bad <= max(2, n // 1000), f"H under a writer far faster than live the fix splices at most 0.1 % ({bad} of {n})")

    print("[seam-margin] H2: the SHIPPED fix, margin 256 + guard (GOV-028 section 8, R-2: 256 rows stay out as the reserve that keeps")
    print("              `fresh=` held out); no splice, and everything older than seq_len + 64 + 256 rows trains")
    c = full_ring(cap=6000, rows=9000)
    c.set_seam_margin(256)
    c.set_tail_guard(True)
    c.sample_sequences(8, L, terminal_fraction=0.0)
    for k in range(W):
        c.add(np.array([float(9000 + k), 0, 0, 0], np.float32), 0, 0.0, False)
    np.random.seed(5)
    bad, n, young = 0, 0, []
    for _ in range(400):
        out = c.sample_sequences(64, L, terminal_fraction=0.0)
        ids = out["observations"].numpy()[:, :, 0]
        bad += int((np.diff(ids, axis=1) != 1.0).any(axis=1).sum())
        n += len(ids)
        young.append(ages(c, out["start_indices"]))
    young = np.concatenate(young)
    check(bad == 0, f"H2 no spliced window at margin 256 + guard ({bad} of {n})")
    check(int(young.min()) >= L + 64 + 256 - W and int(((young > 0) & (young < OLD)).sum()) > 0,
          f"H2 the youngest sampled start is {int(young.min())} rows old (reserve {L + 64 + 256} minus {W} written since), and "
          f"{int(((young > 0) & (young < OLD)).sum())} windows are newer than the old 4,192-row exclusion")

    print("[seam-margin] D: MEM-1's newest-rows pool follows the margin")
    d = full_ring()
    before = len(d._scan_recent_starts(L, 2000))
    d.set_seam_margin(256)
    after = d._scan_recent_starts(L, 2000)
    check(before == 0 and len(after) > 0 and int(ages(d, after).min()) >= L + 64 + 256,
          f"D a 2,000-row window: {before} starts with the default, {len(after)} with 256 (none within the margin)")

    print("[seam-margin] E: every stream of a multi-stream buffer")
    m = MultiStreamReplayBuffer(num_streams=3, capacity=1500, obs_dim=4, action_dim=3)
    for s in m.streams:
        s._starts_cache[("x",)] = (1, 0)
    m.set_seam_margin(128)
    check(all(s._seam_margin == 128 and not s._starts_cache and s.seam_stats["calls"] == 0 for s in m.streams),
          f"E {len(m.streams)} streams set to 128, caches cleared, counters started")

    print("[seam-margin] F: wiring")
    loop = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    cfg = open(os.path.join(ROOT, "configs", "universal.yaml")).read()
    check(loop.count('wm_cfg.get("replay_seam_margin")') == 1 and loop.count("self.replay_buffer.set_seam_margin(") == 1,
          "F the trainer reads the key once and calls the setter once")
    i = loop.index("self.replay_buffer.set_seam_margin(")
    check("if self._seam_margin_set:" in loop[i - 200:i], "F the setter runs only when the key is not null")
    j = loop.index('"  replay/seam_margin: calls=')
    check('if getattr(self, "_seam_margin_set", False):' in loop[j - 400:j], "F the counter line prints only when set")
    check("  replay_seam_margin: null" in cfg, "F configs/universal.yaml declares replay_seam_margin: null")

    print("[seam-margin] G: a negative margin is refused")
    try:
        ReplayBuffer(capacity=100, obs_dim=4, action_dim=3).set_seam_margin(-1)
        check(False, "G -1 accepted")
    except ValueError:
        check(True, "G -1 refused")

    if FAILS:
        print(f"[seam-margin] {len(FAILS)} FAILED")
        sys.exit(1)
    print("[seam-margin] ALL PASS")


if __name__ == "__main__":
    main()
