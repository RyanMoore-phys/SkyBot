"""Contracts for the held-out reserve and its leak counter (GOV-029 IP-2; ASS-033 A-02).

THE DEFECT. `fresh=` scores each stream's newest `seq_len` rows and was described as "never sampled for training".
That holds only on a FULL ring, and only by the margin in force. Before a ring fills (about 37 minutes from a fresh
brain) nothing is held out: MEM-1's pool starts at age `seq_len`, which IS the newest window's own start, and ordinary
starts of age seq_len+1 .. 2*seq_len-1 overlap it. In a 30-minute phase from a fresh brain the treated arm can train
on the exact rows its own measure scores.

FOUND WHILE WRITING THESE (2026-11-10): on a full ring row ages do NOT only grow. A cached start among the oldest rows
is overwritten by the next writes and then BEGINS in the newest rows (the tail splice, 0.71 to 0.80 % of windows
live). So an integer reserve also applies the tail guard's rule, and contract F tests the live shape.

    world_model.heldout_reserve: null   nothing called, no attribute, sampling byte-identical
                                 false  measure only: the counter runs, sampling unchanged
                                 N >= 0 also refuse every start whose window touches the newest seq_len + N rows

Run:  PYTHONPATH=. python tests/world_model/_heldout_reserve_smoke.py      (NOT RUN when written: owner, 2026-11-10)

A  witness: with the reserve off, MEM-1 on a not-full ring samples the newest window EXACTLY; the counter sees it
B  on (0 and 100 rows), a row written between calls: no window touches the newest seq_len + N rows; refused > 0;
   MEM-1 still draws (not a latch). Falsifier: the same check on an untouched buffer finds overlaps.
C  the counter is exact against row ids (fresh_overlap and in_reserve)
D  false is a measurement: the same starts as an untouched buffer under the same seed
E  null: no attribute on a fresh buffer; true and negative values are refused
F  LIVE SHAPE: a full 9,400-row ring, margin 0, batch 1, one write between calls, a stale start cache:
   measure-only sees the tail splice in the newest rows and counts it exactly; an integer reserve leaves none
G  escape path: a ring too small for the reserve still samples (every-start fallback) and the counter shows it
H  the multi-stream setter forwards; 8 streams at batch 8; the loop and config wiring
"""
import os
import sys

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


def row(i):
    return np.array([float(i), 0, 0, 0], np.float32)


def ring(cap, rows):
    b = ReplayBuffer(capacity=cap, obs_dim=4, action_dim=3)
    for i in range(rows):
        b.add(row(i), i % 3, 0.0, False)
    return b


def drive(b, n, calls, batch, extra=0, seed=0, **kw):
    """Sample `calls` times, one row written between calls. Ground truth from the row ids in observations[..., 0]:
    over = windows holding any of the newest L rows; res = any of the newest L + extra rows; exact = the newest window
    itself. Returns the counts, the starts drawn and the rows written."""
    np.random.seed(seed)
    over = res = exact = 0
    starts = []
    for _ in range(calls):
        out = b.sample_sequences(batch, L, terminal_fraction=0.0, **kw)
        ids = out["observations"].numpy()[:, :, 0]
        mx = ids.max(axis=1)
        over += int((mx >= n - L).sum())
        res += int((mx >= n - L - extra).sum())
        exact += int(((ids[:, 0] == n - L) & (ids[:, -1] == n - 1)).sum())
        starts.append(np.asarray(out["start_indices"]).copy())
        b.add(row(n), n % 3, 0.0, False)
        n += 1
    return {"over": over, "res": res, "exact": exact, "starts": starts, "n": n}


def main():
    mem1 = dict(recent_fraction=1.0, recent_window=64)

    print("A  witness: nothing is held out before a ring is full")
    b = ring(6000, 500)
    r = drive(b, 500, 300, 4, **mem1)
    check(r["exact"] > 0, f"reserve never set: MEM-1 drew the newest window itself {r['exact']} times in 1,200 windows")
    check(not hasattr(b, "heldout_stats"), "and nothing counted it (no counter without the switch)")
    b = ring(6000, 500)
    b.set_heldout_reserve(False)
    r = drive(b, 500, 300, 4, **mem1)
    check(r["exact"] > 0 and b.heldout_stats["fresh_overlap"] > 0,
          f"measure only: still drawn ({r['exact']}), and the counter reads fresh_overlap={b.heldout_stats['fresh_overlap']}")

    print("B  the reserve holds on a not-full ring, with MEM-1 on")
    for extra in (0, 100):
        b = ring(6000, 500)
        b.set_heldout_reserve(extra)
        r = drive(b, 500, 300, 4, extra=extra, recent_fraction=0.5, recent_window=256)
        hs = b.heldout_stats
        check(r["res"] == 0, f"reserve {extra}: no sampled window touches the newest {L + extra} rows (row ids: {r['res']})")
        check(hs["in_reserve"] == 0 and hs["windows"] == 1200, f"reserve {extra}: counter in_reserve=0 over {hs['windows']} windows")
        check(hs["refused"] > 0, f"reserve {extra}: the scans refused starts ({hs['refused']})")
        check(getattr(b, "new_share_stats", {}).get("drawn", 0) > 0,
              f"reserve {extra}: MEM-1 still draws ({getattr(b, 'new_share_stats', {}).get('drawn', 0)} rows; not a latch)")
    b = ring(6000, 500)
    r = drive(b, 500, 300, 4, recent_fraction=0.5, recent_window=256)
    check(r["over"] > 0, f"falsifier: the same check on an untouched buffer finds {r['over']} overlapping windows")

    print("C  the counter is exact against row ids")
    b = ring(6000, 500)
    b.set_heldout_reserve(False)
    b._heldout_rows = 100          # test only: count a 100-row reserve without enforcing it
    r = drive(b, 500, 300, 4, extra=100, **mem1)
    hs = b.heldout_stats
    check(hs["fresh_overlap"] == r["over"] and r["over"] > 0, f"fresh_overlap {hs['fresh_overlap']} == row-id count {r['over']}")
    check(hs["in_reserve"] == r["res"] and r["res"] >= r["over"], f"in_reserve {hs['in_reserve']} == row-id count {r['res']}")
    check(hs["calls"] == 300 and hs["windows"] == 1200, f"calls {hs['calls']} and windows {hs['windows']} are counted once each")

    print("D  false is a measurement, not a change")
    a, b = ring(6000, 500), ring(6000, 500)
    b.set_heldout_reserve(False)
    ra = drive(a, 500, 120, 4, seed=7, recent_fraction=0.5, recent_window=256)
    rb = drive(b, 500, 120, 4, seed=7, recent_fraction=0.5, recent_window=256)
    check(all(np.array_equal(x, y) for x, y in zip(ra["starts"], rb["starts"])), "false: the same starts as an untouched buffer")
    c = ring(6000, 500)
    c.set_heldout_reserve(0)
    rc = drive(c, 500, 120, 4, seed=7, recent_fraction=0.5, recent_window=256)
    check(not all(np.array_equal(x, y) for x, y in zip(ra["starts"], rc["starts"])), "falsifier: an integer does change the starts")

    print("E  null and refused values")
    b = ring(6000, 100)
    check(not hasattr(b, "heldout_stats") and not getattr(b, "_heldout_enforce", False), "a fresh buffer carries nothing")
    for bad in (True, -1):
        try:
            b.set_heldout_reserve(bad)
            check(False, f"{bad!r} is refused")
        except ValueError:
            check(True, f"{bad!r} is refused")

    print("F  live shape: full ring, margin 0, batch 1, stale cache")
    CAP, ROWS, CALLS, EXTRA = 9400, 12400, 6000, 1000
    b = ring(CAP, ROWS)
    b.set_seam_margin(0)
    b.set_heldout_reserve(False)
    r = drive(b, ROWS, CALLS, 1, extra=EXTRA, seed=3)
    hs = b.heldout_stats
    check(r["over"] > 0, f"witness: {r['over']} of {CALLS} windows began in the newest rows (the tail splice)")
    check(hs["fresh_overlap"] == r["over"], f"the counter is exact at this shape too ({hs['fresh_overlap']} == {r['over']})")
    check(r["res"] > r["over"], f"falsifier: without the reserve {r['res']} windows touch the newest {L + EXTRA} rows")
    b = ring(CAP, ROWS)
    b.set_seam_margin(0)
    b.set_heldout_reserve(EXTRA)
    r = drive(b, ROWS, CALLS, 1, extra=EXTRA, seed=3)
    hs = b.heldout_stats
    check(r["res"] == 0, f"reserve {EXTRA}: no window touches the newest {L + EXTRA} rows (row ids: {r['res']})")
    check(hs["in_reserve"] == 0 and hs["windows"] == CALLS and hs["refused"] > 0,
          f"reserve {EXTRA}: in_reserve=0 over {hs['windows']} windows, refused={hs['refused']}")

    print("G  escape path: a ring too small for the reserve")
    b = ring(80, 60)
    b.set_heldout_reserve(0)
    try:
        out = b.sample_sequences(4, L, terminal_fraction=0.0)
        ok = len(out["start_indices"]) == 4
    except Exception as exc:                                      # noqa: BLE001
        ok = False
        print("        raised:", repr(exc))
    check(ok, "it still samples (the scan's every-start fallback)")
    check(b.heldout_stats["in_reserve"] > 0, f"and the counter shows it (in_reserve={b.heldout_stats['in_reserve']})")

    print("H  multi-stream and wiring")
    m = MultiStreamReplayBuffer(num_streams=8, capacity=1500, obs_dim=4, action_dim=3)
    for i in range(400):
        for s in range(8):
            m.add(row(i), i % 3, 0.0, False, stream=s)
    m.set_heldout_reserve(5)
    check(all(getattr(s, "_heldout_enforce", False) and s._heldout_rows == 5 for s in m.streams), "the setter reaches all 8 streams")
    np.random.seed(1)
    for _ in range(50):
        m.sample_sequences(8, L, terminal_fraction=0.0)
    tot = {k: sum(s.heldout_stats[k] for s in m.streams) for k in ("windows", "in_reserve")}
    check(tot["windows"] > 0 and tot["in_reserve"] == 0, f"8 streams at batch 8: {tot['windows']} windows, in_reserve={tot['in_reserve']}")
    loop = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    cfg = open(os.path.join(ROOT, "configs", "universal.yaml")).read()
    check(loop.count('wm_cfg.get("heldout_reserve")') == 1 and loop.count("self.replay_buffer.set_heldout_reserve(") == 1,
          "the loop reads the key and calls the setter once")
    check(loop.count('"  replay/heldout_reserve: calls=') == 1 and loop.count('if getattr(self, "_heldout_reserve_set", False):') == 1,
          "the counter line is printed once, only when the key is set")
    check(loop.count('wm_cfg.get("fresh_both_ways"') == 1 and loop.count('"  infra/fresh_both: reset=') == 1,
          "the both-ways reading is wired once")
    check("\n  heldout_reserve: null\n" in cfg and "\n  fresh_both_ways: false\n" in cfg, "both keys are declared, default off")

    if FAILS:
        print(f"[heldout_reserve] {len(FAILS)} FAILED")
        sys.exit(1)
    print("[heldout_reserve] ALL PASS")


if __name__ == "__main__":
    main()
