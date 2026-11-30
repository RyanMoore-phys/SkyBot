"""GOV-032 FL-3b, event rehearsal (owner, 2026-11-17: "start building the next phase and queue it"; ASS-036 Amendment 2).
Mac-ok, a few seconds.

    PYTHONPATH=. python tests/world_model/_event_rehearsal_smoke.py

WHY. GOV-030 4.2 (AF-15, now GOV-032 FL-3): the world model should lean on what SkyBot's own appraisal marked, while the broad
stream keeps training. FL-3a carried the fast learner's choices into the slow POLICY; FL-3b carries the marked MOMENTS into the
slow WORLD MODEL: when an event record is written (AF-10, a spike of SkyBot's own surprise), the newest replay row of that
stream becomes an anchor, and up to `fraction` of every world-model batch is drawn from usable windows that hold an anchor.
No game label, no engine read: the anchor is SkyBot's own surprise. Anchors live as long as their rows survive in the ring
and are saved beside the replay, so they cross relaunches and games (the tour's legs). Selection by "does this memory still
teach" (AF-11's judgement) is not part of this package.

Contracts:
  A  Off is byte-identical: a buffer never set draws the same starts from the same RNG state, creates no counter and saves no
     event_anchors.json.
  B  At the LIVE shape (batch 1 per stream per call), fraction 0.5: drawn / calls is about 0.5 (stochastic rounding; MEM-1 read
     asked=0 live for 27,648 calls because int(1 x 0.5) = 0) and every drawn window holds an anchor row AND the row after it
     (the loop notes the anchor before the event's own row is written; cold review 2026-11-17).
  C  Falsifier: the same containment check FAILS on a broken pool that ignores the anchors (draws any usable window).
  D  With no anchor the quota shrinks: asked > 0, drawn 0, the batch is full and every start usable.
  E  An overwritten anchor is dropped on a full ring: after `capacity` more writes the live count is 0 and nothing is drawn.
  F  Save and load: anchors come back on rows holding the same observation; anchors in rows the save cut off (max_transitions)
     are dropped; a save without anchors writes no file, and loading it clears anchors that pointed at the replaced rows.
  G  Multi-stream: note_event(s) anchors stream s only; the share draws on that stream only; the background sampler draws it.
  H  With prioritized replay on, the importance weights are finite and in (0, 1] and the batch is full.
  J  The newest row is not yet drawable: an anchor on it has an empty pool until later writes put it inside a usable window
     (and the start cache, refreshed every 64 writes, sees them); live this delays rehearsal of an event by about seq_len + 64
     decisions, never loses it.
  K  The pool is cached (3.6 ms a call uncached at 1,024 anchors) and the cache follows the anchors: a new anchor's windows join
     the pool at the next call; a dropped anchor's leave it.
  I  Wiring: the loop sets the share from world_model.event_rehearsal only when enabled, anchors a row where an event record is
     written, prints the counters line; configs/universal.yaml ships it OFF.
"""
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from developmental_ai.world_model.replay_buffer import (BackgroundSampler, MultiStreamReplayBuffer,  # noqa: E402
                                                        ReplayBuffer)

FAILS = []
L = 8


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def filled(n, cap=2000, done_every=0):
    b = ReplayBuffer(capacity=cap, obs_dim=4, action_dim=3)
    for i in range(n):
        b.add(np.full(4, float(i), np.float32), i % 3, 0.0, bool(done_every and i % done_every == done_every - 1))
    return b


def holds(b, start, rows):
    """The window holds an anchor row and the row after it (the event's own row: the anchor is noted before it is written)."""
    w = {(int(start) + k) % int(b.capacity) for k in range(L)}
    return any(r in w and (r + 1) % int(b.capacity) in w for r in rows)


def main():
    print("[event-rehearsal] A: off is byte-identical")
    b1, b2 = filled(300), filled(300)
    np.random.seed(5)
    r1 = b1.sample_sequences(16, L)["start_indices"]
    np.random.seed(5)
    b2.note_event()                                   # a note without the share set is a no-op
    r2 = b2.sample_sequences(16, L)["start_indices"]
    d = tempfile.mkdtemp()
    b2.save(os.path.join(d, "s"))
    check(np.array_equal(r1, r2) and getattr(b2, "event_share_stats", None) is None
          and not os.path.exists(os.path.join(d, "s", "event_anchors.json")),
          "A same starts, no counter, no anchors file")

    print("[event-rehearsal] B: the live shape (batch 1), fraction 0.5")
    b = filled(300)
    b.set_event_share(0.5)
    for _ in range(3):
        for _k in range(40):
            b.add(np.zeros(4, np.float32), 0, 0.0, False)
        b.note_event()
    rows = b._event_live()
    np.random.seed(1)
    calls, inside = 2000, 0
    drawn_ok = True
    for _ in range(calls):
        before = b.event_share_stats["drawn"]
        s = int(b.sample_sequences(1, L, terminal_fraction=0.0)["start_indices"][0])
        if b.event_share_stats["drawn"] > before:
            drawn_ok = drawn_ok and holds(b, s, rows)
        inside += holds(b, s, rows)
    st = b.event_share_stats
    rate = st["drawn"] / calls
    check(0.45 <= rate <= 0.55 and drawn_ok and st["noted"] == 3 and len(rows) == 3,
          f"B drawn/calls {rate:.3f}, every drawn window holds an anchor ({drawn_ok}); counters {st}")
    base = 3 * L / (b.size - L)
    check(inside / calls > 0.45 and inside / calls > 5 * base,
          f"B anchored windows {inside / calls:.3f} of draws against {base:.3f} by chance")

    print("[event-rehearsal] C: falsifier, a pool that ignores the anchors fails the containment check")
    orig = ReplayBuffer._event_pool
    ReplayBuffer._event_pool = lambda self, seq_len, valid: np.asarray(valid, dtype=np.int64)
    try:
        np.random.seed(2)
        bad = True
        for _ in range(400):
            before = b.event_share_stats["drawn"]
            s = int(b.sample_sequences(1, L, terminal_fraction=0.0)["start_indices"][0])
            if b.event_share_stats["drawn"] > before:
                bad = bad and holds(b, s, rows)
    finally:
        ReplayBuffer._event_pool = orig
    check(not bad, "C the broken pool draws windows without an anchor (the check catches it)")

    print("[event-rehearsal] D: no anchor -> the quota shrinks")
    b = filled(300)
    b.set_event_share(0.5)
    np.random.seed(3)
    out = b.sample_sequences(16, L, terminal_fraction=0.0)
    usable = set(int(x) for x in b._scan_valid_starts(L)[0])
    st = b.event_share_stats
    check(len(out["start_indices"]) == 16 and all(int(x) in usable for x in out["start_indices"]) and st["asked"] == 8
          and st["drawn"] == 0, f"D full batch, all usable, counters {st}")

    print("[event-rehearsal] E: an overwritten anchor is dropped")
    b = filled(500, cap=500)
    b.set_event_share(0.5)
    b.note_event()
    live0 = len(b._event_live())
    for _ in range(499):
        b.add(np.zeros(4, np.float32), 0, 0.0, False)
    live1 = len(b._event_live())
    b.add(np.zeros(4, np.float32), 0, 0.0, False)
    live2 = len(b._event_live())
    np.random.seed(4)
    b.sample_sequences(16, L, terminal_fraction=0.0)
    check(live0 == 1 and live1 == 1 and live2 == 0 and b.event_share_stats["drawn"] == 0,
          f"E live {live0} -> {live1} after 499 writes -> {live2} after the overwrite; drawn {b.event_share_stats['drawn']}")

    print("[event-rehearsal] F: anchors saved and restored with the replay")
    b = filled(700, cap=500)                       # a wrapped ring
    b.set_event_share(0.5)
    marks = []
    for k in range(5):
        for j in range(30):
            b.add(np.full(4, 1000.0 + k * 100 + j, np.float32), 0, 0.0, False)
        b.note_event()
        marks.append(float(1000.0 + k * 100 + 29))
    d = tempfile.mkdtemp()
    b.save(os.path.join(d, "s"))
    c = ReplayBuffer(capacity=500, obs_dim=4, action_dim=3)
    c.load(os.path.join(d, "s"))
    got = sorted(float(c.observations[r][0]) for r in c._event_live())
    check(got == marks, f"F restored anchors hold the same frames: {got}")
    b.save(os.path.join(d, "t"), max_transitions=60)   # keeps the newest 60 rows: the last two anchors
    c2 = ReplayBuffer(capacity=500, obs_dim=4, action_dim=3)
    c2.set_event_share(0.5)
    c2.load(os.path.join(d, "t"))
    got2 = sorted(float(c2.observations[r][0]) for r in c2._event_live())
    check(got2 == marks[-2:] and c2.event_share_stats["restored"] == 2, f"F a cut save keeps only its anchors: {got2}")
    plain = filled(100)
    plain.save(os.path.join(d, "u"))                 # a save with no anchors
    c2.load(os.path.join(d, "u"))
    check(c2._event_live() == [], "F loading a save without anchors clears the replaced rows' anchors")

    print("[event-rehearsal] G: multi-stream and the background sampler")
    import torch
    m = MultiStreamReplayBuffer(num_streams=2, capacity=4000, obs_dim=4, action_dim=3)
    for i in range(300):
        for s in range(2):
            m.add(np.zeros(4, np.float32), 0, 0.0, False, stream=s)
    m.set_event_share(0.5)
    m.note_event(1)
    for i in range(80):                         # an anchor on the newest row is not in a usable window until later writes
        for s in range(2):
            m.add(np.zeros(4, np.float32), 0, 0.0, False, stream=s)
    np.random.seed(6)
    m.sample_sequences(16, L, terminal_fraction=0.0)
    per = [s.event_share_stats["drawn"] for s in m.streams]
    bg = BackgroundSampler(buffer=m, batch_size=16, seq_len=L, device=torch.device("cpu"), terminal_fraction=0.0)
    bg.request(1)
    bg.get()
    for name in ("stop", "close", "shutdown"):
        if hasattr(bg, name):
            getattr(bg, name)()
            break
    per2 = [s.event_share_stats["drawn"] for s in m.streams]
    check(per == [0, 4] and per2[0] == 0 and per2[1] > per[1], f"G stream 1 only: direct {per}, after the background sampler {per2}")

    print("[event-rehearsal] H: importance weights with prioritized replay")
    b = filled(300)
    b.set_event_share(0.5)
    b.note_event()
    for _ in range(80):
        b.add(np.zeros(4, np.float32), 0, 0.0, False)
    np.random.seed(7)
    out = b.sample_sequences(16, L, prioritized=True, terminal_fraction=0.0)
    w = out["weights"].numpy()
    check(len(w) == 16 and np.isfinite(w).all() and (w > 0).all() and (w <= 1.0 + 1e-6).all() and b.event_share_stats["drawn"] > 0,
          f"H weights finite in (0, 1], drawn {b.event_share_stats['drawn']}")

    print("[event-rehearsal] J: an anchor on the newest row waits for later writes")
    b = filled(300)
    b.set_event_share(0.5)
    b.note_event()
    np.random.seed(8)
    b.sample_sequences(4, L, terminal_fraction=0.0)
    d0 = b.event_share_stats["drawn"]
    for _ in range(80):
        b.add(np.zeros(4, np.float32), 0, 0.0, False)
    b.sample_sequences(4, L, terminal_fraction=0.0)
    check(d0 == 0 and b.event_share_stats["drawn"] > 0, f"J drawn {d0} at once, {b.event_share_stats['drawn']} after 80 writes")

    print("[event-rehearsal] K: the cached pool follows the anchors")
    b = filled(300)
    b.set_event_share(0.5)
    b._ev_anchors.append((100, int(b._n_added)))
    vs = b._find_valid_starts(L, False)[0]
    p1 = set(b._event_pool(L, vs).tolist())
    b._ev_anchors.append((200, int(b._n_added)))
    b._ev_version = getattr(b, "_ev_version", 0) + 1          # what note_event does
    p2 = set(b._event_pool(L, vs).tolist())
    b.note_event()                                            # through the public path too
    p3 = b._event_pool(L, vs)
    check(p1 and all(93 <= x <= 100 for x in p1) and any(193 <= x <= 200 for x in p2) and p1 < p2 and len(p3) >= len(p2),
          f"K pool {len(p1)} -> {len(p2)} -> {len(p3)} starts as anchors are added")

    print("[event-rehearsal] I: wiring")
    src = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    import yaml
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "universal.yaml")))
    er = (cfg.get("world_model") or {}).get("event_rehearsal") or {}
    # GOV-030 AF-20 (2026-11-18) adds ONE more setter, anchors only (fraction 0.0: no world-model draw), for failure dreams
    check(src.count("set_event_share(") == 2 and src.count("self.replay_buffer.set_event_share(0.0, ") == 1
          and src.count('getattr(self.replay_buffer, "note_event"') == 1
          and src.count("replay/event_rehearsal:") == 1 and er.get("enabled") is False,
          f"I one setter, one anchor hook, one counters line; config off ({er})")

    print("[event-rehearsal] " + ("ALL PASS" if not FAILS else f"FAILED {len(FAILS)}"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
