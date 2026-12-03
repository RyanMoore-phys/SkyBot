"""GOV-030 AF-20, dreams from important failures (owner, 2026-11-18: "start building the next phase and queue it"; ASS-034
Amendment 14). Mac-ok, a few seconds.

    PYTHONPATH=. python tests/world_model/_failure_dreams_smoke.py

WHY. GOV-030 6.1 / RES-018: rumination. Today every dream starts at a state drawn from the replay at random. With
dream_training.failure_dreams a share of each dream batch starts `lead` decisions BEFORE a moment SkyBot's own appraisal
recorded (AF-10 records; FL-3b's replay anchors), so the dream actor tries other actions from just before what went wrong.
Starts are drawn by salience (the record's own surprise z) x relevance to now (cosine of the start's h with the nearest
stream's acting h). The plan's contracts: weights 0 (the switch off) = today's dream starts; the seed counter matches the
weights.

Contracts:
  A  GEOMETRY: a failure window ENDS `lead` rows before its anchor; an anchor whose gap (window end .. anchor) holds an episode
     end is refused (the dream starts in the life of the failure), although its window alone is usable (the falsifier: only
     the gap check refuses it); a window that would start before row 0 is refused. A' on a full ring a window whose first
     row (plus the start cache's staleness) has been overwritten is refused (cold review 2026-11-18).
  B  OFF = TODAY: note_event's salience changes no world-model sample (same seed, same starts, with and without a salience);
     configs/universal.yaml ships failure_dreams disabled; the dream path reaches the failure starts only behind the switch.
  C  WEIGHTS: two candidates of equal salience, one relevant (cosine 1) and one not (cosine 0): the relevant one is drawn in
     >= 95 % of draws; falsifier: with the acting state hidden (relevance 1 for all) the split is about even. Salience alone:
     a candidate with 3 x the salience is drawn about 3 x as often at equal relevance.
  D  THE COUNTER MATCHES THE DRAW: `drawn` equals the rows replaced; at batch 1 and fraction 0.5 the ask is stochastically
     rounded (mean about 0.5, never always 0: MEM-1's int(1 x 0.5) = 0 lesson).
  E  NO LATCH: with no candidate the starts are returned unchanged, `no_pool` counts it, and the next call asks again.
  F  UNKNOWN SALIENCE (an anchor restored from disk): filled with the median of the known; all unknown -> 1. F' the
     multi-stream gather returns only anchored streams' windows, with their salience and the context length.
  G  REFUSALS: the switch needs affect.events and affect.appraisal (the anchor hook runs inside the appraisal) and the multi-stream replay (source scan of the messages and their guards).
"""
import os
import sys
import types

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from developmental_ai.core.developmental_loop import DevelopmentalAI  # noqa: E402
from developmental_ai.world_model.replay_buffer import MultiStreamReplayBuffer, ReplayBuffer  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def filled(n, cap=2000, dones=()):
    b = ReplayBuffer(capacity=cap, obs_dim=4, action_dim=3)
    for i in range(n):
        b.add(np.full(4, float(i), np.float32), i % 3, 0.0, i in dones)
    return b


def anchor_at(b, row, sal=None):
    """Anchor an already-written `row` (as note_event did right after it was written)."""
    if getattr(b, "_ev_anchors", None) is None:
        b.set_event_share(0.0, 1024)
    a = int(b._n_added) - ((int(b.position) - 1 - int(row)) % int(b.capacity))
    b._ev_anchors.append((int(row), a))
    if sal is not None:
        b._ev_sal = getattr(b, "_ev_sal", None) or {}
        b._ev_sal[a] = float(sal)


class FakeLoop:
    """Just what _failure_dream_starts reads; the 'world model' returns h = the window's observation, z = 2 x that."""

    def __init__(self, cands, h_now, fraction=0.5, candidates=4):
        self._fail_dreams = {"fraction": fraction, "lead": 8, "candidates": candidates, "context": 4}
        self._fail_stats = {"batches": 0, "asked": 0, "drawn": 0, "candidates": 0, "no_pool": 0, "relevance_sum": 0.0,
                            "salience_sum": 0.0}
        self.device = torch.device("cpu")
        self._ll = types.SimpleNamespace(rssm_state={"h": h_now}) if h_now is not None else None
        self._cands = cands
        outer = self

        class RB:
            def failure_candidates(rb, m, seq_len, lead, device):
                c = outer._cands
                if c is None:
                    return None
                return {"observations": c["h"][:, None, :].repeat(1, seq_len, 1), "actions": torch.zeros(len(c["h"]), seq_len, 3),
                        "salience": np.asarray(c["sal"], dtype=np.float64), "stream": np.zeros(len(c["h"]), dtype=np.int64)}

        class WM:
            def observe_sequence(wm, obs, act, pp, elapsed=None):
                return {"h": obs, "z": obs * 2.0}, {}
        self.replay_buffer = RB()
        self.world_model = WM()


def starts(b, d=3):
    return {"h": torch.zeros(b, d), "z": torch.zeros(b, d)}


def main():
    f = DevelopmentalAI._failure_dream_starts

    print("[failure-dreams] A: geometry")
    b = filled(300, dones={150})
    anchor_at(b, 200)          # window of 4 ends at 192, starts at 189: the same life
    anchor_at(b, 155)          # ends at 147; the death at row 150 lies between -> refused
    anchor_at(b, 9)            # would start at -2 -> refused
    st, _ = b.failure_starts(4, 8)
    usable_alone = bool(np.isin([155 - 8 - 3], np.asarray(b._find_valid_starts(4)[0])).all())
    check(list(st) == [189] and usable_alone,
          f"A starts {list(st)} (want [189]); the refused window is usable on its own, so only the gap check refuses it ({usable_alone})")
    C = 6000                                    # a full ring (the write-seam margin keeps the newest 4,164 starts out)
    full = filled(7000, cap=C)
    anchor_at(full, (full.position - 1 - 4300) % C)      # 4,300 rows old: its window is held
    anchor_at(full, (full.position - 1 - 5950) % C)      # 5,950 rows old: its first row + 64 stale writes reach the head
    stf, _ = full.failure_starts(4, 8)
    want = [((full.position - 1 - 4300) - 8 - 3) % C]
    s_old = ((full.position - 1 - 5950) - 8 - 3) % C
    old_listed = bool(np.isin([s_old], np.asarray(full._find_valid_starts(4)[0])).all())
    check([int(x) for x in stf] == want and old_listed,
          f"A' a full ring refuses a window within 64 writes of being overwritten: {[int(x) for x in stf]} (want {want}); "
          f"the scan alone still lists it ({old_listed})")

    print("[failure-dreams] B: off = today")
    b1, b2 = filled(300), filled(300)
    b1.set_event_share(0.0, 64)
    b2.set_event_share(0.0, 64)
    b1.note_event()
    b2.note_event(salience=4.2)
    np.random.seed(7)
    r1 = b1.sample_sequences(16, 8)["start_indices"]
    np.random.seed(7)
    r2 = b2.sample_sequences(16, 8)["start_indices"]
    import yaml
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "universal.yaml")))
    off = (cfg["dream_training"].get("failure_dreams") or {}).get("enabled") is False
    lsrc = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    gated = ('if getattr(self, "_fail_dreams", None) is not None:          # GOV-030 AF-20 (default off: not reached)\n'
             '                starting_states = self._failure_dream_starts(') in lsrc
    check(np.array_equal(r1, r2) and off and gated, f"B same starts with a salience ({np.array_equal(r1, r2)}); shipped off "
                                                     f"({off}); the dream path is gated ({gated})")

    print("[failure-dreams] C: weights")
    torch.manual_seed(0)
    np.random.seed(0)
    c = {"h": torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), "sal": [2.0, 2.0]}
    hits = sum(int(f(FakeLoop(c, torch.tensor([[1.0, 0.0, 0.0]]), 1.0, 2), starts(1), 1)["h"][0, 0] == 1.0) for _ in range(400))
    blind = sum(int(f(FakeLoop(c, None, 1.0, 2), starts(1), 1)["h"][0, 0] == 1.0) for _ in range(400))
    c3 = {"h": torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 1e-3]]), "sal": [3.0, 1.0]}
    first = sum(int(f(FakeLoop(c3, torch.tensor([[1.0, 0.0, 0.0]]), 1.0, 2), starts(1), 1)["h"][0, 2] == 0.0) for _ in range(800))
    ratio = first / max(1, 800 - first)
    check(hits >= 380 and 140 <= blind <= 260 and 2.2 <= ratio <= 4.0,
          f"C relevant drawn {hits}/400; blind {blind}/400 (about even); salience 3:1 -> ratio {ratio:.2f}")

    print("[failure-dreams] D: the counter matches the draw")
    c4 = {"h": torch.ones(8, 3), "sal": [1.0] * 8}
    fl = FakeLoop(c4, torch.ones(1, 3), fraction=0.5, candidates=4)
    out = f(fl, starts(4), 4)
    replaced = int((out["h"].abs().sum(-1) > 0).sum())
    asks = []
    for _ in range(400):
        fl1 = FakeLoop(c4, torch.ones(1, 3), fraction=0.5, candidates=4)
        f(fl1, starts(1), 1)
        asks.append(fl1._fail_stats["asked"])
    check(fl._fail_stats["drawn"] == replaced == 2 and 0.4 <= np.mean(asks) <= 0.6,
          f"D drawn {fl._fail_stats['drawn']} = replaced {replaced}; batch 1 at 0.5 asks {np.mean(asks):.2f} on average")

    print("[failure-dreams] E: no latch")
    fl = FakeLoop(None, torch.ones(1, 3), fraction=1.0)
    s0 = starts(2)
    o1 = f(fl, s0, 2)
    fl._cands = c4
    f(fl, starts(2), 2)
    check(o1 is s0 and fl._fail_stats["no_pool"] == 1 and fl._fail_stats["drawn"] == 2 and fl._fail_stats["asked"] == 4,
          f"E unchanged with no pool, then drawn on the next call: {fl._fail_stats}")

    print("[failure-dreams] F: unknown salience")
    c5 = {"h": torch.tensor([[1.0, 0.0, 0.0], [1.0, 1e-3, 0.0], [1.0, 0.0, 1e-3]]), "sal": [float("nan"), 2.0, 4.0]}
    seen = set()
    for _ in range(60):
        fl = FakeLoop(c5, torch.tensor([[1.0, 0.0, 0.0]]), fraction=1.0, candidates=3)
        f(fl, starts(1), 1)
        seen.add(round(fl._fail_stats["salience_sum"], 3))
    fl6 = FakeLoop({"h": torch.ones(2, 3), "sal": [float("nan"), float("nan")]}, torch.ones(1, 3), fraction=1.0, candidates=2)
    f(fl6, starts(1), 1)
    check(seen <= {2.0, 3.0, 4.0} and 3.0 in seen and abs(fl6._fail_stats["salience_sum"] - 1.0) < 1e-6,
          f"F a NaN reads the median 3 (salience drawn {sorted(seen)}); all unknown read 1 ({fl6._fail_stats['salience_sum']})")
    m = MultiStreamReplayBuffer(num_streams=2, capacity=500, obs_dim=4, action_dim=3)
    m.set_event_share(0.0, 64)
    for i in range(120):
        for k in range(2):
            m.add(np.full(4, float(i), np.float32), i % 3, 0.0, False, stream=k)
        if i in (60, 100):
            m.note_event(1, salience=5.0)
    cand = m.failure_candidates(8, 4, 8)
    check(cand is not None and set(cand["stream"].tolist()) == {1} and np.allclose(cand["salience"], 5.0)
          and tuple(cand["observations"].shape) == (2, 4, 4),
          f"F' the multi-stream gather: streams {None if cand is None else cand['stream'].tolist()}, "
          f"shape {None if cand is None else tuple(cand['observations'].shape)}")

    print("[failure-dreams] G: refusals")
    g1 = ("dream_training.failure_dreams needs affect.events and affect.appraisal" in lsrc
          and 'if not (_aff.get("events") and _aff.get("appraisal")):' in lsrc)
    g2 = "dream_training.failure_dreams needs the multi-stream replay" in lsrc
    check(g1 and g2, f"G refusals present ({g1}, {g2})")

    print("[failure-dreams] " + ("ALL PASS" if not FAILS else f"FAILED {len(FAILS)}"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
