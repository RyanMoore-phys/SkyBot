"""GOV-025 step 1 (owner, 2026-11-07: "Approve M1 and M2, build and queue step 1"): the replay-mix experiment's measurement and
scoring. Mac-ok, a second.

    PYTHONPATH=. python tests/environments/_replaymix_smoke.py

WHY. A local 2 x 2 found that a toured brain learns a new game slowly because its replay holds the old games, not because of
its weights (GOV-025 section 2.3). Step 1 repeats it on `main` at five seeds, records the price on the OLD games, and decides
whether MEM-1 is built next. These contracts pin the pieces the decision rests on, so a wrong measurement cannot pass as a result
(the `_v2` waves trained nothing and every suite passed, ASS-029 Result 5).

Contracts:
  A  ReplayMix (MEM-0c) counts the share of sampled sequences that start in rows written during the leg: a buffer with 150 old
     rows and 50 new, sampled 30 new + 70 old, reads 0.30; with the ring wrapped past the leg start it still counts by age, and
     a leg that wrote more than the capacity counts everything new. The sampler's batch is returned unchanged and restored after.
  B  The wave: 15 jobs = {frozenlake, cliffwalking} at the tour's leg length + frozenlake with a 3 x longer held-out leg, seeds
     1-5, portable, tour cartpole, acrobot, mountaincar.
  C  Scoring on synthetic waves: a planted dilution (the old replay makes the held-out game's end error 10 x worse, A/A noise
     5 %) meets P-RM-1a, P-RM-1b, P-RM-2 and the M2 gate; with NO effect the gate stays closed and no claim is made; an empty
     wave exits 1 (an empty measurement is a broken instrument).
"""
import json
import math
import os
import random
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import brain_portability as BP  # noqa: E402
import portability_wave as PW  # noqa: E402
import replaymix_report as RR  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


class Stream:
    def __init__(self, cap, size, pos):
        self.capacity, self.size, self.position, self._n_added = cap, size, pos, size      # as the real ring: only add() raises _n_added


class FakeBuffer:
    def __init__(self, streams):
        self.streams = streams
        self.next = None

    def sample_sequences(self, batch_size, seq_len, **kw):
        return {"start_indices": self.next, "observations": "unchanged"}


def fake_ai(buf):
    class A:
        replay_buffer = buf
    return A()


def write_wave(d, effect, noise, seeds=(1, 2, 3, 4, 5)):
    rng = random.Random(7)
    for var in ("frozenlake_std", "cliffwalking_std", "frozenlake_long"):
        for s in seeds:
            base = 0.004 * math.exp(rng.gauss(0, noise))
            ends = {"toured_noreplay": base * math.exp(rng.gauss(0, noise)), "fresh": base * math.exp(rng.gauss(0, noise)),
                    "toured_full": base * effect * math.exp(rng.gauss(0, noise)),
                    "toured_full_aa": base * effect * math.exp(rng.gauss(0, noise)),
                    "fresh_oldreplay": base * effect * math.exp(rng.gauss(0, noise))}
            r = {"held": var.split("_")[0], "seed": s, "learned": {"cartpole": 0.01}}
            for a, e in ends.items():
                r[a] = {"curve": [0.07, e], "old_end_over_learned": {"cartpole": 2.0 if a == "toured_noreplay" else 1.2},
                        "replay_mix": {"new_share": 1.0 if a in ("toured_noreplay", "fresh") else 0.25}, "matrix_ol": {}, "plasticity": {}}
            p = os.path.join(d, var, f"rm_s{s}")
            os.makedirs(p)
            json.dump(r, open(os.path.join(p, "result.json"), "w"))


def main():
    print("[replaymix] A: the batch's new-data share")
    buf = FakeBuffer([Stream(1000, 150, 150)])
    mix = BP.ReplayMix(fake_ai(buf))
    buf.streams[0].size, buf.streams[0].position, buf.streams[0]._n_added = 200, 200, 200          # 50 rows written during the leg: indices 150..199
    buf.next = np.array([[0, 150 + i % 50] for i in range(30)] + [[0, i % 150] for i in range(70)])
    out = buf.sample_sequences(100, 16)
    r = mix.close()
    check(abs(r["new_share"] - 0.30) < 1e-9 and out["observations"] == "unchanged" and getattr(buf.sample_sequences, "__name__", "") != "_wrap",
          f"A1 share {r['new_share']} (want 0.30); batch unchanged; sampler restored")
    wrap = FakeBuffer([Stream(100, 100, 90)])
    m2 = BP.ReplayMix(fake_ai(wrap))
    wrap.streams[0].position = 10; wrap.streams[0]._n_added += 20     # wrote 20 rows: 90..99 and 0..9
    wrap.next = np.array([[0, 95], [0, 5], [0, 50], [0, 89]])
    wrap.sample_sequences(4, 16)
    r2 = m2.close()
    check(abs(r2["new_share"] - 0.5) < 1e-9, f"A2 wrapped ring counts by age: {r2['new_share']} (want 0.5)")
    full = FakeBuffer([Stream(100, 100, 0)])
    m3 = BP.ReplayMix(fake_ai(full))
    full.streams[0].position, full.streams[0]._n_added = 50, 350      # 250 rows into a ring of 100: two whole turns and a half (GOV-038 3.26.1)
    full.next = np.array([[0, 3], [0, 60]])
    full.sample_sequences(2, 16)
    check(m3.close()["new_share"] == 1.0, "A3 a leg that wrote more than the capacity counts every row as new")

    print("[replaymix] B: the wave")
    js = PW.jobs("replaymix")
    var = sorted({j[0].split("/")[0] for j in js})
    longs = [j for j in js if j[0].startswith("frozenlake_long")]
    check(len(js) == 15 and var == ["cliffwalking_std", "frozenlake_long", "frozenlake_std"]
          and len(longs) == 5 and all(j[2].get("PORT_HELD_SEGS") == str(3 * int(PW.BASE["PORT_SEGS"])) for j in longs)
          and all(j[2].get("PORT_PORTABLE") == "1" and j[1][j[1].index("--order") + 1] == "cartpole,acrobot,mountaincar" for j in js),
          f"B 15 jobs, variants {var}, long legs 3 x, portable, the three-game tour")

    print("[replaymix] C: scoring")
    with tempfile.TemporaryDirectory() as t:
        dil = os.path.join(t, "dil")
        write_wave(dil, effect=10.0, noise=0.05)
        s = RR.score(RR.load(dil))
        check(s["P-RM-1a"]["claim"] and s["P-RM-1b"]["claim"] and s["P-RM-2"]["met"] and s["P-RM-3"]["met"] and s["P-RM-6"]["met"]
              and s["M2_gate"]["met"], f"C1 planted dilution: 1a {s['P-RM-1a']['claim']}, 1b {s['P-RM-1b']['claim']}, 2 {s['P-RM-2']['met']}, "
              f"3 {s['P-RM-3']['met']}, 6 {s['P-RM-6']['met']}, gate {s['M2_gate']['met']}")
        null = os.path.join(t, "null")
        write_wave(null, effect=1.0, noise=0.05)
        s0 = RR.score(RR.load(null))
        check(not s0["P-RM-1a"]["claim"] and not s0["P-RM-1b"]["claim"] and not s0["M2_gate"]["met"],
              "C2 no effect: no claim, the gate stays closed")
        rc_empty = RR.main([os.path.join(t, "nothing"), "--out", os.path.join(t, "r0", "rep")])
        rc_ok = RR.main([dil, "--out", os.path.join(t, "r1", "rep")])
        check(rc_empty == 1 and rc_ok == 0 and "P-RM-1a: MET" in open(os.path.join(t, "r1", "rep.md")).read(),
              f"C3 empty wave exits {rc_empty} (want 1); a real one {rc_ok} and writes the scored report")

    if FAILS:
        print(f"[replaymix] {len(FAILS)} FAILED")
        sys.exit(1)
    print("[replaymix] ALL PASS")


if __name__ == "__main__":
    main()
