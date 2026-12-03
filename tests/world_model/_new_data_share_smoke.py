"""GOV-025 MEM-1, the new-data share, and the revision-15 repairs (owner, 2026-11-07: "Stage the next revision, just explain
exact what is happening. Make sure to keep this well documented."). Mac-ok, a few seconds.

    PYTHONPATH=. python tests/world_model/_new_data_share_smoke.py

WHY. GOV-025 step 1 on `main` (mem_20261107_replaymix_wave, 5 seeds) found that a toured brain learns a new game 10 to 15 x
worse BECAUSE OF ITS OLD REPLAY, not its weights: the new game was 0.7 % (FrozenLake) and 18 % (CliffWalking) of the windows
the world model trained on. Two mechanisms (GOV-025 section 10): plain proportion (CliffWalking: its rows are a minority of
the buffer) and USABILITY (FrozenLake: its episodes are shorter than the 32-step training window, and a window that contains
an episode end anywhere but its last step is never sampled, so with any long-episode data in the buffer FrozenLake's rows are
almost never chosen; 0 and 14 of 224 possible windows in the local 2 x 2). MEM-1 addresses the first one only: a guaranteed
slice of every WORLD-MODEL batch from the newest rows, by age, with no game label. It does not change what counts as a usable
window, so it is predicted NOT to help FrozenLake (P-NS-5, the falsifier).

Contracts:
  A  Off is byte-identical: recent_fraction 0, or window 0, gives the same start indices from the same RNG state as a call
     without the arguments; no counters are created.
  B  On: a 300-row buffer with no episode ends, fraction 0.5, window 100, batch 16: every call has at least 8 starts whose age
     (rows since written) is <= 100; the counters record asked 8 and drawn 8 per call.
  C  The quota shrinks, it does not duplicate: when the newest rows have no usable window (an episode end every 5 rows), the
     share draws 0, the batch is still full size and every start is a usable window; asked > 0, drawn 0.
  D  The multi-stream buffer and the BackgroundSampler pass the share to every stream (each counts by its own age).
  E  With prioritized replay on, the importance weights are finite and in (0, 1].
  F  Wiring: the trainer passes the share at exactly the two world-model training paths (the direct loop and the
     BackgroundSampler), nowhere else; configs/universal.yaml ships it OFF.
  G  The harness: ReplayMix.usable counts the leg's usable windows (a short-episode leg has none); the `newshare` wave is 10
     jobs and `replaymix_relong` 3; a job removes its own half-written directories before it starts; the wave runner keeps a
     FINAL passed result after a restart and re-runs anything else.
  H  The checks read what the campaign's prune keeps: lp_detrend_check and compute_bench find the gzip copies in
     results/<phase>/ when devai/ is gone (both dry-run checks failed 'no run log' on 2026-11-07 on runs that had worked).
  J  The pool is computed fresh over the newest rows: rows written after the cached start scan (refreshed every 64 writes)
     are drawn. Found by the end-to-end check on 2026-11-07: with the cache, a 64-row leg was never sampled at all.
  I  Scoring (tools/newshare_report.py) on synthetic waves: a planted share effect in CliffWalking meets P-NS-1 and the MEM-1
     candidate gate; no effect makes no claim; an empty wave exits 1.
"""
import gzip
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

from developmental_ai.world_model.replay_buffer import (BackgroundSampler, MultiStreamReplayBuffer,  # noqa: E402
                                                        ReplayBuffer)

FAILS = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def filled(n, done_every=0, cap=2000):
    b = ReplayBuffer(capacity=cap, obs_dim=4, action_dim=3)
    for i in range(n):
        b.add(np.full(4, i / n, np.float32), i % 3, 0.0, bool(done_every and (i % done_every == done_every - 1)))
    return b


def ages(b, idx):
    return (int(b.position) - np.asarray(idx)) % int(b.capacity)


def main():
    L = 32
    print("[new_data_share] A: off is byte-identical")
    b = filled(300)
    np.random.seed(5)
    ref = b.sample_sequences(16, L)["start_indices"]
    np.random.seed(5)
    z0 = b.sample_sequences(16, L, recent_fraction=0.0, recent_window=100)["start_indices"]
    np.random.seed(5)
    w0 = b.sample_sequences(16, L, recent_fraction=0.5, recent_window=0)["start_indices"]
    check(np.array_equal(ref, z0) and np.array_equal(ref, w0) and getattr(b, "new_share_stats", None) is None,
          "A same indices with fraction 0 or window 0; no counters created")

    print("[new_data_share] B: on, the newest rows get their share")
    b = filled(300)
    np.random.seed(1)
    worst = 99
    for _ in range(20):
        idx = b.sample_sequences(16, L, recent_fraction=0.5, recent_window=100, terminal_fraction=0.0)["start_indices"]
        worst = min(worst, int((ages(b, idx) <= 100).sum()))
    st = b.new_share_stats
    check(worst >= 8 and st["asked"] == 160 and st["drawn"] == 160 and st["calls"] == 20,
          f"B at least 8 of 16 starts within the newest 100 rows in every call (worst {worst}); counters {st}")

    print("[new_data_share] C: no usable new window -> the quota shrinks")
    b = ReplayBuffer(capacity=2000, obs_dim=4, action_dim=3)
    for i in range(300):                                    # 250 rows of a long-episode game, then 50 of a 5-step one
        b.add(np.zeros(4, np.float32), 0, 0.0, bool(i >= 250 and i % 5 == 4))
    np.random.seed(2)
    out = b.sample_sequences(16, L, recent_fraction=0.5, recent_window=50, terminal_fraction=0.0)
    idx = out["start_indices"]
    usable = set(int(x) for x in b._scan_valid_starts(L)[0])
    st = b.new_share_stats
    check(len(idx) == 16 and all(int(x) in usable for x in idx) and st["asked"] == 8 and st["drawn"] == 0 and st["pool"] == 0,
          f"C batch {len(idx)}, all usable, counters {st}")

    print("[new_data_share] J: the pool sees rows the start cache has not caught up with")
    b = filled(300)
    np.random.seed(6)
    b.sample_sequences(16, L)                               # builds the start cache at 300 rows
    for i in range(50):                                     # 50 new rows: fewer than the cache's refresh (64)
        b.add(np.zeros(4, np.float32), 0, 0.0, False)
    stale = set(int(x) for x in b._find_valid_starts(L)[0])
    idx = b.sample_sequences(16, L, recent_fraction=0.5, recent_window=60, terminal_fraction=0.0)["start_indices"]
    newest = [int(x) for x in idx if ages(b, [x])[0] <= 60]
    check(len(newest) >= 8 and any(x not in stale for x in newest),
          f"J {len(newest)} starts within the newest 60 rows, {sum(x not in stale for x in newest)} of them absent from the stale cache")

    print("[new_data_share] D: multi-stream and the background sampler pass it through")
    import torch
    m = MultiStreamReplayBuffer(num_streams=2, capacity=4000, obs_dim=4, action_dim=3)
    for i in range(300):
        for s in range(2):
            m.add(np.zeros(4, np.float32), 0, 0.0, False, stream=s)
    np.random.seed(3)
    m.sample_sequences(16, L, recent_fraction=0.5, recent_window=100, terminal_fraction=0.0)
    per = [s.new_share_stats["drawn"] for s in m.streams]
    bg = BackgroundSampler(buffer=m, batch_size=16, seq_len=L, device=torch.device("cpu"), terminal_fraction=0.0,
                           recent_fraction=0.5, recent_window=100)
    bg.request(1)
    got = bg.get()
    for name in ("stop", "close", "shutdown"):
        if hasattr(bg, name):
            getattr(bg, name)()
            break
    per2 = [s.new_share_stats["drawn"] for s in m.streams]
    check(per == [4, 4] and per2 == [8, 8] and tuple(got["observations"].shape[:2]) == (16, L),
          f"D each stream drew its share: direct {per}, after the background sampler {per2}")

    print("[new_data_share] E: importance weights with prioritized replay")
    b = filled(300)
    np.random.seed(4)
    w = b.sample_sequences(16, L, prioritized=True, recent_fraction=0.5, recent_window=100)["weights"].numpy()
    check(np.isfinite(w).all() and (w > 0).all() and (w <= 1.0 + 1e-6).all(), f"E weights finite in (0, 1]: {w.min():.3f}..{w.max():.3f}")

    print("[new_data_share] F: wiring")
    src = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    import yaml
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "universal.yaml")))
    nds = (cfg.get("world_model") or {}).get("new_data_share") or {}
    check(src.count("recent_fraction=getattr(self, \"_new_share\"") == 2 and src.count("recent_fraction=") == 2
          and nds.get("enabled") is False,
          f"F two training paths pass it ({src.count('recent_fraction=')}); universal.yaml enabled={nds.get('enabled')}")

    print("[new_data_share] G: the harness")
    import brain_portability as BP
    import portability_wave as PW

    class A:
        pass
    a = A()
    b = filled(250)
    a.replay_buffer = b
    mix = BP.ReplayMix(a)
    for i in range(50):                                     # a 5-step-episode leg
        b.add(np.zeros(4, np.float32), 0, 0.0, i % 5 == 4)
    b.sample_sequences(4, L)
    r = mix.close()
    u = r.get("usable") or {}
    check(u.get("new_rows") == 50 and u.get("new_usable") == 0 and u.get("all_usable", 0) > 0,
          f"G1 a short-episode leg: {u}")
    ns, rl = PW.jobs("newshare"), PW.jobs("replaymix_relong")
    check(len(ns) == 10 and len(rl) == 3 and all(j[1][0] == "newshare" for j in ns)
          and all(j[2].get("PORT_HELD_SEGS") == str(3 * int(PW.BASE["PORT_SEGS"])) for j in rl),
          f"G2 newshare {len(ns)} jobs, relong {len(rl)} jobs with the long leg")
    with tempfile.TemporaryDirectory() as t:
        for k in ("tour", "toured_full"):
            os.makedirs(os.path.join(t, k, "x"))
        BP._clean_job_dir(t, ("toured_full",))
        check(not os.path.exists(os.path.join(t, "tour")) and not os.path.exists(os.path.join(t, "toured_full")),
              "G3 a job removes its own half-written brain directories")
        calls = []
        real = PW.run_child
        PW.run_child = lambda cmd, **kw: (calls.append(cmd) or (0, 1))
        try:
            d = os.path.join(t, "w")
            os.makedirs(os.path.join(d, "x", "done"))
            json.dump({"pass": True, "cmd": "newshare", "seconds": 5.0}, open(os.path.join(d, "x", "done", "result.json"), "w"))
            os.makedirs(os.path.join(d, "x", "partial"))
            json.dump({"pass": False, "cmd": "newshare"}, open(os.path.join(d, "x", "partial", "result.json"), "w"))
            PW.run(("x/done", ["newshare"], {}), d, sys.executable)
            PW.run(("x/partial", ["newshare"], {}), d, sys.executable)
        finally:
            PW.run_child = real
        prog = open(os.path.join(d, "progress.txt")).read()
        check(len(calls) == 1 and "x/done rc=0 result=yes skip" in prog,
              f"G4 a final passed result is kept after a restart ({len(calls)} job re-run)")

    print("[new_data_share] H: the checks read the pruned layout")
    import compute_bench as CB
    import lp_detrend_check as LC
    with tempfile.TemporaryDirectory() as t:
        for arm, det in (("x_on_s1", 7), ("x_off_s1", 0)):
            res = os.path.join(t, "runs", arm, "results", "target")
            os.makedirs(res)
            with gzip.open(os.path.join(res, "learning.jsonl.gz"), "wt") as f:
                f.write(json.dumps({"curiosity": {"evaluated": 10, "passed_sig": 1, "detrended": det}}) + "\n")
            with gzip.open(os.path.join(res, "minecraft_skybot_run.log.gz"), "wt") as f:
                f.write("INFO curiosity overlap: submitted 9 waits 8\ntrain_overlap ON\n")
        bad = LC.check(t, ["x_on:on", "x_off:off"])
        check(bad == [], f"H1 lp_detrend_check passes from the gzip copies ({bad})")
        bad2 = CB.check(t, ["x_on:overlap"])
        check(bad2 == [], f"H2 compute_bench check reads the gzip run log ({bad2})")

    print("[new_data_share] I: scoring")
    import newshare_report as NR

    def wave(d, effect):
        rng = random.Random(3)
        for held in ("cliffwalking", "frozenlake"):
            for s in range(1, 6):
                base = 0.004 * math.exp(rng.gauss(0, 0.05))
                e = effect if held == "cliffwalking" else 1.0
                ends = {"toured_full": base * 10, "toured_full_aa": base * 10 * math.exp(rng.gauss(0, 0.05)),
                        "toured_nds25_w256": base * 10 / e ** 0.5, "toured_nds50_w256": base * 10 / e,
                        "toured_nds50_w512": base * 10 / e ** 0.7, "toured_noreplay": base}
                r = {"held": held, "seed": s}
                for k, v in ends.items():
                    r[k] = {"curve": [0.07, v * math.exp(rng.gauss(0, 0.05))],
                            "old_end_over_learned": {"cartpole": 8.0 if k == "toured_noreplay" else 1.2},
                            "replay_mix": {"new_share": 0.6 if "nds50" in k else (1.0 if k == "toured_noreplay" else 0.18),
                                           "usable": {"new_usable_share": 0.01 if held == "frozenlake" else 0.2, "new_usable": 3},
                                           "new_data_share": {"asked": 100, "drawn": 10 if held == "frozenlake" else 100}}}
                p = os.path.join(d, f"{held}_std", f"ns_s{s}")
                os.makedirs(p)
                json.dump(r, open(os.path.join(p, "result.json"), "w"))
    with tempfile.TemporaryDirectory() as t:
        wave(os.path.join(t, "eff"), effect=8.0)
        sc = NR.score(NR.load(os.path.join(t, "eff")))
        check(sc["P-NS-1"]["claim"] and sc["P-NS-3"]["met"] and sc["P-NS-4"]["met"] and sc["P-NS-5"]["met"] and sc["P-NS-6"]["met"]
              and sc["P-NS-7"]["met"] and sc["MEM1_candidate"]["met"],
              "I1 planted effect: " + ", ".join(f"{k} {v.get('claim', v.get('met'))}" for k, v in sc.items()))
        wave(os.path.join(t, "null"), effect=1.0)
        s0 = NR.score(NR.load(os.path.join(t, "null")))
        check(not s0["P-NS-1"]["claim"] and not s0["P-NS-2"]["claim"] and not s0["MEM1_candidate"]["met"], "I2 no effect: no claim")
        rc = NR.main([os.path.join(t, "none"), "--out", os.path.join(t, "r", "rep")])
        check(rc == 1, f"I3 an empty wave exits {rc} (want 1)")

    print("[new_data_share] K: one window per stream (live: batch 8 over 8 streams), ASS-013 section 30")
    # The live dry run read asked=0 drawn=0 over 27,648 calls: int(1 x 0.5) = 0. Stochastic rounding: whole part plus one with
    # probability equal to the remainder. FALSIFIER of the old rule: with it, `asked` would stay 0 here.
    m8 = MultiStreamReplayBuffer(num_streams=8, capacity=4000, obs_dim=4, action_dim=3)
    for i in range(400):
        for s in range(8):
            m8.add(np.zeros(4, np.float32), 0, 0.0, False, stream=s)
    np.random.seed(9)
    for _ in range(500):
        m8.sample_sequences(8, L, recent_fraction=0.5, recent_window=200, terminal_fraction=0.0)
    asked = sum(s.new_share_stats["asked"] for s in m8.streams)
    drawn = sum(s.new_share_stats["drawn"] for s in m8.streams)
    windows = 500 * 8
    check(0.45 <= asked / windows <= 0.55 and drawn == asked,
          f"K {asked} of {windows} windows asked for ({asked / windows:.3f}, want ~0.5), {drawn} drawn")
    # a whole quota draws no random number: the same seed gives the same starts AND leaves the generator where it was
    b1, b2 = filled(300), filled(300)
    np.random.seed(4)
    x = b1.sample_sequences(16, L, recent_fraction=0.5, recent_window=100, terminal_fraction=0.0)["start_indices"]
    after1 = np.random.random()
    np.random.seed(4)
    y = b2.sample_sequences(16, L, recent_fraction=0.5, recent_window=100, terminal_fraction=0.0)["start_indices"]
    after2 = np.random.random()
    check(np.array_equal(x, y) and after1 == after2 and b1.new_share_stats["asked"] == 8,
          "K a whole quota (16 x 0.5 = 8) asks 8 with no extra random draw, as before")

    if FAILS:
        print(f"[new_data_share] {len(FAILS)} FAILED")
        sys.exit(1)
    print("[new_data_share] ALL PASS")


if __name__ == "__main__":
    main()
