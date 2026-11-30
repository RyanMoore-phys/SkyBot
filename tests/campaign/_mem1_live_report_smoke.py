"""Contracts for the live A/B of MEM-1 (GOV-025 section 15; owner, 2026-11-08: "Queue a live A/B of MEM-1 on main", option 2).

`tools/mem1_live_report.py` scores the A/B from the kept run logs, and its `check` holds the long stage unless the dry run shows the
share DRAWING rows in the real trainer (a dry-run check must ask for the effect, not only its log line: ASS-013 section 18). The
trainer prints MEM-1's counters once per segment, only when the share is on.

    PYTHONPATH=. python tests/campaign/_mem1_live_report_smoke.py

A. A synthetic stage where MEM-1 lowers the target error on every seed, with a noisy A/A twin, makes a claim (P-ML-1) and the
   instrument passes (P-ML-2).
B. FALSIFIER: the arm equal to the control (noise only) makes NO claim.
C. Rotated logs are read oldest first, so "the last 3 readings" are the newest; a target phase with fewer than 3 readings is
   not scored.
D. The dry-run check passes when the share drew, and fails when it drew nothing or its line is missing.
E. The trainer's telemetry lines (MEM-1, MEM-1b, the seam margin) each exist once, gated, in the format the report parses.
F. The margin A/B (`score_seam`, GOV-025 section 17 with Amendment 1): a lower error on every seed claims; instrument, cost and
   safety read; the tail-guard arm (section 18) is scored on its instrument (no splice, starts refused; the control splices).
The pair arm (GOV-025 section 15, Amendment 1) is scored in A and B, and the check's per-switch needs in D.
"""
import gzip
import os
import re
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import mem1_live_report as M  # noqa: E402


def write_run(stage, arm, seed, fresh, act=200.0, nds=None, phase="target", rotated=None, gz=True, xep=None, seam=None, tail=None):
    d = os.path.join(stage, "runs", f"{arm}_s{seed}", "results", phase)
    os.makedirs(d, exist_ok=True)
    lines = ["12:00:00 INFO x: doom stream 0: {'map': 'MAP29', 'damage_total': 40.0, 'hits_total': 3.0, 'deaths': 2, 'exits': 0}"]
    for f in fresh:
        lines.append(f"  infra/autoscale: HOLD (tiny x 8): x | fresh={f:.5f} train=0.01 gap=1.2 z=27 rr=18 vram=0.4 act_ms={act:.1f}")
        if nds:
            lines.append(f"  replay/new_data_share: calls={nds[0]} asked={nds[1]} drawn={nds[2]} pool={nds[3]} drawn_over_asked=0.9 "
                         "fraction=0.50 window_rows=8192")
        if xep:
            lines.append(f"  replay/cross_episode: calls={xep[0]} windows={xep[1]} crossing={xep[2]} starts={xep[3]}")
        if seam:
            lines.append(f"  replay/seam_margin: calls={seam[0]} windows={seam[1]} newer_than_default={seam[2]} margin=256")
        if tail:
            lines.append(f"  replay/tail_guard: calls={tail[0]} windows={tail[1]} stale_spliced={tail[2]} guarded={tail[3]} on={tail[4]}")
    body = "\n".join(lines) + "\n"
    p = os.path.join(d, "minecraft_skybot_run.log" + (".gz" if gz else ""))
    (gzip.open(p, "wt") if gz else open(p, "w")).write(body)
    if rotated is not None:
        old = "\n".join(f"  infra/autoscale: HOLD x | fresh={f:.5f} act_ms={act:.1f}" for f in rotated) + "\n"
        with gzip.open(os.path.join(d, "minecraft_skybot_run.log.1.gz"), "wt") as fh:
            fh.write(old)


def build(stage, gain):
    aa_noise = [0.03, -0.05, 0.04, -0.02, 0.01]
    for s in range(1, 6):
        b = 0.02
        write_run(stage, "mem1_base", s, [0.03, 0.025, b, b, b])
        write_run(stage, "mem1_base_aa", s, [0.03, 0.025] + [b * (1 + aa_noise[s - 1])] * 3)
        write_run(stage, "mem1_nds50", s, [0.03, 0.025] + [b / gain * (1 + 0.01 * s)] * 3, act=210.0, nds=(100, 400, 380, 9000))
        write_run(stage, "mem1_pair", s, [0.03, 0.025] + [b / gain * (1 - 0.01 * s)] * 3, act=212.0, nds=(100, 400, 380, 9000),
                  xep=(100, 800, 120, 140))


def main():
    n = 0
    with tempfile.TemporaryDirectory() as t:
        a = os.path.join(t, "a")
        build(a, gain=2.0)
        sc = M.score(M.load(a))
        assert sc["P-ML-1"]["claim"] is True, sc["P-ML-1"]
        assert sc["P-ML-2"]["met"] is True and sc["P-ML-3"]["met"] is True, (sc["P-ML-2"], sc["P-ML-3"])
        assert sc["P-ML-4"]["met"] is False
        assert sc["P-ML-5"]["claim"] is True and sc["P-ML-6"]["met"] is True and sc["P-ML-1"]["alpha"] == 0.025, sc["P-ML-5"]
        n += 1
        print("A. MEM-1 lower on every seed with a noisy A/A: claim, instrument and cost pass")

        b = os.path.join(t, "b")
        build(b, gain=1.0)
        sc = M.score(M.load(b))
        assert sc["P-ML-1"]["claim"] is False, sc["P-ML-1"]
        assert sc["P-ML-5"]["claim"] is False, sc["P-ML-5"]
        assert sc["P-ML-4"]["met"] is True
        n += 1
        print("B. FALSIFIER: an arm equal to the control makes no claim")

        c = os.path.join(t, "c")
        write_run(c, "mem1_base", 1, [0.5, 0.01], rotated=[0.9, 0.8, 0.7])
        r = M.read_phase(os.path.join(c, "runs", "mem1_base_s1", "results", "target"))
        assert r["fresh"] == [0.9, 0.8, 0.7, 0.5, 0.01], r["fresh"]
        write_run(c, "mem1_base", 2, [0.5, 0.4])
        got = M.load(c)
        assert 1 in got["mem1_base"] and 2 not in got["mem1_base"], got.keys()
        assert abs(got["mem1_base"][1]["score"] - (0.7 + 0.5 + 0.01) / 3) < 1e-9
        n += 1
        print("C. rotations read oldest first; last 3 are the newest; a short target phase is not scored")

        d = os.path.join(t, "d")
        write_run(d, "mem1_dry", 1, [0.03], nds=(10, 40, 36, 900), phase="target")
        assert M.check(d, "mem1_dry") == 0
        e = os.path.join(t, "e")
        write_run(e, "mem1_dry", 1, [0.03], nds=(10, 40, 0, 0), phase="target")
        assert M.check(e, "mem1_dry") == 1
        f = os.path.join(t, "f")
        write_run(f, "mem1_dry", 1, [0.03], nds=None, phase="target")
        assert M.check(f, "mem1_dry") == 1
        assert M.check(os.path.join(t, "none"), "mem1_dry") == 1
        g = os.path.join(t, "g")
        write_run(g, "pair_dry", 1, [0.03], nds=(10, 40, 36, 900), xep=(10, 80, 0, 0))
        assert M.check(g, "pair_dry", ("nds",)) == 0 and M.check(g, "pair_dry", ("nds", "xep")) == 1
        h = os.path.join(t, "h")
        write_run(h, "seam_dry", 1, [0.03], seam=(10, 80, 12))
        assert M.check(h, "seam_dry", ("seam",)) == 0
        write_run(h, "seam_zero", 1, [0.03], seam=(10, 80, 0))
        assert M.check(h, "seam_zero", ("seam",)) == 1
        n += 1
        print("D. the dry-run check passes only when the share drew rows and the reading exists")

        f2 = os.path.join(t, "seamab")
        noise = [0.03, -0.05, 0.04, -0.02, 0.01]
        for sd in range(1, 6):
            write_run(f2, "seam_base", sd, [0.03, 0.025, 0.02, 0.02, 0.02], tail=(50, 400, 3, 0, 0))
            write_run(f2, "seam_base_aa", sd, [0.03, 0.025] + [0.02 * (1 + noise[sd - 1])] * 3, tail=(50, 400, 2, 0, 0))
            write_run(f2, "seam_m256", sd, [0.03, 0.025] + [0.012 * (1 + 0.01 * sd)] * 3, act=201.0, seam=(50, 400, 90),
                      tail=(50, 400, 1, 0, 0))
            write_run(f2, "seam_tail", sd, [0.03, 0.025] + [0.02 * (1 + noise[(sd + 1) % 5])] * 3, act=200.5,
                      tail=(50, 400, 0, 77, 1))
        sc = M.score_seam(M.load(f2))
        assert sc["P-SM-1"]["claim"] is True and sc["P-SM-2"]["met"] is True and sc["P-SM-3"]["met"] is True, sc
        assert sc["P-SM-4"]["met"] is True and sc["P-SM-1"]["alpha"] == 0.025
        # the tail arm: same error as the control (no claim, as expected), instrument met, cost met
        assert sc["P-TG-1"]["claim"] is False and sc["P-TG-2"]["met"] is True and sc["P-TG-3"]["met"] is True, sc
        assert sc["P-TG-2"]["guard_per_seed"] == {1: True, 2: True, 3: True, 4: True, 5: True}
        assert sc["P-TG-4"]["met"] is True and abs(sc["P-TG-4"]["control_splice_share_median"] - 3 / 400) < 1e-12
        # the tail checks: guard ran, measurement seen; a guard arm that still spliced fails
        assert M.check(f2, "seam_tail", ("tail",)) == 0 and M.check(f2, "seam_m256", ("seam", "tailseen")) == 0
        write_run(f2, "seam_badtail", 1, [0.03], tail=(5, 40, 2, 9, 1))
        assert M.check(f2, "seam_badtail", ("tail",)) == 1
        # Amendment 2 (GOV-025 section 18): the guard must cut the spliced share to <= 1 % of the unguarded arm's, same seed.
        # The dry run's own numbers pass (1 of 57,431 against 335 of 47,103); a guard that cuts nothing fails.
        cut = os.path.join(t, "cut")
        write_run(cut, "seam_m256", 1, [0.03], seam=(9, 9, 9), tail=(56807, 47103, 335, 0, 0))
        write_run(cut, "seam_tail", 1, [0.03], tail=(56815, 57431, 1, 43968, 1))
        write_run(cut, "seam_weak", 1, [0.03], tail=(56815, 47103, 300, 43968, 1))
        assert M.check(cut, "seam_tail", ("tailcut",), ref="seam_m256") == 0
        assert M.check(cut, "seam_weak", ("tailcut",), ref="seam_m256") == 1
        assert M.check(cut, "seam_tail", ("tailcut",), ref=None) == 1
        n += 1
        print("F. the margin A/B: a lower error on every seed claims; instrument, cost and safety read from the counters")

    src = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    assert src.count('"  replay/new_data_share: calls=') == 1, "the telemetry line must exist exactly once"
    i = src.index('"  replay/new_data_share: calls=')
    gate = src.rfind("if getattr(self, \"_new_share\", (0.0, 0))[0] > 0.0:", 0, i)
    assert gate != -1 and i - gate < 900, "the telemetry line must be gated on the share being on"
    sample = ("  replay/new_data_share: calls=5 asked=20 drawn=18 pool=300 drawn_over_asked=0.900 fraction=0.50 window_rows=8192")
    m = M.NDS.search(sample)
    assert m and m.groups() == ("5", "20", "18", "300")
    fmt = re.search(r'print\(f"  replay/new_data_share: calls=\{_tot\[\'calls\'\]\} asked=\{_tot\[\'asked\'\]\} '
                    r'drawn=\{_tot\[\'drawn\'\]\} "', src)
    assert fmt, "the printed field order must match the report's parser"
    for name, rx in (("cross_episode", M.XEP), ("seam_margin", M.SEAM), ("tail_guard", M.TAIL)):
        assert src.count(f'"  replay/{name}: calls=') == 1, name
    assert M.XEP.search("  replay/cross_episode: calls=1 windows=2 crossing=3 starts=4")
    assert M.SEAM.search("  replay/seam_margin: calls=1 windows=2 newer_than_default=3 margin=256")
    assert M.TAIL.search("  replay/tail_guard: calls=1 windows=2 stale_spliced=3 guarded=4 on=1")
    n += 1
    print("E. the trainer prints MEM-1's counters once, gated on the share, in the parsed format")
    print(f"[_mem1_live_report_smoke] ALL PASS ({n} contracts)")


if __name__ == "__main__":
    main()
