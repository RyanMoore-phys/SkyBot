"""Contracts for the reader fixes from CodeRabbit's first review (PR #4; ASS-013 section 51). Each case sits EXACTLY on a
registered margin, where float arithmetic used to fail it, and each has a falsifier one count below the margin.

  A  d0b_check: P = 42/60, U = A = 30/60 (lifts exactly 0.20) EXPECTS PHYSICS; P = 42/60, U = 31/60 does not.
  B  wm_bench_reread.seed_verdict: support/gravity 0.85 vs untrained 0.65 (exactly 0.20 over) passes; 0.65 vs 0.50 fails.
  C  wm_bench_check.seed_verdict: P all 0.85 vs U all 0.65 is physics; hidden colour 0.60 vs 0.40 is holding; one count
     less (0.80 vs 0.65, 0.60 vs 0.45) is not.
  D  wm_bench_reread.RUN_NAME: `slots_s3`, `slots_s12` are runs; `slots_s3_oom_20261217`,
     `slots_s9_interrupted_restart_20261220`, `slots_s4_requeued_202612201200_r1` are kept folders, not runs.
  E  minigrid_check.read_run decides on unrounded rates: a last tenth of 18,000 of 20,001 successes (0.89996, which
     rounds to 0.9 at 4 places) is NOT learned; 18,001 of 20,001 is.
  F  wm_bench_habituate.event_verdict: n = 7 pairs, 6 trained vs 5 untrained positives (1/7 < 0.20) does not favour; at
     the registered n = 20, 4 over (exactly 0.20) still does, 3 over does not.
  G  wm_bench_habituate.merge refuses two parts whose habituation sets share a name but not their content (sha256).
  H  reach_plan_diag.model_check refuses a single episode (no shuffle is possible).
  I  (2nd review) wm_bench_d0c.passes_rule decides on counts: 63 vs 47 of 80 pairs (exactly 0.20 over; rounded shares
     0.787 - 0.588 = 0.199) passes; 63 vs 48 does not.
  J  (2nd review) merge refuses a part without a hab_sha256 (a read from before the digest).
  K  (2nd review) ppo_ref.train refuses --eval with a memory (sequence) learner instead of dropping it.
  L  (2nd review) the requeue archive name is unique per job: two requeues of one output name in the same second
     leave two archives side by side, neither nested in the other.

Run:
    PYTHONPATH=. ./venv/bin/python tests/devworld/_reader_margins_smoke.py
"""
from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "devworld"))
sys.path.insert(0, str(ROOT / "tools" / "reftest"))
sys.path.insert(0, str(ROOT))
import d0b_check as D0B  # noqa: E402
import minigrid_check as MG  # noqa: E402
import wm_bench_check as WBC  # noqa: E402
import wm_bench_habituate as HAB  # noqa: E402
import wm_bench_reread as RR  # noqa: E402

FAILS = []


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def d0b_seed(root: Path, p, u, a) -> dict:
    def probe(rate, untrained=False, clips="/x/d0b_clips_20261215.npz", restored=("world_model",)):
        ev = {e: {"voe_rate": rate, "mean_gap": rate - 0.5} for e in ("gravity", "permanence", "support", "all")}
        return {"pairs": 60, "untrained": untrained, "clips": clips, "restored": list(restored), "summary": ev}
    root.mkdir(parents=True)
    (root / "voe_probe_d0b.json").write_text(json.dumps(probe(p)))
    (root / "voe_probe_untrained_d0b.json").write_text(json.dumps(probe(u, untrained=True, restored=())))
    (root / "voe_probe_d0baa.json").write_text(json.dumps(probe(a, clips="/x/d0baa_clips_20261215.npz")))
    return D0B.seed_read(root)


def bench_rec(p_all, u_all, hid, hid0) -> dict:
    def ro(step, prim, hidden):
        return {"step": step, "d0b_primary": prim,
                "probe": {"hidden": hidden, "visible": {"colour_acc": 1.0}},
                "probe_pixels": {"visible": {"colour_acc": 1.0}, "hidden": {"colour_acc": 0.3}}}
    return {"done": True, "steps": 200, "model": "pixel",
            "readouts": [ro(0, {"all": u_all, "permanence": 0.5}, {"colour_acc": hid0, "speed_r2": 0.0}),
                         ro(200, {"all": p_all, "permanence": 0.9}, {"colour_acc": hid, "speed_r2": 0.5})]}


def main() -> int:
    tmp = Path(tempfile.mkdtemp())
    on = d0b_seed(tmp / "on", 42 / 60, 30 / 60, 30 / 60)
    off = d0b_seed(tmp / "off", 42 / 60, 31 / 60, 30 / 60)
    check("A", on["physics"] and not off["physics"],
          f"lifts exactly 0.20 -> physics {on['physics']} (float gap {42 / 60 - 30 / 60!r}); one count short -> {off['physics']}")

    def rr(t_sg, u_sg):
        mk = lambda sg, passes: {"shares": {"support": sg, "gravity": sg}, "perm": {"passes": passes}}
        return RR.seed_verdict(mk(t_sg, True), mk(u_sg, False))["physics"]
    check("B", rr(0.85, 0.65) and not rr(0.65, 0.50) and not rr(0.85, 0.70),
          f"0.85 vs 0.65 -> {rr(0.85, 0.65)}; 0.65 (below 0.70) -> {rr(0.65, 0.50)}; 0.85 vs 0.70 -> {rr(0.85, 0.70)}")

    v_on, v_off = WBC.seed_verdict(bench_rec(0.85, 0.65, 0.60, 0.40)), WBC.seed_verdict(bench_rec(0.80, 0.65, 0.60, 0.45))
    check("C", v_on["physics"] and v_on["holding"] and not v_off["physics"] and not v_off["holding"],
          f"on the margins: physics {v_on['physics']}, holding {v_on['holding']}; one count less: "
          f"{v_off['physics']}, {v_off['holding']}")

    runs = ["slots_s3", "slots_s12", "slotlat_s1"]
    kept = ["slots_s3_oom_20261217", "slots_s9_interrupted_restart_20261220", "slots_s4_requeued_202612201200_r1"]
    check("D", all(RR.RUN_NAME.fullmatch(r) for r in runs) and not any(RR.RUN_NAME.fullmatch(k) for k in kept),
          f"runs {[bool(RR.RUN_NAME.fullmatch(r)) for r in runs]}; kept {[bool(RR.RUN_NAME.fullmatch(k)) for k in kept]}")

    def mg(last_successes):
        d = tmp / f"mg_lstm_s{last_successes}"
        d.mkdir()
        (d / "summary.json").write_text(json.dumps({"memory": "lstm", "steps": 1000}))
        with open(d / "episodes.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["timesteps", "return"])
            for i in range(200010):                         # ten tenths of 20,001 episodes; only the last has successes
                ok = i >= 180009 and (i - 180009) < last_successes
                w.writerow([i + 1, 1.0 if ok else 0.0])
        return MG.read_run(d, "lstm", 1000)
    below, at = mg(18000), mg(18001)
    check("E", below["last"] < MG.LEARN_BAR and below["first_learned_tenth"] is None and at["first_learned_tenth"] == 9,
          f"18,000 of 20,001: last {below['last']:.6f} (shown {below['tenths'][-1]}), learned {below['first_learned_tenth']}; "
          f"18,001: learned at tenth {at['first_learned_tenth']}")

    def ev(n, t_pos, u_pos):
        base = {"readable": n, "insample_drop_twin": 1.0, "insample_drop_imp": 1.0, "aa_floor": 0.0}
        return HAB.event_verdict({**base, "n_pos": t_pos, "mean_D": 1.0}, {**base, "n_pos": u_pos, "mean_D": 0.0})["violation"]
    check("F", not ev(7, 6, 5) and ev(20, 18, 14) and not ev(20, 18, 15),
          f"n 7, 6 vs 5 -> {ev(7, 6, 5)}; n 20, 18 vs 14 -> {ev(20, 18, 14)}; 18 vs 15 -> {ev(20, 18, 15)}")

    parts = []
    for i, content in enumerate((b"set one", b"set two")):
        hab = tmp / f"h{i}" / "HAB.npz"
        hab.parent.mkdir()
        hab.write_bytes(content)
        rec = {"rule": "GOV-038 3.4.2 (P-C)", "steps": 10, "checks": [10], "batch": 8, "window": 4, "events": ["support"],
               "hab": "HAB.npz", "hab_sha256": HAB.file_sha256(str(hab)), "hab_meta": {}, "device": "cpu",
               "runs": {f"r{i}": {"support": {}}}}
        p = tmp / f"part{i}.json"
        p.write_text(json.dumps(rec))
        parts.append(str(p))
    try:
        HAB.merge(parts, ["r0", "r1"], ["support"])
        refused = False
    except SystemExit as e:
        refused = "hab_sha256" in str(e)
    check("G", refused, "two different sets both named HAB.npz are refused by content")

    import reach_plan_diag as RPD
    try:
        RPD.model_check(None, "cpu", np.zeros((1, 50, 64, 64, 3), np.uint8), np.zeros((1, 50, 2)), np.zeros((1, 50, 6)))
        h = False
    except ValueError as e:
        h = "at least 2 episodes" in str(e)
    check("H", h, "a single episode is refused before the shuffle")
    import wm_bench_d0c as D0C
    pr = lambda t, u: D0C.passes_rule({"pairs": 80, "n_pos": t}, {"pairs": 80, "n_pos": u})
    check("I", pr(63, 47) and not pr(63, 48) and not pr(55, 30),
          f"63 vs 47 -> {pr(63, 47)}; 63 vs 48 -> {pr(63, 48)}; 55 (below 0.70) -> {pr(55, 30)}")

    legacy = json.loads(Path(parts[0]).read_text())
    legacy.pop("hab_sha256")
    Path(parts[0]).write_text(json.dumps(legacy))
    try:
        HAB.merge([parts[0]], ["r0"], ["support"])
        j = False
    except SystemExit as e:
        j = "no hab_sha256" in str(e)
    check("J", j, "a part without a digest is refused")

    import ppo_ref as PR
    try:
        PR.train("delay_bandit", 256, 1, tempfile.mkdtemp(), memory="lstm", eval_episodes=5, log=lambda *_: None)
        k = False
    except ValueError as e:
        k = "--eval" in str(e)
    check("K", k, "eval with a memory learner is refused")

    import subprocess
    line = next(x for x in (ROOT / "tools" / "reftest" / "ppo_ref.sbatch").read_text().splitlines() if "_requeued_" in x)
    cmd = line.split("#")[0]
    w = tmp / "rq"
    w.mkdir()
    for job in ("101", "102"):
        (w / "run_s1").mkdir()
        (w / "run_s1" / "f.txt").write_text(job)
        subprocess.run(["bash", "-c", f'out={w}/run_s1; {cmd}'], check=True,
                       env={"SLURM_RESTART_COUNT": "1", "SLURM_JOB_ID": job, "PATH": "/usr/bin:/bin"})
    kept = sorted(x.name for x in w.iterdir())
    check("L", len(kept) == 2 and all("_requeued_" in x for x in kept) and all((w / x / "f.txt").exists() for x in kept),
          f"archives: {kept}")
    print(f"[reader-margins] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
