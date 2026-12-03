"""Contracts for the appraisal channels, MEASURED ONLY (GOV-030 Phase 2 step 2, AF-06; developmental_ai/affect/appraisal.py).

  A  SURPRISE: latent_surprise equals the hand-computed KL(posterior || prior), is >= 0, and is 0 when posterior == prior.
  B  CONTROL: on a newborn model control reads 0 (FiLM starts as the identity, so actions change nothing until learned);
     once the action pathway is not the identity, action_effect is exactly 0 when the alternative IS the taken action,
     above 0 when it differs, and leaves the global
     random stream exactly as it was (imagine_step samples; the measurement runs on a fork), with no gradient.
  C  LIFT AGAINST TRUTH: a channel that is higher at an event reads lift > 1 there; FALSIFIER: the same channel with the events
     placed at random reads lift near 1 (an instrument that always reports a lift is broken).
  D  CONSEQUENCE: None at a stream's first reading and after a break that is not a death; the difference of log v otherwise.
  E  RECORDS: the dump holds one row per stream per step with the channels and the truth; the summary line comes every
     report_every calls and the segment sums then restart.
  F  WIRING (source): the loop calls _appraisal_step in BOTH stepping bodies (count 2), right after the life-value step; the
     helper never writes `intrinsic` (it pays nothing); the novelty channel is captured once in the episodic helper; the game's
     truth is read only to label events; configs/universal.yaml has affect.appraisal: false.

Run:
    PYTHONPATH=. python tests/affect/_appraisal_smoke.py
"""
import json
import os
import re
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from developmental_ai.affect import appraisal as A  # noqa: E402

FAILS = []


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def main() -> int:
    print("[appraisal] GOV-030 AF-06")
    # ---- A
    torch.manual_seed(0)
    Sz, Cz = 4, 5
    post, pri = torch.randn(3, Sz * Cz), torch.randn(3, Sz * Cz)
    got = A.latent_surprise({"posterior_logits": post, "prior_logits": pri}, Sz, Cz)
    lp, lq = torch.log_softmax(post.view(3, Sz, Cz), -1), torch.log_softmax(pri.view(3, Sz, Cz), -1)
    ref = (lp.exp() * (lp - lq)).sum((-1, -2)).tolist()
    same = A.latent_surprise({"posterior_logits": post, "prior_logits": post}, Sz, Cz)
    check("A", all(abs(g - r) < 1e-5 for g, r in zip(got, ref)) and min(got) >= 0 and max(abs(x) for x in same) < 1e-6,
          f"KL {[round(g, 3) for g in got]} == hand {[round(r, 3) for r in ref]}; identical -> {[round(x, 7) for x in same]}")
    # ---- B
    from tools import rssm_size_experiment as X
    m, _, _ = X.build("tiny", 32, torch.device("cpu"), seed=0)
    rssm = m.rssm
    st = rssm.initial_state(2, torch.device("cpu"))
    st = {"h": torch.randn_like(st["h"]), "z": st["z"]}
    a = torch.zeros(2, X.ACTION_DIM)
    a[0, 1] = a[1, 2] = 1.0
    b = torch.zeros(2, X.ACTION_DIM)
    b[0, 3] = b[1, 4] = 1.0
    k_newborn = A.action_effect(rssm, st, a, b)          # an untrained FiLM is the identity: the action changes nothing yet
    with torch.no_grad():                                # stands in for a model that has learned its actions matter
        g = torch.Generator().manual_seed(5)
        for p_ in (rssm.film.parameters() if getattr(rssm, "film", None) is not None else rssm.gru_input_proj.parameters()):
            p_.add_(0.2 * torch.randn(p_.shape, generator=g))
    torch.manual_seed(42)
    k_same = A.action_effect(rssm, st, a, a.clone())
    k_diff = A.action_effect(rssm, st, a, b)
    after = torch.rand(1).item()
    torch.manual_seed(42)
    clean = torch.rand(1).item()
    check("B", max(abs(x) for x in k_same) < 1e-6 and min(k_diff) > 0 and after == clean,
          f"newborn {[round(x, 6) for x in k_newborn]} (identity FiLM: control reads 0 until learned); same action "
          f"{[round(x, 7) for x in k_same]}; different {[round(x, 4) for x in k_diff]}; RNG untouched {after == clean}")
    # ---- C
    rng = np.random.default_rng(1)
    T = 4000
    ev = np.where(rng.random(T) < 0.05, "door_open", "")
    s_val = np.where(ev == "door_open", 2.0, 1.0) + 0.1 * rng.standard_normal(T)
    ap = A.Appraisal(1, report_every=10 ** 9)
    for t in range(T):
        ap.step({"S": [float(s_val[t])]}, [str(ev[t])])
    lift = ap.summary()["events"]["door_open"]["S"]["lift"]
    ap2 = A.Appraisal(1, report_every=10 ** 9)
    ev_shuf = rng.permutation(ev)
    for t in range(T):
        ap2.step({"S": [float(s_val[t])]}, [str(ev_shuf[t])])
    lift2 = ap2.summary()["events"]["door_open"]["S"]["lift"]
    check("C", lift > 1.7 and abs(lift2 - 1.0) < 0.1, f"lift at the true event {lift:.2f}; events at random (falsifier) {lift2:.2f}")
    # ---- D
    ap = A.Appraisal(2)
    r = [ap.consequence(0, -1.0, False), ap.consequence(0, -1.5, False), ap.consequence(0, -1.2, True), ap.consequence(1, None, False)]
    check("D", r[0] is None and abs(r[1] + 0.5) < 1e-12 and r[2] is None and r[3] is None, f"{r}")
    # ---- G (ASS-034 Amendment 5): a death scores log v_min minus the dying life's last reading, and the respawn is a new life
    import math as _m
    fl = _m.log(0.002)
    ap = A.Appraisal(1)
    g = [ap.consequence(0, -1.0, False), ap.consequence(0, -1.1, False),
         ap.consequence(0, -0.2, False, True, fl),        # the death step: its latent is the respawn frame (log v -0.2)
         ap.consequence(0, -0.3, False), ap.consequence(0, -0.4, False)]
    ok_g = (g[0] is None and abs(g[1] + 0.1) < 1e-12 and abs(g[2] - (fl + 1.1)) < 1e-9 and g[2] < -4
            and g[3] is None and abs(g[4] + 0.1) < 1e-12)
    # falsifier: the first form (a death treated as an ordinary step) scored the death as a RISE of +0.9
    ap_old = A.Appraisal(1)
    old = [ap_old.consequence(0, x, False) for x in (-1.0, -1.1, -0.2)]
    check("G", ok_g and old[2] is not None and old[2] > 0, f"new {g}; old form at the death {old[2]}")
    # ---- E
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "aff.jsonl")
        ap = A.Appraisal(2, dump=path, report_every=3)
        lines = [ap.step({"S": [1.0, 2.0], "N": [0.5, None]}, ["", "pickup"]) for _ in range(6)]
        ap.close()
        rows = [json.loads(x) for x in open(path)]
    ok_e = (len(rows) == 12 and rows[1]["ev"] == "pickup" and "N" not in rows[1] and rows[0]["N"] == 0.5
            and [x is not None for x in lines] == [False, False, True, False, False, True] and ap.cnt["S"] == 0)
    check("E", ok_e, f"{len(rows)} rows; summary at calls {[i + 1 for i, x in enumerate(lines) if x]}: {lines[2]}")
    # ---- F
    loop = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    body = loop[loop.index("    def _appraisal_step("):loop.index("    def _life_policy_fn(")]
    import yaml
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "universal.yaml")))
    check("F0", "ap.consequence(i, logv[i], bool(broke[i]), bool(died[i]), _fl)" in body, "the loop passes the death and v_min")
    calls = loop.count("self._appraisal_step(latent, _rssm_prev, _ex_tensor, _obs_mi, dones, restarted, step_infos)")
    after_lv = len(re.findall(r"self\._life_value_step\(latent, rssm_state, intrinsic, dones, restarted, step_infos\)\n(?:\s*#.*\n)*\s*self\._appraisal_step\(", loop))
    check("F", calls == 2 and after_lv == 2 and "intrinsic" not in body and loop.count("self._aff_nov[i] = float(b or 0.0)") == 1
          and body.count("evaluator") == 1 and cfg["affect"]["appraisal"] is False,
          f"calls {calls}, after the life-value step {after_lv}; pays nothing; truth read once; default off")
    print(f"[appraisal] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
