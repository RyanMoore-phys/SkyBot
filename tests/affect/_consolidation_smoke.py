"""Contracts for GOV-030 Phase 3 step 3.2 (AF-11): developmental_ai/memory/consolidate.py and tools/consolidate_records.py.
Synthetic records with KNOWN structure; ASS-034 Amendment 9.

  A  CAUSAL KEPT, RANDOM FOLDED: a context that always leads to the same effect stays `active` and gains strength; a context
     that leads to random effects becomes a `kind` with NO instances kept.
  B  WRONG MEMORY DEMOTED: a memory planted with effect E, then met again with effect -E, is `demoted`. FALSIFIER: met again with
     E it stays `active`.
  C  FADING: a memory never met again fades after enough passes (instances dropped), while one met every pass does not.
  D  NEAR-DUPLICATES MERGE: slightly perturbed copies of one context join one memory and count as confirmations.
  E  THE TOOL: on a dump where causal records sit at true events and random ones do not, kept_share > dropped_share beyond its
     chance band, the run is deterministic, and the report loads back; a missing file exits 1.
  F  NO MODEL, NO PAY: the consolidator imports nothing of torch, the world model, an optimiser or the reward.

Run:
    PYTHONPATH=. python tests/affect/_consolidation_smoke.py
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import numpy as np  # noqa: E402
from developmental_ai.memory.consolidate import Consolidator  # noqa: E402
import consolidate_records as CR  # noqa: E402

FAILS = []
D = 16


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def main() -> int:
    print("[consolidation] GOV-030 AF-11")
    rng = np.random.default_rng(0)
    ctx = [rng.standard_normal(D) * 3 for _ in range(6)]
    eff = [rng.standard_normal(D) * 3 for _ in range(6)]
    c = Consolidator()
    causal, random_ = [], []
    for k in range(300):
        j = k % 6
        e = eff[j] if j < 3 else rng.standard_normal(D) * 3        # contexts 0-2 causal, 3-5 random
        i = c.add(k, ctx[j] + 0.05 * rng.standard_normal(D), e + 0.05 * rng.standard_normal(D))
        (causal if j < 3 else random_).append(i)
        if (k + 1) % 30 == 0:
            c.consolidate()
    st_c = {c.memories[i]["status"] for i in causal}
    st_r = {c.memories[i]["status"] for i in random_}
    inst_r = sum(len(c.memories[i]["instances"]) for i in set(random_))
    check("A", st_c == {"active"} and st_r == {"kind"} and inst_r == 0 and min(c.memories[i]["strength"] for i in causal) > 10,
          f"causal {st_c}, random {st_r}, instances kept of random {inst_r}")

    def planted(sign):
        cc = Consolidator()
        for k in range(40):                                        # background so standardisation is meaningful
            cc.add(k, rng.standard_normal(D) * 3, rng.standard_normal(D) * 3)
        x, e = ctx[0] * 2, eff[0] * 2
        i = cc.add(100, x, e)
        for k in range(4):
            cc.add(101 + k, x + 0.01 * rng.standard_normal(D), sign * e)
        return cc.memories[i]["status"]
    bad, good = planted(-1), planted(+1)
    check("B", bad == "demoted" and good == "active", f"contradicted -> {bad}; confirmed -> {good}")

    cc = Consolidator()
    for k in range(40):
        cc.add(k, rng.standard_normal(D) * 3, rng.standard_normal(D) * 3)
    lone = cc.add(50, ctx[1] * 2, eff[1] * 2)
    kept = cc.add(51, ctx[2] * 2, eff[2] * 2)
    for p in range(30):
        cc.add(60 + p, ctx[2] * 2 + 0.01 * rng.standard_normal(D), eff[2] * 2)
        cc.consolidate()
    check("C", cc.memories[lone]["status"] == "faded" and cc.memories[lone]["instances"] == [] and cc.memories[kept]["status"] == "active",
          f"never met again -> {cc.memories[lone]['status']}; met every pass -> {cc.memories[kept]['status']}")

    m = c.memories[causal[0]]
    check("D", len(set(causal)) == 3 and m["seen"] == 50 and m["confirm"] >= 45,
          f"3 causal contexts -> {len(set(causal))} memories; one seen {m['seen']} times, confirmed {m['confirm']}")

    with tempfile.TemporaryDirectory() as td:
        dp, rp = os.path.join(td, "a.jsonl"), os.path.join(td, "r.jsonl")
        with open(dp, "w") as fa, open(rp, "w") as fr:
            for k in range(300):
                j = k % 6
                fa.write(json.dumps({"t": k * 10, "s": 0, "g": "door", "ev": "door_open" if j < 3 else ""}) + "\n")
                e = eff[j] if j < 3 else rng.standard_normal(D) * 3
                fr.write(json.dumps({"stream": 0, "step": k * 10, "game": "door",
                                     "context": list(ctx[j] + 0.05 * rng.standard_normal(D)),
                                     "effect": {"latent_change": list(e), "consequence": None}}) + "\n")
        rc = CR.main(["--dump", dp, "--records", rp, "--out", td, "--pass-every", "30"])
        rep = json.load(open(os.path.join(td, "consolidate.json")))
        s = rep["score"]
        miss = CR.main(["--dump", os.path.join(td, "x"), "--records", rp, "--out", td])
        check("E", rc == 0 and s["beyond_chance"] and s["kept_share"] > 0.9 and s["dropped_share"] < 0.1 and rep["deterministic"] and rep["no_instances_outside_active"] and miss == 1,
              f"kept {s['kept_share']}, dropped {s['dropped_share']}, band {s['null_95']}, deterministic {rep['deterministic']}")

    src = open(os.path.join(ROOT, "developmental_ai", "memory", "consolidate.py")).read()
    code = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("#", '"')))
    check("F", all(x not in src for x in ("import torch", "from torch")) and "world_model" not in code.split('"""')[-1]
          and "reward" not in src and "optim" not in src,
          "the consolidator imports no torch, world model, optimiser or reward")
    print(f"[consolidation] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
