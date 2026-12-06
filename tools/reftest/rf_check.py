#!/usr/bin/env python3
"""Reader for RES-019's tests T-2 to T-6 on the forced-visible maze (RES-019 section 6; ASS-043 section 6.8; owner
2026-12-06: "Do all of T-1 to T-6 in order of your recommended"). tools/reftest/cue_wave.sbatch, FORCED_WALK=1, TEL=1,
tree rf_20261206_code (m1_47f878f_code + the default-off switches), PFX rf (dry: rfdry). One setting per arm:

    T-2 nocap     runs/rf_vis_lat_nocap_s*       policy.logit_range 0
    T-4 mb256     runs/rf_vis_lat_mb256_s*       policy.minibatch_size 256, n_epochs 4
    T-5 nolat     runs/rf_vis_nolat_s*           policy.hybrid.latent false (array index 3-5)
    T-3 tanh      runs/rf_vis_lat_tanh_s*        policy.logit_bound_mode tanh
    T-6 advvalid  runs/rf_vis_lat_advvalid_s*    policy.adv_norm_scope valid

    python3 tools/reftest/rf_check.py RUNS_ROOT dry     # seed 1 of each arm, 4 segments
    python3 tools/reftest/rf_check.py RUNS_ROOT score   # seeds 1-3 of each arm, 16,384 decisions

EFFECT (dry and score), per arm: the overlay carries the arm's setting and telemetry.ppo_extra, every probe row carries
kl_pre (telemetry acting), and the switch acts on every update:
  nocap: overlay only (logit_range 0 makes _bound_logits return its input: no counter exists; the junction max_prob
         above the old cap is read, descriptive);   mb256: epochs_requested 4 and at most 8 minibatch steps;
  nolat: feat_dim 729 (the latent-free width of ASS-041's cue_vis_nolat runs; 1241 with the latent);
  tanh: logit_bound_mode 'tanh';   advvalid: adv_norm_scope 'valid' and adv_norm_rows below rows.
REGISTERED READING (score, written before any run): each seed by forced_check.read_run(..., visible=True) at 16,384
decisions; an arm HOLDS if its last tenth is above +0.5 in at least 2 of 3 seeds (ASS-043 6.1's bar).
DESCRIPTIVE per seed: flips (updates whose largest minibatch KL exceeds 3), updates with the junction at the old cap
(junction max_prob = 6 * max_prob - 5 at or above 0.9932: 5 of 6 rows are forced at 1.0), the largest junction
max_prob, F-4 (kl_pre mean and max), F-5 (encoder gradient: value-part over policy-part, mean; fraction of steps where
the actor clip binds).
Exit 0 when every arm's dry effect is present / every seed of every arm is read; 1 otherwise.
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

BAR = 0.5
CAP_JUNCTION = 0.9932
ARMS = {
    "nocap": ("vis_lat_nocap", {"logit_range": 0.0}),
    "mb256": ("vis_lat_mb256", {"minibatch_size": 256, "n_epochs": 4}),
    "nolat": ("vis_nolat", {}),
    "tanh": ("vis_lat_tanh", {"logit_bound_mode": "tanh"}),
    "advvalid": ("vis_lat_advvalid", {"adv_norm_scope": "valid"}),
}


def _f(r, k, default=None):
    try:
        return float(r.get(k))
    except (TypeError, ValueError):
        return default


def overlay_ok(arm: str, d: Path) -> bool:
    pol = json.loads((d / "overlay.json").read_text()).get("policy") or {}
    if not (pol.get("telemetry") or {}).get("ppo_extra"):
        return False
    if arm == "nolat" and (pol.get("hybrid") or {}).get("latent") is not False:
        return False
    return all(k in pol and pol[k] == v for k, v in ARMS[arm][1].items())


def acting(arm: str, rows: list) -> bool:
    if not rows or any(r.get("kl_pre") in (None, "None") for r in rows):
        return False
    if arm == "mb256":
        return all(_f(r, "epochs_requested") == 4.0 and (_f(r, "n_updates") or 99) <= 8 for r in rows)
    if arm == "nolat":
        return all(_f(r, "feat_dim") == 729.0 for r in rows)
    if arm == "tanh":
        return all(r.get("logit_bound_mode") == "tanh" for r in rows)
    if arm == "advvalid":
        return all(r.get("adv_norm_scope") == "valid" and (_f(r, "adv_norm_rows") or 1e9) < (_f(r, "rows") or 0)
                   for r in rows)
    return True                                  # nocap: the overlay is the evidence (see the docstring)


def stats(rows: list) -> dict:
    junc = [6 * (_f(r, "max_prob") or 0.0) - 5 for r in rows]
    mb = [_f(r, "approx_kl_mb_max") or 0.0 for r in rows]
    pre = [_f(r, "kl_pre") for r in rows if _f(r, "kl_pre") is not None]
    gv = [_f(r, "enc_grad_value_mean") for r in rows]
    gp = [_f(r, "enc_grad_policy_mean") for r in rows]
    ratio = [v / p for v, p in zip(gv, gp) if v is not None and p]
    clip = [_f(r, "actor_clip_bound_frac") for r in rows if _f(r, "actor_clip_bound_frac") is not None]
    return {"updates": len(rows), "flips_mb_kl_above_3": sum(k > 3 for k in mb), "max_minibatch_kl": max(mb or [0.0]),
            "updates_junction_at_old_cap": sum(j >= CAP_JUNCTION for j in junc),
            "junction_max_prob_max": round(max(junc or [0.0]), 4),
            "kl_pre_mean": st.mean(pre) if pre else None, "kl_pre_max": max(pre) if pre else None,
            "enc_grad_value_over_policy": st.mean(ratio) if ratio else None,
            "actor_clip_bound_frac": st.mean(clip) if clip else None}


def load_probe(d: Path) -> list:
    return [json.loads(l) for l in (d / "probe.jsonl").read_text().splitlines() if l.strip()]


def dry(root, read):
    out, ok = {"mode": "dry", "arms": {}}, True
    for arm, (name, _) in ARMS.items():
        d = Path(root) / f"rfdry_{name}_s1"
        try:
            read(d, 4 * 256, 1, visible=True)
            rows = load_probe(d)
            r = {"overlay_ok": overlay_ok(arm, d), "acting": acting(arm, rows), **stats(rows)}
            r["effect"] = bool(r["overlay_ok"] and r["acting"])
        except (OSError, ValueError, KeyError, TypeError) as e:
            r = {"error": repr(e), "effect": False}
        out["arms"][arm] = r
        ok &= r["effect"]
    out["all_effects"] = bool(ok)
    print(json.dumps(out, indent=1))
    return 0 if ok else 1


def score(root, read):
    out, complete = {"mode": "score", "arms": {}}, True
    for arm, (name, _) in ARMS.items():
        seeds, lasts = {}, []
        for s in (1, 2, 3):
            d = Path(root) / f"rf_{name}_s{s}"
            try:
                r, _ = read(d, 16384, s, visible=True)
                rows = load_probe(d)
                if not (overlay_ok(arm, d) and acting(arm, rows)):
                    raise ValueError("the arm's setting is not in the overlay or not acting on every update")
                r.update(stats(rows))
            except (OSError, ValueError, KeyError, TypeError) as e:
                seeds[s] = {"error": repr(e)}
                continue
            r["pass"] = r["last"] > BAR
            seeds[s] = r
            lasts.append(r["last"])
        a = {"seeds": seeds, "complete": len(lasts) == 3, "passing_seeds": sum(x > BAR for x in lasts)}
        a["holds"] = bool(a["complete"] and a["passing_seeds"] >= 2)
        complete &= a["complete"]
        out["arms"][arm] = a
    out["complete"] = bool(complete)
    out["holding_arms"] = [k for k, v in out["arms"].items() if v["holds"]]
    print(json.dumps(out, indent=1))
    return 0 if complete else 1


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] not in ("dry", "score"):
        print(__doc__)
        sys.exit(2)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from forced_check import read_run
    sys.exit((dry if sys.argv[2] == "dry" else score)(sys.argv[1], read_run))
