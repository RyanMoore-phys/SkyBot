"""RF-0: the reward defect fixes of the cold audit (ASS-037 section 2.4).

Owner, 2026-11-27: "Fixing the known defects should come first so they don't mess with results from any runs."

Seven fixes, each behind its own default-OFF switch under the top-level `reward_fixes` block, plus one umbrella switch
`reward_fixes.rf0` that turns all seven on together (the A/B arm). Every switch off = byte-identical current behaviour.
Every fix is universal: no per-game branch, no engine read.

  episodic_scale       AU-01  episodic novelty divided by a LIFETIME scale (curiosity/episodic_novelty.py)
  imagination_outcome  AU-02  the imagination bonus pays U_outcome against a U_outcome baseline (WP-36 source + match)
  lp_gate_l3           GOV-024 7.10-7.12  learning-progress gate L3 (curiosity/learning_progress.py)
  rewind_boundary      AU-05  a stuck-watch rewind ends the PPO trace (core/developmental_loop.py _ppo_store, _rt_credit_step)
  lp_scale             AU-06  a paid learning-progress event scaled by the mean paid value, clipped at 1
  terminal_training    AU-03/04  terminal and reward windows drawn at batch 1; continue/reward heads trained on the death step
  shaping_plain        ASS-037 2.1  persistence and empowerment potentials as plain differences, reset at life boundaries

Each fix has an effect counter, printed once per segment by `segment_lines` (only when at least one fix is on, so a run
with all off logs exactly as before). Suite: tests/curiosity/_reward_fixes_rf0_smoke.py.
"""

from __future__ import annotations

from typing import Any, Dict, List

FIXES = ("episodic_scale", "imagination_outcome", "lp_gate_l3", "rewind_boundary", "lp_scale",
         "terminal_training", "shaping_plain")

EPISODIC_SCALE_HORIZON = 100_000   # scored views per stream before the lifetime mean becomes an EMA of that length


def _section(config) -> Dict[str, Any]:
    if config is None:
        return {}
    try:
        sec = config.get("reward_fixes", {}) or {}
    except AttributeError:
        return {}
    return dict(sec)


def resolve(config) -> Dict[str, bool]:
    """Which fixes are on: each its own switch, or all of them through `rf0`. Unknown keys are refused (a typo must not
    silently leave a fix off)."""
    sec = _section(config)
    known = set(FIXES) | {"rf0", "episodic_scale_horizon"}
    bad = sorted(k for k in sec if k not in known)
    if bad:
        raise ValueError(f"reward_fixes: unknown key(s) {bad}; known: {sorted(known)}")
    umbrella = bool(sec.get("rf0", False))
    return {k: bool(umbrella or sec.get(k, False)) for k in FIXES}


def episodic_horizon(config) -> int:
    return int(_section(config).get("episodic_scale_horizon", EPISODIC_SCALE_HORIZON))


def any_on(flags: Dict[str, bool]) -> bool:
    return any(bool(v) for v in (flags or {}).values())


def fingerprint_part(flags: Dict[str, bool]):
    """What the reward fingerprint adds: nothing while every fix is off (so today's fingerprints are unchanged), else the
    resolved flags (a policy trained on another reward must not resume as if nothing changed)."""
    return dict(sorted(flags.items())) if any_on(flags) else None


def _mean(s: float, n: int) -> float:
    return float(s) / n if n else 0.0


def segment_lines(loop) -> List[str]:
    """One `rf0/<fix>:` line per fix that is on, each from that fix's own cumulative effect counter."""
    flags = getattr(loop, "_rf0_flags", None) or {}
    out: List[str] = []
    if flags.get("episodic_scale"):
        st = getattr(getattr(loop, "_episodic", None), "rf_stats", None) or {}
        n = int(st.get("n", 0))
        out.append(f"  rf0/episodic_scale: scored={n} mean_paid={_mean(st.get('sum_new', 0.0), n):.4f} "
                   f"mean_old_scale={_mean(st.get('sum_old', 0.0), n):.4f}")
    if flags.get("imagination_outcome"):
        insts = [getattr(loop, "imagination_curiosity", None)] + list((getattr(loop, "_sc_imag", None) or {}).values())
        sts = [getattr(i, "rf_stats", None) for i in insts if i is not None]
        sts = [s for s in sts if s]
        p = sum(int(s["probes"]) for s in sts)
        out.append(f"  rf0/imagination_outcome: probes={p} "
                   f"mean_U_outcome={_mean(sum(s['sum_outcome'] for s in sts), p):.5f} "
                   f"mean_U_action={_mean(sum(s['sum_action'] for s in sts), p):.5f} "
                   f"baselines_matched={sum(int(s['baselines_matched']) for s in sts)}")
    cur = getattr(loop, "curiosity", None)
    if flags.get("lp_gate_l3"):
        st = getattr(cur, "rf_l3_stats", None) or {}
        out.append("  rf0/lp_gate_l3: " + " ".join(f"{k}={int(st.get(k, 0))}"
                                                     for k in ("decided", "paid", "drift_refused", "deferred")))
    if flags.get("lp_scale"):
        st = getattr(cur, "rf_scale_stats", None) or {}
        n = int(st.get("paid", 0))
        out.append(f"  rf0/lp_scale: paid={n} mean_new={_mean(st.get('sum_new', 0.0), n):.4f} "
                   f"mean_old={_mean(st.get('sum_old', 0.0), n):.4f}")
    if flags.get("rewind_boundary"):
        st = getattr(loop, "_rf0_rewind_stats", None) or {}
        out.append(f"  rf0/rewind_boundary: rewinds={int(st.get('rewinds', 0))} "
                   f"rows_cut={int(st.get('rows_cut', 0))}")
    if flags.get("terminal_training"):
        rb = getattr(loop, "replay_buffer", None)
        ss = list(getattr(rb, "streams", None) or ([rb] if rb is not None else []))
        qs = [getattr(s, "quota_stats", None) for s in ss]
        qs = [q for q in qs if q]
        q = {k: sum(int(x.get(k, 0)) for x in qs)
             for k in ("calls", "terminal_asked", "terminal_drawn", "reward_asked", "reward_drawn", "terminal_pool")}
        ts = getattr(getattr(loop, "world_model", None), "terminal_stats", None) or {}
        out.append("  rf0/terminal_training: " + " ".join(f"{k}={v}" for k, v in q.items())
                   + f" wm_windows={int(ts.get('windows', 0))} wm_terminal={int(ts.get('terminal', 0))}"
                   f" wm_trained={int(ts.get('trained', 0))} wm_errors={int(ts.get('errors', 0))}"
                   f" mean_cont_logit={_mean(ts.get('cont_logit_sum', 0.0), int(ts.get('trained', 0))):.3f}")
    if flags.get("shaping_plain"):
        es = getattr(getattr(loop, "infra", None), "rf_emp_stats", None) or {}
        ps = getattr(loop, "_rf0_persist_stats", None) or {}
        out.append(f"  rf0/shaping_plain: emp_plain_readings={int(es.get('plain_readings', 0))} "
                   f"emp_resets={int(es.get('resets', 0))} persist_steps={int(ps.get('steps', 0))} "
                   f"persist_nonzero={int(ps.get('nonzero', 0))} persist_sum={float(ps.get('sum', 0.0)):+.4f}")
    return out
