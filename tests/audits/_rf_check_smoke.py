"""Contracts for RES-019's T-2..T-6 reader (tools/reftest/rf_check.py) and cue_wave.sbatch's PPO / TEL options (owner
2026-12-06: "Do all of T-1 to T-6 in order of your recommended").

  A  The script: for each of nocap, mb256, tanh, advvalid with TEL=1 the bash block yields the arm suffix and exactly
     that setting plus telemetry.ppo_extra; TEL unset adds no telemetry; an unknown PPO value is refused (exit 2).
  B  Dry EFFECT: a planted run per arm with its counter right is the effect for every arm (exit 0). Falsifiers, each on
     its own: mb256 rows asking 10 epochs; nolat rows at width 1241; tanh rows reporting 'rescale'; advvalid rows using
     every row; rows with no kl_pre (telemetry off); an overlay without telemetry.ppo_extra.
  C  Score rule per arm: 2 of 3 above +0.5 holds, 1 of 3 does not, a rejected seed leaves the arm incomplete (exit 1).
  D  Junction readout: max_prob 0.99889 (junction rows at the old cap among 5 forced rows) counts as at the cap,
     0.99 does not; flips count minibatch KL above 3.

Run:
    PYTHONPATH=. ./venv/bin/python tests/audits/_rf_check_smoke.py
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "reftest"))
import rf_check as R  # noqa: E402

FAILS = []


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def script_overlay(ppo, tel):
    src = open(os.path.join(ROOT, "tools", "reftest", "cue_wave.sbatch")).read()
    block = src[src.index('KLE=${KLE:-}; POLX=""'):src.index("MODE=${MODE:-full}")]
    env = {k: v for k, v in os.environ.items() if k not in ("KLE", "PPO", "TEL")}
    if ppo:
        env["PPO"] = ppo
    if tel:
        env["TEL"] = "1"
    out = subprocess.run(["bash", "-c", "ARM=vis_lat\n" + block + 'echo "$ARM"\necho \'{"policy":{"a":1\'"$POLX"\'}}\'\n'],
                         env=env, capture_output=True, text=True)
    lines = out.stdout.strip().splitlines()
    return out.returncode, (lines[0] if lines else ""), (json.loads(lines[1])["policy"] if len(lines) > 1 else None)


OVL = {"nocap": {"logit_range": 0.0}, "mb256": {"minibatch_size": 256, "n_epochs": 4},
       "tanh": {"logit_bound_mode": "tanh"}, "advvalid": {"adv_norm_scope": "valid"}}


def row(arm, **kw):
    r = {"kl_pre": 0.001, "epochs_requested": 10.0, "n_updates": 64.0, "feat_dim": 1241.0, "logit_bound_mode": "rescale",
         "adv_norm_scope": "all", "adv_norm_rows": 512.0, "rows": 512.0, "max_prob": 0.99, "approx_kl_mb_max": 0.1,
         "enc_grad_value_mean": 0.2, "enc_grad_policy_mean": 0.1, "actor_clip_bound_frac": 0.5}
    r.update({"mb256": {"epochs_requested": 4.0, "n_updates": 8.0}, "nolat": {"feat_dim": 729.0},
              "tanh": {"logit_bound_mode": "tanh"}, "advvalid": {"adv_norm_scope": "valid", "adv_norm_rows": 86.0}}
             .get(arm, {}))
    r.update(kw)
    return r


def plant(root, prefix, arm, seed, rows=None, tel=True):
    name = R.ARMS[arm][0]
    d = Path(root) / f"{prefix}_{name}_s{seed}"
    d.mkdir(parents=True, exist_ok=True)
    pol = {"arch": "hybrid", "hybrid": {"latent": arm != "nolat"}, **R.ARMS[arm][1]}
    if tel:
        pol["telemetry"] = {"ppo_extra": True}
    (d / "overlay.json").write_text(json.dumps({"policy": pol}))
    rows = rows or [row(arm) for _ in range(4)]
    (d / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def run(fn, root, read):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = fn(root, read)
    return rc, json.loads(buf.getvalue())


def ok_read(d, budget, seed, visible=False):
    return ({"last": 0.0, "first": 0.0}, [])


def main():
    good = True
    for ppo, keys in OVL.items():
        rc, arm, pol = script_overlay(ppo, True)
        good &= rc == 0 and arm == f"vis_lat_{ppo}" and all(pol.get(k) == v for k, v in keys.items()) \
            and pol.get("telemetry") == {"ppo_extra": True}
    rc0, _, pol0 = script_overlay(None, False)
    rcb, _, _ = script_overlay("bogus", False)
    check("A", good and rc0 == 0 and pol0 == {"a": 1} and rcb == 2,
          f"each PPO value + TEL gives its setting and telemetry {good}; none -> {pol0}; bogus refused rc {rcb}")

    r = tempfile.mkdtemp()
    for arm in R.ARMS:
        plant(r, "rfdry", arm, 1)
    rc, o = run(R.dry, r, ok_read)
    fals = {}
    for name, arm, kw, tel in (("mb256_epochs10", "mb256", {"epochs_requested": 10.0}, True),
                               ("nolat_1241", "nolat", {"feat_dim": 1241.0}, True),
                               ("tanh_rescale", "tanh", {"logit_bound_mode": "rescale"}, True),
                               ("advvalid_all_rows", "advvalid", {"adv_norm_rows": 512.0}, True),
                               ("no_kl_pre", "nocap", {"kl_pre": None}, True),
                               ("overlay_no_tel", "nocap", {}, False)):
        rr = tempfile.mkdtemp()
        for a in R.ARMS:
            plant(rr, "rfdry", a, 1)
        plant(rr, "rfdry", arm, 1, rows=[row(arm), row(arm, **kw)], tel=tel)
        rc_, o_ = run(R.dry, rr, ok_read)
        fals[name] = (rc_, o_["arms"][arm]["effect"], o_["all_effects"])
    check("B", rc == 0 and o["all_effects"] and all(v == (1, False, False) for v in fals.values()),
          f"all effects {o['all_effects']}; falsifiers (rc, arm effect, all) {fals}")

    def reader(lasts, reject=()):
        def read(d, budget, seed, visible=False):
            if seed in reject:
                raise ValueError("incomplete tour")
            return ({"last": lasts[seed - 1], "first": 0.5}, [])
        return read
    r4 = tempfile.mkdtemp()
    for arm in R.ARMS:
        for s in (1, 2, 3):
            plant(r4, "rf", arm, s)
    rc4, o4 = run(R.score, r4, reader([0.51, 0.49, 0.9]))
    rc5, o5 = run(R.score, r4, reader([0.51, 0.5, 0.2]))
    rc6, o6 = run(R.score, r4, reader([0.9, 0.9, 0.9], reject=(2,)))
    check("C", rc4 == 0 and len(o4["holding_arms"]) == 5 and rc5 == 0 and o5["holding_arms"] == []
          and rc6 == 1 and not o6["complete"] and o6["holding_arms"] == [],
          f"2 of 3 holds in every arm {o4['holding_arms']}; 1 of 3 {o5['holding_arms']}; rejected seed complete {o6['complete']}")

    s = R.stats([row("nocap", max_prob=0.99889, approx_kl_mb_max=4.9), row("nocap", max_prob=0.99),
                 row("nocap", max_prob=0.99889)])
    check("D", s["updates_junction_at_old_cap"] == 2 and s["flips_mb_kl_above_3"] == 1
          and abs(s["junction_max_prob_max"] - 0.9933) < 2e-4 and abs(s["enc_grad_value_over_policy"] - 2.0) < 1e-9,
          f"at the cap {s['updates_junction_at_old_cap']} of 3; flips {s['flips_mb_kl_above_3']}; "
          f"junction max {s['junction_max_prob_max']}; value/policy encoder gradient {s['enc_grad_value_over_policy']}")
    print(f"[rf-check] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
