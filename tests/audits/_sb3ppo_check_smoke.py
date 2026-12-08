"""Contracts for SkyBot-with-SB3-settings on the forced-visible maze (tools/reftest/sb3ppo_check.py and cue_wave.sbatch's
PPO=sb3 option; ASS-043 section 6.7; owner 2026-12-06: "go ahead with SkyBot on the maze using SB3's settings").

  A  The overlay: the PPO=sb3 block of cue_wave.sbatch, run in bash, gives JSON whose policy section carries every SB3
     setting and the arm suffix _sb3ppo; without PPO the policy additions are empty (the overlay unchanged).
  B  Dry EFFECT: probe rows with entropy_coef_eff 0.01, epochs_requested 4, minibatched, no KL stop, and the full overlay
     are the effect. Falsifiers, each failing alone: entropy 0.03 (M-1's), 10 epochs requested, one KL stop, an overlay
     missing logit_range.
  C  Score rule: last tenth above +0.5 in exactly 2 of 3 seeds holds; 1 of 3 does not; a rejected seed is incomplete.

Run:
    PYTHONPATH=. ./venv/bin/python tests/audits/_sb3ppo_check_smoke.py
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
import sb3ppo_check as M  # noqa: E402

FAILS = []


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def overlay_from_script(ppo):
    """Run cue_wave.sbatch's KLE and PPO blocks in bash and build the policy section as its OVL line does."""
    src = open(os.path.join(ROOT, "tools", "reftest", "cue_wave.sbatch")).read()
    block = src[src.index('KLE=${KLE:-}; POLX=""'):src.index("MODE=${MODE:-full}")]
    script = ('ARM=vis_lat\n' + block +
              'echo "$ARM"\necho \'{"policy":{"arch":"hybrid"\'"$POLX"\'}}\'\n')
    env = dict(os.environ)
    env.pop("KLE", None)
    env.pop("PPO", None)
    if ppo is not None:
        env["PPO"] = ppo
    out = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    lines = out.stdout.strip().splitlines()
    return out.returncode, lines[0] if lines else "", json.loads(lines[1]) if len(lines) > 1 else None


def plant(root, name, rows_kw=None, overlay=None, n=4):
    d = Path(root) / name
    d.mkdir(parents=True, exist_ok=True)
    pol = dict(M.SB3) if overlay is None else overlay
    (d / "overlay.json").write_text(json.dumps({"policy": pol}))
    rows = []
    for i in range(n):
        r = {"entropy_coef_eff": 0.01, "epochs_requested": 4.0, "minibatched": 1.0, "kl_stopped": 0.0,
             "approx_kl_mb_max": 0.02 if i else 1.5, "max_prob": 0.99}
        r.update((rows_kw or {}).get(i, {}))
        rows.append(r)
    (d / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def run(fn, root, read):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = fn(root, read)
    return rc, json.loads(buf.getvalue())


def ok_read(d, budget, seed, visible=False):
    return ({"last": 0.0, "first": 0.0}, [])


def main():
    # A
    rc_on, arm_on, ov_on = overlay_from_script("sb3")
    rc_off, arm_off, ov_off = overlay_from_script(None)
    rc_bad, _, _ = overlay_from_script("cleanrl")
    pol = (ov_on or {}).get("policy", {})
    keys_ok = all(pol.get(k) == v for k, v in M.SB3.items())
    check("A", rc_on == 0 and arm_on == "vis_lat_sb3ppo" and keys_ok
          and rc_off == 0 and arm_off == "vis_lat" and ov_off == {"policy": {"arch": "hybrid"}} and rc_bad == 2,
          f"PPO=sb3 -> arm {arm_on}, all SB3 keys {keys_ok}; unset -> {ov_off}; PPO=cleanrl refused rc {rc_bad}")

    # B
    r = tempfile.mkdtemp(); plant(r, "m1sdry_vis_lat_sb3ppo_s1")
    rc, o = run(M.dry, r, ok_read)
    fals = {}
    for name, kw in (("entropy_0.03", {"rows_kw": {2: {"entropy_coef_eff": 0.03}}}),
                     ("epochs_10", {"rows_kw": {1: {"epochs_requested": 10.0}}}),
                     ("kl_stop", {"rows_kw": {3: {"kl_stopped": 1.0}}}),
                     ("no_logit_key", {"overlay": {k: v for k, v in M.SB3.items() if k != "logit_range"}})):
        rr = tempfile.mkdtemp(); plant(rr, "m1sdry_vis_lat_sb3ppo_s1", **kw)
        fals[name] = run(M.dry, rr, ok_read)
    check("B", rc == 0 and o["effect"] and o["updates_mb_kl_above_1"] == 1
          and all(v[0] == 1 and not v[1]["effect"] for v in fals.values()),
          f"effect {o['effect']}; falsifiers effect {[(k, v[1]['effect']) for k, v in fals.items()]}")

    # C
    def reader(lasts, reject=()):
        def read(d, budget, seed, visible=False):
            if seed in reject:
                raise ValueError("incomplete tour")
            return ({"last": lasts[seed - 1], "first": 0.5}, [])
        return read
    r4 = tempfile.mkdtemp()
    for s in (1, 2, 3):
        plant(r4, f"m1s_vis_lat_sb3ppo_s{s}")
    rc4, o4 = run(M.score, r4, reader([0.51, 0.49, 0.9]))
    rc5, o5 = run(M.score, r4, reader([0.51, 0.5, 0.2]))
    rc6, o6 = run(M.score, r4, reader([0.9, 0.9, 0.9], reject=(3,)))
    check("C", rc4 == 0 and o4["holds"] and rc5 == 0 and not o5["holds"] and o5["passing_seeds"] == 1
          and rc6 == 1 and not o6["complete"] and not o6["holds"],
          f"2 of 3 holds {o4['holds']}; 1 of 3 {o5['holds']}; rejected seed complete {o6['complete']}")
    print(f"[sb3ppo-check] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
