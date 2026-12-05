#!/usr/bin/env python3
"""Where does a trained brain keep the T-maze cue on its OWN path? (ASS-042 section 7; owner 2026-12-03: "keep working on
adjustments right now and do a and b"). Evaluation only: nothing here trains, and nothing in developmental_ai/ imports it.

    python3 tools/reftest/cue_otprobe.py RUN_DIR [--decisions 6144]

Why: cue_hprobe.py walks a FIXED path (5 "up" moves) so that the actions carry no cue. On that walk, ASS-042's `add` seed 3
holds no cue in h at the junction (0.545 against a floor of 0.553), yet it scores +0.71 with every episode reaching an end.
Its episodes take 9 to 20 steps where 8 suffice, so the open hypothesis is that it WRITES the cue into its own trajectory:
the cue frame (step 0) is on screen, the policy reads it, and a cue-dependent action changes what h receives. This tool lets
the brain play.

The brain is copied (without its replay) and resumed by the same harness the run used (brain_portability.runnable/build, the
run's own overlay), exactly as cue_hprobe.py does. Then it PLAYS INSIDE THE REAL LOOP (version 3, ASS-042 7.1): `ai.run(...)`,
the call brain_portability.leg makes, for `--decisions` decisions over both streams. Dry probes 1 and 2 re-implemented the
stepping body (option columns, the game's controller mask, the loop-assembled body sense) and still did not play the brain as
trained (+0.09, then -0.01, against +0.71). Two hooks only read: the loop's `_acting_latent` (h, z, zp and the maze's position
at every decision) and each maze's own `step` (the native action it received, and its own outcome). The brain keeps learning
while it plays, as in the last tenth it is compared with; the kept brain itself is untouched (a scratch copy plays).

At the FIRST arrival at the junction (5, 1), before the policy chooses there, it keeps h, z and (feed_probs on) zp, and the
native actions taken so far. Readings (the cue truth is the maze's own `cue` attribute, never an input):
    score, ends, correct          the brain's play: mean score, share reaching an end, share of ends that are right
    act_acc / act_floor           a linear probe of the cue from the action history before the junction (counts per action,
                                  prefix length, first action), against its shuffle floor (cue_hprobe.floor)
    first_action                  P(first action = k | cue), per cue: the direct trace of a cue-dependent first move
    h_acc / z_acc / zp_acc        the same probe on h, z, zp at the first arrival, each with its floor
    matched                       the most common action prefix: if both cues have at least MIN_MATCHED episodes on it, the
                                  h probe on those episodes alone (identical actions, so only memory proper can carry the cue)
INSTRUMENT CHECKS: the world model AND the policy were restored; at least MIN_JUNCTION episodes reached the junction.
Standard library + numpy + torch.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cue_hprobe as HP  # noqa: E402

JUNCTION = (5, 1)
NATIVE_ACTIONS = 5        # the maze's own actions (cue_tmaze_env: 0 no-op, 1 up, 2 down, 3 left, 4 right)
MIN_JUNCTION = 100
MIN_MATCHED = 20


def _row(t):
    return t[0].float().reshape(-1).cpu().numpy()


def play_live(ai, decisions):
    """The brain plays inside the REAL loop: `ai.run(...)`, the call brain_portability.leg makes, so every piece of loop
    state (option columns, the game's controller mask, the 473-wide body sense, the world model's one-step body memory) is
    the live one by construction (ASS-042 7.1: dry probes 1 and 2 re-implemented the stepping body and did not play the
    brain as trained). Two hooks only READ:
      * `_acting_latent` (called once per decision for all streams): each stream's h, z, zp at the decision, with the
        maze's position and step; a stream whose maze shows t == 0 has started a new episode;
      * each maze's own `step`: the NATIVE action it received (0..4) and, at the end, its own outcome.
    The brain keeps learning while it plays (PPO between segments, the world model as configured), as in training."""
    recs, cur, mazes = [], {}, {}
    orig = ai._acting_latent

    def maze_of(e):
        if e not in mazes:
            mz = HP.find_maze(ai._parallel_envs[e])
            mazes[e] = mz
            inner = mz.step

            def step(a, _e=e, _mz=mz, _inner=inner):
                ep = cur.get(_e)
                if ep is not None:
                    ep["acts"].append(int(a))
                out = _inner(a)
                if (out[2] or out[3]) and ep is not None:
                    ep["outcome"] = _mz.outcome if _mz.outcome in ("right", "wrong") else "truncated"
                    ep["score"] = {"right": 1.0, "wrong": -1.0}.get(ep["outcome"], 0.0)
                    ep["steps"] = int(_mz.t)
                    recs.append(ep)
                    cur[_e] = None
                return out
            mz.step = step
        return mazes[e]

    def hooked(rssm_state):
        lat = orig(rssm_state)
        n = int(rssm_state["h"].shape[0])
        for e in range(min(n, len(getattr(ai, "_parallel_envs", None) or []))):
            mz = maze_of(e)
            ep = cur.get(e)
            if int(mz.t) == 0 and (ep is None or ep["acts"]):
                ep = cur[e] = {"cue": 1 if mz.cue == "red" else 0, "acts": [], "junction": None,
                               "score": 0.0, "outcome": "open", "steps": 0, "stream": e}
            if ep is not None and ep["junction"] is None and tuple(mz.agent) == JUNCTION:
                ep["junction"] = {"t": int(mz.t), "prefix": list(ep["acts"]),
                                  "h": rssm_state["h"][e].float().reshape(-1).cpu().numpy(),
                                  "z": rssm_state["z"][e].float().reshape(-1).cpu().numpy(),
                                  "zp": (rssm_state["zp"][e].float().reshape(-1).cpu().numpy()
                                         if "zp" in rssm_state else None)}
        return lat
    ai._acting_latent = hooked
    ai.run(total_timesteps=int(decisions), verbose=0, log_interval=10 ** 9)
    play_live.mask_slots = [None if getattr(ai, "_stream_masks", None) is None or m is None else int(np.asarray(m).sum())
                            for m in (getattr(ai, "_stream_masks", None) or [])]
    return recs


def action_features(prefixes, n_act):
    """Counts per action, prefix length and the first action (one-hot) for each action history."""
    rows = []
    for p in prefixes:
        c = np.bincount(np.asarray(p, dtype=int), minlength=n_act)[:n_act].astype(float) if p else np.zeros(n_act)
        first = np.zeros(n_act)
        if p:
            first[int(p[0]) % n_act] = 1.0
        rows.append(np.concatenate([c, [float(len(p))], first]))
    return np.stack(rows)


def _probe(X, y):
    if X is None or len(y) < 10 or len(set(y.tolist())) < 2:
        return None, None
    return round(HP.cv_acc(X, y), 3), round(HP.floor(X, y), 3)


def analyse(recs, n_act):
    """Pure function of the play records (contract H tests it on planted records)."""
    n = len(recs)
    ends = [r for r in recs if r["outcome"] in ("right", "wrong")]
    J = [r for r in recs if r["junction"] is not None]
    out = {"episodes": n, "score": round(float(np.mean([r["score"] for r in recs])), 3) if n else None,
           "ends": round(len(ends) / n, 3) if n else None,
           "correct": round(sum(r["outcome"] == "right" for r in ends) / len(ends), 3) if ends else None,
           "mean_steps": round(float(np.mean([r["steps"] for r in recs])), 2) if n else None,
           "at_junction": len(J)}
    y = np.array([r["cue"] for r in J], dtype=int)
    prefixes = [r["junction"]["prefix"] for r in J]
    out["act_acc"], out["act_floor"] = _probe(action_features(prefixes, n_act) if J else None, y)
    for key in ("h", "z", "zp"):
        X = np.stack([r["junction"][key] for r in J]) if J and J[0]["junction"][key] is not None else None
        out[f"{key}_acc"], out[f"{key}_floor"] = _probe(X, y)
    fa = {}
    for c, name in ((1, "red"), (0, "blue")):
        firsts = [r["acts"][0] for r in recs if r["cue"] == c and r["acts"]]
        cnt = collections.Counter(firsts)
        fa[name] = {str(k): round(v / len(firsts), 3) for k, v in sorted(cnt.items())} if firsts else {}
    out["first_action"] = fa
    plen = [len(p) for p in prefixes]
    out["prefix_len"] = {name: (round(float(np.mean([l for l, c in zip(plen, y) if c == v])), 2) if (y == v).any() else None)
                         for v, name in ((1, "red"), (0, "blue"))}
    common = collections.Counter(tuple(p) for p in prefixes).most_common(1)
    matched = {"prefix": None, "n_red": 0, "n_blue": 0, "h_acc": None, "h_floor": None}
    if common:
        pref = common[0][0]
        M = [r for r in J if tuple(r["junction"]["prefix"]) == pref]
        ym = np.array([r["cue"] for r in M], dtype=int)
        matched.update(prefix=list(pref), n_red=int((ym == 1).sum()), n_blue=int((ym == 0).sum()))
        if matched["n_red"] >= MIN_MATCHED and matched["n_blue"] >= MIN_MATCHED:
            matched["h_acc"], matched["h_floor"] = _probe(np.stack([r["junction"]["h"] for r in M]), ym)
    out["matched"] = matched
    return out


def probe(run_dir, decisions):
    ov = json.load(open(os.path.join(run_dir, "overlay.json")))
    os.environ["PORT_OVERLAY"] = json.dumps(ov)
    seed = int(run_dir.rstrip("/").rsplit("_s", 1)[1])
    import brain_portability as BP
    scratch = tempfile.mkdtemp(prefix="otprobe_")
    try:
        root = os.path.join(scratch, "b")
        src = os.path.join(run_dir, "tour", "brain")
        if not os.path.isdir(os.path.join(src, "logs", "checkpoints")):
            raise RuntimeError(f"{src}: no kept brain (logs/checkpoints)")
        shutil.copytree(src, root, ignore=shutil.ignore_patterns("replay_buffer", "*.lock"))
        ai = BP.build(BP.runnable("ref_cue", root, seed=seed + 4343))
        resumed = list(getattr(ai, "_resumed_ok", None) or [])
        recs = play_live(ai, decisions)
        n_act = NATIVE_ACTIONS
        arch = str(getattr(ai.policy, "arch", ""))
        BP._close(ai)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    out = {"run": run_dir, "decisions": decisions, "restored": resumed, "policy_arch": arch, "n_act": n_act,
           "mask_slots": getattr(play_live, "mask_slots", None), "readings": analyse(recs, n_act)}
    # the resume record names the policy "policy" or "policy_full" (dry run 2026-12-03: ['world_model', ..., 'policy_full'])
    pol_ok = any(str(c) in ("policy", "policy_full") for c in resumed)
    out["instrument_ok"] = bool("world_model" in resumed and pol_ok   # lint: key-ok (this probe's own keys)
                                and out["readings"]["at_junction"] >= MIN_JUNCTION)
    return out


ARMS = (("hid_lat", (1, 2, 3)), ("hid_lat_aa", (1001, 1002, 1003)), ("hid_lat_fpadd", (1, 2, 3)),
        ("hid_lat_fpreplace", (1, 2, 3)))
LEARNERS = {("hid_lat_fpadd", 3): "P-T1", ("hid_lat_fpreplace", 2): "P-T2"}


def score(root, prefix="cuek"):
    """ASS-042 section 7's predictions over the 12 probes, each beside its own run's last tenth (cue_check.tenths)."""
    import cue_check as CC
    rows, verdict, missing = [], {}, []
    for arm, seeds in ARMS:
        for s in seeds:
            d = os.path.join(root, f"{prefix}_{arm}_s{s}")
            p = os.path.join(d, "otprobe.json")
            t = CC.tenths(CC.rows(d))
            if not os.path.exists(p) or t is None:
                missing.append(f"{arm}_s{s}")
                rows.append({"arm": arm, "seed": s, "missing": True})
                continue
            o = json.load(open(p))
            r = o["readings"]
            if r["score"] is None:
                missing.append(f"{arm}_s{s}: no play score")
            last = t["last"]
            row = {"arm": arm, "seed": s, "instrument_ok": o["instrument_ok"], "train_last": last, "play": r["score"],
                   "play_minus_train": None if last is None or r["score"] is None else round(r["score"] - last, 3),
                   "ends": r["ends"], "correct": r["correct"], "at_junction": r["at_junction"],
                   "act": (r["act_acc"], r["act_floor"]), "h": (r["h_acc"], r["h_floor"]), "z": (r["z_acc"], r["z_floor"]),
                   "zp": (r["zp_acc"], r["zp_floor"]), "first_action": r["first_action"], "prefix_len": r["prefix_len"],
                   "matched": r["matched"]}
            rows.append(row)
            key = LEARNERS.get((arm, s))
            if key:
                delta = row["play_minus_train"]
                t0 = bool(o["instrument_ok"] and delta is not None and abs(delta) <= 0.2)
                verdict[f"P-T0 {arm} s{s}"] = t0
                label = ("P-T1 add s3: cue in actions AND in h" if key == "P-T1"
                         else "P-T2 replace s2: cue in h, NOT in actions")
                if not t0:
                    verdict[label] = "not read (P-T0 failed)"
                    continue
                if any(r[k] is None for k in ("act_acc", "act_floor", "h_acc", "h_floor")):
                    missing.append(f"{arm}_s{s}: missing action or h reading")
                    continue
                # The source files report probe accuracy and floor to three decimals.
                action_gap = round(r["act_acc"] - r["act_floor"], 3)
                h_gap = round(r["h_acc"] - r["h_floor"], 3)
                action_matches = action_gap > 0.10 if key == "P-T1" else abs(action_gap) <= 0.10
                verdict[label] = h_gap > 0.10 and action_matches
    if missing:
        print(json.dumps({"rows": rows, "missing_readings": missing}, indent=1))
        return 1
    others = [x for x in rows if not x.get("missing") and (x["arm"], x["seed"]) not in LEARNERS]
    verdict["P-T3 (descriptive) non-learners play within 0.2 of their last tenth"] = \
        f"{sum(1 for x in others if x['play_minus_train'] is not None and abs(x['play_minus_train']) <= 0.2)} of {len(others)}"
    print(json.dumps({"rows": rows, "predictions": verdict}, indent=1))
    return 0


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ["--score"]:
        return score(argv[1], argv[2] if len(argv) > 2 else "cuek")
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--decisions", type=int, default=6144)
    a = ap.parse_args(argv)
    res = probe(a.run_dir, a.decisions)
    with open(os.path.join(a.run_dir, "otprobe.json"), "w") as f:
        json.dump(res, f, indent=1)
    r = res["readings"]
    print("OTPROBE " + json.dumps({"run": res["run"], "instrument_ok": res["instrument_ok"], "score": r["score"],
                                   "act_acc": r["act_acc"], "h_acc": r["h_acc"], "h_floor": r["h_floor"]}))
    return 0 if res["instrument_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
