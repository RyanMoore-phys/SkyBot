#!/usr/bin/env python3
"""Where does a trained brain keep the T-maze cue on its OWN path? (ASS-042 section 7; owner 2026-12-03: "keep working on
adjustments right now and do a and b"). Evaluation only: nothing here trains, and nothing in developmental_ai/ imports it.

    python3 tools/reftest/cue_otprobe.py RUN_DIR [--episodes 400]

Why: cue_hprobe.py walks a FIXED path (5 "up" moves) so that the actions carry no cue. On that walk, ASS-042's `add` seed 3
holds no cue in h at the junction (0.545 against a floor of 0.553), yet it scores +0.71 with every episode reaching an end.
Its episodes take 9 to 20 steps where 8 suffice, so the open hypothesis is that it WRITES the cue into its own trajectory:
the cue frame (step 0) is on screen, the policy reads it, and a cue-dependent action changes what h receives. This tool lets
the brain play.

The brain is copied (without its replay) and resumed by the same harness the run used (brain_portability.runnable/build, the
run's own overlay), exactly as cue_hprobe.py does. Then, per episode, the trained policy acts as the live stepping body acts:

    reset -> observe the cue frame with a zero action -> repeat: feats = ai._acting_latent(state);
    a = ai.policy.select_action(frame, knowledge, feats=feats)  (a sample, as in training) -> step -> observe with a's one-hot

At the FIRST arrival at the junction (5, 1), before the policy chooses there, it keeps h, z and (feed_probs on) zp, and the
actions taken so far. Readings (the cue truth is the env's own `cue` attribute, never an input):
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
MAX_DECISIONS = 70        # the env truncates at 60 (cue_tmaze_env.MAX_STEPS); a margin, never reached
MIN_JUNCTION = 100
MIN_MATCHED = 20


def _row(t):
    return t[0].float().reshape(-1).cpu().numpy()


def choose(ai, obs, st):
    """One decision, made the way the live stepping body makes it (developmental_loop._collect_segment): the acting latent
    first; then, when the brain has an option executor, `option_executor.act` (it opens and continues skills; the policy
    head is wider than the primitive actions, 72 against 48 on this harness), else `policy.select_action`."""
    lat = ai._acting_latent(st)
    ai._act_latent = lat
    kfn = getattr(ai, "_current_knowledge_feature", None)
    kv = kfn() if callable(kfn) else None
    frame = np.asarray(obs, dtype=np.float32)
    ox = getattr(ai, "option_executor", None)
    if ox is None:
        a, _ = ai.policy.select_action(frame, knowledge=kv, feats=lat)
        return int(a)
    # act() walks every stream it was built for (num_envs, 2 on this harness): stream 0 is the probed one; the others get a
    # copy of its frame and latent, and their decisions are discarded.
    n = int(ox.num_envs)
    import torch
    lat_n = torch.cat([lat] * n, dim=0)
    ai._act_latent = lat_n
    preds = ai._predicates_batch(lat_n) if ox.gate_by_preconditions else None
    comp = None
    if ox.competence_floor > 0.0 and ai.broadcaster is not None and hasattr(ai.broadcaster, "competence"):
        cv = ai.broadcaster.competence.predict_all()
        names = getattr(ai.broadcaster, "slot_names", [])
        comp = {f"ach_{i:02d}_{nm}"[:64]: float(cv[i]) for i, nm in enumerate(names) if i < len(cv)}
        comp.update({i: float(cv[i]) for i in range(len(cv))})
    acts = ox.act([frame] * n, kv, ai.policy, ai.total_timesteps, predicates_per_env=preds, competence=comp,
                  proprio_per_env=None, feats_per_env=ai._feats_for_act(n))
    return int(acts[0])


def play(ai, episodes):
    """The brain plays `episodes` episodes of the maze it was built on. Returns one record per episode."""
    import torch
    maze = HP.find_maze(ai.env)
    wm = ai.world_model
    n_act = int(ai.action_dim)
    zero = torch.zeros(1, n_act, device=ai.device)
    ox = getattr(ai, "option_executor", None)
    if ox is not None:
        # The live loop installs each game's controller mask into the executor when it builds its streams
        # (developmental_loop._install_stream_masks), so decisions stay on the game's mapped slots. A probe that never runs a
        # segment must install it itself. Dry run 2026-12-03 (job 421, add seed 3) without it: first actions spread over
        # slots 0..46 of 48, play score +0.087 against the run's last tenth +0.707.
        from developmental_ai.environments.universal import find_attr
        m = find_attr(ai.env, "action_mask")
        if m is None:
            raise RuntimeError("the env exposes no controller action_mask: cannot act as the live loop acts")
        ox.stream_masks = [np.asarray(m, dtype=bool)] * int(ox.num_envs)
        play.mask_slots = int(np.asarray(m, dtype=bool).sum())
    recs = []
    with torch.no_grad():
        for _ in range(episodes):
            obs, info = ai.env.reset()
            if ox is not None:
                ox.clear_all(ai.total_timesteps)         # a new episode: no skill runs on from the last one
            cue = 1 if maze.cue == "red" else 0
            st = wm.rssm.initial_state(1, ai.device)
            o = torch.from_numpy(np.asarray(obs, dtype=np.float32)[None]).to(ai.device)
            st, _ = wm.rssm.observe_step(st, zero, wm.embed(o, ai._wm_proprio_batch([info], 1)))
            acts, at_j, score, outcome, steps = [], None, 0.0, "open", 0
            for t in range(MAX_DECISIONS):
                if at_j is None and tuple(maze.agent) == JUNCTION:
                    at_j = {"t": t, "prefix": list(acts), "h": _row(st["h"]), "z": _row(st["z"]),
                            "zp": (_row(st["zp"]) if "zp" in st else None)}
                a = choose(ai, obs, st)
                acts.append(a)
                obs, r, te, tr, info = ai.env.step(a)
                steps = t + 1
                if te or tr:
                    # the maze's own record (evaluator truth, never an input): the adapter reports a timeout as
                    # terminated, so te/tr and the shaped reward cannot tell a timeout from a wrong end
                    outcome = maze.outcome if maze.outcome in ("right", "wrong") else "truncated"
                    score = {"right": 1.0, "wrong": -1.0}.get(outcome, 0.0)
                    break
                onehot = torch.zeros(1, n_act, device=ai.device)
                onehot[0, a] = 1.0
                o = torch.from_numpy(np.asarray(obs, dtype=np.float32)[None]).to(ai.device)
                st, _ = wm.rssm.observe_step(st, onehot, wm.embed(o, ai._wm_proprio_batch([info], 1)))
            recs.append({"cue": cue, "acts": acts, "junction": at_j, "score": score, "outcome": outcome, "steps": steps})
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


def probe(run_dir, episodes):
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
        recs = play(ai, episodes)
        n_act = int(ai.action_dim)
        arch = str(getattr(ai.policy, "arch", ""))
        BP._close(ai)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    out = {"run": run_dir, "episodes": episodes, "restored": resumed, "policy_arch": arch, "n_act": n_act,
           "mask_slots": getattr(play, "mask_slots", None), "readings": analyse(recs, n_act)}
    # the resume record names the policy "policy" or "policy_full" (dry run 2026-12-03: ['world_model', ..., 'policy_full'])
    pol_ok = any(str(c) in ("policy", "policy_full") for c in resumed)
    out["instrument_ok"] = bool("world_model" in resumed and pol_ok   # lint: key-ok (this probe's own keys)
                                and out["readings"]["at_junction"] >= MIN_JUNCTION)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--episodes", type=int, default=400)
    a = ap.parse_args(argv)
    res = probe(a.run_dir, a.episodes)
    with open(os.path.join(a.run_dir, "otprobe.json"), "w") as f:
        json.dump(res, f, indent=1)
    r = res["readings"]
    print("OTPROBE " + json.dumps({"run": res["run"], "instrument_ok": res["instrument_ok"], "score": r["score"],
                                   "act_acc": r["act_acc"], "h_acc": r["h_acc"], "h_floor": r["h_floor"]}))
    return 0 if res["instrument_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
