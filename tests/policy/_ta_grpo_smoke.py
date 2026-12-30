"""RES-015 IMP-49 (owner 2026-11-21: "add TA-GRPO to RES-015 as a proposal. If you need to reconstruct some dependent parts then
please do so as long as your schedule the right tests, perform the right changes, and document everything"): the actor's
advantage from SEGMENT GROUPS instead of the critic (`policy.advantage.source: segment_group`, default `gae`;
StandaloneActorCritic._ta_segment_advantages), the `tagrpo` wave and tools/ta_grpo_report.py.

  A  DEFAULT UNCHANGED: no `advantage` and {"source": "gae"} give bit-identical weights after the same update; no TA counters;
     an unknown source is refused.
  B  EXACT SEGMENTS on a hand-built case (segment 4, horizon 6, min_group 2): the life age column written by store_transition
     restarts after a death; a segment's score stops at the life's end; a segment whose horizon window does not fit in the
     rollout is NOT scored, EVEN IF it died inside it (review 2026-11-21: that censoring biased scores toward dying); a group of
     one is NOT scored; the scored pair gets exactly +1 / -1. History pools earlier scores into the next call's groups (the group
     of one then has two equal members: FLAT, advantage 0, and NOT valid). A ragged age column falls back to the critic and is
     COUNTED (fallback 1), never silent.
  C  IT LEARNS WITHOUT A CRITIC, AND ITS NULL DOES NOT (falsifier): paid 1 per decision of action 1, segment-group PPO raises
     P(action 1) from about 0.5 to a mean above 0.85 over three seeds in 12 updates; the same with the segment advantages
     shuffled across the WHOLE rollout (diagnostic.shuffle_scope "all", among scored rows) stays at a mean below 0.62.
  D  THE ACTOR NO LONGER READS THE CRITIC, THE CRITIC STILL TRAINS: two rollouts that differ only in the stored values give a
     bit-identical actor under segment_group and a different critic; under gae the actors differ (the falsifier of the contract).
  E  WIRING: the loop passes policy.advantage; configs/universal.yaml declares source gae; the harness records `ta_grpo`; the
     `tagrpo` wave has 40 jobs (4 arms x seeds 21-30), the A/A twin at seed + 1000, the segment switch only on the two TA arms,
     the diagnostic (whole-rollout shuffle) only on the null, pain and fear paid in every arm.
  F  THE REPORT: on a planted wave (tagrpo dies least, the null most) P-TG-1 and P-TG-2 are met; a TA job without counters, and
     a null that never shuffled, are INVALID and P-TG-1 fails; a control job that ran the segment advantage is INVALID.
  G  WHY THE NULL SHUFFLES THE WHOLE ROLLOUT (found 2026-11-21, RES-015 PF-20): a within-stream shuffle keeps each stream's MEAN
     advantage, so on a rollout where one stream chose the paid action and was paid, the shuffled advantages still correlate with
     the action (r = 1 here); the whole-rollout shuffle does not (|r| < 0.5). Witness kept: the stream scope stays the default.

Run:
    PYTHONPATH=. python tests/policy/_ta_grpo_smoke.py
"""
import json
import os
import sys
import tempfile
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from developmental_ai.policy.actor_critic import StandaloneActorCritic  # noqa: E402
import portability_wave as PW  # noqa: E402
import ta_grpo_report as TR  # noqa: E402

FAILS = []


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def policy(**kw):
    torch.manual_seed(0)
    kw.setdefault("learning_rate", 3e-3)
    return StandaloneActorCritic(obs_dim=8, action_dim=2, hidden_dim=32, **kw)


def fill(p, n=256, seed=0, values=None, life=40):
    """Two streams, a death every `life` decisions, paid 1 for action 1; actions drawn by the policy itself."""
    g = np.random.default_rng(seed)
    for i in range(n):
        o = g.standard_normal(8).astype(np.float32)
        a, info = p.select_action(o)
        s = i % 2
        k = i // 2
        p.store_transition(o, int(a), float(a == 1), (k % life) == life - 1, float(info["log_prob"]),
                           float(values[i]) if values is not None else float(info["value"]), stream=s)


def weights(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def p_one(p):
    g = np.random.default_rng(99)
    with torch.no_grad():
        o = torch.as_tensor(g.standard_normal((256, 8)).astype(np.float32), device=p.device)
        lg = p.actor.action_head(p.actor.shared(p._augment(p._encode(o), None, None)))
        return float(torch.softmax(lg, -1)[:, 1].mean())


def main() -> int:
    print("[ta-grpo] RES-015 IMP-49")
    # A
    pa, pb = policy(), policy(advantage={"source": "gae"})
    for p in (pa, pb):
        torch.manual_seed(1)
        fill(p, seed=1)
        torch.manual_seed(2)
        p.train_step(n_epochs=4)
    refused = False
    try:
        policy(advantage={"source": "nope"})
    except AssertionError:
        refused = True
    check("A", same(weights(pa.actor), weights(pb.actor)) and same(weights(pa.critic), weights(pb.critic))
          and pa.ta_stats is None and pb.ta_stats is None and refused,
          f"default and explicit gae identical; no counters; unknown source refused {refused}")

    # B
    p = policy(advantage={"source": "segment_group", "segment": 4, "horizon": 6, "min_group": 2, "bins": 3, "history": 0})
    for i, d in enumerate([0, 0, 0, 0, 1, 0, 0, 0, 0, 0]):
        p.store_transition(np.zeros(8, np.float32), 0, 0.0, bool(d), 0.0, 0.0, stream=0)
    ages_written = list(p.rollout_age)
    st = np.array([0] * 10 + [1] * 8)
    ages = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4] + list(range(8)))
    dones = np.zeros(18, np.float32)
    dones[4] = 1
    rew = np.array(list(range(10)) + [1] * 8, np.float32)
    adv, valid = p._ta_segment_advantages(rew, dones, st, ages)
    want_valid = np.zeros(18, bool)
    want_valid[0:4] = want_valid[10:14] = True
    want_adv = np.zeros(18)
    want_adv[0:4], want_adv[10:14] = 1.0, -1.0
    pc = policy(advantage={"source": "segment_group", "segment": 4, "horizon": 6, "min_group": 2, "bins": 3, "history": 0})
    d2 = np.zeros(18, np.float32)
    d2[4], d2[8] = 1, 1                              # a second death at row 8: the segment 5-8 dies 4 rows before the rollout ends
    _, v2 = pc._ta_segment_advantages(rew, d2, st, np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 0] + list(range(8))))
    cens_ok = not v2[5:9].any()
    pf = policy(advantage={"source": "segment_group"})
    torch.manual_seed(3)
    fill(pf, seed=3)
    pf.rollout_age.pop()                             # ragged: the update must fall back AND say so
    pf.train_step(n_epochs=1)
    fb_ok = pf.ta_stats["fallback"] == 1
    ph = policy(advantage={"source": "segment_group", "segment": 4, "horizon": 6, "min_group": 2, "bins": 3, "history": 64})
    ph._ta_segment_advantages(rew, dones, st, ages)
    g1 = ph.last_ta["group_n_mean"]
    ph._ta_segment_advantages(rew, dones, st, ages)
    g2 = ph.last_ta["group_n_mean"]
    check("B", ages_written == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4] and np.array_equal(valid, want_valid) and np.allclose(adv, want_adv)
          and p.last_ta["segments"] == 6 and p.last_ta["segments_scored"] == 2 and g1 == 2 and abs(g2 - 10 / 3) < 1e-9
          and ph.last_ta["segments_flat"] == 1 and cens_ok and fb_ok,
          f"ages {ages_written}; valid rows {np.flatnonzero(valid).tolist()}; advantages {adv[valid].tolist()}; "
          f"segments {p.last_ta['segments']:.0f}, scored {p.last_ta['segments_scored']:.0f}; group size with history {g1:.2f} -> {g2:.2f}, "
          f"flat {ph.last_ta['segments_flat']:.0f}; a death near the rollout's end unscored {cens_ok}; ragged column counted as fallback {fb_ok}")

    # C
    def climb(seed0, **kw):
        q = policy(advantage={"source": "segment_group"}, **kw)
        p0 = p_one(q)
        for u in range(12):
            torch.manual_seed(seed0 + u)
            fill(q, n=512, seed=seed0 + u)
            q.train_step(n_epochs=4)
        return p0, p_one(q), q
    real = [climb(s0) for s0 in (100, 300, 500)]
    null = [climb(s0, diagnostic_shuffle_advantages=True, diagnostic_shuffle_scope="all") for s0 in (100, 300, 500)]
    a1 = float(np.mean([r[1] for r in real]))
    n1 = float(np.mean([r[1] for r in null]))
    qt = real[0][2]
    check("C", a1 > 0.85 and n1 < 0.62 and qt.ta_stats["segments_scored"] > 0,
          f"segment groups: P(paid action) {real[0][0]:.3f} -> {[round(r[1], 3) for r in real]} (mean {a1:.3f}); whole-rollout "
          f"shuffled null -> {[round(r[1], 3) for r in null]} (mean {n1:.3f}); segments scored {qt.ta_stats['segments_scored']}, "
          f"rows with a score {qt.ta_stats['rows_valid']}/{qt.ta_stats['rows']}")

    # D
    def pair(source):
        out = []
        for vals in (np.zeros(256), np.linspace(-3, 3, 256)):
            q = policy(advantage={"source": source})
            torch.manual_seed(5)
            fill(q, seed=5, values=vals)
            torch.manual_seed(6)
            q.train_step(n_epochs=4)
            out.append((weights(q.actor), weights(q.critic)))
        return out
    t = pair("segment_group")
    gg = pair("gae")
    check("D", same(t[0][0], t[1][0]) and not same(t[0][1], t[1][1]) and not same(gg[0][0], gg[1][0]),
          "segment_group: actor identical whatever the critic said, critic trained on its own targets; gae: actors differ")

    # E
    src = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "universal.yaml")))
    bp = open(os.path.join(ROOT, "tools", "brain_portability.py")).read()
    jobs = PW.jobs("tagrpo")
    by = {}
    for name, args, env in jobs:
        by.setdefault(name.split("/")[0], []).append((args, json.loads(env["PORT_OVERLAY"])))
    seeds = {a: sorted(int(x[0][x[0].index("--seed") + 1]) for x in v) for a, v in by.items()}
    sw = {a: all((ov.get("policy") or {}).get("advantage", {}).get("source") == "segment_group" for _, ov in v) for a, v in by.items()}
    dg = {a: all(bool(ov.get("diagnostic")) and ov["diagnostic"].get("shuffle_scope") == "all" for _, ov in v) for a, v in by.items()}
    paid = all(ov["life_value"].get("pain_weight", 0) > 0 for v in by.values() for _, ov in v)
    check("E", 'advantage=pol_cfg.get("advantage")' in src and cfg["policy"]["advantage"]["source"] == "gae"
          and '"ta_grpo":' in bp and len(jobs) == 40 and seeds["ppo"] == list(range(21, 31)) and seeds["ppo_aa"] == list(range(1021, 1031))
          and sw == {"ppo": False, "ppo_aa": False, "tagrpo": True, "tagrpo_null": True}
          and dg == {"ppo": False, "ppo_aa": False, "tagrpo": False, "tagrpo_null": True} and paid,
          f"{len(jobs)} jobs; seeds {seeds['ppo'][0]}-{seeds['ppo'][-1]}, twin {seeds['ppo_aa'][0]}-{seeds['ppo_aa'][-1]}; "
          f"switch {sw}; diagnostic {dg}; pain paid everywhere {paid}")

    # F
    def wave(drop_counters=False, control_ta=False):
        d = tempfile.mkdtemp(prefix="tagrpo_rep_")
        rate = {"ppo": 30, "ppo_aa": 30, "tagrpo": 15, "tagrpo_null": 45}
        for arm in TR.TA_ARMS + ("ppo", "ppo_aa"):
            for s in range(21, 31):
                j = os.path.join(d, arm, f"hazard_s{s}")
                os.makedirs(j)
                g = np.random.default_rng(s * 7 + len(arm))
                ta = ({"rows": 6000, "rows_valid": 5000, "segments": 800, "segments_scored": 700, "segments_flat": 10,
                       "group_n_sum": 7000.0, "updates": 24, "shuffled": 24 if arm == "tagrpo_null" else 0, "fallback": 0, "skipped": 0}
                      if (arm in TR.TA_ARMS or (control_ta and arm == "ppo")) else None)
                if drop_counters and arm == "tagrpo" and s == 21:
                    ta = None
                if drop_counters and arm == "tagrpo_null" and s == 22:
                    ta = dict(ta, shuffled=0)            # a null that never shuffled is no null
                json.dump({"legs": [{"game": "hazard", "life_value": {"pain_total": 2.0}, "ta_grpo": ta}]},
                          open(os.path.join(j, "result.json"), "w"))
                with open(os.path.join(j, "appraisal.jsonl"), "w") as fh:
                    r = (rate[arm] + g.normal(0, 3)) / 1000.0
                    for st_ in (0, 1):
                        for t_ in range(3000):
                            fh.write(json.dumps({"s": st_, "t": t_, "ev": "died" if g.random() < r else ""}) + "\n")
        return d
    good = TR.build(wave())
    bad = TR.build(wave(drop_counters=True))
    ctl = TR.build(wave(control_ta=True))
    check("F", good["predictions"]["P-TG-1"] and good["predictions"]["P-TG-2"] and not good["invalid"]
          and 21 in bad["invalid"].get("tagrpo", []) and 22 in bad["invalid"].get("tagrpo_null", []) and not bad["predictions"]["P-TG-1"]
          and 21 in ctl["invalid"].get("ppo", []),
          f"planted: {good['predictions']}; missing counters -> invalid {bad['invalid']}, P-TG-1 {bad['predictions']['P-TG-1']}; "
          f"a control with the switch -> invalid {ctl['invalid'].get('ppo', [])[:3]}...")

    # G
    caught = []
    orig = StandaloneActorCritic._split_half_stats

    def grab(self, feats_t, obs, kn, pro, msk, actions, advantages, streams_np, ov, rt, *more, **kw):
        caught.append((actions.cpu().numpy().copy(), advantages.detach().cpu().numpy().copy()))
        return {}
    StandaloneActorCritic._split_half_stats = grab
    rs = {}
    try:
        for scope in ("stream", "all"):
            q = policy(advantage={"source": "segment_group", "segment": 4, "horizon": 4, "min_group": 2},
                       diagnostic_shuffle_advantages=True, diagnostic_shuffle_scope=scope, split_half=True)
            for i in range(256):                     # stream 0 always takes the paid action, stream 1 never does
                s_ = i % 2
                q.store_transition(np.zeros(8, np.float32), 1 - s_, float(s_ == 0) + 0.01 * ((i * 7) % 5), False, -0.69, 0.0,
                                   stream=s_)
            caught.clear()
            q.train_step(n_epochs=1)
            a_, ad = caught[-1]
            nz = ad != 0
            rs[scope] = float(np.corrcoef(ad[nz], a_[nz])[0, 1])
    finally:
        StandaloneActorCritic._split_half_stats = orig
    check("G", rs["stream"] > 0.95 and abs(rs["all"]) < 0.5,
          f"corr(shuffled advantage, paid action): within stream {rs['stream']:.3f}, whole rollout {rs['all']:.3f}")

    print(f"[ta-grpo] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
