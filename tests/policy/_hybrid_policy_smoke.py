"""ASS-037 section 3.6 (owner 2026-11-27: "do a, give the policy its own encoder beside or instead of the latent (you decide
which one is best)"; decision: BESIDE). `policy.arch: hybrid` (StandaloneActorCritic, HybridEncoder): the policy's input is
[ CNNFeatureEncoder(frame) trained by the PPO loss exactly as arch 'conv' | LayerNorm(world-model latent [h, z]) ], the latent
DETACHED (no gradient into the world model, ever), the LayerNorm learnable and policy-owned. Why: ASS-037 3.2-3.5, every
policy that read FIXED features failed ViZDoom basic (SB3 with a frozen random CNN included); only a policy that trains its own
encoder learned. `policy.hybrid.latent: false` is the conv-only ablation through the same code path.

  A  SHAPES: latent:true -> features conv_dim + latent_dim, policy input + proprio; acting without the latent and storing a
     row without it are REFUSED (h cannot be recomputed from a frame); a latent of the wrong width is refused; latent:false
     -> conv_dim. latent_dropout > 0 never touches ACTING (no-grad forwards): same logits as dropout 0.
  B  GRADIENT ISOLATION: a loss on the policy's output gives non-zero gradient to the conv and to the LayerNorm and NONE to
     the module that produced the latent (a stand-in world model); both are in the policy optimizer; a PPO update moves
     the conv and the LayerNorm. FALSIFIER: the same check on a HybridEncoder whose forward does not detach FAILS.
  C  ALIGNMENT: every stored latent row equals the act-time latent bit for bit, and the update's log-probs recomputed from
     the stored frames + stored latents equal the act-time log-probs (|d| < 1e-5). Falsifier: the same rows with the latents
     shifted by one decision give |d| > 1e-3.
  D  latent:false IS arch 'conv' STRUCTURALLY: under one seed the parameter shapes (optimizer order) and initial values are
     equal, the same frames give the same action / log-prob / value, and after the same rollout and PPO update the actor,
     critic and conv are equal (atol 1e-6).
  E  SAVE / LOAD ROUND TRIP: get_state_dict marks arch 'hybrid', enc_dim = perception width, the layout; load_state_dict,
     load_full and load_features into a differently-seeded hybrid reproduce its outputs exactly; a latent:false state dict
     into a latent:true policy is refused before any copy.
  F  RESUME REFUSAL: an rssm or conv state dict into a hybrid policy (load_state_dict, load_full, load_features) and a
     hybrid one into rssm / conv policies are refused, with the refused policy's weights unchanged.
  G  WIRING (source): both stepping bodies compute the acting latent and keep the bootstrap latent under
     `_policy_reads_latent()` (2 sites each); the episodic body, `_feats_for_act`, the standby actor, the option executor's
     stored features, the skill registry, consolidation and the view key treat 'hybrid' as a latent reader; the default
     is unchanged (configs/universal.yaml sets no arch, the base config stays rssm).

Run (on the cluster; owner 2026-11-27: no local runs):
    PYTHONPATH=. python tests/policy/_hybrid_policy_smoke.py
"""
import os
import sys
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import yaml  # noqa: E402

from developmental_ai.policy.actor_critic import HybridEncoder, StandaloneActorCritic  # noqa: E402

FAILS = []
SIDE, CONV, LAT, PRO, ACT = 16, 32, 24, 3, 4
OBS = 3 * SIDE * SIDE


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def make(arch="hybrid", seed=0, **hy):
    torch.manual_seed(seed)
    np.random.seed(seed)
    kw = dict(obs_dim=OBS, action_dim=ACT, hidden_dim=32, learning_rate=3e-3, device=torch.device("cpu"),
              proprio_dim=PRO, minibatch_size=16)
    if arch == "hybrid":
        kw.update(arch="hybrid", enc_dim=LAT, hybrid={"conv_dim": CONV, **hy})
    elif arch == "conv":
        kw.update(arch="conv", enc_dim=CONV)
    elif arch == "rssm":
        kw.update(arch="rssm", enc_dim=LAT)
    return StandaloneActorCritic(**kw)


def frames(n, seed):
    g = np.random.default_rng(seed)
    return g.random((n, OBS)).astype(np.float32), g.standard_normal((n, LAT)).astype(np.float32), \
        g.standard_normal((n, PRO)).astype(np.float32)


def rollout(p, n=64, seed=1, latent=True, torch_seed=5):
    """Two streams; returns the act-time (obs, latent, action, log_prob)."""
    obs, lat, pro = frames(n, seed)
    torch.manual_seed(torch_seed)
    rec = []
    for i in range(n):
        ft = torch.as_tensor(lat[i]).reshape(1, -1) if latent else None
        a, info = p.select_action(obs[i], proprio=pro[i], feats=ft)
        p.store_transition(obs[i], int(a), float(a == 1), (i % 20) == 19, float(info["log_prob"]), float(info["value"]),
                           proprio=pro[i], stream=i % 2, feats=(lat[i] if latent else None))
        rec.append((obs[i], lat[i], int(a), float(info["log_prob"]), float(info["value"])))
    return rec


def snap(*mods):
    return [t.detach().clone() for m in mods for t in m.state_dict().values()]


def eq(a, b, atol=0.0):
    return len(a) == len(b) and all(x.shape == y.shape and (torch.equal(x, y) if atol == 0 else
                                                           torch.allclose(x, y, atol=atol)) for x, y in zip(a, b))


def logits_of(p, obs, lat, pro):
    with torch.no_grad():
        o = torch.as_tensor(obs)
        f = p._feats_of(o, None if lat is None else torch.as_tensor(lat))
        aug = p._augment(f, None, torch.as_tensor(pro))
        return p.actor.action_head(p.actor.shared(aug)), p._value_of(aug)


class _NoDetach(HybridEncoder):
    """The falsifier of B: the latent is NOT detached."""

    def forward(self, obs, latent=None):
        f = self.conv(obs)
        return torch.cat([f, self.norm(latent.reshape(f.shape[0], -1))], dim=-1)


def isolated(p, enc=None):
    """True iff a policy loss reaches the conv and the LayerNorm and NOT the latent's producer."""
    enc = enc if enc is not None else p.encoder
    wm = nn.Linear(8, LAT)
    for m in (enc,):
        for q in m.parameters():
            q.grad = None
    x = torch.randn(6, 8)
    obs = torch.rand(6, OBS)
    f = enc(obs, wm(x))
    aug = p._augment(f, None, torch.zeros(6, PRO))
    loss = p.actor.action_head(p.actor.shared(aug)).pow(2).mean() + p.critic(aug).pow(2).mean()
    loss.backward()
    conv_g = sum(float(q.grad.abs().sum()) for q in enc.conv.parameters() if q.grad is not None)
    norm_g = sum(float(q.grad.abs().sum()) for q in enc.norm.parameters() if q.grad is not None)
    wm_g = wm.weight.grad
    return conv_g > 0 and norm_g > 0 and (wm_g is None or float(wm_g.abs().sum()) == 0.0)


def main() -> int:
    print("[hybrid-policy] ASS-037 3.6")
    # A
    p = make()
    obs, lat, pro = frames(4, 0)
    _, info = p.select_action(obs[0], proprio=pro[0], feats=torch.as_tensor(lat[0]).reshape(1, -1))
    shapes_ok = (p.encoder.out_dim == CONV + LAT and p.percept_dim == CONV + LAT and p.feat_dim == CONV + LAT + PRO
                 and int(p.actor.shared[0].weight.shape[1]) == CONV + LAT + PRO)
    refused = []
    for fn in (lambda: p.select_action(obs[0], proprio=pro[0]),
               lambda: p.store_transition(obs[0], 0, 0.0, False, 0.0, 0.0, proprio=pro[0]),
               lambda: p.select_action(obs[0], feats=torch.zeros(1, LAT + 1))):
        try:
            fn()
            refused.append(False)
        except (RuntimeError, ValueError):
            refused.append(True)
    p0 = make(latent=False)
    pd = make(latent_dropout=0.5)
    pd.encoder.load_state_dict(p.encoder.state_dict())
    pd.actor.load_state_dict(p.actor.state_dict())
    pd.critic.load_state_dict(p.critic.state_dict())
    l1, _ = logits_of(p, obs, lat, pro)
    l2, _ = logits_of(pd, obs, lat, pro)
    check("A", shapes_ok and all(refused) and p0.encoder.out_dim == CONV and p0.encoder.norm is None
          and torch.equal(l1, l2),
          f"widths {p.encoder.out_dim}/{p.feat_dim}; refusals {refused}; latent:false {p0.encoder.out_dim}; "
          f"dropout off when acting {torch.equal(l1, l2)}")

    # B
    p = make()
    iso = isolated(p)
    opt_ids = {id(q) for g in p.optimizer.param_groups for q in g["params"]}
    in_opt = all(id(q) in opt_ids for q in p.encoder.parameters()) and len(list(p.encoder.norm.parameters())) == 2
    before = snap(p.encoder.conv, p.encoder.norm)
    rollout(p)
    torch.manual_seed(7)
    p.train_step(n_epochs=2)
    after = snap(p.encoder.conv, p.encoder.norm)
    moved_conv = not eq(before[:len(list(p.encoder.conv.state_dict()))], after[:len(list(p.encoder.conv.state_dict()))])
    moved_norm = not eq(before[-2:], after[-2:])
    torch.manual_seed(0)
    bad = _NoDetach(SIDE, CONV, LAT)
    fals = isolated(p, bad)
    check("B", iso and in_opt and moved_conv and moved_norm and not fals,
          f"isolated {iso}; in optimizer {in_opt}; update moves conv {moved_conv} norm {moved_norm}; "
          f"no-detach falsifier isolated {fals} (must be False)")

    # C
    p = make()
    rec = rollout(p, n=48, seed=3)
    stored_ok = len(p.rollout_feats) == len(rec) and all(np.array_equal(p.rollout_feats[i], rec[i][1])
                                                          for i in range(len(rec)))
    obs_t = torch.as_tensor(np.stack(p.rollout_obs).astype(np.float32))
    ft = torch.as_tensor(np.stack(p.rollout_feats))
    pro_t = torch.as_tensor(np.stack(p.rollout_proprio))
    acts = torch.as_tensor([r[2] for r in rec]).reshape(-1, 1)
    lp_act = torch.as_tensor([r[3] for r in rec])
    lp = p._rollout_logp(obs_t, ft, None, pro_t, None).gather(-1, acts).reshape(-1)
    d_ok = float((lp - lp_act).abs().max())
    lp_s = p._rollout_logp(obs_t, torch.roll(ft, 1, 0), None, pro_t, None).gather(-1, acts).reshape(-1)
    d_bad = float((lp_s - lp_act).abs().max())
    check("C", stored_ok and d_ok < 1e-5 and d_bad > 1e-3,
          f"stored == act-time latents {stored_ok}; update log-prob |d| {d_ok:.2e} (< 1e-5); shifted latents {d_bad:.2e}")

    # D
    pc, ph = make("conv", seed=11), make(seed=11, latent=False)
    shapes = ([tuple(q.shape) for g in pc.optimizer.param_groups for q in g["params"]]
              == [tuple(q.shape) for g in ph.optimizer.param_groups for q in g["params"]])
    init_eq = eq(snap(pc.actor, pc.critic, pc.encoder), snap(ph.actor, ph.critic, ph.encoder.conv))
    obs, lat, pro = frames(8, 4)
    torch.manual_seed(3)
    a1 = [pc.select_action(obs[i], proprio=pro[i]) for i in range(8)]
    torch.manual_seed(3)
    a2 = [ph.select_action(obs[i], proprio=pro[i], feats=torch.as_tensor(lat[i]).reshape(1, -1)) for i in range(8)]
    act_eq = all(x[0] == y[0] and abs(x[1]["log_prob"] - y[1]["log_prob"]) < 1e-6
                 and abs(x[1]["value"] - y[1]["value"]) < 1e-6 for x, y in zip(a1, a2))
    pc._clear_rollout()
    ph._clear_rollout()
    for q, latent in ((pc, False), (ph, True)):
        np.random.seed(21)
        rollout(q, n=64, seed=9, latent=latent, torch_seed=13)
        torch.manual_seed(17)
        np.random.seed(17)
        q.train_step(n_epochs=2)
    upd_eq = eq(snap(pc.actor, pc.critic, pc.encoder), snap(ph.actor, ph.critic, ph.encoder.conv), atol=1e-6)
    check("D", shapes and init_eq and act_eq and upd_eq,
          f"param shapes {shapes}; init equal {init_eq}; acting equal {act_eq}; after one update equal {upd_eq}")

    # E
    p = make(seed=0)
    rollout(p, n=32, seed=5)
    torch.manual_seed(2)
    p.train_step(n_epochs=1)
    sd = p.get_state_dict()
    meta_ok = (sd.get("arch") == "hybrid" and int(sd.get("enc_dim", -1)) == CONV + LAT
               and sd.get("hybrid", {}).get("latent") is True and int(sd["hybrid"]["latent_dim"]) == LAT
               and any(k.startswith("norm.") for k in sd["encoder"]))
    obs, lat, pro = frames(5, 8)
    ref = logits_of(p, obs, lat, pro)
    rt = []
    for how in ("state", "full", "features"):
        q = make(seed=99)
        if how == "state":
            q.load_state_dict(sd)
            out = logits_of(q, obs, lat, pro)
            rt.append(torch.equal(out[0], ref[0]) and torch.equal(out[1], ref[1]))
        elif how == "full":
            q.load_full(sd)
            out = logits_of(q, obs, lat, pro)
            rt.append(torch.equal(out[0], ref[0]) and torch.equal(out[1], ref[1]))
        else:
            q.load_features(sd)
            rt.append(eq(snap(q.encoder), snap(p.encoder)) and eq(snap(q.actor.shared), snap(p.actor.shared)))
    q = make(seed=99)
    w0 = snap(q.actor, q.critic, q.encoder)
    lay_refused = False
    try:
        q.load_full(make(seed=1, latent=False).get_state_dict())
    except ValueError:
        lay_refused = True
    check("E", meta_ok and all(rt) and lay_refused and eq(w0, snap(q.actor, q.critic, q.encoder)),
          f"state dict marked {meta_ok}; round trips state/full/features {rt}; latent:false into latent:true refused "
          f"{lay_refused}, weights unchanged")

    # F
    res = []
    for other in ("rssm", "conv"):
        sd_o = make(other, seed=2).get_state_dict()
        for how in ("load_state_dict", "load_full", "load_features"):
            q = make(seed=4)
            w0 = snap(q.actor, q.critic, q.encoder)
            try:
                getattr(q, how)(sd_o)
                res.append((other, how, False))
            except ValueError:
                res.append((other, how, eq(w0, snap(q.actor, q.critic, q.encoder))))
    sd_h = make(seed=2).get_state_dict()
    for other in ("rssm", "conv"):
        for how in ("load_state_dict", "load_full", "load_features"):
            q = make(other, seed=4)
            try:
                getattr(q, how)(sd_h)
                res.append((other + "<-hybrid", how, False))
            except ValueError:
                res.append((other + "<-hybrid", how, True))
    check("F", all(r[2] for r in res), f"{sum(r[2] for r in res)}/{len(res)} refused cleanly "
          f"{[r[:2] for r in res if not r[2]]}")

    # G
    src = open(os.path.join(ROOT, "developmental_ai/core/developmental_loop.py")).read()
    opt = open(os.path.join(ROOT, "developmental_ai/policy/options.py")).read()
    sbk = open(os.path.join(ROOT, "developmental_ai/skill_bank/skill_bank.py")).read()
    con = open(os.path.join(ROOT, "developmental_ai/policy/consolidation.py")).read()
    uni = yaml.safe_load(open(os.path.join(ROOT, "configs/universal.yaml")))
    base = yaml.safe_load(open(os.path.join(ROOT, "configs/minecraft_skybot.yaml")))
    wiring = {
        "acting latent, both bodies": src.count("if self._policy_reads_latent():\n                    with torch.no_grad():\n"
                                                "                        # real-time streams") == 2,
        "bootstrap latent, both bodies": src.count("if self._policy_reads_latent():\n                self._bootstrap_latent")
        == 2,
        "episodic body": "if self._policy_reads_latent():\n                    with torch.no_grad():\n"
                         "                        self._act_latent = self.world_model.rssm.get_latent(" in src,
        "feats_for_act": 'in ("rssm", "hybrid"):\n            _lat = getattr(self, "_act_latent", None)' in src,
        "standby actor": 'use_feats=(getattr(self.policy, "arch", "") in ("rssm", "hybrid"))' in src,
        "view key": 'if self.policy.arch in ("rssm", "hybrid") else None))' in src,
        "constructor": 'hybrid=(_hy_cfg if _arch == "hybrid" else None)' in src,
        "option rows": 'not in ("rssm", "hybrid"):   # hybrid' in opt,
        "skill registry": '_ENC_ARCHS = ("conv", "wm", "hybrid")' in sbk,
        "consolidation": 'policy.arch in ("rssm", "hybrid")' in con,
        "default unchanged": ((uni.get("policy") or {}).get("arch") is None
                              and (base.get("policy") or {}).get("arch") == "rssm"),
    }
    check("G", all(wiring.values()), f"{[k for k, v in wiring.items() if not v] or 'all sites'}")

    print(f"[hybrid-policy] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
