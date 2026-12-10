"""GOV-036 L1: `policy.memory: lstm`, the policy's own working memory (an LSTM(128) over the full input row, stepped once per
decision per stream, its output appended to the actor's and critic's input, trained by PPO through time). Default `none`
builds nothing and changes nothing. Contracts follow GOV-036 section 3.2; each has a falsifier that must FAIL.

  R-1  EXACT RE-RUN: with lr 0, the k3 KL between the acting log-probs and the update's own recomputation (the whole-rollout
       check before the first step AND every minibatch step) is < 1e-6 over 3 updates, each spanning 3 collection calls,
       2 streams, episodes of 5 decisions; also max |logp_act - logp_rerun|. FALSIFIER: a learner that drops the stored
       state in training (chunks start from zero) gives KL > 1e-6.
  R-2  NO CROSS-STREAM LEAK: two streams fed different sequences, interleaved; each stream's final (h, c) equals a
       single-stream replay of its own rows. FALSIFIER: one state shared by both streams differs.
  R-1h EXACT RE-RUN on arch `hybrid` (stored frames re-read by its CNN) in the live lifelong body: KL < 1e-6 at lr 0.
  R-2b OTHER CALLERS: the planner's ActorCriticFallback keeps its own memory key ("planner"); stream 0's state is
       untouched. FALSIFIER: the same steps routed to stream 0 move it.
  R-12 GROWTH: tools/grow_brain.py leaves an LSTM policy checkpoint as is with the GOV-036 reason (verify_policy does
       not check the LSTM). FALSIFIER: a `none` checkpoint is not refused for that reason.
  R-3  RESET: every stored episode-start row has mem_in == 0; every second row of an episode has mem_in != 0.
       FALSIFIER: the same run without the reset hook has non-zero mem_in at episode starts.
  R-4  SEGMENTS (live lifelong body, `_collect_segment`): the first row of stream 0 in segment 2 has mem_in equal to stream
       0's LSTM state at the end of segment 1 and continuity True. FALSIFIER: a per-segment reset breaks both.
  R-5  BOTH STEPPING BODIES AND THE SINGLE-ENV BODY with memory lstm on Crafter (`_collect_segment` with options and scouts,
       `_run_episode_parallel` without options, `_run_episode`): every row carries mem_in, continuity is True inside an
       episode, every row after a terminal row of its stream starts from zero state with continuity False, and the update
       reports the memory effect counters (lifelong: streams 0 and 1 are made to die every 13th step so the death reset
       runs). Plus a live R-1: arch rssm, lr 0, the update's KL check < 1e-6. FALSIFIER: the lifelong run with the loop's
       reset hook removed carries state into the rows after a death.
  R-6  DROPPED / UNSTORED STEPS: a decision that is acted but never stored makes the next row's continuity False and starts
       a new chunk; R-1 still holds on that rollout. FALSIFIER: forcing continuity True across the gap gives KL > 1e-6.
  R-7  memory_distill: `zero` = the distillation loss of a `none` actor with the same weights on the same rows (identical
       logits; the memory columns get zero gradient); `skip` = the live distillation returns without touching the actor.
       FALSIFIER for skip: the same call under `zero` moves the actor.
  R-8  CHECKPOINTS: an lstm policy round-trips (load_state_dict, load_full, load_features) with identical outputs and its
       LSTM; a `none` checkpoint loads into an lstm policy with its old weights intact, zero memory columns (the same
       outputs as before) and a fresh LSTM; an lstm checkpoint into a `none` policy is refused. FALSIFIER: strict loading
       of the `none` actor into the lstm actor raises. A skill copy of an lstm policy binds (flat and rssm families) and
       acts with zero memory columns, its proprio width not inflated by the memory.
  R-9  SPEED (recorded, no bar): seconds per train_step, none vs lstm, on the same rows.
  R-10 `none` UNCHANGED: no memory module, no rollout_mem_* columns, no memory keys in rows, update stats or checkpoints;
       the `stream` argument changes nothing. (The byte-identity of actions, log-probs and update stats against the
       parent commit is checked outside this suite; see the L1 report.)

Run:  PYTHONPATH=. ./venv/bin/python tests/policy/_policy_memory_smoke.py
"""
import copy
import os
import shutil
import sys
import tempfile
import time
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from developmental_ai.policy.actor_critic import StandaloneActorCritic  # noqa: E402

torch.set_num_threads(1)
FAILS = []
OBS, KN, PRO, ACT = 8, 3, 2, 4
CPU = torch.device("cpu")


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def make(memory="lstm", seed=0, lr=0.0, cls=StandaloneActorCritic, **kw):
    torch.manual_seed(seed)
    args = dict(obs_dim=OBS, action_dim=ACT, hidden_dim=32, knowledge_dim=KN, proprio_dim=PRO, device=CPU,
                minibatch_size=16, target_kl=0.05, kl_check="rollout", kl_check_every=1, learning_rate=lr,
                ppo_telemetry=True, memory=memory)
    args.update(kw)
    p = cls(**args)
    with torch.no_grad():
        # A STRONG head (tests/audits/_ppo_ref_lstm_smoke.py contract B): an untrained head is nearly flat and hides the
        # memory; scaled up, a wrong memory input moves the log-probs visibly.
        p.actor.action_head.weight.mul_(30.0)
        if p.mem_lstm is not None:
            p.actor.shared[0].weight[:, -p.mem_hidden:].mul_(10.0)
    return p


def collect(p, rng, steps, streams=(0, 1), ep_len=5, t0=0, store=True, skip=None):
    """`steps` decisions per stream, interleaved; a new episode every ep_len decisions (reset hook + done flag)."""
    for k in range(steps):
        t = t0 + k
        for s in streams:
            if t % ep_len == 0:
                p.reset_memory(s)
            o = rng.standard_normal(OBS).astype(np.float32)
            kn = rng.standard_normal(KN).astype(np.float32)
            pr = rng.standard_normal(PRO).astype(np.float32)
            a, info = p.select_action(o, knowledge=kn, proprio=pr, stream=s)
            if not store or (skip is not None and (t, s) in skip):
                continue
            p.store_transition(o, a, float(rng.standard_normal()), (t % ep_len) == ep_len - 1, info["log_prob"],
                               info["value"], knowledge=kn, proprio=pr, stream=s)
    return t0 + steps


def rerun_gap(p):
    """max |acting log-prob - chunk-path log-prob| over the stored rows (before any update)."""
    obs = torch.from_numpy(np.stack(p.rollout_obs).astype(np.float32))
    kn = torch.from_numpy(np.stack(p.rollout_knowledge))
    pr = torch.from_numpy(np.stack(p.rollout_proprio))
    lp = p._rollout_logp(obs, None, kn, pr, None, mem_ctx=p._mem_ctx())
    a = torch.as_tensor(p.rollout_actions).reshape(-1, 1)
    return float((lp.gather(-1, a).reshape(-1) - torch.tensor(p.rollout_log_probs)).abs().max())


def kl_of(m):
    return max(float(m["kl_pre"] or 0.0), float(m["approx_kl_mb_max"] or 0.0), float(m["approx_kl_rollout"] or 0.0))


def r1_run(cls=StandaloneActorCritic):
    p = make(cls=cls)
    rng = np.random.default_rng(3)
    t, kls, gaps, chunks = 0, [], [], []
    for _u in range(3):
        for _seg in range(3):             # several collection calls per update: state carries between them
            t = collect(p, rng, 7, t0=t)
        gaps.append(rerun_gap(p))
        m = p.train_step(n_epochs=2, last_value={0: 0.0, 1: 0.0})
        kls.append(kl_of(m))
        chunks.append(m.get("mem_chunks"))
    return kls, gaps, chunks


class DropsState(StandaloneActorCritic):
    """Falsifier: the update starts every chunk from zero instead of the stored state."""
    def _mem_ctx(self):
        ctx = super()._mem_ctx()
        return None if ctx is None else (torch.zeros_like(ctx[0]), torch.zeros_like(ctx[1]), ctx[2])


class ForcesCont(StandaloneActorCritic):
    """Falsifier for R-6: continuity claimed across an unstored step."""
    def _mem_chunks(self):
        self.rollout_mem_cont = [True] * len(self.rollout_mem_cont)
        return super()._mem_chunks()


class SharedState(StandaloneActorCritic):
    """Falsifier for R-2: one state for every stream."""
    def _mem_act(self, row, stream):
        return super()._mem_act(row, 0 if stream is not None else None)


def r1():
    kls, gaps, chunks = r1_run()
    check("R-1", max(kls) < 1e-6 and max(gaps) < 1e-4,
          f"3 updates x 3 calls, 2 streams: KL per update {[f'{k:.2e}' for k in kls]}, max |dlogp| "
          f"{[f'{g:.1e}' for g in gaps]}, chunks {chunks}")
    fk, fg, _ = r1_run(DropsState)
    check("R-1 falsifier", max(fk) > 1e-6, f"stored state dropped in training: KL {[f'{k:.2e}' for k in fk]} (> 1e-6), "
          f"max |dlogp| {[f'{g:.2f}' for g in fg]}")


def r2():
    def run(cls, seqs):
        p = make(cls=cls)
        for t in range(len(seqs[0])):
            for s in (0, 1):
                p.select_action(seqs[s][t], knowledge=np.zeros(KN, np.float32), proprio=np.zeros(PRO, np.float32), stream=s)
        return p
    rng = np.random.default_rng(5)
    seqs = [rng.standard_normal((9, OBS)).astype(np.float32), 3.0 + rng.standard_normal((9, OBS)).astype(np.float32)]
    p = run(StandaloneActorCritic, seqs)
    diffs = []
    for s in (0, 1):
        q = make()                      # same seed = same weights
        for t in range(9):
            q.select_action(seqs[s][t], knowledge=np.zeros(KN, np.float32), proprio=np.zeros(PRO, np.float32), stream=7)
        diffs.append(max(float((p._mem_state[s][i] - q._mem_state[7][i]).abs().max()) for i in (0, 1)))
    check("R-2", max(diffs) < 1e-6, f"interleaved vs single-stream replay, max |d(h,c)| per stream {diffs}")
    f = run(SharedState, seqs)
    fd = max(float((f._mem_state[0][0] - p._mem_state[s][0]).abs().max()) for s in (0, 1))
    check("R-2 falsifier", fd > 1e-3, f"one state shared by both streams differs from each stream's own: {fd:.3f}")


def episode_rows(p):
    """(start rows, second rows) of every episode, from the done flags per stream."""
    starts, seconds, prev_done, pos = [], [], {}, {}
    for i, (s, d) in enumerate(zip(p.rollout_stream, p.rollout_dones)):
        if prev_done.get(s, True):
            pos[s] = 0
        else:
            pos[s] += 1
        (starts if pos[s] == 0 else seconds if pos[s] == 1 else []).append(i)
        prev_done[s] = bool(d)
    return starts, seconds


def r3():
    p = make()
    collect(p, np.random.default_rng(7), 15)
    st, sec = episode_rows(p)
    z = [float(np.abs(p.rollout_mem_h[i]).max() + np.abs(p.rollout_mem_c[i]).max()) for i in st]
    nz = [float(np.abs(p.rollout_mem_h[i]).max()) for i in sec]
    check("R-3", max(z) == 0.0 and min(nz) > 0.0 and not any(p.rollout_mem_cont[i] for i in st[2:]),
          f"{len(st)} episode starts all zero (max {max(z)}), {len(sec)} second rows non-zero (min |h| {min(nz):.3f})")

    class NoReset(StandaloneActorCritic):
        def reset_memory(self, stream=None):
            return None
    f = make(cls=NoReset)
    collect(f, np.random.default_rng(7), 15)
    st, _ = episode_rows(f)
    fz = [float(np.abs(f.rollout_mem_h[i]).max()) for i in st[2:]]
    check("R-3 falsifier", min(fz) > 0.0, f"without the reset hook the later episode starts carry state (min |h| {min(fz):.3f})")


def r6():
    p = make()
    rng = np.random.default_rng(11)
    skip = {(3, 0), (8, 1)}                         # acted, never stored (a dropped credit row, a standby step)
    collect(p, rng, 10, ep_len=100, skip=skip)
    ch = p._mem_chunks()
    gap_rows = [i for i, (s, c) in enumerate(zip(p.rollout_stream, p.rollout_mem_cont)) if not c]
    gap = rerun_gap(p)
    m = p.train_step(n_epochs=2, last_value={0: 0.0, 1: 0.0})
    check("R-6", len(gap_rows) == 4 and len(ch) == 4 and kl_of(m) < 1e-6 and gap < 1e-4,
          f"2 unstored steps: continuity False at rows {gap_rows} (2 stream starts + 2 gaps), {len(ch)} chunks "
          f"(lens {[len(c) for c in ch]}), KL {kl_of(m):.2e}, max |dlogp| {gap:.1e}")
    f = make(cls=ForcesCont)
    collect(f, np.random.default_rng(11), 10, ep_len=100, skip=skip)
    fm = f.train_step(n_epochs=2, last_value={0: 0.0, 1: 0.0})
    check("R-6 falsifier", kl_of(fm) > 1e-6, f"continuity forced across the unstored steps: KL {kl_of(fm):.2e}")


def none_twin(p):
    """A memory-none policy with p's weights minus the memory columns."""
    q = make(memory="none", seed=99)
    q.actor.load_state_dict({k: (v[:, :-p.mem_hidden] if k == "shared.0.weight" else v)
                             for k, v in p.actor.state_dict().items()})
    q.critic.load_state_dict({k: (v[:, :-p.mem_hidden] if k == "net.0.weight" else v)
                              for k, v in p.critic.state_dict().items()})
    if q.conditioner is not None:
        q.conditioner.load_state_dict(p.conditioner.state_dict())
    return q


def r7_unit():
    p = make(seed=1)
    q = none_twin(p)
    rng = np.random.default_rng(13)
    f = torch.from_numpy(rng.standard_normal((40, OBS)).astype(np.float32))
    kn = torch.from_numpy(rng.standard_normal((40, KN)).astype(np.float32))
    teacher = torch.softmax(torch.from_numpy(rng.standard_normal((40, ACT)).astype(np.float32)), -1)
    lp_p = torch.log_softmax(p.actor.action_head(p.actor.shared(p._augment(f, kn, None))), -1)
    with torch.no_grad():
        lp_q = torch.log_softmax(q.actor.action_head(q.actor.shared(q._augment(f, kn, None))), -1)
    loss_p = -(teacher * lp_p).sum(-1).mean()
    loss_q = -(teacher * lp_q).sum(-1).mean()
    loss_p.backward()
    g = p.actor.shared[0].weight.grad
    gm = float(g[:, -p.mem_hidden:].abs().max())
    check("R-7 zero", abs(float(loss_p) - float(loss_q)) < 1e-6 and gm == 0.0 and float(g.abs().max()) > 0.0,
          f"distillation loss lstm/zero {float(loss_p):.6f} vs none {float(loss_q):.6f}; memory-column grad {gm}")


def r8():
    p = make(seed=2)
    rng = np.random.default_rng(17)
    collect(p, rng, 6)
    p.train_step(n_epochs=1, last_value={0: 0.0, 1: 0.0})
    sd = copy.deepcopy(p.get_state_dict())
    o = rng.standard_normal(OBS).astype(np.float32)
    kw = dict(knowledge=np.ones(KN, np.float32), proprio=np.ones(PRO, np.float32), deterministic=True)

    def act(pol, stream=0):
        pol.reset_memory(stream)
        outs = [pol.select_action(o + k, stream=stream, **kw)[1] for k in range(3)]
        return [(d["log_prob"], d["value"]) for d in outs]
    ref = act(p)
    same = []
    for how in ("load_state_dict", "load_full", "load_features"):
        q = make(seed=50)
        plan = getattr(q, how)(sd)
        if how == "load_features":           # head and critic stay fresh by design: compare the LSTM only
            same.append(all(torch.equal(a, b) for a, b in zip(q.mem_lstm.state_dict().values(),
                                                               p.mem_lstm.state_dict().values()))
                        and plan.get("memory_lstm") == "loaded")
        else:
            same.append(act(q) == ref)
    check("R-8 round trip", all(same) and "memory_lstm" in sd and sd.get("memory", {}).get("hidden") == 128,
          f"load_state_dict / load_full / load_features reproduce the lstm policy {same}")

    n = make(memory="none", seed=3)
    nsd = copy.deepcopy(n.get_state_dict())
    lq = make(seed=60)
    lstm0 = copy.deepcopy(lq.mem_lstm.state_dict())
    plan = lq.load_full(nsd)
    W = lq.actor.shared[0].weight
    intact = (torch.equal(W[:, :-128], n.actor.shared[0].weight) and float(W[:, -128:].abs().max()) == 0.0
              and torch.equal(lq.actor.action_head.weight, n.actor.action_head.weight)
              and all(torch.equal(lq.mem_lstm.state_dict()[k], v) for k, v in lstm0.items()))
    n_out = [n.select_action(o + k, **kw)[1] for k in range(3)]
    l_out = [lq.select_action(o + k, stream=0, **kw)[1] for k in range(3)]
    fn = max(abs(a["log_prob"] - b["log_prob"]) + abs(a["value"] - b["value"]) for a, b in zip(n_out, l_out))
    check("R-8 none->lstm", intact and plan.get("memory_lstm") == "fresh" and fn < 1e-5,
          f"old weights intact, memory columns zero, LSTM fresh ({plan.get('memory_lstm')}), outputs as before (|d| {fn:.1e})")
    try:
        make(seed=4).actor.load_state_dict(nsd["actor"])
        strict = "accepted"
    except RuntimeError:
        strict = "raised"
    check("R-8 falsifier", strict == "raised", f"strict loading of the none actor into the lstm actor {strict}")
    refused = []
    for how in ("load_state_dict", "load_full"):
        try:
            getattr(make(memory="none", seed=5), how)(sd)
            refused.append(False)
        except ValueError:
            refused.append(True)
    check("R-8 lstm->none", all(refused), f"an lstm checkpoint into a none policy is refused {refused}")

    # skill copies: bind and act with zero memory columns
    from developmental_ai.policy.options import SkillOptionBank
    from developmental_ai.skill_bank.skill_bank import SkillBank
    tmp = tempfile.mkdtemp(prefix="_policy_memory_smoke_")
    try:
        sb = SkillBank(storage_dir=tmp)
        fp = make(seed=6, knowledge_dim=0, proprio_dim=0)
        sb.save_skill("ach_00_flat", "skill", fp.get_state_dict(), success_rate=0.6, total_episodes=5, dedup=False,
                      obs_dim=OBS, action_dim=ACT)
        LAT = 10
        rp = make(seed=7, arch="rssm", enc_dim=LAT, proprio_dim=PRO)
        sb.save_skill("ach_01_rssm", "skill", rp.get_state_dict(), success_rate=0.6, total_episodes=5, dedup=False,
                      obs_dim=OBS, action_dim=ACT, arch="rssm", enc_dim=LAT, head_dim=ACT)
        ob = SkillOptionBank(sb, OBS, ACT, 2, CPU)
        ob.refresh_slots()
        slots = {b["skill_id"]: (i, b) for i, b in enumerate(ob.slots) if b is not None}
        ok = len(slots) == 2
        lat = torch.randn(1, LAT)
        pr = np.ones(PRO, np.float32)
        x = torch.from_numpy(o).reshape(1, -1)
        with torch.no_grad():
            want_f = torch.softmax(fp.actor.action_head(fp.actor.shared(fp._augment(x, None))), -1)
            want_r = torch.softmax(rp.actor.action_head(rp.actor.shared(
                rp._augment(lat, torch.zeros(1, KN), torch.from_numpy(pr).reshape(1, -1)))), -1)
        seen = []
        orig = torch.distributions.Categorical

        class _Rec(orig):
            def __init__(self, probs=None, logits=None, validate_args=None):
                if logits is not None:
                    seen.append(torch.softmax(logits.detach(), -1))
                super().__init__(probs=probs, logits=logits, validate_args=validate_args)
        torch.distributions.Categorical = _Rec
        try:
            if ok:
                ob.skill_action(slots["ach_00_flat"][0], o)
                ob.skill_action(slots["ach_01_rssm"][0], o, proprio=pr, feats=lat)
        finally:
            torch.distributions.Categorical = orig
        ok = ok and len(seen) == 2
        d = (max(float((seen[0] - want_f).abs().max()), float((seen[1] - want_r[:, :seen[1].shape[1]]).abs().max()))
             if ok else float("nan"))
        md = [slots[k][1].get("memory_dim") for k in sorted(slots)] if slots else None
        pd = slots["ach_01_rssm"][1].get("proprio_dim") if "ach_01_rssm" in slots else None
        check("R-8 skill copy", ok and d < 1e-5 and md == [128, 128] and pd == PRO,
              f"flat and rssm skills of lstm policies bind and act with zero memory (|dp| {d:.1e}), memory_dim {md}, "
              f"rssm proprio_dim {pd}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def r9():
    out = {}
    for mem in ("none", "lstm"):
        torch.manual_seed(0)
        p = StandaloneActorCritic(obs_dim=256, action_dim=8, hidden_dim=256, knowledge_dim=0, proprio_dim=8, device=CPU,
                                  minibatch_size=256, target_kl=0.05, kl_check="rollout", memory=mem)
        rng = np.random.default_rng(0)
        ts = []
        for _u in range(2):
            for t in range(256):
                for s in range(4):
                    if t % 64 == 0:
                        p.reset_memory(s)
                    o = rng.standard_normal(256).astype(np.float32)
                    a, i = p.select_action(o, proprio=np.zeros(8, np.float32), stream=s)
                    p.store_transition(o, a, 0.0, t % 64 == 63, i["log_prob"], i["value"], stream=s)
            t0 = time.perf_counter()
            p.train_step(n_epochs=4, last_value={s: 0.0 for s in range(4)})
            ts.append(time.perf_counter() - t0)
        out[mem] = min(ts)
    check("R-9", True, f"seconds per train_step (1,024 rows, 4 streams, minibatch 256, 4 epochs, CPU): none "
          f"{out['none']:.3f}, lstm {out['lstm']:.3f} (x{out['lstm'] / out['none']:.2f})")


def r10():
    p = make(memory="none")
    rng = np.random.default_rng(19)
    collect(p, rng, 6)
    q = make(memory="none")
    rng = np.random.default_rng(19)
    for k in range(6):                                 # the same draws, acting with explicit, varying streams
        for s in (0, 1):
            if k % 5 == 0:
                q.reset_memory(s)
            o = rng.standard_normal(OBS).astype(np.float32)
            kn = rng.standard_normal(KN).astype(np.float32)
            pr = rng.standard_normal(PRO).astype(np.float32)
            a, info = q.select_action(o, knowledge=kn, proprio=pr, stream=5 + s)
            q.store_transition(o, a, float(rng.standard_normal()), (k % 5) == 4, info["log_prob"], info["value"],
                               knowledge=kn, proprio=pr, stream=s)
    same = p.rollout_log_probs == q.rollout_log_probs and p.rollout_actions == q.rollout_actions
    m = p.train_step(n_epochs=1, last_value={0: 0.0, 1: 0.0})
    sd = p.get_state_dict()
    clean = (p.mem_lstm is None and not any(k.startswith("rollout_mem") for k in vars(p))
             and not any("mem" in k for k in m) and "memory" not in sd and "memory_lstm" not in sd
             and not any("mem" in k for k in (p.last_update_stats or {})))
    check("R-10", same and clean, f"none: stream argument ignored ({same}); no memory module, column or key ({clean})")


# ---------------------------------------------------------------- live bodies (Crafter)
def crafter_cfg(sb, n=2, lifelong=True, options=False, arch=None, lr=None, steps=12):
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs/crafter.yaml")))
    cfg["seed"] = 0
    cfg["world_model"].update({"stochastic_size": 8, "stochastic_classes": 8, "deterministic_size": 64,
                               "encoder_hidden": 64, "decoder_hidden": 64, "batch_size": 4, "sequence_length": 8,
                               "train_iters": 1, "buffer_capacity": 4000})
    cfg["environment"]["max_episode_steps"] = steps
    cfg["parallel_envs"] = {"enabled": n > 1, "num_envs": n}
    if lifelong:
        cfg["lifelong"] = {"enabled": True, "forever": False, "segment_len": 30, "wm_train_every": 10 ** 9,
                           "goal_horizon": 10 ** 9, "state_decay": 1.0, "reset_on_death_only": True,
                           "stop_file": os.path.join(sb, "STOP")}
    cfg["policy"].update({"n_steps": 10 ** 9, "minibatch_size": 16, "min_rows_per_update": 0,
                          "max_env_steps_per_update": 0, "target_kl": 0.05, "kl_check": "rollout", "kl_check_every": 1,
                          "scouts_in_ppo": True, "memory": "lstm", "telemetry": {"ppo_extra": True}})
    if arch:
        cfg["policy"]["arch"] = arch
    if lr is not None:
        cfg["policy"]["learning_rate"] = lr
    cfg["skill_bank"]["storage_dir"] = os.path.join(sb, "bank")
    cfg["loop"]["verbose"] = 0
    cfg.setdefault("skills_as_options", {})
    cfg["skills_as_options"].update({"enabled": bool(options), "k_slots": 4, "max_option_steps": 6,
                                     "scouts_use_options": True, "gate_by_preconditions": False,
                                     "competence_floor": 0.0})
    return cfg


def body_rows_ok(p):
    """mem on every row; after a terminal row of a stream: zero state, continuity False; continuity share."""
    n = len(p.rollout_obs)
    aligned = len(p.rollout_mem_h) == len(p.rollout_mem_c) == len(p.rollout_mem_cont) == n
    bad, after, prev = [], 0, {}
    for i, (s, d) in enumerate(zip(p.rollout_stream, p.rollout_dones)):
        if prev.get(s):
            after += 1
            if p.rollout_mem_cont[i] or np.abs(p.rollout_mem_h[i]).max() > 0:
                bad.append(i)
        prev[s] = bool(d)
    # a row whose continuity is False and whose state is non-zero may only be a stream's first row in this rollout
    firsts, seen = set(), set()
    for i, s in enumerate(p.rollout_stream):
        if s not in seen:
            firsts.add(i)
            seen.add(s)
    odd = [i for i in range(n) if not p.rollout_mem_cont[i] and np.abs(p.rollout_mem_h[i]).max() > 0
           and i not in firsts]
    cont = float(np.mean(p.rollout_mem_cont)) if n else 0.0
    return aligned, bad, after, odd, cont, n


def live(tag, cfg, run, check_kl=False, no_reset=False):
    from developmental_ai.core.developmental_loop import DevelopmentalAI
    torch.manual_seed(0)
    np.random.seed(0)
    ai = DevelopmentalAI(config=cfg)
    try:
        assert ai.policy.memory == "lstm", "the config did not switch the memory on: everything below would be vacuous"
        if no_reset:                         # falsifier: the bodies' reset hook removed
            ai._mem_reset = lambda *a, **k: None
        run(ai)
        p = ai.policy
        aligned, bad, after, odd, cont, n = body_rows_ok(p)
        streams = sorted(set(p.rollout_stream))
        m = p.train_step(n_epochs=2, last_value={s: 0.0 for s in streams})
        kl = kl_of(m)
        ok = (aligned and n > 0 and not bad and not odd and cont > 0.5 and m.get("memory") == "lstm"
              and m.get("mem_chunks", 0) >= 1 and np.isfinite(m["policy_loss"]))
        if check_kl:
            ok = ok and kl < 1e-6
        if no_reset:
            check(tag, len(bad) > 0, f"without the reset hook {len(bad)} of {after} rows after a terminal carry state")
            return ai
        check(tag, ok, f"{n} rows, streams {streams}, mem on every row {aligned}, continuity {cont:.2f}, "
              f"{after} rows after a terminal all zero/False (bad {bad[:4]}), unexplained breaks {odd[:4]}, "
              f"chunks {m.get('mem_chunks')}" + (f", live KL {kl:.2e}" if check_kl else ""))
        return ai
    finally:
        try:
            ai.close()
        except Exception:
            pass


def r4_r5():
    tmp = tempfile.mkdtemp(prefix="_policy_memory_live_")
    try:
        # R-4: two segments of the live lifelong body, options off
        from developmental_ai.core.developmental_loop import DevelopmentalAI
        out = {}
        for falsify in (False, True):
            torch.manual_seed(0)
            np.random.seed(0)
            ai = DevelopmentalAI(config=crafter_cfg(os.path.join(tmp, f"r4{int(falsify)}"), steps=200))
            try:
                ai._collect_segment()
                p = ai.policy
                n1 = len(p.rollout_obs)
                h_end = p._mem_state[0][0].reshape(-1).clone()
                if falsify:
                    p.reset_memory()             # a body that resets the memory every segment
                ai._collect_segment()
                j = next(i for i in range(n1, len(p.rollout_obs)) if p.rollout_stream[i] == 0)
                out[falsify] = (float(np.abs(p.rollout_mem_h[j] - h_end.cpu().numpy()).max()), bool(p.rollout_mem_cont[j]),
                                float(h_end.abs().max()))
            finally:
                ai.close()
        d, c, hmag = out[False]
        check("R-4", d == 0.0 and c and hmag > 0.0, f"segment 2's first stream-0 row: mem_in == end-of-segment-1 state "
              f"(max |d| {d}, |h| {hmag:.3f}), continuity {c}")
        fd, fc, _ = out[True]
        check("R-4 falsifier", fd > 1e-3 and not fc, f"per-segment reset: max |d| {fd:.3f}, continuity {fc}")

        def segs(k):
            return lambda ai: [ai._collect_segment() for _ in range(k)]
        def dying(ai):
            # lifelong Crafter rarely ends a life in 90 steps: make streams 0 and 1 die every 13th step so the death
            # reset (lifelong_state.death_reset + the memory reset beside it) is exercised in the live body
            ai._start_stream() if not ai._stream_started else None
            ai._stream_started = True
            for e in (0, 1):
                env = ai._parallel_envs[e]
                orig, k = env.step, [0]

                def step(a, _orig=orig, _k=k):
                    o, r, term, trunc, info = _orig(a)
                    _k[0] += 1
                    return o, r, bool(term or _k[0] % 13 == 0), trunc, info
                env.step = step
            segs(3)(ai)
        live("R-5 lifelong+options", crafter_cfg(os.path.join(tmp, "a"), n=3, options=True), dying)
        live("R-5 falsifier", crafter_cfg(os.path.join(tmp, "a2"), n=3, options=True), dying, no_reset=True)
        live("R-5 episodic parallel", crafter_cfg(os.path.join(tmp, "b"), n=2, lifelong=False),
             lambda ai: [ai._run_episode_parallel(use_dream_actor=False) for _ in range(3)])
        live("R-5 single env", crafter_cfg(os.path.join(tmp, "c"), n=1, lifelong=False),
             lambda ai: [ai._run_episode() for _ in range(3)])
        live("R-5 live R-1 (rssm, lr 0)", crafter_cfg(os.path.join(tmp, "d"), n=2, arch="rssm", lr=0.0), segs(2),
             check_kl=True)

        # R-7 skip / zero through the live distillation
        res = {}
        for mode in ("skip", "zero"):
            cfg = crafter_cfg(os.path.join(tmp, f"r7{mode}"), n=2)
            cfg["policy"]["memory_distill"] = mode
            torch.manual_seed(0)
            np.random.seed(0)
            ai = DevelopmentalAI(config=cfg)
            try:
                ai._collect_segment()
                ai._collect_segment()
                w0 = [q.detach().clone() for q in ai.policy.actor.parameters()]
                ai.dream_distill_weight = max(float(getattr(ai, "dream_distill_weight", 0.0) or 0.0), 1.0)
                ai.dream_distill_min_weight = 0.0
                ai.dream_distill_value_gate = False
                ai.dream_distill_trust_gate = False
                ai.dream_distill_anneal = False
                ai.dream_distill_measure_only = False
                r = ai._distill_dream_to_real()
                moved = max(float((a - b).abs().max()) for a, b in zip(ai.policy.actor.parameters(), w0))
                res[mode] = (r, moved)
            finally:
                ai.close()
        rs, ms = res["skip"]
        check("R-7 skip", rs.get("dream_distill_memory_skip") == 1.0 and ms == 0.0,
              f"skip: distillation returned {sorted(rs)} and moved the actor by {ms}")
        rz, mz = res["zero"]
        check("R-7 falsifier", mz > 0.0 and np.isfinite(rz["dream_distill_loss"]),
              f"zero: the same call trains the actor (moved {mz:.2e}, loss {rz['dream_distill_loss']:.4f})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def r2b():
    """R-2b: callers outside training (the planner's ActorCriticFallback) keep their own memory key and never step a
    training stream's state. Falsifier: the same call routed to stream 0 changes stream 0's state."""
    from developmental_ai.foundation.planning import ActorCriticFallback
    p = make()
    rng = np.random.default_rng(5)
    collect(p, rng, 3, streams=(0,))
    before = [t.clone() for t in p._mem_state[0]]
    kn = np.zeros(KN, np.float32)
    pr = np.zeros(PRO, np.float32)
    fb = ActorCriticFallback(p, knowledge=kn, proprio=pr)
    for _ in range(3):
        fb(rng.standard_normal(OBS).astype(np.float32))
    moved = max(float((a - b).abs().max()) for a, b in zip(p._mem_state[0], before))
    check("R-2b", moved == 0.0 and "planner" in p._mem_state,
          f"planner fallback leaves stream 0's memory untouched (change {moved}) and keeps its own key")
    for _ in range(3):
        p.select_action(rng.standard_normal(OBS).astype(np.float32), knowledge=kn, proprio=pr, stream=0)
    moved_f = max(float((a - b).abs().max()) for a, b in zip(p._mem_state[0], before))
    check("R-2b-falsifier", moved_f > 0.0, f"routed to stream 0 instead, the state moves ({moved_f:.3f})")


def r1h():
    """R-1h: the exact re-run holds for arch `hybrid` (the arch every rung uses, GOV-036 L2) in the live lifelong body:
    its CNN re-reads STORED frames, so any difference between the stored and the acted frame would enter the memory's
    input and compound along a chunk. With lr 0 over two live segments the update's KL is below 1e-6 (measured 0.0 for
    seeds 0 and 1, with and without the LSTM, 2026-12-10)."""
    tmp = tempfile.mkdtemp(prefix="_policy_memory_hyb_")
    try:
        def run(ai):
            ai._collect_segment()
            ai._collect_segment()
        live("R-1h", crafter_cfg(os.path.join(tmp, "h"), arch="hybrid", lr=0.0, steps=200), run, check_kl=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def r12():
    """R-12 growth: tools/grow_brain.py leaves an LSTM policy checkpoint as is (verify_policy does not check the LSTM),
    with the GOV-036 reason. FALSIFIER: a `none` checkpoint is not refused for that reason (it goes on to growth)."""
    from types import SimpleNamespace
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import grow_brain as G

    class WM:
        def __init__(self, d):
            self.d = d

        def eval(self):
            return self

        def observe_sequence(self, obs, act, pro=None):
            n = obs.shape[0] * obs.shape[1]
            return {"h": torch.zeros(n, self.d // 2), "z": torch.zeros(n, self.d - self.d // 2)}, None

    b = {"observations": torch.zeros(2, 3, 4), "actions": torch.zeros(2, 3, 2)}
    out = {}
    for mem in ("lstm", "none"):
        d = tempfile.mkdtemp(prefix="_policy_memory_grow_")
        try:
            torch.save(make(memory=mem).get_state_dict(), os.path.join(d, "policy.pt"))
            rep = {}
            G._grow_readers(d, WM(8), WM(16), SimpleNamespace(latent=8), SimpleNamespace(latent=16), b, 1e-4, 0, rep)
            out[mem] = str(rep.get("readers", {}).get("policy.pt"))
        finally:
            shutil.rmtree(d, ignore_errors=True)
    check("R-12", out["lstm"].startswith("left as is (policy.memory lstm"), f"lstm policy: {out['lstm'][:90]}")
    check("R-12-falsifier", "policy.memory lstm" not in out["none"], f"none policy: {out['none'][:90]}")


def main() -> int:
    print("[policy-memory] GOV-036 L1, policy.memory lstm")
    r12()
    r1h()
    r1()
    r2()
    r2b()
    r3()
    r6()
    r7_unit()
    r8()
    r9()
    r10()
    r4_r5()
    if FAILS:
        print(f"[policy-memory] FAILED: {FAILS}")
        return 1
    print("[policy-memory] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
