"""Contracts for world_model.feed_probs (ASS-042; owner 2026-12-01: "go ahead with the posterior-probabilities screen").

The incident (ASS-041 8.2, jobs 369-371): on the cue T-maze the posterior's probabilities kept a one-frame cue (a probe read
them at 1.00) but differed by about 0.003 between cues, so the categorical SAMPLE z, and through it h, read the cue at chance
in 8 of 9 trained brains, even with the cue visible on every frame. feed_probs gives the next h the probabilities: "add"
(as well as the sample) or "replace" (instead of it, for the GRU only).

  A  off is today's model: no probs_proj, no "zp" key, and observe_step's h equals the original formula
     gru_norm(gru(gru_input_proj(film(a, z)), h)) bit for bit.
  B  on (each mode): "zp" is the posterior's (observe) or prior's (imagine) probabilities; every module the off model has
     starts with the same weights (fork_rng), so the switch is the one difference; "replace" adds no module.
  C  THE INCIDENT, planted: two inputs whose posterior probabilities differ by about 0.006; sampling on. A linear probe
     reads the cue from h_1 at >= 0.9 with "replace". Falsifier: the same model off reads at chance (< 0.62).
     "add" is MEASURED, not asserted: at initialisation the sample's noise swamps the side input (first run, 2026-12-01:
     0.487 vs off 0.497), so "add" can carry a faint cue only if training amplifies probs_proj. Its reading is printed.
  D  resets and missing keys: a row whose z is all zeros (any reset site zeroes z) feeds zp = 0, so a stale zp cannot leak
     into a new episode; a state without "zp" falls back to z and is counted in feed_probs_stats.
  E  the config switch reaches the model through the loop (one read of world_model.feed_probs) and core: pc refuses it.
  G  dream starts (the cold review, 2026-12-01): observe_sequence returns "zp" when on and only then, so the two dream-start
     sites in the loop can slice it instead of starting every dream from the one-hot fallback.
  F  the scorer's signs (tools/reftest/fp_check.py; the owner's ASS-040 recheck): planted runs where the replace arm scores
     +0.6 and the control 0.0 read hid_lat_fpreplace_vs_hid_lat_better > 0 and P-F3 True; the falsifier swaps them and
     must read < 0 and P-F3 False.

Run:
    PYTHONPATH=.:tools/reftest ./venv/bin/python tests/world_model/_feed_probs_smoke.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "reftest"))
import torch  # noqa: E402
from developmental_ai.world_model.rssm import RSSM, WorldModel  # noqa: E402

FAILS = []


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def rssm(mode, seed=0, obs=32, act=4):
    torch.manual_seed(seed)
    r = RSSM(obs, act, stochastic_size=8, stochastic_classes=8, deterministic_size=64, hidden_size=48,
             film_conditioning=True)
    if mode != "off":
        r.enable_feed_probs(mode)
    return r


def main():
    # A
    r = rssm("off")
    st = r.initial_state(3, torch.device("cpu"))
    a = torch.eye(4)[:3]
    o = torch.randn(3, 32)
    s1, _ = r.observe_step(st, a, o)
    s2, _ = r.observe_step(s1, a, o)
    h_ref = r.gru_norm(r.gru(r.gru_input_proj(r.film(a, s1["z"])), s1["h"]))
    check("A", r.probs_proj is None and set(st) == {"h", "z"} and set(s2) == {"h", "z"} and torch.equal(s2["h"], h_ref),
          f"off: keys {sorted(s2)}, h equals the original formula {torch.equal(s2['h'], h_ref)}")

    # B
    for mode, want_extra in (("add", ["probs_proj.bias", "probs_proj.weight"]), ("replace", [])):
        r_on, r_off = rssm(mode), rssm("off")
        sd_on, sd_off = r_on.state_dict(), r_off.state_dict()
        same = all(torch.equal(sd_on[k], sd_off[k]) for k in sd_off)
        extra = sorted(set(sd_on) - set(sd_off))
        st = r_on.initial_state(3, torch.device("cpu"))
        s1, inf = r_on.observe_step(st, a, o)
        want = torch.softmax(inf["posterior_logits"].view(3, 8, 8), -1).reshape(3, -1)
        im = r_on.imagine_step(s1, a)
        want_im = torch.softmax(r_on.prior_net(im["h"]).view(3, 8, 8), -1).reshape(3, -1)
        check("B", same and extra == want_extra and torch.allclose(s1["zp"], want)
              and torch.allclose(im["zp"], want_im, atol=1e-6) and "zp" in st,
              f"{mode}: shared weights identical {same}; new {extra}; zp = posterior probs "
              f"{torch.allclose(s1['zp'], want)}; imagine zp = prior probs {torch.allclose(im['zp'], want_im, atol=1e-6)}")

    # C
    import cue_hprobe as HP

    def h1_acc(mode):
        m = rssm(mode, seed=3)
        m.train()                                    # sampling on, as in the live trainer
        g = torch.Generator().manual_seed(11)
        base = torch.randn(1, 32, generator=g)
        cue_dir = torch.randn(1, 32, generator=g)
        n = 600
        y = (torch.rand(n, generator=g) < 0.5).float()
        obs0 = base.repeat(n, 1) + 0.02 * (2 * y[:, None] - 1) * cue_dir   # a faint cue: probabilities barely move
        act = torch.zeros(n, 4)
        act[:, 1] = 1.0
        with torch.no_grad():
            st = m.initial_state(n, torch.device("cpu"))
            s0, inf0 = m.observe_step(st, torch.zeros(n, 4), obs0)
            s1, _ = m.observe_step(s0, act, base.repeat(n, 1))           # frame 1: no cue
            p0 = torch.softmax(inf0["posterior_logits"].view(n, 8, 8), -1)
            pdiff = float((p0[y == 1].mean(0) - p0[y == 0].mean(0)).abs().max())
        return HP.cv_acc(s1["h"].numpy(), y.numpy().astype(int)), pdiff
    acc_rep, pd = h1_acc("replace")
    acc_add, _ = h1_acc("add")
    acc_off, _ = h1_acc("off")
    check("C", acc_rep >= 0.9 and acc_off < 0.62,
          f"posterior probabilities differ by at most {pd:.4f}; h_1 reads the cue {acc_rep:.3f} with replace, "
          f"falsifier (off) {acc_off:.3f}; add at initialisation (measured, not asserted) {acc_add:.3f}")

    # D
    m = rssm("add")
    st = m.initial_state(2, torch.device("cpu"))
    s1, _ = m.observe_step(st, torch.eye(4)[:2], torch.randn(2, 32))
    stale = {"h": s1["h"].clone(), "z": s1["z"].clone(), "zp": s1["zp"].clone()}
    stale["z"][0] = 0.0                              # a reset site zeroed row 0's z (and h) but not zp
    stale["h"][0] = 0.0
    clean = {"h": stale["h"].clone(), "z": stale["z"].clone(), "zp": stale["zp"].clone()}
    clean["zp"][0] = 0.0
    x_st = m._gru_in(m.film(torch.eye(4)[:2], stale["z"]), stale, m.gru_input_proj, "observe")
    x_cl = m._gru_in(m.film(torch.eye(4)[:2], clean["z"]), clean, m.gru_input_proj, "observe")
    before = dict(m.feed_probs_stats)
    m.observe_step({"h": s1["h"], "z": s1["z"]}, torch.eye(4)[:2], torch.randn(2, 32))
    fb = m.feed_probs_stats["observe_fallback"] - before["observe_fallback"]
    r2 = rssm("replace")
    zin_st = r2._z_in(stale, "observe")
    rep_ok = bool((zin_st[0] == 0).all()) and torch.equal(zin_st[1], stale["zp"][1].to(zin_st.dtype))
    check("D", torch.equal(x_st, x_cl) and fb == 1 and m.feed_probs_stats["observe_fed"] >= 1 and rep_ok,
          f"add: zeroed-z row feeds zp = 0 {torch.equal(x_st, x_cl)}; missing zp counted as fallback {fb}; "
          f"stats {m.feed_probs_stats}; replace: the reset row feeds 0, the live row its zp {rep_ok}")

    # E
    src = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    n_reads = src.count('wm_cfg.get("feed_probs"')
    refused = 0
    for bad in (dict(core="pc", feed_probs="add"), dict(feed_probs="sideways")):
        try:
            WorldModel(obs_dim=16, action_dim=4, **bad)
        except ValueError:
            refused += 1
    wm = WorldModel(obs_dim=16, action_dim=4, feed_probs="add")
    wm0 = WorldModel(obs_dim=16, action_dim=4, feed_probs="off")
    in_opt = any(p is wm.rssm.probs_proj.weight for g in wm.optimizer.param_groups for p in g["params"])
    check("E", n_reads == 1 and refused == 2 and in_opt and wm0.rssm.feed_probs_mode is None,
          f"loop reads the switch {n_reads}x; core pc and an unknown mode refused {refused}/2; probs_proj in the "
          f"optimizer {in_opt}; 'off' is off {wm0.rssm.feed_probs_mode is None}")
    # G
    seq = {}
    for mode in ("off", "replace"):
        torch.manual_seed(0)
        w = WorldModel(obs_dim=16, action_dim=4, feed_probs=mode)
        with torch.no_grad():
            st_seq, _ = w.observe_sequence(torch.randn(2, 5, 16), torch.eye(4)[torch.randint(0, 4, (2, 5))])
        seq[mode] = st_seq
    g_ok = ("zp" not in seq["off"] and "zp" in seq["replace"] and seq["replace"]["zp"].shape == seq["replace"]["z"].shape
            and bool(torch.allclose(seq["replace"]["zp"].sum(-1), torch.full((2, 5), float(w.rssm.stochastic_size)), atol=1e-3)))
    src_loop = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    n_sites = src_loop.count('if "zp" in states:')
    check("G", g_ok and n_sites == 2, f"observe_sequence keys off {sorted(seq['off'])}, replace {sorted(seq['replace'])}; "
          f"zp rows are distributions; dream-start sites slicing zp: {n_sites} (want 2)")

    # F
    import io, json, tempfile, contextlib
    import fp_check as FC

    def planted(ctrl, rep_arm):
        root = tempfile.mkdtemp()
        vals = {"hid_lat": ctrl, "hid_lat_aa": ctrl + 0.05, "hid_lat_fpreplace": rep_arm, "hid_lat_fpadd": ctrl}
        for arm, v in vals.items():
            for sd in (1, 2, 3):
                d = os.path.join(root, f"cuek_{arm}_s{sd + (1000 if arm == 'hid_lat_aa' else 0)}")
                os.makedirs(d)
                with open(os.path.join(d, "returns.jsonl"), "w") as f:
                    for e in range(100):
                        f.write(json.dumps({"return": v if e >= 50 else 0.0, "steps": e * 10, "len": 5}) + "\n")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            status = FC.score(root)
        r = json.loads(buf.getvalue())["hid_lat_fpreplace"]
        check("F-probes", status == 1 and r["P-F1_cue_reaches_h"] is None and r["P-F2_h_holds_one_frame_cue"] is None,
              "missing probe files suppress memory verdicts while play scores remain readable")
        return r["hid_lat_fpreplace_vs_hid_lat_better"], r["P-F3_policy_uses_it"]
    (up, p_up), (down, p_down) = planted(0.0, 0.6), planted(0.6, 0.0)
    check("F", all(v > 0 for v in up.values()) and p_up and all(v < 0 for v in down.values()) and not p_down
          and len(up) == 3, f"planted better {up} P-F3 {p_up}; swapped {down} P-F3 {p_down}")
    print(f"[feed-probs] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
