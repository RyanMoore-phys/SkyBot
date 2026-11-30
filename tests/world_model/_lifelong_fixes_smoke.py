"""Contracts for the lifelong-learning fixes 1, 2, 3 and 5 (owner 2026-11-16: "build fixes 1-6 and queue them"; GOV-031,
ASS-035). Each is a default-off switch; OFF must leave today's model exactly as it was.

  A  FIX-1 recon_balance: off, the training term equals the reported reconstruction loss (unchanged); on, a busy (high-variance)
     window gets a SMALLER weight than a quiet one and the weights average 1. FALSIFIER: two windows of equal variance get
     weight 1 each.
  B  FIX-2 look_strata: a replay whose old era holds 9x the rows of its new era, and the eras LOOK different: off, about 10 % of
     draws come from the new era; on, about half (two look groups, one share each). FALSIFIER: the same look in both eras gives
     one group and the 10 % stays. (The first form, equal AGE bands, read 10 % on: a steadily filled ring has equal rows per
     band, so it changed nothing; replaced, 2026-11-16.)
  C  FIX-3 slow_teacher: the copy starts with the student's weights (equal parameters), the teacher has no gradient, and after
     training it has moved part of the way: neither still at the start nor at the student. FALSIFIER: decay 0 copies the student
     exactly after one update. (The KL is not zero at equal weights: each forward pass samples the latent; the first form of
     this contract assumed it was, a test defect, 2026-11-16.)
  D  FIX-5 context_infer: built, the model's losses on a batch EQUAL the model without it (FiLM starts at zero), its state
     carries `c`, `c` is not reset by initial_state, and after training steps the context weights have moved (it learns).
     Off: no `c` key, no context parameters.

Run:
    PYTHONPATH=. python tests/world_model/_lifelong_fixes_smoke.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from developmental_ai.world_model.replay_buffer import ReplayBuffer  # noqa: E402
from developmental_ai.world_model.rssm import WorldModel  # noqa: E402
from developmental_ai.world_model.slow_teacher import SlowTeacher  # noqa: E402

FAILS = []
IMG = 16


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def wm(seed=3, **kw):
    torch.manual_seed(seed)
    d = dict(obs_dim=3 * IMG * IMG, action_dim=4, stochastic_size=4, stochastic_classes=4, deterministic_size=32, hidden_dim=32,
             pixel_obs=True, image_size=IMG, film_conditioning=True)
    d.update(kw)
    return WorldModel(**d)


def batch(seed=0, B=2, T=6, scales=(1.0, 1.0)):
    g = torch.Generator().manual_seed(seed)
    obs = torch.stack([0.5 + s * 0.2 * torch.randn(T, 3 * IMG * IMG, generator=g) for s in scales[:B]]).clamp(0, 1)
    act = torch.nn.functional.one_hot(torch.randint(0, 4, (B, T), generator=g), 4).float()
    return obs, act, torch.zeros(B, T), torch.ones(B, T)


def loss(m, b, seed=11):
    torch.manual_seed(seed)
    with torch.no_grad():
        return m.compute_loss(*b)


def loss_g(m, b, seed=11):
    """A training-mode loss (gradients on, no step): the balance counts only training calls (ASS-035 5a item 4)."""
    torch.manual_seed(seed)
    return {k: (v.detach() if torch.is_tensor(v) else v) for k, v in m.compute_loss(*b).items()}


def main() -> int:
    print("[lifelong-fixes] fixes 1, 2, 3, 5")
    m = wm()
    b = batch(scales=(3.0, 0.3))
    off = loss_g(m, b)
    m.recon_balance = True
    on = loss_g(m, b)
    st = dict(m.recon_balance_stats)
    m.recon_balance_stats = None
    loss_g(m, batch(scales=(1.0, 1.0), seed=5))
    eq = m.recon_balance_stats
    _same_total = abs(float(off["total"]) - float(on["total"])) > 1e-9
    check("A", abs(float(off["reconstruction"]) - float(on["reconstruction"])) < 1e-9 and st["w_min"] < 0.5 < 1.5 < st["w_max"]
          and abs(eq["w_min"] - 1) < 0.2 and abs(eq["w_max"] - 1) < 0.2 and _same_total,
          f"reported recon unchanged; busy/quiet weights {st['w_min']:.2f}/{st['w_max']:.2f}; equal windows {eq['w_min']:.2f}/{eq['w_max']:.2f}")

    def share(look_differs, on):
        rb = ReplayBuffer(capacity=4000, obs_dim=64, action_dim=3)
        for i in range(2000):
            new = i >= 1800
            v = (1.0 if new else 0.0) if look_differs else 0.5
            o = np.full(64, v, np.float32)
            o[0] = 1.0 if new else 0.0                                 # the era marker the test reads (1 of 64 numbers: a 0.06 RMS look change, under the 0.1 radius)
            rb.add(o, i % 3, 0.0, False)
        np.random.seed(0)
        n = 0
        for _ in range(200):
            ob = rb.sample_sequences(8, 8, terminal_fraction=0.0, look_strata=on)["observations"]
            n += int((ob[:, 0, 0] > 0.5).sum())
        return n / 1600, getattr(rb, "look_strata_stats", {}).get("windows", 0)
    s_off, _ = share(True, False)
    s_on, cnt = share(True, True)
    s_same, _ = share(False, True)
    check("B", s_off < 0.15 and 0.35 < s_on < 0.65 and s_same < 0.15 and cnt == 1600,
          f"draws from the new era: off {s_off:.2f}, on {s_on:.2f}; same look in both eras {s_same:.2f}; counted {cnt}")

    m = wm()
    p0 = [p.detach().clone() for p in m.parameters()]
    m.slow_teacher = SlowTeacher(decay=0.9, weight=1.0)
    loss_g(m, batch(seed=2))                       # a training-mode loss builds the teacher (no-grad readings never do)
    equal_start = all(torch.equal(a, b) for a, b in zip(m.slow_teacher.model.parameters(), p0))
    for s in range(5):
        m.train_step(*batch(seed=10 + s))
    d_start = sum(float((t - a).abs().sum()) for t, a in zip(m.slow_teacher.model.parameters(), p0))
    d_student = sum(float((t - s_).abs().sum()) for t, s_ in zip(m.slow_teacher.model.parameters(), m.parameters()))
    grads = any(p.requires_grad for p in m.slow_teacher.model.parameters())
    m2 = wm()
    m2.slow_teacher = SlowTeacher(decay=0.0)
    m2.train_step(*batch(seed=20))
    copied = all(torch.equal(t, s_) for t, s_ in zip(m2.slow_teacher.model.parameters(), m2.parameters()))
    check("C", equal_start and not grads and d_start > 0 and d_student > 0 and m.slow_teacher.stats["updates"] == 5 and copied,
          f"starts equal {equal_start}; after 5 steps teacher moved {d_start:.3e} from the start and is {d_student:.3e} from the "
          f"student; no grad; decay 0 copies the student: {copied}")

    base, ctx = wm(), wm(context_infer={"dim": 8, "rate": 0.2})
    sd = {k: v for k, v in ctx.state_dict().items() if "ctx_" not in k}
    base.load_state_dict(sd)
    b = batch(seed=4)
    lb, lc = loss(base, b), loss(ctx, b)
    st0 = ctx.rssm.observe_step(ctx.rssm.initial_state(2, torch.device("cpu")), b[1][:, 0], ctx.embed(b[0][:, 0]))[0]
    w0 = ctx.rssm.ctx_film.weight.detach().clone()
    for s in range(5):
        ctx.train_step(*batch(seed=30 + s))
    moved = float((ctx.rssm.ctx_film.weight - w0).abs().max())
    no_c = "c" not in base.rssm.observe_step(base.rssm.initial_state(2, torch.device("cpu")), b[1][:, 0], base.embed(b[0][:, 0]))[0]
    check("D", abs(float(lb["total"]) - float(lc["total"])) < 1e-5 and "c" in st0 and "c" not in ctx.rssm.initial_state(1, torch.device("cpu"))
          and moved > 0 and no_c and base.rssm.ctx_proj is None,
          f"loss with/without the context {float(lc['total']):.5f}/{float(lb['total']):.5f}; context weights moved {moved:.2e}; off: no c")
    # E (ASS-035 5a item 1): a GROWABLE replay that grows after look strata began keeps adding and drawing (the first form
    # raised IndexError at the first row past the old capacity; the gym ring is fixed, so A to D never saw it)
    rng = np.random.default_rng(0)
    gb = ReplayBuffer(64, 48, 4, growth={"enabled": True, "block_transitions": 1000, "hard_max_gb": 1, "max_ram_frac": 0.5})
    for _ in range(100):
        gb.add(rng.random(48).astype(np.float32), 0, 0.0, False)
    gb.sample_sequences(4, 8, terminal_fraction=0.0, look_strata=True)
    try:
        for _ in range(2200):
            gb.add(rng.random(48).astype(np.float32), 0, 0.0, False)
            gb.maybe_grow()
        gb.sample_sequences(4, 8, terminal_fraction=0.0, look_strata=True)
        grew = len(gb._look_id) >= gb.capacity and gb.capacity > 64
        err = None
    except Exception as e:                     # noqa: BLE001 - the defect raised IndexError
        grew, err = False, repr(e)
    check("E", grew, f"capacity {gb.capacity}, group array {len(gb._look_id)}; error {err}")

    # F (ASS-035 5a item 2): with uint8 storage (pixel games' default) one noisy scene is ONE group, and two different scenes
    # are two; the first form compared 0..255 values against a 0..1 radius and filled 32 groups with one scene's noise
    def groups(two_scenes):
        ub = ReplayBuffer(2000, 48, 4, obs_uint8=True)
        r = np.random.default_rng(1)
        for i in range(600):
            base = 0.8 if (two_scenes and i >= 300) else 0.2
            ub.add(np.clip(base + 0.02 * r.standard_normal(48), 0, 1).astype(np.float32), 0, 0.0, False)
        ub.sample_sequences(4, 8, terminal_fraction=0.0, look_strata=True)
        return len(ub._look_centroids)
    g1, g2 = groups(False), groups(True)
    check("F", g1 == 1 and g2 == 2, f"uint8 storage: one scene -> {g1} group(s), two scenes -> {g2}")

    # G (ASS-035 5a items 3 and 4): the teacher runs in TRAIN mode (sampled latents, the student's own mode), and a no-grad
    # held-out reading neither builds a teacher nor counts a balance call
    m = wm()
    m.recon_balance = True
    m.slow_teacher = SlowTeacher()
    with torch.no_grad():
        m.compute_loss(*batch(seed=7))
    no_count = m.slow_teacher.model is None and getattr(m, "recon_balance_stats", None) is None
    m.train_step(*batch(seed=8))
    check("G", no_count and m.slow_teacher.model.training and m.recon_balance_stats["calls"] == 1,
          f"no-grad reading built no teacher and counted nothing: {no_count}; teacher in train mode: {m.slow_teacher.model.training}")
    # H (ASS-035 5b): look strata WITH prioritized replay (on in the base config the universal brain inherits). The first form
    # ran only without PER, so in the real loop it never drew: H fails on it (0 windows counted). With PER on it must still draw
    # about half from the new era, and the importance weights must stay finite and in (0, 1].
    pb = ReplayBuffer(capacity=4000, obs_dim=64, action_dim=3)
    for i in range(2000):
        o = np.full(64, 1.0 if i >= 1800 else 0.0, np.float32)
        pb.add(o, i % 3, 0.0, False)
    np.random.seed(0)
    newn, wts = 0, []
    for _ in range(200):
        bt = pb.sample_sequences(8, 8, terminal_fraction=0.0, prioritized=True, look_strata=True)
        newn += int((bt["observations"][:, 0, 0] > 0.5).sum())
        wts.append(bt["weights"].numpy() if hasattr(bt.get("weights"), "numpy") else np.asarray(bt.get("weights", np.ones(8))))
    w = np.concatenate(wts)
    share = newn / 1600
    drawn = getattr(pb, "look_strata_stats", {}).get("windows", 0)
    check("H", 0.35 < share < 0.65 and drawn == 1600 and np.isfinite(w).all() and w.max() <= 1.0 + 1e-6 and w.min() > 0,
          f"with prioritized replay: new-era share {share:.2f}, look-strata windows {drawn}, weights {w.min():.3f}..{w.max():.3f}")
    print(f"[lifelong-fixes] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
