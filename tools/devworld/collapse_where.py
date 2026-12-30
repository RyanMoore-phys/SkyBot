"""Where does a collapse start? (GOV-039 8.31). Looks inside WM2's lessons; nothing in the brain, its lessons or its luck is changed.

  replay   the kept study of lesson_watch.py --from, lesson for lesson, with what flows back through it written down: how hard each PART of the brain is pushed, how the push
           grows from moment to moment on its way back through the 32, and what the sorting looks like meanwhile. On the processor a study repeats to the last bit.
  gain     asked of any saved brain: a push of size 1 is put on the slots of a lesson's last moment. How large is it when it arrives at the first? By how much does the
           sorting (`attend`) and by how much the prediction (`step`) multiply it at each moment? Below 1 it fades, above 1 it explodes.
  stretch  asked of any saved brain: by how much can the sorting of ONE moment multiply a push at most? How many moments multiply it by more than 10 (tipping points)?
  cuts     a kept lesson pushed back again and again, each time with one path of the sorting closed: which one does the explosion need?

    python tools/devworld/collapse_where.py replay --out FILE.npz [--keep A:B] -- --log LOG.npz --from snap_15500.pt --stop 15760 -- learn ...
    python tools/devworld/collapse_where.py gain|stretch --lb34 RUNS/lb34 --life 5 --out FILE.json BRAIN.pt [BRAIN.pt ...]
    python tools/devworld/collapse_where.py cuts --out FILE.json lesson_15732.pt [...]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

PARTS = {"eye": ("enc.",), "eye_out": ("pos_in.", "norm_in.", "mlp_in."), "sort": ("q.", "k.", "v.", "norm_s.", "tau"), "sort_gru": ("upd.",), "sort_mlp": ("mlp_s.",), "start": ("init",),
         "predict": ("dyn.", "dyn_out."), "told": ("act_tok.", "gap_tok."), "draw": ("pos_dec.", "dec."), "scene": ("scene",)}


def part_of(name):
    """The part of the brain a weight belongs to; whatever is not in `rssm` is a reward or continue head."""
    if not name.startswith("rssm."):
        return "heads"
    hit = [p for p, starts in PARTS.items() if any(name[5:].startswith(s) for s in starts)]
    if len(hit) != 1:
        raise ValueError(f"{name}: {hit}")
    return hit[0]


NAMES = tuple(PARTS) + ("heads",)
LOOK = ("eye_size", "eye_one_way", "f_size", "k_size", "logit_top", "mass_least", "slot_first", "slot_last", "slot_most", "tau")


@torch.no_grad()
def looks(core, x64, f, preds, posts):
    """What the parts put out in this lesson, in the order of LOOK."""
    e = core.enc(x64)
    flat = e.permute(0, 2, 3, 1).reshape(-1, e.shape[1])
    one = float(flat.mean(0).square().sum() / flat.square().sum(1).mean().clamp(min=1e-12))      # 1 = the same everywhere, in every picture
    kf, q = core.k(f), core.q(core.norm_s(torch.stack(preds, 1)))
    logits = torch.einsum("btnd,btkd->btnk", kf, q) / core.D ** .5
    size = torch.stack(posts, 1).norm(dim=-1)                                                    # [B, T, K]
    return [float(flat.norm(dim=1).mean()), one, float(f.norm(dim=-1).mean()), float(kf.norm(dim=-1).mean()), float(logits.abs().max()),
            float(torch.softmax(logits, -1).mean(2).min()), float(size[:, 0].mean()), float(size[:, -1].mean()), float(size.max()), float(core.tau.exp())]


def stand_in(keep=(0, 0), into=None):
    """Stand around WM2's lesson, inside the recorder of lesson_watch.py. Returns (rows, now, undo); now["first"] = the number of the lesson before the first one seen."""
    from developmental_ai.world_model.wm2 import WM2Core, WM2WorldModel
    lesson, attend, rows, now = WM2WorldModel.train_step, WM2Core.attend, [], {"first": -1}

    def watched(core, f, init):
        post, mass = attend(core, f, init)
        if now.get("on") and post.requires_grad:
            t = len(now["posts"])
            now["posts"].append(post.detach()), now["preds"].append(init.detach()), now["f"].append(f.detach())
            post.register_hook(lambda g, t=t: now["back"].__setitem__((0, t), g.detach().flatten(1).norm(dim=1)))
            if init.requires_grad:
                init.register_hook(lambda g, t=t: now["back"].__setitem__((1, t), g.detach().flatten(1).norm(dim=1)))
        return post, mass

    def told(wm, obs, *a, **k):
        at, n = now["first"] + len(rows) + 1, wm.updates + wm.nonfinite_steps
        if into and keep[0] <= at < keep[1]:
            torch.save({"wm": {x: v.clone() for x, v in wm.state_dict().items()}, "init": wm.init_kwargs, "lesson": (obs.clone(), *a), "more": k, "luck": np.random.get_state()},
                       os.path.join(into, f"lesson_{at}.pt"))
        now.update(on=True, posts=[], preds=[], f=[], back={}, look=[np.nan] * len(LOOK))
        B, T = obs.shape[:2]
        before = wm.optimizer.register_step_pre_hook(lambda *_: now.update(look=looks(wm.rssm, wm._frames(obs.reshape(B * T, -1))[0], torch.stack(now["f"], 1), now["preds"], now["posts"])))
        try:                                                      # looked at with the weights the lesson was given to, not with those it left
            got = lesson(wm, obs, *a, **k)
        finally:
            now["on"] = False
            before.remove()
        gn = wm.last_step_stats["grad_norm"]
        if len(now["posts"]) != T or wm.updates + wm.nonfinite_steps != n + 1:
            raise RuntimeError(f"{len(now['posts'])} sortings in a lesson of {T} moments, {wm.updates + wm.nonfinite_steps - n} steps")
        undo = max(1.0, (gn + 1e-6) / wm.grad_clip)                  # the limit has already shortened what the weights hold
        push = dict.fromkeys(NAMES, 0.0)
        for name, p in wm.named_parameters():
            if p.grad is not None:
                push[part_of(name)] += float(p.grad.norm()) ** 2
        back = np.full((2, T, B), np.nan)
        for (which, t), g in now["back"].items():
            back[which, t] = g.cpu().numpy()
        rows.append((gn, [push[x] ** .5 * undo for x in NAMES], back, now["look"]))
        return got

    WM2WorldModel.train_step, WM2Core.attend = told, watched

    def undo():
        WM2WorldModel.train_step, WM2Core.attend = lesson, attend
    return rows, now, undo


def replay(a, words):
    import lesson_watch as L
    rows, now, undo = stand_in(a.keep, os.path.dirname(os.path.abspath(a.out)))
    now["first"] = int(torch.load(words[words.index("--from") + 1], map_location="cpu", weights_only=False)["lesson"]) - 1
    sys.argv = ["lesson_watch.py"] + words
    try:
        return L.main()
    finally:
        undo()
        np.savez_compressed(a.out, first=now["first"] + 1, push=[r[0] for r in rows], parts=[r[1] for r in rows], back=[r[2] for r in rows], looks=[r[3] for r in rows], names=NAMES, looked=LOOK)


def gain(wm, x, a, gap, draws=4, seed=0):
    """How a push of size 1 on the last moment's slots grows on its way back. -> per lesson [the whole way, the sorting's share, the prediction's share], each as a factor a moment."""
    core = wm.rssm
    B, T = x.shape[:2]
    with torch.no_grad():
        seen = core.features(wm._frames(x.reshape(B * T, -1))[0]).view(B, T, 64, 64)
        a_in = wm._aligned(a) * (gap <= 0)[..., None]
    z, posts, preds = core.init.detach().expand(B, -1, -1).clone().requires_grad_(), [], []
    for t in range(T):
        preds.append(core.step(z, a_in[:, t], gap[:, t]))
        z, _ = core.attend(seen[:, t], preds[-1])
        posts.append(z)
    luck, out = torch.Generator().manual_seed(seed), []
    for d in range(draws):
        v = torch.randn(z.shape, generator=luck)
        v = v / v.flatten(1).norm(dim=1)[:, None, None]
        got = torch.autograd.grad(z, posts[:-1] + preds[1:], v, retain_graph=d < draws - 1)
        s = torch.stack([g.flatten(1).norm(dim=1) for g in got], 1).clamp(min=1e-30).log()        # [B, posts 0..T-2 and then preds 1..T-1]
        post, pred = torch.cat([s[:, :T - 1], torch.zeros(B, 1)], 1), s[:, T - 1:]
        out.append(torch.stack([(post[:, 0] - post[:, -1]) / (T - 1), (pred - post[:, 1:]).mean(1), (post[:, :-1] - pred).mean(1)], 1))
    return torch.stack(out).mean(0).exp().numpy()


def stretch(wm, x, a, gap, rounds=6, seed=0):
    """The most each single moment's sorting can multiply a push (its largest singular value, by power iteration) -> [lessons, moments - 1]."""
    core, (B, T) = wm.rssm, x.shape[:2]
    with torch.no_grad():
        f = core.features(wm._frames(x.reshape(B * T, -1))[0]).view(B, T, 64, 64)
        a_in, z, preds = wm._aligned(a) * (gap <= 0)[..., None], core.init.expand(B, -1, -1), []
        for t in range(T):
            preds.append(core.step(z, a_in[:, t], gap[:, t]))
            z = core.attend(f[:, t], preds[-1])[0]
    y = torch.stack(preds[1:], 1).flatten(0, 1).requires_grad_()
    one = lambda u: u.flatten(1).norm(dim=1)[:, None, None].clamp(min=1e-12)
    out, v = core.attend(f[:, 1:].flatten(0, 1), y)[0], torch.randn(y.shape, generator=torch.Generator().manual_seed(seed))
    for _ in range(rounds):
        g = torch.autograd.grad(out, y, v / one(v), retain_graph=True)[0]
        d = torch.zeros_like(out, requires_grad=True)             # forward through the same moment: the way back of the way back
        v = torch.autograd.grad(torch.autograd.grad(out, y, d, create_graph=True)[0], d, (g / one(g)).detach())[0].detach()
    return one(v)[:, 0, 0].view(B, T - 1).numpy()


CUTS = ("", "query", "weights", "share_out", "gate", "carry", "mlp", "first_round")


def cut_open(cut):
    """WM2Core.attend written out, the same numbers to the bit, with one way back closed ("" = none)."""
    def shut(name, v):
        return v.detach() if name == cut else v

    def attend(c, f, init):
        kf, vf, sl = c.k(f), c.v(f), init
        for i in range(2):
            sl = shut("first_round", sl) if i else sl
            q = c.q(c.norm_s(shut("query", sl)))                  # what a slot held asks for its part of the picture (all of wm2.calm_sort)
            attn = torch.softmax(torch.einsum("bnd,bkd->bnk", kf, q) / c.D ** .5, -1) + 1e-8
            w = shut("weights", attn / shut("share_out", attn.sum(1, keepdim=True)))
            u = torch.einsum("bnk,bnd->bkd", w, vf)
            sl = c.upd(u.reshape(-1, c.D), shut("carry", sl).reshape(-1, c.D)).view(u.shape)
            sl = sl + c.mlp_s(shut("mlp", sl))
        mass = attn.mean(1)
        return init + shut("gate", (mass / (mass + c.tau.exp()))[..., None]) * (sl - init), mass
    return attend


def cuts(path):
    """{closed path: how hard the whole lesson pushes}, for one lesson kept by `replay --keep`."""
    from developmental_ai.world_model.wm2 import WM2Core, WM2WorldModel
    d, whole, out = torch.load(path, map_location="cpu", weights_only=False), WM2Core.attend, {}
    wm = WM2WorldModel(**d["init"])
    wm.load_state_dict(d["wm"])
    try:
        for cut in (None,) + CUTS:                                # None = WM2's own sorting: the written-out one must push exactly as hard
            WM2Core.attend = whole if cut is None else cut_open(cut)
            np.random.set_state(d["luck"]), wm.zero_grad()
            wm.train().compute_loss(*d["lesson"], **d["more"])["total"].backward()
            out[cut] = float(torch.stack([p.grad.norm() for p in wm.parameters() if p.grad is not None]).norm())
    finally:
        WM2Core.attend = whole
    if not abs(out.pop(None) - out[""]) <= 1e-3 * out[""]:
        raise RuntimeError("the sorting written out here is no longer WM2's")
    return {k or "as it is": round(v, 4) for k, v in out.items()}


def lessons(lb34, life, diary, n=16, seed=77, moments=20000):
    """Half ordinary, half stitched with the true cause, from this life; the same ones for every brain asked."""
    import look_back as K
    import open_questions as Q
    d = os.path.join(lb34, f"s{life}_d100")
    b = json.loads(open(os.path.join(d, "truth_1.json")).read().splitlines()[-1])["brain"]
    c, truth, rng = Q.pages(diary, b, 1, moments), Q.truth_of(os.path.join(d, "truth_1.jsonl"), moments), np.random.default_rng(seed)
    pairs = K.pairs_of("right", truth, 100, moments, rng)
    at, gap = rng.integers(0, moments - Q.LESSON + 1, n)[:, None] + np.arange(Q.LESSON), np.zeros((n, Q.LESSON), np.float32)
    at[n // 2:], gap[n // 2:], _ = K.stitch([pairs[j] for j in rng.integers(0, len(pairs), n - n // 2)], rng)
    return torch.as_tensor(c["observations"][at]).float() / 255.0, torch.as_tensor(c["actions"][at]), torch.as_tensor(gap)


def load(path, like):
    """A saved brain, or the brain inside a kept study (whose settings are those of `like`)."""
    import look_back as K
    from developmental_ai.world_model.wm2 import WM2WorldModel
    got = torch.load(path, map_location="cpu", weights_only=False)
    if "state" in got:
        return K.brain(path, "cpu", gap_token=True, record=False)[0].eval()
    wm = WM2WorldModel(**{**torch.load(like, map_location="cpu", weights_only=False)["init"], "gap_token": True, "record": False})
    wm.load_state_dict(got["wm"])
    return wm.eval()


def main():
    cut = sys.argv.index("--") if "--" in sys.argv else len(sys.argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("replay", "gain", "stretch", "cuts"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", type=lambda s: [int(x) for x in s.split(":")], default=[0, 0], help="A:B = the brain and the lesson themselves are kept for lessons A to B-1, beside --out")
    ap.add_argument("--lb34")
    ap.add_argument("--life", type=int)
    ap.add_argument("--diary", default="/mnt/temp_drive/skybot_diary_dev")
    ap.add_argument("brains", nargs="*")
    a = ap.parse_args(sys.argv[1:cut])
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists")
    sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
    if a.cmd == "replay":
        return replay(a, sys.argv[cut + 1:])
    out = []
    if a.cmd == "cuts":
        for path in a.brains:
            out.append({"lesson": path, **cuts(path)})
            print(json.dumps(out[-1]), flush=True)
        json.dump(out, open(a.out, "w"), indent=1)
        return 0
    x, act, gap = lessons(a.lb34, a.life, a.diary, n=48 if a.cmd == "stretch" else 16)
    for path in a.brains:
        wm = load(path, os.path.join(a.lb34, "s5_d100", "wm.pt"))
        if a.cmd == "stretch":
            s = stretch(wm, x, act, gap)
            out.append({"brain": path, "life": a.life, "moments": s.size, "middle": round(float(np.median(s)), 2), "most": round(float(s.max()), 1),
                        "over_10": int((s > 10).sum()), "over_50": int((s > 50).sum())})
            print(json.dumps(out[-1]), flush=True)
            continue
        g = gain(wm, x, act, gap)
        half, row = len(g) // 2, {"brain": path, "life": a.life}
        for kind, part in (("ordinary", g[:half]), ("stitched", g[half:])):
            for k, v in (("whole", np.median(part[:, 0])), ("worst", part[:, 0].max()), ("sorting", np.median(part[:, 1])), ("prediction", np.median(part[:, 2]))):
                row[f"{k}_{kind}"] = round(float(v), 4)
        out.append(row)
        print(json.dumps(row), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
