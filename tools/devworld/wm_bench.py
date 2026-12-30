"""WM2 reference bench: which world-model design learns infant physics from SkyBot's own D0 clips?
(GOV-037 phase P1; ASS-046; ADR-017; owner 2026-12-16: "start implementing and queuing as many runs as necessary").

Four small world models, all from scratch (ADR-016: no outside weights), trained on exactly the clips SkyBot watched in D0
(`train_frames` of the D0 clip set: 500 possible clips, 40 frames, 64 x 64, first person). No actions: this is watching.

    pixel   a miniature of SkyBot's current world model: CNN -> GRU h + categorical z (posterior/prior), full-res pixel
            reconstruction + balanced KL with free bits. Surprise = KL(posterior || prior), SkyBot's D0 instrument.
            Expected to reproduce D0b (gravity yes, permanence no): it is the bench's instrument check.
    latent  holistic latent prediction (JEPA): GRU over the CNN embedding; the target is a slow (EMA) copy of the encoder,
            LayerNormed; open-loop K-step prediction with a learned "no observation" input; VICReg variance/covariance
            guard against collapse. Surprise = 1-step latent prediction error.
    slots   object slots predicting PIXELS: slot attention (K slots) seeded from the slots it predicted (tracking), a
            presence gate (a slot that finds no evidence keeps its prediction: an object file survives occlusion by
            structure), a transformer over slots as the dynamics, a spatial-broadcast decoder at 32 x 32 ("blurry infant
            vision"); losses: reconstruct the frame from the posterior slots + predict the low-res frames 1 and K steps
            ahead open-loop. Surprise = low-res error of the frame decoded from the slots predicted BEFORE it was seen.
    slotlat the combined design (GOV-037 C-1 .. C-3): the same slots, but the 1- and K-step predictions are scored in SLOT
            space against the slots later inferred (stop-gradient, scale-normalised), and the reconstruction anchor fades
            from 1.0 to 0.2 over training ("vision matures"). Surprise: as `slots` (the decoded predicted frame), so the
            two slot designs are read by one instrument and differ only in what their prediction is trained against.

Every run reads ALL of its tests at several points of ONE training run (owner: "run multiple tests during individual
runs"); step 0 is the untrained reference of the same seed. At each readout:
  - D0 VoE: share of the 100 held-out pairs with impossible > possible surprise in the window after onset, per event;
  - D0b: impossible vs the possible-but-never-watched twin (60 pairs; ASS-045), per event and overall (the physics test);
  - hidden-object probe: a small set probe (DeepSets: sum over slots; one item for the holistic models) trained on the
    training clips to read the ball's colour, speed and position (evaluator truth, never a learner input), scored on
    held-out possible clips while the ball is FULLY HIDDEN behind a screen (permanence, continuity) and while visible
    (fully in the open and in view: instrument check). Colour and speed cannot be read from elapsed time, so they show an object kept in mind;
  - secondary surprise readouts and the effect counters (embedding spread, slots in use, gate).

    python tools/devworld/wm_bench.py positions --out POS.npz                    (once; needs MuJoCo)
    python tools/devworld/wm_bench.py train --model slotlat --seed 1 --clips D0.npz --novel D0B.npz --pos POS.npz \
        --steps 15000 --evals 0,100,500,2000,6000 --out RUN_DIR [--stream STREAM.npy]
    python tools/devworld/wm_bench.py stream --out STREAM.npy --n 15000          (P1b: fresh possible clips; needs MuJoCo)

--stream (ASS-046 section 8, P1b "more watching"): training windows come from a large set of FRESH possible clips
(uint8 [N, 40, 64, 64, 3], read as a memory map) instead of the 500 D0 training clips; every readout is unchanged (the
same probe, D0b and hidden-probe clips, the hidden probe still fitted on the 500 D0 training clips).

--target motion (ASS-046 section 9, GOV-037 C-3b, `slots` and `slotlat` only; default `colour` is the bench unchanged):
every PIXEL target of the slot designs (the reconstruction, the 1-step and K-step predictions, and the surprise readout)
becomes the low-res FRAME CHANGE, 0.5 + 0.5 * (frame t - frame t-1), 0.5 = no change (frame 0: no change), instead of
the low-res colour frame. The input is unchanged (colour frames). What moves (the ball) is then almost the whole target;
the still background and screens are not in it (Spelke's common fate).

Writes RUN_DIR/bench.json after every readout and RUN_DIR/model.pt at the end.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np

EVENTS = ("permanence", "solidity", "support", "continuity", "gravity")
NOVEL_EVENTS = ("permanence", "support", "gravity")
HIDDEN_EVENTS = ("permanence", "continuity")
SCREENS = {"permanence": [(-0.25, 0.25)], "continuity": [(-0.65, -0.25), (0.25, 0.65)]}
OCC_MARGIN = 0.12          # ball radius 0.1 + 0.02: the ball's whole width is behind the screen
WINDOW = 10                # frames read after the onset (as voe_probe.py)
TRAIN_SEED0, PROBE_SEED0, PER_EVENT_TRAIN, PER_EVENT_PROBE = 100000, 900000, 100, 20
STREAM_SEED0 = 300000      # P1b's fresh training clips (ASS-046 section 8): disjoint from train (100000+) and probe (900000+)
MODELS = ("pixel", "latent", "slots", "slotlat")
TARGETS = ("colour", "motion")


# ----------------------------------------------------------------------------------------------------------- positions
def occluded(event: str, x: np.ndarray) -> np.ndarray:
    m = np.zeros(len(x), bool)
    for lo, hi in SCREENS.get(event, []):
        m |= (x > lo + OCC_MARGIN) & (x < hi - OCC_MARGIN)
    return m


def in_open(event: str, x: np.ndarray) -> np.ndarray:
    """The ball is fully in view and clear of every screen (the instrument's 'visible' frames): inside the camera's
    field (|x| < 1.1 at the stage; the view's half-width is about 1.27) and not overlapping a screen's edge."""
    m = np.abs(x) < 1.1
    for lo, hi in SCREENS.get(event, []):
        m &= ~((x > lo - OCC_MARGIN) & (x < hi + OCC_MARGIN))
    return m


def make_positions(out: str) -> dict:
    """True object x per frame for the training clips and the held-out POSSIBLE probe clips, in the clip sets' order
    (make_voe_dataset.build: events in EVENTS order, seeds TRAIN_SEED0+i / PROBE_SEED0+i). Physics only, no rendering."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import voe_scenes as V
    out_d = {f"{s}_{k}": [] for s in ("train", "probe") for k in ("x", "col", "vx")}

    def add(split, ev, seed):
        c = V.make_clip(ev, "possible", seed, render=False)
        out_d[f"{split}_x"].append(c["pos"][:, 0])
        # the colour is the first draw of the clip's generator (voe_scenes._xml); the speed is 0 where none is set
        out_d[f"{split}_col"].append(int(np.random.default_rng(seed).integers(len(V._COLOURS))))
        out_d[f"{split}_vx"].append(float(c["params"].get("vx", 0.0)))

    for ev in EVENTS:
        for i in range(PER_EVENT_TRAIN):
            add("train", ev, TRAIN_SEED0 + i)
        for i in range(PER_EVENT_PROBE):
            add("probe", ev, PROBE_SEED0 + i)
    data = {k: np.array(v, np.float32 if not k.endswith("col") else np.int64) for k, v in out_d.items()}
    np.savez_compressed(out, **data)
    return data


# --------------------------------------------------------------------------------------------------------------- model
def slot_space_err(pred, target):
    """`slotlat`'s prediction loss: squared error between per-slot LayerNormed slots (no learned scale), so the loss is
    bounded (at most 4 per dimension) whatever the slot vectors' size. ASS-046 7.1: the first version divided by the
    target slots' batch variance (floor 1e-4) and diverged (non-finite) in 3 of 3 seeds by step 2,075."""
    import torch.nn.functional as F
    return ((F.layer_norm(pred, pred.shape[-1:]) - F.layer_norm(target, target.shape[-1:])) ** 2).mean()


def pixel_targets(xl, target: str = "colour"):
    """The slot designs' pixel target per frame. xl: low-res frames [B, T, 3, 32, 32] in [0, 1].
    colour: xl itself (the bench before ASS-046 section 9). motion: 0.5 + 0.5 * (xl_t - xl_{t-1}) in [0, 1]; frame 0
    has no earlier frame and is 'no change' (0.5)."""
    import torch
    if target == "colour":
        return xl
    if target != "motion":
        raise ValueError(target)
    return torch.cat([xl.new_full(xl[:, :1].shape, 0.5), 0.5 + 0.5 * (xl[:, 1:] - xl[:, :-1])], 1)


def build(kind: str, K: int = 5, target: str = "colour"):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def enc():
        return nn.Sequential(nn.Conv2d(3, 32, 4, 2, 1), nn.SiLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(),
                             nn.Conv2d(64, 64, 4, 2, 1), nn.SiLU(), nn.Conv2d(64, 64, 3, 1, 1))   # [B,64,8,8]

    def lowres(x):
        return F.avg_pool2d(x, 2)                                                                     # 64 -> 32

    class Dec64(nn.Module):
        def __init__(s, d):
            super().__init__()
            s.fc = nn.Linear(d, 64 * 8 * 8)
            s.net = nn.Sequential(nn.SiLU(), nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.SiLU(),
                                  nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.SiLU(), nn.ConvTranspose2d(32, 3, 4, 2, 1))

        def forward(s, v):
            return torch.sigmoid(s.net(s.fc(v).view(-1, 64, 8, 8)))

    # ------------------------------------------------------------------ pixel: miniature of the current SkyBot RSSM
    class Pixel(nn.Module):
        G, C, H = 16, 16, 256

        def __init__(s):
            super().__init__()
            Z = s.G * s.C
            s.enc, s.emb = enc(), nn.Sequential(nn.Flatten(), nn.Linear(4096, 256), nn.SiLU())
            s.gru = nn.GRUCell(Z, s.H)
            s.prior = nn.Sequential(nn.Linear(s.H, 256), nn.SiLU(), nn.Linear(256, Z))
            s.post = nn.Sequential(nn.Linear(s.H + 256, 256), nn.SiLU(), nn.Linear(256, Z))
            s.dec = Dec64(s.H + Z)

        def _dist(s, logits):
            p = torch.softmax(logits.view(-1, s.G, s.C), -1)
            return 0.99 * p + 0.01 / s.C                                                   # unimix, as DreamerV3

        def _sample(s, probs, train):
            idx = torch.distributions.Categorical(probs=probs).sample() if train else probs.argmax(-1)
            one = F.one_hot(idx, s.C).float()
            return (one + probs - probs.detach()).flatten(1)

        def run(s, x, train=True, **_):
            B, T = x.shape[:2]
            e = s.emb(s.enc(x.flatten(0, 1))).view(B, T, -1)
            h = x.new_zeros(B, s.H)
            z = x.new_zeros(B, s.G * s.C)
            rec, kl_loss, out = 0.0, 0.0, {"kl": [], "pix": [], "state": []}
            for t in range(T):
                h = s.gru(z, h)
                pr = s._dist(s.prior(h))
                po = s._dist(s.post(torch.cat([h, e[:, t]], -1)))
                if not train:
                    zp = s._sample(pr, False)
                    out["pix"].append(((lowres(s.dec(torch.cat([h, zp], -1))) - lowres(x[:, t])) ** 2).mean((1, 2, 3)))
                z = s._sample(po, train)
                lq, lp = po.log(), pr.log()
                out["kl"].append((po * (lq - lp)).sum(-1).sum(-1).detach())
                out["state"].append(torch.cat([h, po.flatten(1)], -1).detach()[:, None])
                if train:
                    dyn = (po.detach() * (lq.detach() - lp)).sum(-1).sum(-1)
                    rep = (po * (lq - lp.detach())).sum(-1).sum(-1)
                    kl_loss = kl_loss + (0.8 * dyn.clamp(min=1.0) + 0.2 * rep.clamp(min=1.0)).mean()
                    rec = rec + ((s.dec(torch.cat([h, z], -1)) - x[:, t]) ** 2).sum((1, 2, 3)).mean()
            if train:
                return (rec + kl_loss) / T, {"kl": round(float(torch.stack(out["kl"]).mean()), 3)}
            sur = torch.stack(out["kl"], 1)
            sur[:, 0] = 0.0
            pix = torch.stack(out["pix"], 1)
            pix[:, 0] = 0.0
            return {"primary": sur, "pixel": pix, "state": torch.stack(out["state"], 1)}

    # ------------------------------------------------------------------ latent: holistic JEPA
    class Latent(nn.Module):
        H, D = 256, 256

        def __init__(s):
            super().__init__()
            s.enc, s.emb = enc(), nn.Sequential(nn.Flatten(), nn.Linear(4096, s.D))
            s.gru = nn.GRUCell(s.D, s.H)
            s.null = nn.Parameter(torch.zeros(s.D))
            s.head = nn.Sequential(nn.Linear(s.H, 256), nn.SiLU(), nn.Linear(256, s.D))
            s.t_enc, s.t_emb = copy.deepcopy(s.enc), copy.deepcopy(s.emb)
            for p in list(s.t_enc.parameters()) + list(s.t_emb.parameters()):
                p.requires_grad_(False)

        def ema(s, m=0.99):
            with torch.no_grad():
                for a, b in zip(list(s.t_enc.parameters()) + list(s.t_emb.parameters()),
                                list(s.enc.parameters()) + list(s.emb.parameters())):
                    a.mul_(m).add_(b, alpha=1 - m)

        def run(s, x, train=True, K=8, starts=3, **_):
            B, T = x.shape[:2]
            e = s.emb(s.enc(x.flatten(0, 1))).view(B, T, -1)
            with torch.no_grad():
                tgt = F.layer_norm(s.t_emb(s.t_enc(x.flatten(0, 1))), (s.D,)).view(B, T, -1)
            h = x.new_zeros(B, s.H)
            null = s.null.expand(B, -1)
            hs, err = [], []
            loss = 0.0
            for t in range(T):
                pred = s.head(s.gru(null, h))                                                    # predicted BEFORE seeing t
                d = ((pred - tgt[:, t]) ** 2).mean(-1)
                err.append(d.detach())
                if t > 0:
                    loss = loss + d.mean()
                h = s.gru(e[:, t], h)
                hs.append(h)
            if not train:
                sur = torch.stack(err, 1)
                sur[:, 0] = 0.0
                return {"primary": sur, "state": torch.stack(hs, 1).detach()[:, :, None]}
            loss = loss / (T - 1)
            ol = 0.0
            for t0 in np.random.randint(0, T - K - 1, size=starts):                        # open loop: no observations
                g = hs[t0]
                for j in range(1, K + 1):
                    g = s.gru(null, g)
                    ol = ol + ((s.head(g) - tgt[:, t0 + j]) ** 2).mean()
            ol = ol / (starts * K)
            en = F.layer_norm(e.flatten(0, 1), (s.D,))
            std = en.std(0)
            var = F.relu(1.0 - std).mean()
            c = en - en.mean(0)
            cov = (c.T @ c) / (len(c) - 1)
            off = (cov - torch.diag(torch.diag(cov))).pow(2).sum() / s.D
            return loss + ol + var + 0.04 * off, {"emb_std": round(float(std.detach().mean()), 4)}

    # ------------------------------------------------------------------ slots / slotlat
    class SlotModel(nn.Module):
        D = 64

        def __init__(s, latent_pred: bool):
            super().__init__()
            s.latent_pred, s.K, s.target = latent_pred, K, target
            s.enc = enc()
            gy, gx = torch.meshgrid(torch.linspace(-1, 1, 8), torch.linspace(-1, 1, 8), indexing="ij")
            s.register_buffer("grid8", torch.stack([gx, gy], -1).view(64, 2))
            s.pos_in = nn.Linear(2, 64)
            s.norm_in = nn.LayerNorm(64)
            s.mlp_in = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64))
            s.q = nn.Linear(s.D, s.D, bias=False)
            s.k = nn.Linear(64, s.D, bias=False)
            s.v = nn.Linear(64, s.D, bias=False)
            s.norm_s = nn.LayerNorm(s.D)
            s.upd = nn.GRUCell(s.D, s.D)
            s.mlp_s = nn.Sequential(nn.LayerNorm(s.D), nn.Linear(s.D, 128), nn.SiLU(), nn.Linear(128, s.D))
            s.init = nn.Parameter(torch.randn(K, s.D) * 0.5)
            s.tau = nn.Parameter(torch.tensor(math.log(0.02)))                                  # presence gate scale
            layer = nn.TransformerEncoderLayer(s.D, 4, 128, dropout=0.0, batch_first=True)
            s.dyn = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            s.dyn_out = nn.Linear(s.D, s.D)
            nn.init.zeros_(s.dyn_out.weight)                                                   # starts as "nothing changes"
            nn.init.zeros_(s.dyn_out.bias)
            s.pos_dec = nn.Linear(2, s.D)
            s.dec = nn.Sequential(nn.Conv2d(s.D, 64, 3, 1, 1), nn.SiLU(), nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.SiLU(),
                                  nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.SiLU(), nn.Conv2d(32, 4, 3, 1, 1))   # 8 -> 32

        def features(s, x):
            f = s.enc(x).flatten(2).transpose(1, 2)                                          # [N, 64 positions, 64]
            return s.mlp_in(s.norm_in(f + s.pos_in(s.grid8)))

        def attend(s, f, init):
            """Slot attention seeded from `init` (2 iterations); returns gated slots and each slot's share of the image."""
            kf, vf = s.k(f), s.v(f)
            sl = init
            for _ in range(2):
                q = s.q(s.norm_s(sl))
                logits = torch.einsum("bnd,bkd->bnk", kf, q) / math.sqrt(s.D)
                attn = torch.softmax(logits, -1) + 1e-8                                       # slots compete for pixels
                w = attn / attn.sum(1, keepdim=True)
                u = torch.einsum("bnk,bnd->bkd", w, vf)
                sl = s.upd(u.reshape(-1, s.D), sl.reshape(-1, s.D)).view(u.shape)
                sl = sl + s.mlp_s(sl)
            mass = attn.mean(1)
            g = (mass / (mass + s.tau.exp()))[..., None]                                     # no evidence: keep the prediction
            return init + g * (sl - init), mass

        def step(s, sl):
            return sl + s.dyn_out(s.dyn(sl))

        def decode(s, sl):
            B, Kk, D = sl.shape
            b = sl.reshape(B * Kk, D, 1, 1).expand(-1, -1, 8, 8) + s.pos_dec(s.grid8).T.reshape(1, D, 8, 8)
            o = s.dec(b).view(B, Kk, 4, 32, 32)
            a = torch.softmax(o[:, :, 3:], 1)
            return (torch.sigmoid(o[:, :, :3]) * a).sum(1)

        def run(s, x, train=True, K=8, starts=3, frac=1.0, **_):
            B, T = x.shape[:2]
            f = s.features(x.flatten(0, 1)).view(B, T, 64, 64)
            xl = pixel_targets(lowres(x.flatten(0, 1)).view(B, T, 3, 32, 32), s.target)
            pred = s.init.expand(B, -1, -1)
            # GOV-038 P-D (default 0: unchanged): in training, a sequence with probability occlude_p has a 4-frame gap it
            # does not see; there the slots keep their prediction, and the gap and the frame after it are still scored
            occ = torch.zeros(B, T, dtype=torch.bool, device=x.device)
            p_occ = float(getattr(s, "occlude_p", 0.0))
            if train and p_occ > 0.0 and T >= 7:
                for b in range(B):
                    if np.random.rand() < p_occ:
                        t0 = np.random.randint(1, T - 5)
                        occ[b, t0:t0 + 4] = True
            post, masses, pix, slot_err = [], [], [], []
            rec, p1 = 0.0, 0.0
            for t in range(T):
                sl, mass = s.attend(f[:, t], pred)
                if bool(occ[:, t].any()):
                    sl = torch.where(occ[:, t][:, None, None], pred, sl)
                post.append(sl)
                masses.append(mass)
                if t > 0:
                    pe = ((s.decode(pred) - xl[:, t]) ** 2).mean((1, 2, 3))
                    d = ((pred - sl.detach()) ** 2).mean(-1)                                   # [B, K]
                    pix.append(pe.detach())
                    slot_err.append(d.max(-1).values.detach())
                    if train:
                        if s.latent_pred:
                            p1 = p1 + slot_space_err(pred, sl.detach())
                        else:
                            p1 = p1 + pe.mean()
                else:
                    pix.append(x.new_zeros(B))
                    slot_err.append(x.new_zeros(B))
                if train:
                    rec = rec + ((s.decode(sl) - xl[:, t]) ** 2).mean()
                pred = s.step(sl)
            if not train:
                return {"primary": torch.stack(pix, 1), "slot": torch.stack(slot_err, 1),
                        "state": torch.stack(post, 1).detach(), "mass": torch.stack(masses, 1).detach()}
            ol = 0.0
            for t0 in np.random.randint(0, T - K - 1, size=starts):
                g = post[t0]
                for j in range(1, K + 1):
                    g = s.step(g)
                    if s.latent_pred:
                        ol = ol + slot_space_err(g, post[t0 + j].detach())
                    else:
                        ol = ol + ((s.decode(g) - xl[:, t0 + j]) ** 2).mean()
            ol = ol / (starts * K)
            p1 = p1 / (T - 1)
            m = torch.stack(masses, 1)
            info = {"slots_used": float((m.mean((0, 1)) > 0.02).sum()), "gate_tau": round(float(s.tau.detach().exp()), 4)}
            if s.latent_pred:
                w_rec = 1.0 - 0.8 * frac                                                      # vision matures
                info["w_rec"] = round(w_rec, 3)
                return w_rec * 100 * rec / T + (p1 + ol), info
            return 100 * (rec / T + p1 + ol), info

    if target != "colour" and kind not in ("slots", "slotlat"):
        raise ValueError(f"--target {target} is defined for the slot designs only")
    if kind == "pixel":
        return Pixel()
    if kind == "latent":
        return Latent()
    if kind in ("slots", "slotlat"):
        return SlotModel(latent_pred=(kind == "slotlat"))
    raise ValueError(kind)


# ------------------------------------------------------------------------------------------------------------- readout
def infer(model, frames, dev, bs=20):
    """frames uint8 [N,T,64,64,3] -> dict of per-frame arrays (eval mode, no grad)."""
    import torch
    outs = {}
    model.eval()
    with torch.no_grad():
        for i in range(0, len(frames), bs):
            x = torch.as_tensor(frames[i:i + bs], device=dev).float().div_(255.0).movedim(-1, -3)
            for k, v in model.run(x, train=False).items():
                outs.setdefault(k, []).append(v.float().cpu().numpy())
    model.train()
    return {k: np.concatenate(v) for k, v in outs.items()}


def voe_rates(s_pos, s_imp, onset, events):
    rows = {}
    for i, ev in enumerate(events):
        w = slice(int(onset[i]), min(int(onset[i]) + WINDOW, s_pos.shape[1]))
        rows.setdefault(str(ev), []).append(float(s_imp[i, w].mean() - s_pos[i, w].mean()))
    out = {ev: round(float(np.mean(np.array(g) > 0)), 3) for ev, g in rows.items()}
    out["all"] = round(float(np.mean(np.concatenate([np.array(g) > 0 for g in rows.values()]))), 3)
    return out


def hidden_probe(train_state, train_lab, train_ev, test_state, test_lab, test_ev, dev, seed):
    """Does the state still hold the ball while it is FULLY HIDDEN? A DeepSets probe (sum over items) is trained on the
    training clips' states (all frames) to read three evaluator truths, then scored on held-out possible clips:
      - colour (4 classes, chance 0.25): WHAT is behind the screen; elapsed time cannot explain it;
      - speed vx (R^2 across clips): HOW it was moving, which says when it will come out; time cannot explain it either;
      - position x (Pearson r): where it is now (partly explained by time since the start, so secondary).
    Scored on hidden frames (the registered measure) and on visible frames (instrument check). Labels: dict of
    x [N,T], col [N], vx [N]."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.manual_seed(seed)

    def pick(state, lab, evs):
        S, X, C, V, H, O = [], [], [], [], [], []
        for i, ev in enumerate(evs):
            if str(ev) in HIDDEN_EVENTS:
                T = len(lab["x"][i])
                S.append(state[i])
                X.append(lab["x"][i])
                C.append(np.repeat(int(lab["col"][i]), T))
                V.append(np.repeat(float(lab["vx"][i]), T))
                H.append(occluded(str(ev), lab["x"][i]))
                O.append(in_open(str(ev), lab["x"][i]))
        return [np.concatenate(a) for a in (S, X, C, V, H, O)]

    S, X, C, V, _, _ = pick(train_state, train_lab, train_ev)
    St, Xt, Ct, Vt, Ht, Ot = pick(test_state, test_lab, test_ev)
    flat = S.reshape(-1, S.shape[-1])
    mu, sd = flat.mean(0), flat.std(0) + 1e-6
    S, St = (S - mu) / sd, (St - mu) / sd
    xm, xs, vm, vs = X.mean(), X.std() + 1e-6, V.mean(), V.std() + 1e-6
    g = nn.Sequential(nn.Linear(S.shape[-1], 128), nn.SiLU(), nn.Linear(128, 128)).to(dev)
    head = nn.Sequential(nn.SiLU(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 2 + 4)).to(dev)
    opt = torch.optim.Adam(list(g.parameters()) + list(head.parameters()), 1e-3)
    tt = lambda a, dt=torch.float32: torch.as_tensor(a, device=dev).to(dt)
    Sg, Xg, Vg, Cg = tt(S), tt((X - xm) / xs), tt((V - vm) / vs), tt(C, torch.long)
    for _ in range(1500):
        idx = torch.randint(0, len(Sg), (256,), device=dev)
        o = head(g(Sg[idx]).sum(1))
        loss = ((o[:, 0] - Xg[idx]) ** 2).mean() + ((o[:, 1] - Vg[idx]) ** 2).mean() + F.cross_entropy(o[:, 2:], Cg[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        o = head(g(tt(St)).sum(1)).cpu().numpy()
    px, pv, pc = o[:, 0] * xs + xm, o[:, 1] * vs + vm, o[:, 2:].argmax(-1)

    def score(m):
        if m.sum() < 5:
            return None
        r2v = 1 - ((pv[m] - Vt[m]) ** 2).sum() / (((Vt[m] - Vt[m].mean()) ** 2).sum() + 1e-9)
        rx = np.corrcoef(px[m], Xt[m])[0, 1] if px[m].std() > 1e-9 else 0.0
        return {"colour_acc": round(float((pc[m] == Ct[m]).mean()), 3), "speed_r2": round(float(r2v), 3),
                "x_r": round(float(rx), 3), "frames": int(m.sum())}

    return {"hidden": score(Ht), "visible": score(Ot)}


def raw_states(frames):
    """The instrument's own reference state: the frame itself, averaged to 16 x 16 x 3 (one item). Used once per run to show
    the truths and the probe work (ASS-046 I-1): the visible ball's colour must be readable from it, the hidden one not."""
    f = frames.astype(np.float32).reshape(*frames.shape[:2], 16, 4, 16, 4, 3).mean((3, 5)) / 255.0
    return f.reshape(*frames.shape[:2], 1, 768)


def readout(model, data, dev, seed, step=None):
    t0 = time.time()
    res = {}
    pos, imp = infer(model, data["probe_possible"], dev), infer(model, data["probe_impossible"], dev)
    nov, nimp = infer(model, data["novel_possible"], dev), infer(model, data["novel_impossible"], dev)
    for key in [k for k in pos if k not in ("state", "mass")]:
        res[f"voe_{key}"] = voe_rates(pos[key], imp[key], data["probe_onset"], data["probe_event"])
        res[f"d0b_{key}"] = voe_rates(nov[key], nimp[key], data["novel_onset"], data["novel_event"])
    hi = data["train_hidden_idx"]
    tr = infer(model, data["train_frames"][hi], dev)
    lab = lambda split, idx: {k: data[f"{split}_{k}"][idx] for k in ("x", "col", "vx")}
    res["probe"] = hidden_probe(tr["state"], lab("train", hi), data["train_event"][hi], pos["state"],
                                lab("probe", slice(None)), data["probe_event"], dev, seed)
    if step == 0:
        res["probe_pixels"] = hidden_probe(raw_states(data["train_frames"][hi]), lab("train", hi), data["train_event"][hi],
                                           raw_states(data["probe_possible"]), lab("probe", slice(None)),
                                           data["probe_event"], dev, seed)
    if "mass" in pos:
        res["slots_in_use"] = int((pos["mass"].mean((0, 1)) > 0.02).sum())
    res["readout_s"] = round(time.time() - t0, 1)
    return res


# --------------------------------------------------------------------------------------------------------------- train
def load(clips, novel, posf):
    a, b, p = np.load(clips), np.load(novel), np.load(posf)
    data = {k: a[k] for k in ("train_frames", "train_event", "probe_possible", "probe_impossible", "probe_event",
                              "probe_onset")}
    data.update(novel_possible=b["probe_possible"], novel_impossible=b["probe_impossible"],
                novel_event=b["probe_event"], novel_onset=b["probe_onset"],
                **{f"{s}_{k}": p[f"{s}_{k}"] for s in ("train", "probe") for k in ("x", "col", "vx")})
    if data["train_x"].shape != data["train_frames"].shape[:2] or data["probe_x"].shape != data["probe_possible"].shape[:2]:
        raise SystemExit("positions do not match the clip set")
    data["train_hidden_idx"] = np.array([i for i, e in enumerate(data["train_event"]) if str(e) in HIDDEN_EVENTS])
    return data


def make_stream(out: str, n: int) -> dict:
    """Render n fresh POSSIBLE clips (events interleaved, seeds STREAM_SEED0 + i) into a uint8 .npy memory map. Writes
    out + '.part' and renames when complete, so a reader never sees a half-written stream."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import voe_scenes as V
    if os.path.exists(out):
        raise SystemExit(f"{out} exists: refuse to overwrite")
    part = out + ".part"
    first = V.make_clip(EVENTS[0], "possible", STREAM_SEED0)["frames"]
    arr = np.lib.format.open_memmap(part, mode="w+", dtype=np.uint8, shape=(n,) + first.shape)
    events = []
    t0 = time.time()
    for i in range(n):
        ev = EVENTS[i % len(EVENTS)]
        arr[i] = first if i == 0 else V.make_clip(ev, "possible", STREAM_SEED0 + i)["frames"]
        events.append(ev)
        if (i + 1) % 1000 == 0:
            arr.flush()
            print(json.dumps({"clips": i + 1, "s": round(time.time() - t0, 1)}), flush=True)
    arr.flush()
    del arr
    with open(out + ".json", "w") as fh:
        json.dump({"n": n, "seed0": STREAM_SEED0, "events": events, "variant": "possible"}, fh)
    os.replace(part, out)
    return {"n": n, "shape": list(first.shape), "s": round(time.time() - t0, 1)}


def windows(frames, clips, starts, w):
    """Stretches of `w` frames from many clips. From a file on disk each is read by itself and nothing more: through the memory map the
    system read ahead 103 MB a step for the 4 MB used, and the drive held three benches back (2026-12-23, GOV-038 3.2.1). Same bytes."""
    if not isinstance(frames, np.memmap):
        return np.stack([frames[c, s:s + w] for c, s in zip(clips, starts)])
    T, one = frames.shape[1], frames[0, 0].nbytes
    fd = _FILES.get(frames.filename)
    if fd is None:
        fd = _FILES[frames.filename] = os.open(frames.filename, os.O_RDONLY)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
    out = np.empty((len(clips), w) + frames.shape[2:], frames.dtype)
    for k, (c, s) in enumerate(zip(clips, starts)):
        got = os.pread(fd, w * one, frames.offset + (int(c) * T + int(s)) * one)
        if len(got) != w * one:
            raise OSError(f"{frames.filename}: a short read at clip {c}, frame {s}")
        out[k] = np.frombuffer(got, frames.dtype).reshape(out.shape[1:])
    return out


_FILES = {}


def train(a) -> int:
    import torch
    if os.path.exists(os.path.join(a.out, "bench.json")):
        raise SystemExit(f"{a.out}/bench.json exists: refuse to overwrite")
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    data = load(a.clips, a.novel, a.pos)
    model = build(a.model, target=a.target).to(dev)
    model.occlude_p = float(getattr(a, "occlude", 0.0) or 0.0)           # GOV-038 P-D (slot designs read it)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    evals = sorted({int(v) for v in a.evals.split(",")} | {a.steps})
    rec = {"model": a.model, "seed": a.seed, "steps": a.steps, "device": dev, "lr": a.lr, "batch": a.batch,
           "window": a.window, "K": a.K, "target": a.target, "occlude": float(getattr(a, "occlude", 0.0) or 0.0), "params": int(sum(p.numel() for p in model.parameters())),
           "torch": torch.__version__, "readouts": [], "train_log": []}
    frames = data["train_frames"]
    if a.stream:                                                     # P1b: train on fresh clips, read out as before
        frames = np.load(a.stream, mmap_mode="r")
        if frames.shape[1:] != data["train_frames"].shape[1:]:
            raise SystemExit("stream clips do not match the D0 clip shape")
        rec["stream"] = {"path": a.stream, "clips": int(frames.shape[0])}
    N, T = frames.shape[:2]
    rng = np.random.default_rng(a.seed)
    t_start, last = time.time(), {}

    def save():
        tmp = os.path.join(a.out, "bench.json.tmp")
        with open(tmp, "w") as fh:
            json.dump(rec, fh, indent=1)
        os.replace(tmp, os.path.join(a.out, "bench.json"))

    for step in range(a.steps + 1):
        if step in evals:
            r = readout(model, data, dev, a.seed, step)
            r.update(step=step, wall_s=round(time.time() - t_start, 1), train=last)
            rec["readouts"].append(r)
            save()
            print(json.dumps({"step": step, "d0b": r.get("d0b_primary"), "hidden": r["probe"]["hidden"],
                              "wall_s": r["wall_s"]}), flush=True)
        if step == a.steps:
            break
        ci = rng.integers(0, N, a.batch)
        t0 = rng.integers(0, T - a.window + 1, a.batch)
        x = windows(frames, ci, t0, a.window)
        x = torch.as_tensor(x, device=dev).float().div_(255.0).movedim(-1, -3)
        loss, info = model.run(x, train=True, K=a.K, frac=step / a.steps)
        if not math.isfinite(float(loss.detach())):
            rec["failed"] = f"non-finite loss at step {step}"
            save()
            return 3
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
        opt.step()
        if hasattr(model, "ema"):
            model.ema()
        if step % 250 == 0:
            last = {"step": step, "loss": round(float(loss), 5), **info}
            rec["train_log"].append(last)
    torch.save(model.state_dict(), os.path.join(a.out, "model.pt"))
    rec["done"] = True
    rec["wall_s"] = round(time.time() - t_start, 1)
    save()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("positions")
    p.add_argument("--out", required=True)
    st = sub.add_parser("stream")
    st.add_argument("--out", required=True)
    st.add_argument("--n", type=int, default=15000)
    t = sub.add_parser("train")
    t.add_argument("--model", choices=MODELS, required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--clips", required=True)
    t.add_argument("--novel", required=True)
    t.add_argument("--pos", required=True)
    t.add_argument("--steps", type=int, default=15000)
    t.add_argument("--evals", default="0,100,500,2000,6000")
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--window", type=int, default=20)
    t.add_argument("--K", type=int, default=8)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--cpu", action="store_true")
    t.add_argument("--stream", default=None)
    t.add_argument("--target", choices=TARGETS, default="colour")
    t.add_argument("--occlude", type=float, default=0.0, help="GOV-038 P-D: share of training sequences with an unseen gap")
    t.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "stream":
        print(json.dumps(make_stream(a.out, a.n)))
        return 0
    if a.cmd == "positions":
        d = make_positions(a.out)
        print(json.dumps({k: list(v.shape) for k, v in d.items()}))
        return 0
    return train(a)


if __name__ == "__main__":
    sys.exit(main())
