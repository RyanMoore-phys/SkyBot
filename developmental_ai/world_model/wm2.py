"""WM2: SkyBot's object-slot world model (GOV-037 P2; ADR-017; owner 2026-12-16 and 2026-12-17: "Yes please do this,
follow your recommended").

The design P1 chose (ASS-046 9.5): the bench `slots` model (tools/devworld/wm_bench.py, colour target), learned from
first-person pixels only, plus what SkyBot's brain needs from a world model (GOV-037 5.3):

    slots     K object slots (D = 64 each), inferred by slot attention seeded from the PREDICTED slots, with a presence
              gate (a slot with no evidence keeps its prediction), predicted forward by a small transformer
    action    the executed action enters the dynamics as one extra token (C-4)
    scene     a GRU state h over the slots, the action and the body sense (C-6): the fixed-width part of the latent
    latent    [h, slots flattened]: what the policy, dreams and drives read (det + K * D wide)
    heads     reward (symlog) and continue, on the latent, as the RSSM's
    surprise  the decoded PREDICTED frame against the observed one at 32 x 32 (C-5 primary), per stream per step

Frames arrive as SkyBot's flat CHW [0, 1] rows (image_size x image_size, 128 live); the adapter average-pools them to
64 x 64 for the encoder (ADR-005: shrink the input, not the model) and to 32 x 32 for the target, as the bench does.

`WM2WorldModel` exposes the part of `rssm.WorldModel`'s interface the brain uses (its `rssm` attribute is the WM2 core:
initial_state / observe_step / imagine_step / get_latent / latent_dim), so callers need no change. RSSM-only
machinery (flow head, inverse dynamics, FiLM, growth surgery) does not exist here and is switched off under
`world_model.kind: wm2` (GOV-037 5.3).
"""
from __future__ import annotations

import contextlib
import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from developmental_ai.world_model.rssm import symexp, symlog

BENCH_SIZE = 64            # the bench encoder's input
TARGET_SIZE = 32           # the bench decoder's output (colour target)


# The parts of the brain (GOV-039 8.31): the one definition, for `wm2.part_limit` and for tools/devworld/collapse_where.py, which looks inside a lesson.
PARTS = {"eye": ("enc.",), "eye_out": ("pos_in.", "norm_in.", "mlp_in."), "sort": ("q.", "k.", "v.", "norm_s.", "tau"), "sort_gru": ("upd.",), "sort_mlp": ("mlp_s.",), "start": ("init",),
         "predict": ("dyn.", "dyn_out."), "told": ("act_tok.", "gap_tok."), "draw": ("pos_dec.", "dec."), "scene": ("scene",)}
PART_NAMES = tuple(PARTS) + ("heads",)


def part_of(name: str) -> str:
    """The part of the brain a weight belongs to; whatever is not in `rssm` is a reward, continue or action head."""
    if not name.startswith("rssm."):
        return "heads"
    hit = [p for p, starts in PARTS.items() if any(name[5:].startswith(s) for s in starts)]
    if len(hit) != 1:
        raise ValueError(f"{name}: {hit}")
    return hit[0]


def _enc() -> nn.Sequential:
    """The bench encoder, layer for layer: [N,3,64,64] -> [N,64,8,8]."""
    return nn.Sequential(nn.Conv2d(3, 32, 4, 2, 1), nn.SiLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(),
                         nn.Conv2d(64, 64, 4, 2, 1), nn.SiLU(), nn.Conv2d(64, 64, 3, 1, 1))


GAP_CODE = 33


def gap_code(gap: torch.Tensor) -> torch.Tensor:
    """How long was skipped, told so that both 84 from 90 moments and a minute from an hour can be told apart: its logarithm, and 16 clock hands that go round once in
    2, 4, 8 ... 65,536 moments. The logarithm alone (GOV-039 8.3) moved by 0.001 a moment at 90: nothing could learn a time from it (8.16)."""
    g = gap.to(torch.float64).clamp(min=0)
    turn = g[:, None] * (2 * math.pi / 2.0 ** torch.arange(1, 17, device=g.device, dtype=torch.float64))
    return torch.cat([torch.log1p(g)[:, None] / 10.0, torch.sin(turn), torch.cos(turn)], -1).float()


class WM2Core(nn.Module):
    """The slot machinery (parameter names as the bench SlotModel, so a bench state_dict loads into it) plus the action
    token, the scene GRU and the RSSM-shaped state interface the brain calls."""

    def __init__(self, action_dim: int, proprio_dim: int = 0, num_slots: int = 5, slot_dim: int = 64,
                 deterministic_size: int = 256, action_token: bool = True, obs_dim: int = 0):
        super().__init__()
        if slot_dim != 64:
            raise ValueError("WM2 slot_dim is the bench's 64 (the encoder's feature width)")
        K, D = num_slots, slot_dim
        self.K, self.D = K, D
        self.action_dim, self.proprio_dim, self.obs_dim = action_dim, proprio_dim, obs_dim
        self.deterministic_size = deterministic_size
        self.stochastic_size, self.stochastic_classes = K, D        # callers multiply these: K * D = the slot width
        self.stoch_dim = K * D
        self.experiment = None
        self.feed_probs_mode = None
        self.hebbian = False
        self.use_action_token = action_token
        # ---- the bench SlotModel, same names ------------------------------------------------------------------
        self.enc = _enc()
        gy, gx = torch.meshgrid(torch.linspace(-1, 1, 8), torch.linspace(-1, 1, 8), indexing="ij")
        self.register_buffer("grid8", torch.stack([gx, gy], -1).view(64, 2))
        self.pos_in = nn.Linear(2, 64)
        self.norm_in = nn.LayerNorm(64)
        self.mlp_in = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64))
        self.q = nn.Linear(D, D, bias=False)
        self.k = nn.Linear(64, D, bias=False)
        self.v = nn.Linear(64, D, bias=False)
        self.norm_s = nn.LayerNorm(D)
        self.upd = nn.GRUCell(D, D)
        self.mlp_s = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 128), nn.SiLU(), nn.Linear(128, D))
        self.init = nn.Parameter(torch.randn(K, D) * 0.5)
        self.tau = nn.Parameter(torch.tensor(math.log(0.02)))
        layer = nn.TransformerEncoderLayer(D, 4, 128, dropout=0.0, batch_first=True)
        self.dyn = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.dyn_out = nn.Linear(D, D)
        nn.init.zeros_(self.dyn_out.weight)                       # starts as "nothing changes"
        nn.init.zeros_(self.dyn_out.bias)
        self.pos_dec = nn.Linear(2, D)
        self.dec = nn.Sequential(nn.Conv2d(D, 64, 3, 1, 1), nn.SiLU(), nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.SiLU(),
                                 nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.SiLU(), nn.Conv2d(32, 4, 3, 1, 1))
        # ---- added for SkyBot (GOV-037 5.3) ----------------------------------------------------------------------
        self.act_tok = nn.Linear(action_dim, D)                   # C-4
        self.scene_in = nn.Linear(2 * D + action_dim + proprio_dim, deterministic_size)
        self.scene = nn.GRUCell(deterministic_size, deterministic_size)   # C-6
        self.scene_norm = nn.LayerNorm(deterministic_size)
        self.open_eye = False                                     # wm2.open_eye (default off): see WM2WorldModel
        self.last_round = False                                   # wm2.last_round (default off): see WM2WorldModel
        self.calm_sort = False                                    # wm2.calm_sort (default off): see WM2WorldModel
        self.scene_tok = None                                     # wm2.scene_token (default off): see WM2WorldModel

    # ------------------------------------------------------------------ the bench machinery
    def features(self, x64: torch.Tensor) -> torch.Tensor:
        e = self.enc(x64)
        if self.open_eye:                                         # wm2.open_eye: what differs between the places of this one picture, at one loudness
            e = e.float()
            e = (e - e.mean((2, 3), keepdim=True)) / (e.var((2, 3), keepdim=True, unbiased=False) + 1e-5).sqrt()
        f = e.flatten(2).transpose(1, 2)                                                 # [N, 64 positions, 64]
        return self.mlp_in(self.norm_in(f + self.pos_in(self.grid8)))

    def attend(self, f: torch.Tensor, init: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        kf, vf = self.k(f), self.v(f)
        sl = init
        for i in range(2):
            if i and self.last_round:                              # wm2.last_round: the same numbers, a shorter way back
                sl = sl.detach()
            q = self.q(self.norm_s(sl.detach() if self.calm_sort else sl))   # wm2.calm_sort: the same numbers, no way back through who gets what
            logits = torch.einsum("bnd,bkd->bnk", kf, q) / math.sqrt(self.D)
            attn = torch.softmax(logits, -1) + 1e-8
            w = attn / attn.sum(1, keepdim=True)
            u = torch.einsum("bnk,bnd->bkd", w, vf)
            sl = self.upd(u.reshape(-1, self.D), sl.reshape(-1, self.D)).view(u.shape)
            sl = sl + self.mlp_s(sl)
        mass = attn.mean(1)
        g = (mass / (mass + self.tau.exp()))[..., None]
        return init + g * (sl - init), mass

    def step(self, sl: torch.Tensor, action: Optional[torch.Tensor] = None, gap: Optional[torch.Tensor] = None,
             h: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Predict the next slots. With the action token on, the action is one extra token the slots attend to. `gap` [N] (GOV-039 section 3):
        moments that passed unseen before the next one; where it is above 0 the token says how long, in place of a movement. `h` is the scene
        memory so far: read only with wm2.scene_token on, and then never left out silently."""
        if self.scene_tok is not None and (h is None or action is None):
            raise ValueError("wm2.scene_token is on: the prediction needs the scene memory and the action")
        if not self.use_action_token or action is None:
            return sl + self.dyn_out(self.dyn(sl))
        tok = self.act_tok(action.to(sl.dtype))[:, None]
        if gap is not None:
            far = self.gap_tok(gap_code(gap).to(sl.dtype))[:, None]
            tok = torch.where((gap > 0)[:, None, None], far, tok)
        toks = [sl, tok] if self.scene_tok is None else [sl, tok, self.scene_tok(h)[:, None]]
        out = self.dyn(torch.cat(toks, 1))[:, :self.K]
        return sl + self.dyn_out(out)

    def decode(self, sl: torch.Tensor) -> torch.Tensor:
        B, Kk, D = sl.shape
        b = sl.reshape(B * Kk, D, 1, 1).expand(-1, -1, 8, 8) + self.pos_dec(self.grid8).T.reshape(1, D, 8, 8)
        o = self.dec(b).view(B, Kk, 4, TARGET_SIZE, TARGET_SIZE)
        a = torch.softmax(o[:, :, 3:], 1)
        return (torch.sigmoid(o[:, :, :3]) * a).sum(1)

    # ------------------------------------------------------------------ the RSSM-shaped interface
    @property
    def latent_dim(self) -> int:
        return self.deterministic_size + self.stoch_dim

    def slots_of(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        """The state's slots, [N, K, D]. A row of EXACT zeros means "a fresh start" and reads as the learned start
        slots `init` (with their gradient). Every reset path in the brain writes zeros, as the RSSM's start state is
        zeros (the lifelong body's death_reset, is_first): without this a reset would set every slot to the same
        zero vector, and slot attention and the transformer, being symmetric in the slots, would keep them identical
        copies for good (review of 2026-12-17, GOV-037 5.3: spread 1.08 from `init`, 5.6e-8 from zeros)."""
        z = state["z"].view(-1, self.K, self.D)
        fresh = z.abs().sum((1, 2)) == 0
        if bool(fresh.any()):
            z = torch.where(fresh[:, None, None], self.init.to(z.dtype).unsqueeze(0).expand_as(z), z)
        return z

    def initial_state(self, batch_size: int, device) -> Dict[str, torch.Tensor]:
        """Zeros, as the RSSM's: slots_of reads a zero row as the learned start slots `init`."""
        return {"h": torch.zeros(batch_size, self.deterministic_size, device=device),
                "z": torch.zeros(batch_size, self.stoch_dim, device=device)}

    def _scene(self, h, sl, action, proprio):
        parts = [sl.mean(1), sl.max(1).values, action.to(sl.dtype)]
        if self.proprio_dim > 0:
            parts.append(proprio if proprio is not None else sl.new_zeros(sl.shape[0], self.proprio_dim))
        return self.scene_norm(self.scene(F.silu(self.scene_in(torch.cat(parts, -1))), h))

    def split_embed(self, embed: torch.Tensor):
        """embed = [features (64 x 64) | 32 x 32 target (3 x 32 x 32) | proprio]: see WM2WorldModel.embed."""
        nf, nt = 64 * 64, 3 * TARGET_SIZE * TARGET_SIZE
        f = embed[:, :nf].view(-1, 64, 64)
        tgt = embed[:, nf:nf + nt].view(-1, 3, TARGET_SIZE, TARGET_SIZE)
        pr = embed[:, nf + nt:] if self.proprio_dim > 0 else None
        return f, tgt, pr

    def observe_step(self, prev_state: Dict[str, torch.Tensor], action: torch.Tensor,
                     observation: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """`observation` is WM2WorldModel.embed's vector. Returns the posterior state and, in info, the predicted and
        inferred slots and the primary surprise (decoded predicted frame vs the observed one, per row)."""
        f, tgt, pr = self.split_embed(observation)
        prev = self.slots_of(prev_state)
        pred = self.step(prev, action, h=prev_state["h"])
        post, mass = self.attend(f, pred)
        surprise = ((self.decode(pred) - tgt) ** 2).mean((1, 2, 3))
        h = self._scene(prev_state["h"], post, action, pr)
        state = {"h": h, "z": post.reshape(post.shape[0], -1)}
        info = {"prior_z": pred.reshape(pred.shape[0], -1), "posterior_z": state["z"], "mass": mass,
                "surprise": surprise, "slot_error": ((pred - post) ** 2).mean(-1).max(-1).values}
        return state, info

    def imagine_step(self, prev_state: Dict[str, torch.Tensor], action: torch.Tensor,
                     knowledge: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        pred = self.step(self.slots_of(prev_state), action, h=prev_state["h"])
        h = self._scene(prev_state["h"], pred, action, None)
        return {"h": h, "z": pred.reshape(pred.shape[0], -1)}

    def get_latent(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([state["h"], state["z"]], dim=-1)

    @contextlib.contextmanager
    def sampling(self, mode: Optional[str] = None):
        """WM2 is deterministic: every sampling mode is the same (kept for callers of the RSSM's context manager)."""
        if mode not in (None, "default", "stochastic", "mode"):
            raise ValueError(f"sampling mode must be default|stochastic|mode, got {mode!r}")
        yield self


class ActionReader(nn.Module):
    """Which action lies between two moments' slots, [N, K, D] twice -> [N, action_dim]; order-free over the slot pairs."""

    def __init__(self, D: int, action_dim: int):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(2 * D), nn.Linear(2 * D, 256), nn.SiLU(), nn.Linear(256, 257))
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(256, action_dim))

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        v = self.f(torch.cat([a, b], -1))
        return self.out((torch.softmax(v[..., 256:], -2) * v[..., :256]).sum(-2))


class _Encoder(nn.Module):
    """`world_model.encoder` for callers that read `vec_dim` / `image_size` or encode frames (the view key)."""

    def __init__(self, wm: "WM2WorldModel"):
        super().__init__()
        self._wm = [wm]                                           # a list: not registered as a submodule twice
        self.image_size = wm.image_size
        self.vec_dim = 64 * 64 + 3 * TARGET_SIZE * TARGET_SIZE

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self._wm[0].embed(observations, None)[:, :self.vec_dim]


class _Decoder(nn.Module):
    """`world_model.decoder(latent)`: the slots' 32 x 32 frame, upsampled to the live frame, flat (N, C*H*W)."""

    def __init__(self, wm: "WM2WorldModel"):
        super().__init__()
        self._wm = [wm]

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        wm = self._wm[0]
        lead = latent.shape[:-1]
        sl = latent.reshape(-1, latent.shape[-1])[:, wm.rssm.deterministic_size:].view(-1, wm.rssm.K, wm.rssm.D)
        img = wm.rssm.decode(sl)
        if wm.image_size != TARGET_SIZE:
            img = F.interpolate(img, size=(wm.image_size, wm.image_size), mode="bilinear", align_corners=False)
        return img.reshape(*lead, -1)


class _Tape(nn.Module):
    """What gets recorded: a function of tensors, with the core's weights in sight. Held outside the model's own modules."""

    def __init__(self, core: nn.Module, fn):
        super().__init__()
        self.core, self._fn = core, fn

    def forward(self, *args):
        return self._fn(*args)


class WM2WorldModel(nn.Module):
    """The adapter: rssm.WorldModel's interface over WM2Core (GOV-037 5.3)."""

    kind = "wm2"

    def __init__(self, obs_dim: int, action_dim: int, image_size: int = 128, image_channels: int = 3,
                 proprio_dim: int = 0, num_slots: int = 5, slot_dim: int = 64, deterministic_size: int = 256,
                 learning_rate: float = 3e-4, open_loop: int = 8, open_loop_starts: int = 3,
                 action_token: bool = True, hidden_dim: int = 256, grad_clip: float = 100.0,
                 occlusion_p: float = 0.0, occlusion_len: int = 4, inverse_weight: float = 0.0,
                 inverse_shuffle: bool = False, record: bool = False, gap_token: bool = False,
                 scene_token: bool = False, lean: bool = False, look_harder: float = 0.0, last_round: bool = False, calm_sort: bool = False,
                 open_eye: bool = False, stay_self: float = 0.0, part_limit: float = 0.0, trusted_parts: bool = False,
                 part_give: float = 0.0, **ignored):
        super().__init__()
        if image_channels != 3 or obs_dim != 3 * image_size * image_size:
            raise ValueError(f"WM2 reads RGB pixel rows: obs_dim {obs_dim} != 3 x {image_size}^2")
        if image_size % BENCH_SIZE:
            raise ValueError(f"WM2 pools frames to {BENCH_SIZE}: image_size {image_size} is not a multiple")
        self.init_kwargs = dict(obs_dim=obs_dim, action_dim=action_dim, image_size=image_size,
                                image_channels=image_channels, proprio_dim=proprio_dim, num_slots=num_slots,
                                slot_dim=slot_dim, deterministic_size=deterministic_size, learning_rate=learning_rate,
                                open_loop=open_loop, open_loop_starts=open_loop_starts, action_token=action_token,
                                hidden_dim=hidden_dim, grad_clip=grad_clip, kind="wm2",
                                occlusion_p=occlusion_p, occlusion_len=occlusion_len,
                                inverse_weight=inverse_weight, inverse_shuffle=inverse_shuffle, record=record, gap_token=gap_token,
                                scene_token=scene_token, lean=lean, look_harder=look_harder, last_round=last_round, calm_sort=bool(calm_sort), open_eye=bool(open_eye),
                                stay_self=float(stay_self), part_limit=float(part_limit))
        if trusted_parts:
            if not part_limit:
                raise ValueError("trusted_parts requires part_limit")
            self.init_kwargs["trusted_parts"] = True
        self.trusted_parts = bool(trusted_parts)
        # A way out for the trusted limit, default OFF (0.0 = as before; GOV-039 8.38). With `trusted_parts` a held push is not remembered, so while a part is held its limit cannot
        # move: one part was held for 4,721 lessons in a row (8.36.1), and a brain that enters a new world has good reasons to push harder for long. With N > 1 a held push is
        # remembered as N times the middle of the part's remembered ones, however hard it was: a short burst can hardly loosen the limit (a tenth in 60 lessons), a push that stays high is let through in the end (the limit is ten times as wide after some 1,300 held lessons in a row).
        self.part_give = float(part_give)
        if self.part_give:
            if not trusted_parts or not 1.0 < self.part_give < float(part_limit):
                raise ValueError("wm2.part_give is 0 (off) or more than 1 and less than part_limit, and requires trusted_parts")
            self.init_kwargs["part_give"] = self.part_give
        self.ignored_kwargs = sorted(ignored)                    # RSSM-only options, recorded, never silently used
        self.obs_dim, self.action_dim, self.proprio_dim = obs_dim, action_dim, proprio_dim
        self.image_size, self.image_channels, self.pixel_obs = image_size, image_channels, True
        self.open_loop, self.open_loop_starts, self.grad_clip = open_loop, open_loop_starts, grad_clip
        # GOV-038 P-D, hidden-object memory (default OFF: 0.0 = training exactly as before). In training, each sequence
        # with probability occlusion_p has a gap of occlusion_len frames it does NOT see: there its slots keep their
        # prediction (no attention to the frame), and every frame of the gap and the one after it is still scored. To
        # predict what comes back, the slots must carry the objects through the gap.
        self.occlusion_p, self.occlusion_len = float(occlusion_p), int(occlusion_len)
        self.causal_align = True                                  # actions[:, t] is taken AFTER frame t (as the RSSM)
        self.flow_enabled = False
        self.flow_mode = None
        self.inverse_dynamics_enabled = False
        self.experiment = None
        self.repr_aux = self.latent_target = self.rate = self.anchored_cycle = self.confidence = None
        self.rssm = WM2Core(action_dim, proprio_dim, num_slots, slot_dim, deterministic_size, action_token, obs_dim)
        L = self.rssm.latent_dim
        self.reward_predictor = nn.Sequential(nn.Linear(L, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))
        self.continue_predictor = nn.Sequential(nn.Linear(L, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))
        self.encoder = _Encoder(self)
        self.decoder = _Decoder(self)
        # GOV-038 3.6 (default OFF: 0.0 = the model, its start and its training exactly as before). The inverse-dynamics
        # lesson of arXiv 2610.03137: read the action back from two moments, so sight keeps what the body changes.
        # `inverse_shuffle` is that paper's control (actions dealt to the wrong moments), never a setting to live with.
        self.inverse_weight, self.inverse_shuffle = float(inverse_weight), bool(inverse_shuffle)
        if self.inverse_weight < 0:
            raise ValueError("wm2.inverse_weight must be >= 0")
        self.action_reader = ActionReader(slot_dim, action_dim) if self.inverse_weight > 0 else None
        # GOV-039 section 3, truthful lessons (default OFF: no weight more, training exactly as before). A lesson stitched from two moments far
        # apart says how much time lies between them. Without this switch such a lesson is REFUSED: it would pose as one unbroken stretch.
        self.gap_token = bool(gap_token)
        if self.gap_token:
            if not action_token:
                raise ValueError("wm2.gap_token needs the action token")
            self.rssm.gap_tok = nn.Linear(GAP_CODE, slot_dim)
        # GOV-039 8.6 (default OFF: no weight more, training exactly as before). The prediction of the next moment reads the slots and the
        # action only; the scene memory h never reaches it, and only the reward and continue heads teach h. With this switch h is one more
        # token the slots attend to, in the walk, in the looks ahead and in imagination, so what happened a while ago can foretell what comes.
        self.scene_token = bool(scene_token)
        if self.scene_token:
            if not action_token:
                raise ValueError("wm2.scene_token needs the action token")
            self.rssm.scene_tok = nn.Linear(deterministic_size, slot_dim)
        # Speed, default OFF (GOV-037 5.6 "One recorded job"; owner 2026-12-22: "Is there a way we not walk through 32 moments one by
        # one"). The walk through a clip is thousands of small jobs, and the card waits for each to be sent. `record` has the card
        # record the whole walk, forward and backward, once, and replay it: the same maths and the FULL lesson through every moment.
        # CUDA only; a clip with a reset or hidden frames inside takes the plain walk.
        self.record, self._tapes = bool(record), {}
        self.recorded_batches = 0                                 # effect counter
        # Memory, default OFF (owner 2026-12-23: "Redoing some scratch work instead of storing on vram would be great"; GOV-037 5.7). A lesson
        # draws about a thousand pictures (every slot of every moment) and keeps every half-drawn one until the end, only to learn from it: most of
        # a run's graphics memory. `lean` lets them go and draws them once more when they are needed: the same lesson, less memory, some time.
        self.lean = bool(lean)
        # Small things, default OFF (0.0 = the lesson exactly as before; GOV-038 3.15). A brain that never draws the ball leaves over half of its
        # drawing error on about 1 % of the picture, and there it stays. With N > 0 a point of the picture counts as many times as it is drawn worse
        # than the picture's average, at least once and at most N times. Nothing names what matters: only WM2's own error does. It weighs the drawing
        # of what is SEEN now, never a prediction (but for frames `occlusion_p` hides), so luck that nobody can foresee (a flickering lamp) draws no more study to itself.
        self.look_harder = float(look_harder)
        if self.look_harder and not self.look_harder >= 1:
            raise ValueError("wm2.look_harder is 0 (off) or at least 1")
        # Steadiness, default OFF (False = the lesson exactly as before; GOV-039 8.24). At every moment the slots sort the picture in two rounds, and a
        # lesson flows back through both, 64 rounds in a row. Slot attention taught through all its rounds is known to grow unstable (arXiv 2207.00787).
        # With this switch SkyBot sees and foresees the same to the bit, but a lesson flows back through the last round only. The price: the slots of
        # the moment before get only what the gate leaves them, so a lesson hardly teaches the slots to carry something from moment to moment.
        self.rssm.last_round = bool(last_round)
        # Steadiness, a finer cut, default OFF (False = the lesson exactly as before; GOV-039 8.32). What explodes is one path only: what a slot held decides which part of the
        # picture it wins, and where two slots are nearly even a hair's breadth hands it over whole: there one moment multiplies a push by a hundred and more. With this switch
        # SkyBot sees and foresees the same to the bit and still learns WHAT to look for, but no lesson flows back through the contest into what a slot held before it (the moments before, and the first of a moment's two rounds). What a slot
        # carries on (through `upd`, `mlp_s` and the gate) is taught through all 32 moments as before; `last_round` cut that too, and lost the link.
        self.rssm.calm_sort = bool(calm_sort)
        # An eye that opens, default OFF (GOV-038 3.17). A newborn's eye says nearly the same at every place of every picture, and `norm_in` then takes away the little that
        # differs: some brains never learn to look at all. With this switch each of the eye's 64 numbers is told as its difference from its own middle over the 64 places of
        # that one picture, at one loudness. It has no weights, mixes no two pictures, and a kept brain can be given it. The price: how bright a whole picture is, is not told.
        self.rssm.open_eye = bool(open_eye)
        # Stay yourself, default OFF (0.0 = the lesson exactly as before; GOV-038 3.18.2-3.20). The slots compete for the picture, but while all pull alike each is handed the
        # same mixture, and they draw together into copies; five copies draw as well as one, so nothing in the lesson speaks against it. With N > 0 each slot must be
        # recognisable a moment later as itself, among all the slots of all the lesson's clips (the slot contrast of arXiv 2412.14295). Learned, not declared: it names no
        # object and no number of them, and says nothing of WHAT a slot should hold; the only teacher is SkyBot's own slots a moment later. The other CLIPS matter: within one
        # picture a slot could pass by a name tag it was born with. A lesson of one clip therefore does not teach it.
        self.stay_self = float(stay_self)
        if not 0.0 <= self.stay_self < float("inf"):
            raise ValueError("wm2.stay_self must be >= 0")
        # A limit for each part, default OFF (0.0 = the lesson exactly as before; GOV-039 8.33). `grad_clip` looks at the whole brain, and the lessons a collapse begins with
        # hardly show there: 3 to 5 times the usual push for the whole, 18 to 216 times for the eye (8.31.3). With N > 0 no part of the brain is pushed more than N times the
        # middle of its own last PART_WINDOW pushes; the push is shortened, its direction inside the part kept, no lesson dropped. What is remembered is how hard the lesson
        # WOULD have pushed, not what was let through: a part whose pushes really have grown is free again after half a window or a little more (their own
        # spread decides how much). A newborn part is not held before it has
        # PART_WINDOW pushes to go by, nor is one whose middle is nought. The pushes live in Adam's own memory, beside the momentum, and are saved and lost with it;
        # lessons studied with the switch off are not remembered, so switched on again it goes by the old ones until new ones have taken their place.
        self.part_limit = float(part_limit)
        if self.part_limit and not 1.0 < self.part_limit < float("inf"):
            raise ValueError("wm2.part_limit is 0 (off) or more than 1")
        self._part_of = [PART_NAMES.index(part_of(k)) for k, _ in self.named_parameters()] if self.part_limit else []
        self._part_where: Dict[tuple, torch.Tensor] = {}
        self._part_lessons = 0
        self.last_part_push = self._part_held = None              # effect: how hard each part was pushed by the last lesson, and in how many lessons it was held
        self.last_posts = None                                    # the slots of the last training batch, for whoever reads them
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        self.last_step_stats: Dict[str, float] = {}
        self.nonfinite_steps = 0
        self.updates = 0                                          # optimizer steps taken (curiosity.wm_progress reads it)

    def __getstate__(self):                                       # a copy or a saved model records its own walk again
        return dict(super().__getstate__() if hasattr(super(), "__getstate__") else self.__dict__, _tapes={}, last_posts=None)

    # ------------------------------------------------------------------ mode setters
    # The RSSM's RF-0 terminal step, carry-across-death and cross-episode windows have no WM2 implementation yet. They
    # are off by default; turning one on under wm2 is REFUSED rather than silently ignored (review of 2026-12-17).
    def _refuse(self, name: str, on: bool) -> None:
        if on:
            raise NotImplementedError(f"world_model.kind wm2 does not implement {name} yet (GOV-037 5.3); "
                                      f"switch it off or use kind rssm_v1")

    def set_terminal_step(self, on: bool) -> None:
        self._refuse("the RF-0 terminal step", on)

    def set_carry_across_death(self, on: bool) -> None:
        self._refuse("carry_across_death", on)

    def set_cross_episode(self, on: bool) -> None:
        self._refuse("cross-episode windows (MEM-1b)", on)

    # ------------------------------------------------------------------ pixels
    def as_images(self, observations: torch.Tensor) -> torch.Tensor:
        return observations.reshape(-1, 3, self.image_size, self.image_size)

    def _frames(self, observations: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Flat rows -> (64 x 64 encoder input, 32 x 32 colour target), both [N,3,s,s] in [0, 1]."""
        x = self.as_images(observations).float()
        x64 = F.avg_pool2d(x, self.image_size // BENCH_SIZE) if self.image_size != BENCH_SIZE else x
        return x64, F.avg_pool2d(x64, BENCH_SIZE // TARGET_SIZE)

    def embed(self, observations: torch.Tensor, proprio: Optional[torch.Tensor] = None) -> torch.Tensor:
        """[slot features (64 x 64 flat) | 32 x 32 target (flat) | proprio]: everything observe_step needs. Only the
        first `proprio_dim` columns of the body vector are read: the sensor bus puts its vector fields first, so WM2
        reads those and not the image fields (fovea, audio), which join with the body in P6 (C-9)."""
        x64, tgt = self._frames(observations)
        parts = [self.rssm.features(x64).flatten(1), tgt.flatten(1)]
        if self.proprio_dim > 0:
            parts.append(proprio[:, :self.proprio_dim].to(x64.dtype) if proprio is not None
                         else x64.new_zeros(len(x64), self.proprio_dim))
        return torch.cat(parts, -1)

    # ------------------------------------------------------------------ heads
    def _reward_symlog(self, latent: torch.Tensor) -> torch.Tensor:
        return self.reward_predictor(latent).squeeze(-1)

    def predict_reward(self, latent: torch.Tensor) -> torch.Tensor:
        return symexp(self._reward_symlog(latent))

    # ------------------------------------------------------------------ sequences
    def _aligned(self, actions: torch.Tensor) -> torch.Tensor:
        """The action that LED INTO frame t: actions[:, t-1] (zero at t = 0) when causal_align, as the RSSM."""
        if not self.causal_align:
            return actions
        return torch.cat([torch.zeros_like(actions[:, :1]), actions[:, :-1]], 1)

    def _occlusion_mask(self, B: int, T: int, device):
        """(B, T) bool: True where a training sequence's frame is withheld (P-D). All False when off or too short."""
        m = torch.zeros(B, T, dtype=torch.bool, device=device)
        L = self.occlusion_len
        if self.occlusion_p <= 0.0 or T < L + 3:
            return m
        hit = torch.rand(B, device=device) < self.occlusion_p
        starts = torch.randint(1, T - L - 1, (B,), device=device)
        for b in torch.nonzero(hit).flatten().tolist():
            m[b, int(starts[b]):int(starts[b]) + L] = True
        return m

    def _moment(self, h, z, a, f, pr, gap=None):
        """One moment of the walk on plain tensors: the loop body of _unroll with no reset and nothing hidden. The start slots are
        put in without asking the card whether any row needs them (slots_of asks, which stops a compiled step)."""
        c = self.rssm
        z = z.view(-1, c.K, c.D)
        prev = torch.where((z.abs().sum((1, 2)) == 0)[:, None, None], c.init.to(z.dtype).unsqueeze(0).expand_as(z), z)
        pred = c.step(prev, a, gap, h)
        post, mass = c.attend(f, pred)
        return c._scene(h, post, a, pr), post, pred, mass

    def _walk_told(self, f, a_in, gap, pr=None):
        return self._walk(f, a_in, pr, gap)

    def _walk(self, f, a_in, pr=None, gap=None):
        """(clips, moments, ...) from a fresh start -> h, post, pred, mass stacked over the moments. No question is ever put to the
        card, so it can be recorded."""
        s, out = self.rssm.initial_state(f.shape[0], f.device), []
        h, z = s["h"], s["z"]
        for t in range(a_in.shape[1]):
            h, post, pred, mass = self._moment(h, z, a_in[:, t], f[:, t], None if pr is None else pr[:, t], None if gap is None else gap[:, t])
            z = post.reshape(post.shape[0], -1)
            out.append((h, post, pred, mass))
        return tuple(torch.stack(x, 1) for x in zip(*out))

    def _drawn(self, sl):
        """rssm.decode; under `lean` its workings are not kept but drawn again on the way back."""
        if self.lean and torch.is_grad_enabled() and sl.requires_grad:
            return checkpoint(self.rssm.decode, sl, use_reentrant=False, preserve_rng_state=False)      # nothing in it is random
        return self.rssm.decode(sl)

    def _look_ahead(self, g, a, h=None):
        """Slots g [N, K, D] pushed through actions a [N, steps, A] with no picture -> [N, steps, K, D]. With the scene token on, the scene
        memory h goes along, moved on by what is imagined, exactly as in imagine_step."""
        seen = []
        for j in range(a.shape[1]):
            g = self.rssm.step(g, a[:, j], h=h)
            if self.scene_token:
                h = self.rssm._scene(h, g, a[:, j], None)
            seen.append(g)
        return (torch.stack(seen, 1),)

    MAX_TAPES = 4

    def _replay(self, name: str, fn, *args):
        """fn(*args) as one recorded job (torch.cuda.make_graphed_callables). A recording is tied to the shapes it saw and to the
        ADDRESSES of the weights: moved weights (a .to(), a swapped tensor) are recorded again, a loaded state is copied in place and
        is not. More than MAX_TAPES shapes: the odd ones are walked plainly."""
        core = self.rssm
        where = tuple(p.data_ptr() for p in core.parameters())
        if self._tapes.get("where") != where:
            self._tapes.clear()
            self._tapes["where"] = where
        key = (name,) + tuple((tuple(a.shape), a.dtype, a.requires_grad) for a in args)
        if key not in self._tapes:
            if len(self._tapes) > self.MAX_TAPES:
                return fn(*args)
            self._tapes[key] = torch.cuda.make_graphed_callables(
                _Tape(core, fn), tuple(torch.zeros_like(a).normal_().requires_grad_(a.requires_grad) for a in args),
                allow_unused_input=True)
        self.recorded_batches += name != "ahead"                  # a lesson's walk; the look ahead is part of the same lesson
        return tuple(x.clone() for x in self._tapes[key](*args))  # the next replay writes over the recording's own outputs

    def _recording(self, *tensors) -> bool:
        return self.record and self.training and torch.is_grad_enabled() and all(t.is_cuda for t in tensors)

    def _told(self, gap, elapsed=None):
        """Moments skipped before each frame [B, T], or None when nothing was. What cannot be told to the model is refused."""
        if elapsed is not None:
            raise NotImplementedError("WM2 does not read `elapsed`: say the moments skipped before each frame as `gap` (GOV-039 section 3)")
        if gap is None:
            return None
        if bool((gap < 0).any()) or bool((gap[:, 0] > 0).any()):
            raise ValueError("a gap lies between two moments of the lesson, and time does not run backwards")
        if not bool((gap > 0).any()):
            return None
        if not self.gap_token:
            raise ValueError("a lesson with skipped time needs world_model.wm2.gap_token: untold, it would pose as one unbroken stretch")
        return gap

    def _unroll(self, observations, actions, proprio=None, is_first=None, occlude=None, gap=None):
        B, T, _ = observations.shape
        x64, tgt = self._frames(observations.reshape(B * T, -1))
        f = self.rssm.features(x64).view(B, T, 64, 64)
        tgt = tgt.view(B, T, 3, TARGET_SIZE, TARGET_SIZE)
        a_in = self._aligned(actions.float())
        if gap is not None:                                       # the movement before a gap did not lead to the moment after it
            a_in = a_in * (gap <= 0)[..., None]
        if self._recording(f, a_in) and is_first is None and (occlude is None or not bool(occlude.any())):
            body = () if self.proprio_dim <= 0 else ((proprio[:, :, :self.proprio_dim].to(f.dtype) if proprio is not None
                                                      else f.new_zeros(B, T, self.proprio_dim)),)
            h, post, pred, mass = (self._replay("walk", self._walk, f, a_in, *body) if gap is None else
                                   self._replay("told", self._walk_told, f, a_in, gap.to(f.dtype), *body))
            return {"f": f, "h": h, "post": post, "pred": pred, "mass": mass, "tgt": tgt, "a_in": a_in}
        state = self.rssm.initial_state(B, observations.device)
        hs, posts, preds, masses = [], [], [], []
        for t in range(T):
            if is_first is not None and t > 0:
                reset = is_first[:, t].bool()
                if reset.any():
                    fresh = self.rssm.initial_state(B, observations.device)
                    state = {k: torch.where(reset[:, None], fresh[k], v) for k, v in state.items()}
                    a_in = a_in.clone()
                    a_in[reset, t] = 0.0
            prev = self.rssm.slots_of(state)
            pred = self.rssm.step(prev, a_in[:, t], None if gap is None else gap[:, t], state["h"])
            post, mass = self.rssm.attend(f[:, t], pred)
            if occlude is not None and bool(occlude[:, t].any()):          # P-D: unseen frame -> keep the prediction
                hid = occlude[:, t][:, None, None]
                post = torch.where(hid, pred, post)
                mass = torch.where(hid[:, :, 0], torch.zeros_like(mass), mass)
            pr = proprio[:, t, :self.proprio_dim] if (proprio is not None and self.proprio_dim > 0) else None
            h = self.rssm._scene(state["h"], post, a_in[:, t], pr)
            state = {"h": h, "z": post.reshape(B, -1)}
            hs.append(h)
            posts.append(post)
            preds.append(pred)
            masses.append(mass)
        return {"f": f, "h": torch.stack(hs, 1), "post": torch.stack(posts, 1), "pred": torch.stack(preds, 1),
                "mass": torch.stack(masses, 1), "tgt": tgt, "a_in": a_in}

    def observe_sequence(self, observations, actions, proprio=None, return_maps=False, elapsed=None, is_first=None):
        u = self._unroll(observations, actions, proprio, is_first)
        B, T = observations.shape[:2]
        states = {"h": u["h"], "z": u["post"].reshape(B, T, -1)}
        infos = {"prior_z": u["pred"].reshape(B, T, -1), "posterior_z": states["z"], "mass": u["mass"]}
        return states, infos

    def imagine_trajectory(self, initial_state, policy_fn, horizon: int = 15, knowledge=None):
        state = initial_state
        latents, actions, rewards, continues = [], [], [], []
        for _ in range(horizon):
            latent = self.rssm.get_latent(state)
            action = policy_fn(latent)
            latents.append(latent)
            actions.append(action)
            rewards.append(self._reward_symlog(latent).unsqueeze(-1))
            continues.append(torch.sigmoid(self.continue_predictor(latent)))
            state = self.rssm.imagine_step(state, action)
        return {"latents": torch.stack(latents, 1), "actions": torch.stack(actions, 1),
                "rewards": torch.stack(rewards, 1), "continues": torch.stack(continues, 1)}

    # ------------------------------------------------------------------ losses
    def _inverse_loss(self, u, is_first=None, gap=None):
        """Two terms, one reader. SIGHT: the slots each PICTURE gives by itself (attention from the learned start, then from the
        frame before), because WM2's tracked slots were already told the action and could answer without looking. IMAGINATION:
        from the present to the predicted next slots, with the present held fixed, so it teaches the dynamics only."""
        f, post, a = u["f"], u["post"], u["a_in"][:, 1:]
        B, T = f.shape[:2]
        core, flat = self.rssm, lambda x: x.reshape(B * (T - 1), *x.shape[2:])
        still, _ = core.attend(f.reshape(B * T, 64, 64), core.init.unsqueeze(0).expand(B * T, -1, -1))
        s0 = flat(still.view(B, T, core.K, core.D)[:, :-1])
        s1, _ = core.attend(flat(f[:, 1:]), s0)
        now, act = flat(post[:, :-1]).detach(), flat(a)
        want = act[torch.randperm(len(act), device=act.device)] if self.inverse_shuffle else act
        sight = ((self.action_reader(s0, s1) - want) ** 2).mean(-1)
        mind = ((self.action_reader(now, core.step(now, act, h=flat(u["h"][:, :-1]).detach())) - want) ** 2).mean(-1)
        both = sight + mind
        if is_first is not None:                                  # a pair across two worlds holds no action
            ok = ~flat(is_first[:, 1:]).bool()
            if gap is not None:
                ok = ok & (flat(gap[:, 1:]) <= 0)
            return (both * ok).sum() / ok.sum().clamp(min=1)
        if gap is not None:                                       # nor does a pair with unseen time between
            ok = flat(gap[:, 1:]) <= 0
            return (both * ok).sum() / ok.sum().clamp(min=1)
        return both.mean()

    SELF_HEAT = 0.1                                               # the temperature of arXiv 2412.14295

    def _self_loss(self, post, is_first=None, gap=None):
        """How badly each slot is told from all the lesson's other slots one moment later. post [B, T, K, D] -> a mean over slots and pairs of moments; ln(B x K) =
        all alike. A pair across two worlds, or with unseen time between, is not asked: nobody lived the moment between."""
        B, T, K, D = post.shape
        if B < 2 or T < 2:
            return post.new_zeros(())
        s = F.normalize(post.float(), dim=-1).transpose(0, 1).reshape(T, B * K, D)
        alike = torch.bmm(s[:-1], s[1:].transpose(1, 2)) / self.SELF_HEAT                      # [T - 1, slot now, slot next]
        ok = torch.ones(B, T - 1, dtype=torch.bool, device=post.device)
        if is_first is not None:
            ok = ok & ~is_first[:, 1:].bool()
        if gap is not None:
            ok = ok & (gap[:, 1:] <= 0)
        ok = ok.T.repeat_interleave(K, 1)
        miss = -torch.log_softmax(alike, -1).diagonal(dim1=1, dim2=2)
        return (miss * ok).sum() / ok.sum().clamp(min=1)

    @staticmethod
    def _fair(err, gap):
        """err, gap [B, starts, steps]: the mean error of the looks ahead up to the first gap each one meets."""
        ok = ((gap > 0).cumsum(-1) == 0).to(err.dtype)
        return (err * ok).sum() / ok.sum().clamp(min=1)

    def compute_loss(self, observations, actions, rewards, continues, importance_weights=None, proprio=None,
                     elapsed=None, is_first=None, per_sample: bool = False, gap=None, **_):
        """The bench `slots` loss (100 x (reconstruction / T + one-step prediction + open loop), colour target) plus the
        reward (symlog MSE) and continue (BCE) heads. Keys as the RSSM's metrics: `kl` carries the one-step prediction
        error (WM2's counterpart of the RSSM's prior mismatch); RSSM-only terms are reported as 0. `gap` [B, T] (GOV-039): moments
        skipped before each frame. The first moment after a gap, and a look-ahead over one, are not scored: nobody could have foreseen them."""
        gap = self._told(gap, elapsed)
        B, T = observations.shape[:2]
        occ = self._occlusion_mask(B, T, observations.device) if self.training else None
        u = self._unroll(observations, actions, proprio, is_first, occlude=occ, gap=gap)
        dec = self._drawn
        tgt, post, pred = u["tgt"], u["post"], u["pred"]
        if self.training:
            self.last_posts = post.detach()
        miss = (dec(post.flatten(0, 1)) - tgt.flatten(0, 1)) ** 2
        rec_bt = miss.mean((1, 2, 3)).view(B, T)
        p1_bt = ((dec(pred[:, 1:].flatten(0, 1)) - tgt[:, 1:].flatten(0, 1)) ** 2).mean((1, 2, 3)).view(B, T - 1)
        if gap is not None:                                       # the mean over the moments that could be foreseen
            fair = (gap[:, 1:] <= 0).to(p1_bt.dtype)
            p1_bt = p1_bt * fair * (T - 1) / fair.sum(1, keepdim=True).clamp(min=1)
        ol = observations.new_zeros(())
        Kh = min(self.open_loop, T - 2)
        if Kh >= 1 and self.open_loop_starts > 0:
            starts = np.random.randint(0, T - Kh - 1, size=self.open_loop_starts)
            if self._recording(post):                             # the same starts and the same sum, side by side
                n, at = len(starts), torch.as_tensor(starts, device=post.device)[:, None] + torch.arange(1, Kh + 1, device=post.device)
                mem = (u["h"][:, at[:, 0] - 1].flatten(0, 1),) if self.scene_token else ()
                seen = self._replay("ahead", self._look_ahead, post[:, at[:, 0] - 1].flatten(0, 1), u["a_in"][:, at].flatten(0, 1), *mem)[0]
                each = (dec(seen.flatten(0, 1)) - tgt[:, at].flatten(0, 2)) ** 2
                ol = (each.mean() if gap is None else self._fair(each.mean((1, 2, 3)).view(B, n, Kh), gap[:, at])) * (n * Kh)
                starts = ()
            plain = []
            for t0 in starts:
                g, mem = post[:, t0], u["h"][:, t0]
                for j in range(1, Kh + 1):
                    g = self.rssm.step(g, u["a_in"][:, t0 + j], h=mem)
                    if self.scene_token:
                        mem = self.rssm._scene(mem, g, u["a_in"][:, t0 + j], None)
                    if gap is None:
                        ol = ol + ((dec(g) - tgt[:, t0 + j]) ** 2).mean()
                    else:
                        plain.append(((dec(g) - tgt[:, t0 + j]) ** 2).mean((1, 2, 3)))
            if plain:
                at = torch.as_tensor(starts, device=post.device)[:, None] + torch.arange(1, Kh + 1, device=post.device)
                ol = self._fair(torch.stack(plain, 1).view(B, len(starts), Kh), gap[:, at]) * (len(starts) * Kh)
            ol = ol / (self.open_loop_starts * Kh)
        latent = torch.cat([u["h"], post.reshape(B, T, -1)], -1)
        rew = ((self._reward_symlog(latent) - symlog(rewards.float())) ** 2)
        cont = F.binary_cross_entropy_with_logits(self.continue_predictor(latent).squeeze(-1), continues.float(),
                                                  reduction="none")
        per_seq = rec_bt.mean(1) + p1_bt.mean(1)
        if importance_weights is not None:
            w = importance_weights.float().view(B)
            rec, p1 = (rec_bt.mean(1) * w).mean(), (p1_bt.mean(1) * w).mean()
            rew_l, cont_l = (rew.mean(1) * w).mean(), (cont.mean(1) * w).mean()
        else:
            rec, p1, rew_l, cont_l = rec_bt.mean(), p1_bt.mean(), rew.mean(), cont.mean()
        look = rec                                                # what the drawing teaches; `reconstruction` stays the plain error
        if self.look_harder:
            at = miss.mean(1)                                     # [B x T, 32, 32], the error of each point
            times = (at.detach() / at.detach().mean((1, 2), keepdim=True).clamp(min=1e-12)).clamp(1.0, self.look_harder)
            look = (times * at).mean((1, 2)).view(B, T).mean(1)
            look = look.mean() if importance_weights is None else (look * w).mean()
        total = 100.0 * (look + p1 + ol) + rew_l + cont_l
        inv = self._inverse_loss(u, is_first, gap) if self.action_reader is not None and T > 1 else total.new_zeros(())
        total = total + self.inverse_weight * inv
        if self.stay_self:
            self_l = self._self_loss(post, is_first, gap)
            total = total + self.stay_self * self_l
        m = u["mass"]
        out = {"total": total, "reconstruction": rec, "kl": p1, "horizon": ol, "reward": rew_l, "continue": cont_l,
               "inverse": inv, "flow": total.new_zeros(()), "flow_mask": total.new_zeros(()),
               "slot": total.new_zeros(()), "slots_used": (m.mean((0, 1)) > 0.02).sum().float(),
               "gate_tau": self.rssm.tau.exp()}
        if self.look_harder:
            out["look"] = look                                    # above `reconstruction` by as much as the worst points count more
        if self.stay_self:
            out["self"] = self_l
            with torch.no_grad():                                 # its effect: how far a picture's slots are from each other, over their size (0 = copies)
                s = post.detach().float().flatten(0, 1)
                out["apart"] = (torch.cdist(s, s).sum((1, 2)) / (s.shape[1] * (s.shape[1] - 1)) / s.norm(dim=-1).mean(1).clamp(min=1e-9)).mean()
        if per_sample:
            out["_per_sample"] = per_seq
        return out

    def train_step(self, observations, actions, rewards, continues, importance_weights=None,
                   return_per_sample: bool = False, proprio=None, elapsed=None, gap=None):
        self.train()
        losses = self.compute_loss(observations, actions, rewards, continues, importance_weights=importance_weights,
                                   proprio=proprio, per_sample=return_per_sample, elapsed=elapsed, gap=gap)
        per_sample = losses.pop("_per_sample", None)
        self.optimizer.zero_grad(set_to_none=True)
        losses["total"].backward()
        if self.part_limit:                                       # `gn` stays what the lesson pushed, before any limit: whoever watches for a collapse must see it
            gn, push, short = self._hold_parts()
            let_through = torch.nn.utils.clip_grad_norm_(self.parameters(), self.grad_clip)
        else:
            gn = torch.nn.utils.clip_grad_norm_(self.parameters(), self.grad_clip)
        if torch.isfinite(gn):
            self.optimizer.step()
            self.updates += 1
            if self.part_limit:
                self._remember_parts(push, short)
        else:
            self.optimizer.zero_grad(set_to_none=True)
            self.nonfinite_steps += 1
        metrics = {k: float(v.detach()) for k, v in losses.items()}
        self.last_step_stats = {"loss_" + k: v for k, v in metrics.items()}
        self.last_step_stats["grad_norm"] = float(gn)
        if self.part_limit:
            self.last_step_stats["grad_norm_let_through"] = min(float(let_through), float(self.grad_clip))
        if return_per_sample:
            return metrics, per_sample.detach().cpu().numpy()
        return metrics

    PART_WINDOW = 100

    @torch.no_grad()
    def _hold_parts(self):
        """Shorten each part's push to `part_limit` times the middle of its own remembered ones. -> (the whole push before, each part's push before, which parts were held).
        Nothing here waits for the card."""
        held = [(p.grad, i) for p, i in zip(self.parameters(), self._part_of) if p.grad is not None]
        grads, key = [g for g, _ in held], tuple(i for _, i in held)
        if key not in self._part_where or self._part_where[key].device != grads[0].device:
            self._part_where[key] = torch.tensor(key, device=grads[0].device)
        where = self._part_where[key]
        each = torch.stack(torch._foreach_norm(grads))
        whole = torch.linalg.vector_norm(each)                    # as clip_grad_norm_ works it out
        push = each.new_zeros(len(PART_NAMES)).index_add_(0, where, each.square()).sqrt()
        past, scale = self.optimizer.state.get(self.rssm.init, {}).get("part_pushes"), torch.ones_like(push)
        if past is not None and past.shape == (self.PART_WINDOW, len(PART_NAMES)):
            n = self.PART_WINDOW
            middle = past.sort(0).values[(n - 1) // 2:n // 2 + 1].mean(0)
            most = torch.where((past.min(0).values >= 0) & (middle > 0), self.part_limit * middle, float("inf"))
            scale = (most / push).nan_to_num(nan=1.0, posinf=1.0).clamp(max=1.0)
        for g, by in zip(grads, scale[where].unbind()):
            g.mul_(by)
        return whole, push, scale < 1

    @torch.no_grad()
    def _remember_parts(self, push, short) -> None:
        """After a lesson that was taken (one whose push is no number is refused, and leaves no trace here either)."""
        mind = self.optimizer.state.get(self.rssm.init)
        if mind:                                                  # Adam makes its own memory first; -1 = no lesson there yet
            past = mind.get("part_pushes")
            if past is None or past.shape != (self.PART_WINDOW, len(PART_NAMES)):
                past = push.new_full((self.PART_WINDOW, len(PART_NAMES)), -1.0)
            advanced = torch.cat([past[1:], push[None].to(past.dtype)])
            # GOV-039 8.35. A run of held pushes must not raise its own threshold.
            # Freeze only the affected columns. Raw pushes remain visible to the recorder.
            kept = torch.where(short[None], past, advanced) if self.trusted_parts else advanced
            if self.part_give:                                    # `middle` as the limit itself worked it out: `past` has not moved since
                n = self.PART_WINDOW
                middle = past.sort(0).values[(n - 1) // 2:n // 2 + 1].mean(0)
                kept = torch.where(short[None], torch.cat([past[1:], (self.part_give * middle)[None]]), kept)
            mind["part_pushes"] = kept
        self.last_part_push, self._part_lessons = push, self._part_lessons + 1
        self._part_held = short.long() if self._part_held is None else self._part_held.to(push.device) + short

    def parts_held(self) -> Dict[str, int]:
        """In how many lessons each part was held since this model was built (waits for the card: not to be asked every lesson)."""
        return dict(zip(PART_NAMES, self._part_held.tolist() if self._part_held is not None else [0] * len(PART_NAMES)))

    def lines(self) -> list:
        """The effect of what is on, for the run's log and its results; nothing when all is off."""
        return [f"  wm2/part_limit {self.part_limit:g}: lessons since it woke {self._part_lessons}, held " + " ".join(f"{k}={v}" for k, v in self.parts_held().items())] if self.part_limit else []

    def _optimization_groups(self):
        return {"learner": list(self.parameters())}

    # ------------------------------------------------------------------ measurement
    @torch.no_grad()
    def get_prediction_error(self, state, action, next_observation) -> torch.Tensor:
        """The primary surprise of one transition (C-5): decoded predicted frame vs the observed one at 32 x 32."""
        pred = self.rssm.step(self.rssm.slots_of(state), action, h=state["h"])
        _, tgt = self._frames(next_observation)
        return ((self.rssm.decode(pred) - tgt) ** 2).mean((1, 2, 3))


KINDS = ("rssm_v1", "wm2")


def world_model_kind(wm_cfg) -> str:
    """`world_model.kind` (GOV-037 5.3 step 2): rssm_v1 (the RSSM, the control) | wm2. The shipped configs set wm2, the
    default since the step-4 gate (2026-12-18; configs/universal.yaml, which wins in the composed config). A config
    with NO world_model.kind (old trees, unit harnesses) still reads rssm_v1, so nothing built before reads differently."""
    kind = str((wm_cfg or {}).get("kind", "rssm_v1"))
    if kind not in KINDS:
        raise ValueError(f"world_model.kind must be one of {KINDS}, got {kind!r}")
    return kind


def build_from_config(wm_cfg, obs_dim: int, action_dim: int, image_size: int, proprio_dim: int, device):
    """The loop's WM2 construction: the `world_model.wm2` block overrides the defaults (num_slots, deterministic_size,
    learning_rate, open_loop, action_token, ...); `world_model.causal_align` is honoured as the RSSM's."""
    kw = dict((wm_cfg or {}).get("wm2") or {})
    wm = WM2WorldModel(obs_dim=obs_dim, action_dim=action_dim, image_size=image_size, proprio_dim=proprio_dim, **kw)
    wm.causal_align = bool((wm_cfg or {}).get("causal_align", True))
    return wm.to(device)


# GOV-037 5.3 step 3: machinery that reads RSSM internals (or resizes them) and has no WM2 meaning yet. Applied by the loop
# to its config BEFORE any component is built, only when world_model.kind is wm2; each change is logged and is a row of
# GOV-037 section 6's inventory with its own check.
WM2_OFF = (
    (("foundation", "shadow", "enabled"), False, "the foundation shadow reads RSSM internals (gru_norm, prior logits)"),
    (("world_model", "flow_head"), False, "no flow head in WM2; flow senses and the surprise grid read neutral"),
    (("dream_training", "trust_gate"), False, "the dream trust gate is a KL in nats over RSSM categoricals"),
    # Owner 2026-12-21 ("yes turn dream distillation off under WM2"; ASS-013 51.3). With the KL gate off, nothing checked the
    # model before dreams moved the real policy: under the RSSM the gate held the weight below distill_min_weight (no step),
    # under WM2 the step was taken. measure_only computes and reports the loss and takes NO step. What re-opens it: the
    # slot-prediction-error trust gate (GOV-037 5.3), built and tested; then this row goes.
    (("dream_training", "distill_measure_only"), True, "no model-quality check for WM2 dreams yet: measured, never applied"),
    (("infra", "autoscaler", "enabled"), False, "the size ladder and growth surgery are RSSM-shaped (det/stoch/classes)"),
)
# Keys whose LOOP default (when the config leaves them out) is ON, so an absent key must be written off too. Until
# 2026-12-21 every absent key was skipped as "already off"; `dream_training.trust_gate` defaults to True in the loop, so a
# WM2 config without it would read `posterior_logits` WM2 never returns (CodeRabbit on PR #4; ASS-013 section 51).
WM2_ABSENT_IS_ON = {("dream_training", "trust_gate")}


def wm2_config_overrides(config) -> list:
    """Set WM2_OFF's keys to their listed values in `config` (a plain nested dict) when world_model.kind is wm2; returns one line per
    key that CHANGED (nothing when the kind is rssm_v1 or the key was already off; an absent key counts as off unless
    the loop's own default for it is on, WM2_ABSENT_IS_ON)."""
    if world_model_kind((config or {}).get("world_model")) != "wm2":
        return []
    lines = []
    for path, value, why in WM2_OFF:
        d = config
        for k in path[:-1]:
            if not isinstance(d.get(k), dict):
                d[k] = {}
            d = d[k]
        old = d.get(path[-1])
        if old != value and not (old is None and value is False and path not in WM2_ABSENT_IS_ON):
            d[path[-1]] = value
            lines.append(f"{'.'.join(path)}: {old!r} -> {value!r} ({why})")
    return lines
