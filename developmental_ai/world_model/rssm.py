"""
RSSM — Recurrent State Space Model (DreamerV3-style)
=====================================================
The core world model that encodes observations into a compressed latent space
and imagines future trajectories WITHOUT actually interacting with the environment.

Architecture overview:
  - The latent state has TWO parts:
    1. Deterministic (h): GRU hidden state — carries history forward
    2. Stochastic (z): Categorical distribution — captures uncertainty
  - The "prior" predicts z from h alone (what the model expects)
  - The "posterior" uses h + actual observation (what really happened)
  - The gap between prior and posterior = prediction error = learning signal

This is a simplified PyTorch implementation inspired by SimpleDreamer and DreamerV3.
The original DreamerV3 uses JAX; this version keeps the same core math in PyTorch.

Reference: Hafner et al., "Mastering Diverse Domains through World Models" (2023/2025)
  - arxiv: 2301.04104
  - Key insight: symlog predictions + fixed hyperparameters across all domains
"""

import contextlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
import numpy as np


# ---------------------------------------------------------------------------
# Utility: Symlog transform (from DreamerV3)
# ---------------------------------------------------------------------------
# Symlog compresses large values while preserving sign and small values.
# This is what lets DreamerV3 use the SAME hyperparameters across all domains —
# rewards of 0.01 and rewards of 10000 both become manageable numbers.

def symlog(x: torch.Tensor) -> torch.Tensor:
    """Symmetric logarithmic compression: sign(x) * ln(|x| + 1)"""
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    """Inverse of symlog: sign(x) * (exp(|x|) - 1)"""
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1)


# ---------------------------------------------------------------------------
# Twohot distributional encoding (DreamerV3 reward head)
# ---------------------------------------------------------------------------
# A scalar MSE-on-symlog reward head is mean-collapse-prone: when the goal
# reward fires on ~1% of steps, the regression target's least-squares optimum is
# the mean (~0), so the head goes flat near the goal. DreamerV3 instead predicts
# a categorical distribution over a fixed grid of symlog values and trains it
# with cross-entropy to a TWOHOT target (probability split between the two bins
# bracketing the true value). This keeps gradients sharp at the rare nonzero
# reward and is robust across reward magnitudes. Bins span symlog space; the
# range [-5, 5] in symlog covers real rewards up to symexp(5) ~= 147 while
# keeping fine resolution (~0.04) right where DoorKey rewards live (0..~1).
# ---- WORLD-MODEL STEP TELEMETRY (2026-10-07, measurement only) ------------
# When True, WorldModel.train_step fills `last_step_stats` (every loss head as
# loss_<name>, the unclamped KL, the pre-clip grad norm and the prior /
# posterior entropies). All of it is computed under no_grad from tensors the
# step already produced and draws no random numbers, so parameters and RNG
# are byte-identical on or off (tests/infra/_ml_stats_smoke.py). Cost: ONE extra
# device sync per gradient step (a single .tolist() of four scalars).
COLLECT_STATS = True

# Short, stable names for the telemetry keys (anything else -> loss_<key>).
_STAT_LOSS_NAMES = {"total": "loss_total", "reconstruction": "loss_recon",
                    "kl": "loss_kl", "reward": "loss_reward",
                    "continue": "loss_continue", "flow": "loss_flow"}

TWOHOT_BINS = 255
TWOHOT_LOW = -5.0
TWOHOT_HIGH = 5.0


def twohot_encode(x: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Soft two-hot encoding of x over `bins`. x:(...,) -> (..., B).

    Splits unit mass between the two adjacent bins bracketing x, weighted by
    linear distance, so the expected value of the encoding equals x exactly."""
    B = bins.shape[0]
    x = x.clamp(min=float(bins[0].item()), max=float(bins[-1].item()))
    # upper = index of the first bin >= x (>=1 so lower=upper-1 is valid)
    ge = bins.view(*([1] * x.dim()), B) >= x.unsqueeze(-1)        # (..., B)
    upper = ge.float().argmax(dim=-1).clamp(min=1)                # (...,)
    lower = upper - 1
    bl = bins[lower]
    bu = bins[upper]
    w_u = ((x - bl) / (bu - bl + 1e-8)).clamp(0.0, 1.0)
    w_l = 1.0 - w_u
    target = torch.zeros(*x.shape, B, device=x.device, dtype=w_u.dtype)
    target.scatter_(-1, lower.unsqueeze(-1), w_l.unsqueeze(-1))
    target.scatter_(-1, upper.unsqueeze(-1), w_u.unsqueeze(-1))
    return target


def twohot_decode(logits: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Expected value (in symlog space) of the categorical reward head.
    logits:(..., B) -> (...,)."""
    p = F.softmax(logits, dim=-1)
    return (p * bins).sum(dim=-1)


# ---------------------------------------------------------------------------
# Straight-Through Categorical
# ---------------------------------------------------------------------------
# DreamerV3's stochastic state uses categorical distributions with
# straight-through gradients — sample discretely in forward pass,
# but use continuous probabilities for backpropagation.

class StraightThroughCategorical(nn.Module):
    force_sampling = None      # WP-36: None | True | False; see RSSM.sampling()

    """
    Samples from a categorical distribution but passes gradients through
    as if we used the soft probabilities. This lets the model be discrete
    (good for representing distinct concepts) while still being trainable
    with gradient descent.
    """

    def __init__(self, num_categoricals: int, num_classes: int):
        super().__init__()
        self.num_categoricals = num_categoricals
        self.num_classes = num_classes
        # WP-21 (GOV-019 section 3, RES-011 M-3/M-4). Both default to today's behaviour; with the defaults forward() runs the
        # original lines below untouched (tests/world_model/_wm_objective_smoke.py asserts the off-state is bit-identical).
        #   mode   "gumbel"   : gumbel_softmax(hard=True) (today)
        #          "st_probs" : a categorical draw whose gradient is that of the probabilities, z = onehot + p - sg[p]
        #   unimix 0.0 (off)  : mix this fraction of uniform into every categorical, p~ = (1-e) p + e / K
        self.mode = "gumbel"
        self.unimix = 0.0

    def mixed_probs(self, logits: torch.Tensor) -> torch.Tensor:
        """softmax(logits) with `unimix` of uniform mixed in (identity when unimix is 0). Shape of `logits`: (..., K)."""
        p = F.softmax(logits.float(), dim=-1)
        if self.unimix > 0.0:
            p = (1.0 - self.unimix) * p + self.unimix / p.shape[-1]
        return p

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: shape (batch, num_categoricals * num_classes)
        Returns:
            One-hot samples with straight-through gradients,
            shape (batch, num_categoricals * num_classes)
        """
        batch_size = logits.shape[0]
        logits = logits.view(batch_size, self.num_categoricals, self.num_classes)
        # WP-36 (GOV-021, RES-012 FIX-02): None = the module's train/eval mode decides, as before. RSSM.sampling() sets it explicitly,
        # because every dream consumer calls world_model.eval() first and eval means argmax: imagination never sampled.
        _sample = self.training if self.force_sampling is None else self.force_sampling
        if getattr(self,"_coupled",False):
            probs=self.mixed_probs(logits)
            u=torch.rand((1,self.num_categoricals,self.num_classes),device=logits.device).clamp_(1e-6,1-1e-6)
            noisy=torch.log(probs)-torch.log(-torch.log(u))
            hard=F.one_hot(noisy.argmax(-1),self.num_classes).to(probs.dtype)
            soft=probs if self.mode=="st_probs" else F.softmax(noisy,-1)
            return (hard+soft-soft.detach()).reshape(batch_size,-1).to(logits.dtype)

        if self.mode != "gumbel" or self.unimix > 0.0:
            probs = self.mixed_probs(logits)
            if _sample and self.mode == "st_probs":
                idx = torch.multinomial(probs.reshape(-1, self.num_classes), 1).view(batch_size, self.num_categoricals)
                hard = F.one_hot(idx, self.num_classes).to(probs.dtype)
                result = hard + probs - probs.detach()
            elif _sample:
                result = F.gumbel_softmax(torch.log(probs), tau=1.0, hard=True, dim=-1)
            else:
                hard = F.one_hot(torch.argmax(probs, dim=-1), self.num_classes).to(probs.dtype)
                result = hard + probs - probs.detach()
            return result.to(logits.dtype).view(batch_size, -1)

        if _sample:
            # Gumbel-softmax with hard=True ALREADY applies the straight-through
            # estimator internally (returns y_hard - y_soft.detach() + y_soft).
            # Do not add a second ST on top — that sums two Jacobians into the
            # logits and silently doubles/noises gradients through z.
            result = F.gumbel_softmax(logits, tau=1.0, hard=True, dim=-1)
        else:
            # Deterministic: pick the most likely class, with a single
            # straight-through path in case gradients are ever needed here.
            indices = torch.argmax(logits, dim=-1)
            samples = F.one_hot(indices, self.num_classes).float()
            probs = F.softmax(logits, dim=-1)
            result = samples + probs - probs.detach()
        return result.view(batch_size, -1)

    def log_prob(self, logits: torch.Tensor, samples: torch.Tensor) -> torch.Tensor:
        """Compute log probability of samples under the distribution."""
        batch_size = logits.shape[0]
        logits = logits.view(batch_size, self.num_categoricals, self.num_classes)
        samples = samples.view(batch_size, self.num_categoricals, self.num_classes)

        log_probs = F.log_softmax(logits, dim=-1)
        # Sum log probs of selected classes across all categoricals
        return (log_probs * samples).sum(dim=(-1, -2))


# ---------------------------------------------------------------------------
# FiLM Action Conditioner
# ---------------------------------------------------------------------------
# Instead of concatenating a small action vector with a large stochastic state
# (diluting the action signal ~150:1), FiLM produces scale (gamma) and shift
# (beta) parameters from the action that MULTIPLICATIVELY modulate the state.
# This gives the action influence proportional to its learned effect, not its
# raw dimension. Initialized to identity (gamma=1, beta=0) so the model starts
# equivalent to no conditioning and learns to use actions as training demands.

class FiLMActionConditioner(nn.Module):
    """Feature-wise Linear Modulation: action → (gamma, beta) to modulate z."""

    def __init__(self, action_dim: int, feature_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 2 * feature_dim),
        )
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()
            self.net[-1].bias[:feature_dim].fill_(1.0)  # gamma=1, beta=0

    def forward(self, action: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        gb = self.net(action)
        gamma, beta = gb.chunk(2, dim=-1)
        return gamma * z + beta


# ---------------------------------------------------------------------------
# RSSM Core
# ---------------------------------------------------------------------------

class RSSM(nn.Module):
    """
    Recurrent State Space Model — the heart of the world model.

    The RSSM maintains a latent state that has two components:
      - Deterministic state (h): Updated by a GRU, carries temporal information
      - Stochastic state (z): Sampled from a categorical distribution, captures uncertainty

    Two modes of operation:
      1. OBSERVE (posterior): Given h and a real observation, compute what z should be
         → This is used during training to learn from actual experience
      2. IMAGINE (prior): Given h alone, predict what z will be
         → This is used during planning to imagine future trajectories

    The KL divergence between prior and posterior is the prediction error —
    when the model is surprised, this gap is large, driving learning.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        stochastic_size: int = 32,
        stochastic_classes: int = 32,
        deterministic_size: int = 512,
        hidden_size: int = 256,
        film_conditioning: bool = False,
    ):
        super().__init__()

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.stochastic_size = stochastic_size
        self.stochastic_classes = stochastic_classes
        self.deterministic_size = deterministic_size
        self.stoch_dim = stochastic_size * stochastic_classes  # Total stochastic dimension
        self.film_conditioning = film_conditioning

        # --- Sequence model: GRU updates deterministic state ---
        # Input: previous stochastic state + action (+ optional knowledge) → next deterministic state
        # DreamerV3 uses LayerNorm on both the GRU input and output to prevent
        # the hidden state from saturating into a fixed point during imagination.
        #
        # With FiLM conditioning (film_conditioning=True), the action modulates z
        # multiplicatively instead of being concatenated, so the GRU input is just
        # the modulated z (stoch_dim). Without FiLM, the original concatenation
        # path is preserved exactly.
        if self.film_conditioning:
            self.film = FiLMActionConditioner(
                action_dim, self.stoch_dim, hidden_dim=max(128, action_dim * 16))
            self._base_input_dim = self.stoch_dim
        else:
            self.film = None
            self._base_input_dim = self.stoch_dim + action_dim
        self.gru_input_proj = nn.Sequential(
            nn.Linear(self._base_input_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ELU(),
        )
        self.gru = nn.GRUCell(hidden_size, deterministic_size)
        self.gru_norm = nn.LayerNorm(deterministic_size)
        self.ctx_proj = None                 # FIX-5 (world_model.context_infer, default off): built by enable_context
        self.probs_proj = None               # ASS-042 (world_model.feed_probs, default off): built by enable_feed_probs
        self.feed_probs_mode = None          # ASS-042: None (off) | "add" | "replace"

        # Knowledge conditioning projection (initialized lazily on first use)
        self._knowledge_proj: Optional[nn.Module] = None
        self._knowledge_dim: int = 0

        # --- Prior: predict stochastic state from deterministic state alone ---
        # "What do I EXPECT to see next?" (before seeing the observation)
        self.prior_net = nn.Sequential(
            nn.Linear(deterministic_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ELU(),
            nn.Linear(hidden_size, self.stoch_dim),
        )

        # --- Posterior: compute stochastic state from deterministic + observation ---
        # "What did I ACTUALLY see?" (after seeing the observation)
        self.posterior_net = nn.Sequential(
            nn.Linear(deterministic_size + obs_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ELU(),
            nn.Linear(hidden_size, self.stoch_dim),
        )

        # --- Categorical sampler for stochastic state ---
        self.categorical = StraightThroughCategorical(stochastic_size, stochastic_classes)
        self.experiment = None

    def enable_context(self, dim: int = 16, rate: float = 0.2) -> None:
        """FIX-5, a LEARNED CONTEXT (world_model.context_infer, default off). A slow state c, carried beside h and z:
        c <- (1 - rate) c + rate tanh(W h). It scales and shifts the GRU input (FiLM, zero-initialised, so the model starts exactly
        as without it) and learns only if telling situations apart helps prediction. Nothing names a game; c is not in
        initial_state, so an episode start does not reset it and a context outlives a life."""
        hid = self.gru.input_size
        self.ctx_dim, self.ctx_rate = int(dim), float(rate)
        self.ctx_proj = nn.Linear(self.deterministic_size, self.ctx_dim)
        self.ctx_film = nn.Linear(self.ctx_dim, 2 * hid)
        nn.init.zeros_(self.ctx_film.weight)
        nn.init.zeros_(self.ctx_film.bias)

    def _ctx_in(self, gru_input: torch.Tensor, prev_state: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.ctx_proj is None:
            return gru_input
        c = prev_state.get("c")
        if c is None:
            c = gru_input.new_zeros(gru_input.shape[0], self.ctx_dim)
        g, b = self.ctx_film(c).chunk(2, dim=-1)
        return gru_input * (1.0 + g) + b

    def _ctx_next(self, h: torch.Tensor, prev_state: Dict[str, torch.Tensor], out: Dict[str, torch.Tensor]) -> None:
        if self.ctx_proj is None:
            return
        c = prev_state.get("c")
        if c is None:
            c = h.new_zeros(h.shape[0], self.ctx_dim)
        out["c"] = (1.0 - self.ctx_rate) * c + self.ctx_rate * torch.tanh(self.ctx_proj(h))

    def enable_feed_probs(self, mode: str = "add") -> None:
        """ASS-042 (world_model.feed_probs, default off; owner 2026-12-01: "go ahead with the posterior-probabilities screen").
        ASS-041 8.2 found a one-frame cue kept in the posterior's probabilities but lost at the categorical sample, so z and h
        never saw it. The previous step's PROBABILITIES are carried as state key "zp" (posterior in observe_step, prior in
        imagine_step) and given to the next h:
          "add"     as well as the sample: a second linear map, added to gru_input_proj's linear layer before its LayerNorm;
          "replace" instead of the sample: the GRU input is built from zp where it was built from z (the sample still goes
                    to the decoder, the KL, the policy and every other reader of z).
        Off: no module, no key, every line as before."""
        if mode not in ("add", "replace"):
            raise ValueError(f"world_model.feed_probs must be off|add|replace, got {mode!r}")
        self.feed_probs_mode = mode
        if mode == "add":
            hid = self.gru_input_proj[0].out_features
            with torch.random.fork_rng(devices=[]):      # the modules built after this one start from the same random stream
                self.probs_proj = nn.Linear(self.stoch_dim, hid)
        self.feed_probs_stats = {"observe_fed": 0, "observe_fallback": 0, "imagine_fed": 0, "imagine_fallback": 0}

    def _zp_of(self, prev_state: Dict[str, torch.Tensor], where: str) -> torch.Tensor:
        """The carried probabilities. Missing (a state built from h and z only): z itself (a one-hot is a distribution),
        counted. Zeroed on rows whose z is all zeros, i.e. at every episode start or reset, whoever zeroed the row."""
        z = prev_state["z"]
        zp = prev_state.get("zp")
        if zp is None or zp.shape != z.shape:
            zp = z
            self.feed_probs_stats[where + "_fallback"] += 1
        else:
            self.feed_probs_stats[where + "_fed"] += 1
        return zp * (z.detach().abs().sum(-1, keepdim=True) > 0).to(zp.dtype)

    def _z_in(self, prev_state: Dict[str, torch.Tensor], where: str) -> torch.Tensor:
        """What the GRU input is built from: z (off, add) or the carried probabilities (replace)."""
        if self.feed_probs_mode != "replace":
            return prev_state["z"]
        return self._zp_of(prev_state, where).to(prev_state["z"].dtype)

    def _probs_of(self, logits: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        b = logits.shape[0]
        return self.categorical.mixed_probs(logits.view(b, self.stochastic_size, self.stochastic_classes)).reshape(b, -1).to(like.dtype)

    def _gru_in(self, base_input: torch.Tensor, prev_state: Dict[str, torch.Tensor], proj: nn.Module, where: str) -> torch.Tensor:
        """proj(base_input) exactly, unless feed_probs is "add": then proj's layers with probs_proj(zp) added after its linear layer."""
        if self.probs_proj is None:
            return proj(base_input)
        zp = self._zp_of(prev_state, where)
        x = proj[0](base_input) + self.probs_proj(zp.to(base_input.dtype))
        for layer in list(proj)[1:]:
            x = layer(x)
        return x

    def initial_state(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        """Create a blank initial state (all zeros) for the start of an episode."""
        state = {
            "h": torch.zeros(batch_size, self.deterministic_size, device=device),
            "z": torch.zeros(batch_size, self.stoch_dim, device=device),
        }
        if self.feed_probs_mode is not None:                  # ASS-042 feed_probs (off: no key)
            state["zp"] = torch.zeros(batch_size, self.stoch_dim, device=device)
        if self.experiment is not None and self.experiment.name=="elapsed_time":
            import time
            state['_observed_at']=torch.full((batch_size,),time.monotonic(),device=device,dtype=torch.float64)
        return state

    def observe_step(
        self,
        prev_state: Dict[str, torch.Tensor],
        action: torch.Tensor,
        observation: torch.Tensor,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        One step of OBSERVE mode — uses the real observation.

        This is called during training: the agent took an action, saw what happened,
        and now updates its internal state using both its prediction AND reality.

        Returns:
            posterior_state: The updated latent state (using real observation)
            model_info: Contains prior/posterior logits for computing KL loss
        """
        # Step 1: Update deterministic state using GRU
        _observed_at=None
        if self.experiment is not None and self.experiment.name=="elapsed_time" and self.experiment.elapsed is None:
            import time
            _observed_at=time.monotonic()
            if '_observed_at' not in prev_state:
                raise ValueError('real-time observation requires its preceding observation timestamp')
            self.experiment.elapsed=(_observed_at-prev_state['_observed_at']).to(device=action.device,dtype=action.dtype)
        # With FiLM: action multiplicatively modulates z, then z feeds the GRU.
        # Without FiLM: original concatenation [z, action] feeds the GRU.
        if self.film is not None:
            gru_input = self._gru_in(self.film(action, self._z_in(prev_state, "observe")), prev_state, self.gru_input_proj,
                                     "observe")
        else:
            gru_input = self._gru_in(torch.cat([self._z_in(prev_state, "observe"), action], dim=-1), prev_state,
                                     self.gru_input_proj, "observe")
        gru_input = self._ctx_in(gru_input, prev_state)          # FIX-5 (identity when off)
        h = self.gru_norm(self.gru(gru_input, prev_state["h"]))
        if self.experiment is not None:
            h = self.experiment.transition(self, prev_state, action, h)

        # Step 2: Compute PRIOR — what the model expected (before seeing observation)
        prior_logits = self.prior_net(h)
        if self.experiment is not None and self.experiment.name=="dependent_prior":
            prior_z,_=self.prior_net.sample(h,self.categorical)
        else:
            prior_z = (None if self.experiment is not None and self.experiment.name == "skip_prior_sample"
                       else self.categorical(prior_logits))

        # Step 3: Compute POSTERIOR — what actually happened (using real observation)
        posterior_logits = (self.experiment.posterior(self, h, observation, prior_logits)
                            if self.experiment is not None else self.posterior_net(torch.cat([h, observation], dim=-1)))
        posterior_z = self.categorical(posterior_logits)
        if self.experiment is not None and self.experiment.name == "dependent_prior":
            prior_logits = self.prior_net.conditional_logits(h, posterior_z)
        if self.experiment is not None and self.experiment.name == "plasticity" and self.training:
            with torch.no_grad():
                hidden = self.prior_net[2](self.prior_net[1](self.prior_net[0](h)))
                self.experiment.utilization.lerp_(hidden.detach().abs().mean(0), .01)
                self.experiment.probe_h=h.detach()[:64]

        posterior_state = {"h": h, "z": posterior_z}
        if self.feed_probs_mode is not None:                  # ASS-042 feed_probs (off: no key)
            posterior_state["zp"] = self._probs_of(posterior_logits, posterior_z)
        self._ctx_next(h, prev_state, posterior_state)            # FIX-5 (nothing when off)
        if _observed_at is not None:
            posterior_state['_observed_at']=torch.full((len(action),),_observed_at,device=action.device,dtype=torch.float64)
            posterior_state['elapsed']=self.experiment.elapsed
            with torch.no_grad():self.experiment.forecast_duration.copy_(self.experiment.elapsed.mean())
            self.experiment.elapsed=None
        model_info = {
            "prior_logits": prior_logits,
            "posterior_logits": posterior_logits,
            "prior_z": prior_z,
            "posterior_z": posterior_z,
        }

        return posterior_state, model_info

    def _ensure_knowledge_proj(
        self, knowledge_dim: int, device: torch.device
    ) -> None:
        """Lazily create the projection that fuses knowledge into the GRU input."""
        if self._knowledge_proj is not None and self._knowledge_dim == knowledge_dim:
            return
        self._knowledge_dim = knowledge_dim
        # gru_input_proj is Sequential(Linear, LayerNorm, ELU)
        base_linear = self.gru_input_proj[0]
        hidden_size = base_linear.out_features
        proj_linear = nn.Linear(
            self._base_input_dim + knowledge_dim, hidden_size,
        ).to(device)
        with torch.no_grad():
            proj_linear.weight[:, :self._base_input_dim].copy_(
                base_linear.weight
            )
            proj_linear.bias.copy_(base_linear.bias)
            nn.init.zeros_(proj_linear.weight[:, self._base_input_dim:])
        self._knowledge_proj = nn.Sequential(
            proj_linear,
            nn.LayerNorm(hidden_size).to(device),
            nn.ELU(),
        )

    def imagine_step(
        self,
        prev_state: Dict[str, torch.Tensor],
        action: torch.Tensor,
        knowledge: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        One step of IMAGINE mode — no real observation, pure prediction.

        This is called during planning: the agent imagines what WOULD happen
        if it took a given action, without actually doing it.
        Used for: dreaming trajectories, planning, evaluating potential actions.

        Args:
            prev_state: Previous latent state (h, z)
            action: Action taken
            knowledge: Optional knowledge vector from GNN. When provided,
                       the GRU transition is conditioned on symbolic knowledge,
                       letting the world model use learned facts during dreaming.
        """
        if self.film is not None:
            base_input = self.film(action, self._z_in(prev_state, "imagine"))
        else:
            base_input = torch.cat([self._z_in(prev_state, "imagine"), action], dim=-1)

        if knowledge is not None:
            self._ensure_knowledge_proj(
                knowledge.shape[-1], base_input.device
            )
            full_input = torch.cat([base_input, knowledge], dim=-1)
            gru_input = self._gru_in(full_input, prev_state, self._knowledge_proj, "imagine")
        else:
            gru_input = self._gru_in(base_input, prev_state, self.gru_input_proj, "imagine")
        gru_input = self._ctx_in(gru_input, prev_state)          # FIX-5 (identity when off)

        h = self.gru_norm(self.gru(gru_input, prev_state["h"]))
        if self.experiment is not None:
            h = self.experiment.transition(self, prev_state, action, h)

        # Only the prior is available (no observation to form posterior)
        if self.experiment is not None and self.experiment.name == "dependent_prior":
            prior_z, prior_logits = self.prior_net.sample(h, self.categorical)
        else:
            prior_logits = self.prior_net(h)
            prior_z = self.categorical(prior_logits)

        result={"h": h, "z": prior_z}
        if self.feed_probs_mode is not None:                  # ASS-042 feed_probs (off: no key)
            result["zp"] = self._probs_of(prior_logits, prior_z)
        self._ctx_next(h, prev_state, result)                     # FIX-5 (nothing when off)
        if self.experiment is not None and self.experiment.name=="elapsed_time" and 'elapsed' in prev_state:
            result['elapsed']=prev_state['elapsed']  # explicitly planned equal-duration continuation
        return result

    @contextlib.contextmanager
    def sampling(self, mode: Optional[str] = None):
        """WP-36 (GOV-021, RES-013 section 2). Scoped choice of how z is drawn, whatever the module's train/eval mode:
        "stochastic" draws a sample, "mode" takes the argmax, None or "default" leaves today's rule (sample only in training). Restores on exit,
        also after an exception. Eval mode changes nothing else here: the RSSM holds LayerNorm, never batch norm."""
        if mode not in (None, "default", "stochastic", "mode"):
            raise ValueError(f"sampling mode must be default|stochastic|mode, got {mode!r}")
        old = self.categorical.force_sampling
        self.categorical.force_sampling = {"stochastic": True, "mode": False}.get(mode)
        try:
            yield self
        finally:
            self.categorical.force_sampling = old

    def get_latent(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Concatenate h and z into a single latent vector for downstream use."""
        return torch.cat([state["h"], state["z"]], dim=-1)

    @property
    def latent_dim(self) -> int:
        """Total dimension of the latent state (h + z)."""
        return self.deterministic_size + self.stoch_dim

    # WP-21 (GOV-019 section 3): the KL objective's options. The class defaults are today's objective; WorldModel calls
    # configure_objective() with the config. perfeature = the original clamp of 0.1 nats on each categorical.
    kl_dyn_floor = "perfeature"        # "perfeature" (today) | "none"  (RES-011 M-1)
    kl_rep_floor = "perfeature"        # "perfeature" (today) | "frame" (RES-011 M-2)
    kl_rep_free_nats = 0.1             # the floor: per categorical (perfeature) or per frame, summed over categoricals (frame)

    def configure_objective(self, kl_dyn_floor: str = "perfeature", kl_rep_floor: str = "perfeature",
                            kl_rep_free_nats: float = 0.1, unimix: float = 0.0, z_sampler: str = "gumbel") -> None:
        if kl_dyn_floor not in ("perfeature", "none"):
            raise ValueError(f"kl_dyn_floor must be perfeature|none, got {kl_dyn_floor!r}")
        if kl_rep_floor not in ("perfeature", "frame"):
            raise ValueError(f"kl_rep_floor must be perfeature|frame, got {kl_rep_floor!r}")
        if z_sampler not in ("gumbel", "st_probs"):
            raise ValueError(f"z_sampler must be gumbel|st_probs, got {z_sampler!r}")
        if not (0.0 <= float(unimix) < 1.0):
            raise ValueError(f"unimix must be in [0, 1), got {unimix!r}")
        if float(kl_rep_free_nats) < 0.0:
            raise ValueError("kl_rep_free_nats must be >= 0")
        self.kl_dyn_floor, self.kl_rep_floor = kl_dyn_floor, kl_rep_floor
        self.kl_rep_free_nats = float(kl_rep_free_nats)
        self.categorical.mode, self.categorical.unimix = z_sampler, float(unimix)

    @property
    def unimix(self) -> float:
        return float(self.categorical.unimix)

    def _legacy_objective(self) -> bool:
        return (self.kl_dyn_floor == "perfeature" and self.kl_rep_floor == "perfeature"
                and self.categorical.unimix <= 0.0 and self.kl_rep_free_nats == 0.1)

    def _compute_kl_loss_options(self, prior_logits: torch.Tensor, posterior_logits: torch.Tensor) -> torch.Tensor:
        """The WP-21 form (GOV-019 section 3). The weights 1.0 : 0.1 are unchanged and the result is the MEAN over the
        categoricals (the sum over them divided by their number), so the overall kl_scale keeps its meaning and the
        arms differ in the named option only. Dynamics term: no floor ("none") or the per-categorical clamp of 0.1.
        Representation term: per-categorical clamp of `kl_rep_free_nats`, or ONE clamp of `kl_rep_free_nats` nats on
        the per-frame sum ("frame")."""
        b = prior_logits.shape[0]
        S, C = self.stochastic_size, self.stochastic_classes
        pri = self.categorical.mixed_probs(prior_logits.view(b, S, C))
        pos = self.categorical.mixed_probs(posterior_logits.view(b, S, C))
        eps = 0.0 if self.categorical.unimix > 0.0 else 1e-8        # unimix bounds the log; the legacy epsilon only without it
        lp, lq = torch.log(pri + eps), torch.log(pos + eps)
        dyn_i = (pos.detach() * (lq.detach() - lp)).sum(dim=-1)      # (B, S)  KL(sg[q] || p)
        rep_i = (pos * (lq - lp.detach())).sum(dim=-1)               # (B, S)  KL(q || sg[p])
        if self.kl_dyn_floor == "none":
            dyn = dyn_i.mean()
        else:
            dyn = torch.clamp(dyn_i, min=0.1).mean()
        if self.kl_rep_floor == "frame":
            rep = torch.clamp(rep_i.sum(dim=-1), min=self.kl_rep_free_nats).mean() / S
        else:
            rep = torch.clamp(rep_i, min=self.kl_rep_free_nats).mean()
        return 1.0 * dyn + 0.1 * rep

    def compute_kl_loss(
        self,
        prior_logits: torch.Tensor,
        posterior_logits: torch.Tensor,
    ) -> torch.Tensor:
        """
        DreamerV3-style KL balancing between posterior and prior.

        WP-21: with any option set (configure_objective) the form in `_compute_kl_loss_options` is used; with none set, the
        body below runs unchanged (bit-identical to the model before WP-21).

        The key insight: split KL into two terms so the prior ALWAYS gets
        a learning signal, even when KL is small.

        - Prior loss:     KL(sg(posterior) || prior)     — trains prior toward posterior
        - Posterior loss:  KL(posterior || sg(prior))     — regularizes posterior

        The prior loss is weighted higher (0.5 vs 0.1) because accurate
        prior predictions are what make dreams accurate. Without this,
        free nats can completely block gradient flow to the prior.
        """
        if not self._legacy_objective():
            return self._compute_kl_loss_options(prior_logits, posterior_logits)
        batch_size = prior_logits.shape[0]
        prior = prior_logits.view(batch_size, self.stochastic_size, self.stochastic_classes)
        posterior = posterior_logits.view(batch_size, self.stochastic_size, self.stochastic_classes)

        prior_probs = F.softmax(prior, dim=-1)
        posterior_probs = F.softmax(posterior, dim=-1)

        # Prior loss: train the prior to match the posterior (posterior is detached)
        # This is the critical term for dream accuracy
        prior_loss = (posterior_probs.detach() * (
            torch.log(posterior_probs.detach() + 1e-8) - torch.log(prior_probs + 1e-8)
        )).sum(dim=-1)

        # Posterior loss: regularize posterior to not diverge too far from prior
        posterior_loss = (posterior_probs * (
            torch.log(posterior_probs + 1e-8) - torch.log(prior_probs.detach() + 1e-8)
        )).sum(dim=-1)

        # Free nats applied per term (small, just to prevent collapse)
        free_nats = 0.1
        prior_loss = torch.clamp(prior_loss, min=free_nats)
        posterior_loss = torch.clamp(posterior_loss, min=free_nats)

        # Weight prior learning much higher than posterior regularization
        kl = 1.0 * prior_loss.mean() + 0.1 * posterior_loss.mean()
        return kl

    def prior_divergence(self, prior_logits: torch.Tensor,
                         posterior_logits: torch.Tensor,
                         mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """UNCLAMPED KL(posterior || prior), posterior detached.

        mask (GOV-025 MEM-1b, optional; (batch,), 1 = keep): the mean over kept rows only (0 when none is kept). None = the
        plain mean, as before.

        WHY NOT compute_kl_loss FOR THE HORIZON TERM (2026-09-19). That
        method applies free nats of 0.1 to BOTH halves, so its value cannot
        fall below 1.0*0.1 + 0.1*0.1 = 0.11 and its gradient vanishes
        entirely underneath. MEASURED while building the multi-horizon term:
        two models with completely different training reported 0.1100 on a
        16-step rollout across three seeds — the instrument was pinned at
        its own floor and could not see anything.

        Free nats exist to stop the POSTERIOR being crushed toward the prior
        early in training. That is not the concern sixteen steps out, where
        the whole point is to keep pressing on a rollout that is already
        roughly right. So the horizon term uses the raw divergence, and
        compute_kl_loss keeps its floor for the one-step term it was tuned
        for.
        """
        b = prior_logits.shape[0]
        if self.categorical.unimix > 0.0:                    # WP-21: the same mixed probabilities the objective uses
            _pri = self.categorical.mixed_probs(
                prior_logits.view(b, self.stochastic_size, self.stochastic_classes))
            _pos = self.categorical.mixed_probs(
                posterior_logits.view(b, self.stochastic_size, self.stochastic_classes)).detach()
            _kl = (_pos * (torch.log(_pos) - torch.log(_pri))).sum(-1)
            return _kl.mean() if mask is None else _masked_rows_mean(_kl, mask)
        pri = F.log_softmax(
            prior_logits.view(b, self.stochastic_size, self.stochastic_classes),
            dim=-1)
        post = F.softmax(
            posterior_logits.view(b, self.stochastic_size,
                                  self.stochastic_classes), dim=-1).detach()
        _kl = (post * (torch.log(post + 1e-8) - pri)).sum(-1)
        return _kl.mean() if mask is None else _masked_rows_mean(_kl, mask)


def _masked_rows_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """GOV-025 MEM-1b: the mean of x (rows first) over the rows whose mask is 1; exactly 0 (with a graph) when none is."""
    m = mask.reshape(-1).to(x.dtype)
    per_row = x.reshape(x.shape[0], -1).mean(dim=1)
    return (per_row * m).sum() / m.sum().clamp(min=1.0)


def _episode_starts(continues: torch.Tensor) -> torch.Tensor:
    """GOV-025 MEM-1b: (batch, seq_len) float, 1 where row t starts a new episode inside the window, i.e. the previous row
    ended one (continues[t-1] < 0.5, the replay's own done flag). Row 0 is always 0: every window starts from the initial
    state already."""
    first = torch.zeros_like(continues, dtype=torch.float32)
    if continues.shape[1] > 1:
        first[:, 1:] = (continues[:, :-1] < 0.5).to(torch.float32)
    return first


def _pairs_within_episode(is_first: torch.Tensor, k: int) -> torch.Tensor:
    """GOV-025 MEM-1b: (batch, seq_len - k), 1 where frames t and t + k belong to one episode (no episode start in (t, t+k])."""
    c = torch.cumsum(is_first, dim=1)
    return ((c[:, k:] - c[:, :-k]) < 0.5).to(torch.float32)


# ---------------------------------------------------------------------------
# Observation Encoder & Decoder
# ---------------------------------------------------------------------------
# These translate between raw observations and the latent space.
# For simple environments (CartPole, etc.) these are MLPs.
# For pixel environments, swap these for CNNs.

class ObservationEncoder(nn.Module):
    """Encodes raw observations into a feature vector for the RSSM."""

    def __init__(self, obs_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class ObservationDecoder(nn.Module):
    """Decodes latent state back into predicted observations (for reconstruction loss)."""

    def __init__(self, latent_dim: int, obs_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, obs_dim),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.net(latent)


class RewardPredictor(nn.Module):
    """Predicts reward from latent state as a categorical distribution over a
    fixed symlog grid (DreamerV3 twohot head). Returns `num_bins` logits;
    decode via twohot_decode(...) then symexp(...) for the real-scale reward."""

    def __init__(self, latent_dim: int, hidden_dim: int = 256,
                 num_bins: int = TWOHOT_BINS):
        super().__init__()
        self.num_bins = num_bins
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, num_bins),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.net(latent)  # (..., num_bins) logits


class ContinuePredictor(nn.Module):
    """Predicts whether the episode continues (1) or terminates (0) from latent state.

    Returns raw logits — caller applies sigmoid or uses BCE-with-logits.
    This allows pos_weight for class imbalance (terminations are rare).
    """

    def __init__(self, latent_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.net(latent)


# ---------------------------------------------------------------------------
# CNN Encoder & Decoder (for pixel-based environments)
# ---------------------------------------------------------------------------
# These replace the MLP encoder/decoder when the environment provides
# image observations (e.g., Atari, rendered MuJoCo, any rgb_array env).
# Architecture: stride-2 convolutions downsample from image_size to a small
# square bottleneck (`min_grid`, historically always 4), then a linear layer
# projects to hidden_dim.
#
# ---- WHY min_grid AND coord_channels EXIST (2026-09-18) --------------------
# An earlier reading of this file claimed the encoder "throws away spatial
# identity at the bottleneck". That is WRONG and is recorded here so nobody
# re-derives it: forward() does reshape -> Linear, and a flatten+Linear is
# POSITION-SPECIFIC — every bottleneck cell owns its own weights, so position
# is representable today.
#
# The real defect is RESOLUTION. `while size > 4` drives every image_size to a
# 4x4 grid, so at 128px one bottleneck cell covers a 32x32 PIXEL SLAB of
# scene. A mid-distance tree trunk lives entirely inside one cell, indistinct
# from the dirt behind it. That is the measured shape of "position-blind"
# (configs/minecraft_skybot.yaml, symbol_weight) and of the vision magnet's
# admitted "no instance disambiguation of two trees in one frame".
#
# min_grid=8 at 128px costs ONE conv stage and makes a cell 16x16 px — about
# one block face at working distance. coord_channels appends normalized (x, y)
# planes to the INPUT so the convolutional stack itself can express "this
# texture, over there" instead of leaving all position information to be
# reconstructed by the final Linear.
#
# Both default to the historical behaviour (min_grid=4, no coord channels), so
# every config that does not opt in builds the same layer structure as before.

def _cnn_channel_ladder(image_size: int, cap: int = 256,
                        min_grid: int = 4) -> list:
    """Stride-2 stage output channels from image_size down to `min_grid`.

    min_grid=4 (the default, unchanged): 64 -> [32, 64, 128, 256] (the
    original hardcoded ladder, byte-identical layer structure); 128 ->
    [32, 64, 128, 256, 256] (one extra stage, same 4x4x256 bottleneck).

    min_grid=8: 128 -> [32, 64, 128, 256], i.e. one FEWER stage and an
    8x8x256 bottleneck. Four times the spatial resolution for the heads that
    read the feature map.
    """
    if image_size < 16 or (image_size & (image_size - 1)) != 0:
        raise ValueError(
            f"image_size must be a power of two >= 16, got {image_size}")
    if min_grid < 1 or (min_grid & (min_grid - 1)) != 0:
        raise ValueError(f"min_grid must be a power of two, got {min_grid}")
    if min_grid >= image_size:
        raise ValueError(
            f"min_grid ({min_grid}) must be smaller than image_size "
            f"({image_size}) — there would be no downsampling stages")
    chans, c, size = [], 32, image_size
    while size > min_grid:
        chans.append(c)
        c = min(c * 2, cap)
        size //= 2
    return chans


class CNNEncoder(nn.Module):
    """Encodes pixel observations (C, H, W) into feature vectors for the RSSM.

    Two outputs, one forward pass:
      * the VECTOR (width `vec_dim`), which is what the RSSM has always
        consumed and what the fovea head reads via `set_crop_encoder`;
      * the FEATURE MAP (B, map_channels, grid, grid), which the flow head and
        any future object-slot head read. Exposed through `encode_with_map`
        rather than cached on the module: a cached activation would retain the
        autograd graph between calls and would be wrong under the loop's
        two-body stepping.
    """

    def __init__(self, in_channels: int = 3, hidden_dim: int = 256,
                 image_size: int = 64, min_grid: int = 4,
                 coord_channels: bool = False,
                 readout_channels: int = 0):
        super().__init__()
        self.image_size = image_size
        self.in_channels = in_channels          # channels of the OBSERVATION
        self.coord_channels = bool(coord_channels)
        self.min_grid = int(min_grid)

        chans = _cnn_channel_ladder(image_size, min_grid=min_grid)
        conv_in = in_channels + (2 if self.coord_channels else 0)
        layers, c_in = [], conv_in
        for c_out in chans:
            layers += [nn.Conv2d(c_in, c_out, 3, stride=2, padding=1), nn.ELU()]
            c_in = c_out
        self.conv = nn.Sequential(*layers)
        feat_size = image_size // (2 ** len(chans))
        self.grid = feat_size
        self.map_channels = chans[-1]

        # READOUT BOTTLENECK. At min_grid=8 the flatten is 8*8*256 = 16384 and
        # a Linear to 768 would be 12.6M params (vs 3.1M at 4x4). A 1x1 conv
        # to `readout_channels` first keeps that at ~6.3M for 128 channels.
        # 0 = no 1x1 conv = the historical path.
        if readout_channels and readout_channels != chans[-1]:
            self.readout = nn.Sequential(
                nn.Conv2d(chans[-1], readout_channels, 1), nn.ELU())
            flat_c = readout_channels
        else:
            self.readout = None
            flat_c = chans[-1]
        self.flatten_dim = flat_c * feat_size * feat_size
        self.fc = nn.Sequential(
            nn.Linear(self.flatten_dim, hidden_dim),
            nn.ELU(),
        )
        # THE ENCODER'S OWN OUTPUT WIDTH. Read this, never `rssm.obs_dim` —
        # once proprioception is concatenated onto the embed (see
        # WorldModel.proprio_dim) the two are no longer the same number, and
        # the fovea head's input width is derived from the ENCODER.
        self.vec_dim = int(hidden_dim)

        if self.coord_channels:
            ys = torch.linspace(-1.0, 1.0, image_size).view(1, 1, -1, 1)
            xs = torch.linspace(-1.0, 1.0, image_size).view(1, 1, 1, -1)
            coords = torch.cat([
                ys.expand(1, 1, image_size, image_size),
                xs.expand(1, 1, image_size, image_size),
            ], dim=1)
            self.register_buffer("_coords", coords, persistent=False)

    def _as_image(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.dim() == 2:
            batch_size = obs.shape[0]
            obs = obs.view(batch_size, self.in_channels,
                           self.image_size, self.image_size)
        if self.coord_channels:
            obs = torch.cat(
                [obs, self._coords.to(obs.dtype).expand(obs.shape[0], -1, -1, -1)],
                dim=1)
        return obs

    def encode_with_map(self, obs: torch.Tensor):
        """-> (vector [B, vec_dim], feature map [B, map_channels, grid, grid])."""
        x = self.conv(self._as_image(obs))
        fmap = x
        if self.readout is not None:
            x = self.readout(x)
        return self.fc(x.reshape(x.shape[0], -1)), fmap

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encode_with_map(obs)[0]


class CNNDecoder(nn.Module):
    """Decodes latent state back to pixel observations for reconstruction loss."""

    def __init__(self, latent_dim: int, out_channels: int = 3, hidden_dim: int = 256,
                 image_size: int = 64, min_grid: int = 4):
        super().__init__()
        self.image_size = image_size
        self.out_channels = out_channels

        # MUST share the encoder's min_grid or the deconv stack lands on the
        # wrong output resolution (8x8 start with a 5-stage ladder would
        # produce 256px from a 128px frame).
        chans = _cnn_channel_ladder(image_size, min_grid=min_grid)
        self.feat_size = image_size // (2 ** len(chans))
        self._bottleneck = chans[-1]
        self.fc = nn.Linear(
            latent_dim, self._bottleneck * self.feat_size * self.feat_size)
        rev = chans[::-1]
        layers = []
        for i in range(len(rev) - 1):
            layers += [
                nn.ConvTranspose2d(rev[i], rev[i + 1], 3, stride=2,
                                   padding=1, output_padding=1),
                nn.ELU(),
            ]
        layers.append(
            nn.ConvTranspose2d(rev[-1], out_channels, 3, stride=2,
                               padding=1, output_padding=1))
        self.deconv = nn.Sequential(*layers)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        x = self.fc(latent)
        x = x.reshape(x.shape[0], self._bottleneck, self.feat_size, self.feat_size)
        x = self.deconv(x)
        return x.reshape(x.shape[0], -1)


# ---------------------------------------------------------------------------
# PERSPECTIVE FROM MOTION — the flow head and its warp objective
# ---------------------------------------------------------------------------
# THE CLAIM: depth is what your own movement reveals, and objectness is what
# moves together when you move. A monocular agent that never moves cannot know
# how far anything is; one that moves and PREDICTS how the scene will sweep
# past it has to represent depth to get that prediction right.
#
# THE MECHANISM. Given the latent at t and the action about to be taken, the
# FlowHead predicts a dense displacement field. That field is used to WARP
# frame t into a prediction of frame t+1, and the photometric error of that
# warp is the loss. Nothing supervises the flow itself — novel-view synthesis
# IS the supervision (the SfMLearner / monodepth2 construction, and the
# ego-motion-as-supervision result of Agrawal/Carreira/Malik 2015 and
# Jayaraman/Grauman 2015).
#
# WHY THIS AND NOT A RADIAL-EXPANSION MEASUREMENT. The intuitive version of
# this idea is behavioural: centre on a blob, step forward, watch its radius
# grow, call it converged when the radius stops growing. That needs a
# hand-written notion of what a blob is, a hand-written controller to chase
# it, and it pays the agent for walking into walls (a wall is the cheapest
# source of monotone radial growth there is). Predicting the field instead
# collapses the whole loop into one head forward: under a forward action,
# PREDICTED FLOW MAGNITUDE IS INVERSE DEPTH. Near things sweep fast. That is
# the same fact the radius test measures, available without moving, learned
# rather than declared.
#
# WHAT THE RESIDUAL IS. Whatever the action-conditioned warp CANNOT explain is
# either (a) something that moved on its own, or (b) geometry the model has
# not learned yet. Both are worth being curious about and neither can be
# obtained by standing still: no ego-motion -> no predicted flow -> no
# residual -> no income. That property is the reason this design is safe to
# attach to the curiosity channel at all, and `tests/perception/_perspective_smoke.py`
# asserts it directly.
#
# COST. Everything here runs inside world-model TRAINING, on replayed
# sequences that already hold consecutive frames. Nothing is added to the
# env-step critical path (the lesson of fovea_interval 12 costing 28% of the
# step rate); the per-step senses in the loop are one small head forward on a
# latent the loop already computed, the same deal _reach_sense gets.

def flow_warp(img: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Sample `img` at (identity + flow) — i.e. warp frame t toward frame t+1.

    CONVENTION, stated because getting it backwards is silent: `flow` is the
    BACKWARD field in NORMALIZED grid units (the [-1, 1] coordinate system
    grid_sample uses, so 1.0 == half the image). output[p] = img[p + flow[p]]:
    "the content that appears at p in the next frame came from p + flow[p] in
    this one". This is the view-synthesis convention, not the tracking one.

    img:  (B, C, H, W)      flow: (B, 2, H, W) with channel 0 = x, 1 = y
    """
    b, _, h, w = img.shape
    ys = torch.linspace(-1.0, 1.0, h, device=img.device, dtype=img.dtype)
    xs = torch.linspace(-1.0, 1.0, w, device=img.device, dtype=img.dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    base = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(b, -1, -1, -1)
    grid = base + flow.permute(0, 2, 3, 1)
    # ---- align_corners=True IS LOAD-BEARING (bug, fixed 2026-09-18) -------
    # It shipped as False, which does NOT pair with a linspace(-1, 1, n) base
    # grid: under that convention -1 and +1 are the OUTER EDGES of the corner
    # pixels, not their centres, so the identity grid resamples at a half-pixel
    # offset. MEASURED on a random 16x16 image: max |warp(img, 0) - img| =
    # 0.490 with False, 0.000001 with True.
    #
    # WHAT THAT COST. Zero flow was not the identity, so the photometric loss
    # charged a large floor of blur error that NO flow field could remove, and
    # the head's cheapest way to reduce it was to learn a constant
    # compensating offset — a bias on every depth reading. The residual was
    # inflated the same way, since its denominator uses no warp at all.
    #
    # WHY NO TEST CAUGHT IT: the zero-motion contract gates on `motion_floor`
    # BEFORE the warp runs, so identical frames returned 0 by the gate and
    # never exercised this path. tests/perception/_perspective_smoke.py now asserts the
    # identity directly.
    return F.grid_sample(img, grid, mode="bilinear",
                         padding_mode="border", align_corners=True)


def photometric(src: torch.Tensor, tgt: torch.Tensor, flow: torch.Tensor,
                eps: float = 1e-3):
    """-> (warp_error, identity_error), each (B, 1, H, W) per-pixel.

    ONE IMPLEMENTATION, TWO CONSUMERS. The training loss and the `mover` sense
    both need "how wrong was the warp" and "how much did the frame change at
    all", and before this they computed them separately. That is the
    tensor-level form of the duplicated-body hazard (CLAUDE.md 4.2): an edit to
    one would silently not apply to the other, and the two numbers are supposed
    to be comparable — auto-masking below depends on exactly that.

    `identity_error` is the error of NOT warping: the null hypothesis that
    nothing moved. It is the denominator of the residual and the threshold for
    auto-masking.
    """
    warped = flow_warp(src, flow)
    return (charbonnier(warped - tgt, eps).mean(dim=1, keepdim=True),
            charbonnier(src - tgt, eps).mean(dim=1, keepdim=True))


CHARBONNIER_EPS = 1e-3


def charbonnier(x: torch.Tensor, eps: float = CHARBONNIER_EPS) -> torch.Tensor:
    """Robust L1. Standard in photometric warp losses — a plain L2 lets a few
    occlusion pixels (where the warp is *correctly* undefined) dominate."""
    return torch.sqrt(x * x + eps * eps)


def edge_aware_smoothness(flow: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
    """Penalize flow gradients, discounted where the IMAGE has an edge.

    THIS IS THE APERTURE-PROBLEM DEFENCE, and it is why a flat sky cannot
    become an income source. Over a texture-free region the photometric term
    is satisfied by ANY flow — the field is unidentifiable — so without a
    prior the head would emit arbitrary large values there and manufacture
    residual out of nothing. The smoothness prior has no image edge to excuse
    a gradient on flat sky, so it pulls the field to the locally constant
    (ego) solution and the residual to zero.
    """
    fx = (flow[:, :, :, 1:] - flow[:, :, :, :-1]).abs().mean(1, keepdim=True)
    fy = (flow[:, :, 1:, :] - flow[:, :, :-1, :]).abs().mean(1, keepdim=True)
    ix = (img[:, :, :, 1:] - img[:, :, :, :-1]).abs().mean(1, keepdim=True)
    iy = (img[:, :, 1:, :] - img[:, :, :-1, :]).abs().mean(1, keepdim=True)
    return ((fx * torch.exp(-ix)).mean() + (fy * torch.exp(-iy)).mean())


# ---------------------------------------------------------------------------
# GEOMETRY THAT IS GIVEN RATHER THAN GUESSED (2026-09-18)
# ---------------------------------------------------------------------------
# In a driving paper, ego-motion has to be regressed because nobody knows it.
# Here it is essentially KNOWN: camera rotation is the commanded action (the
# macro table's +/-15 degree steps, and looking is never blocked), and realised
# translation is the `moved` proprio field along the current heading.
#
# That matters because rotation-induced flow carries NO depth information and
# DOMINATES in first person, while translation-induced flow carries all of it.
# Asked to predict a raw 2-channel field, the head must learn that separation
# from scratch and will mostly learn the rotation, because that is where the
# error mass is. Factoring flow as pi(ego, depth) makes the separation
# structural: the head predicts ONE channel of inverse depth and the geometry
# does the rest.
#
# NO NEW BUFFER COLUMN IS NEEDED. Delta-yaw, delta-pitch and forward distance
# are a FINITE DIFFERENCE of the proprio the buffer already stores (see
# MineRLEnvAdapter.PROPRIO_KEYS: pitch, head_sin, head_cos, moved).

# Index of each field within the env's raw proprio vector. Supplied by the
# LOOP, derived from the env's own PROPRIO_KEYS, so an env with a different
# body supplies its own mapping and this module never has to know one.
#
# The fallback below exists only so a bare WorldModel can be constructed in a
# test without a running environment. It is NOT a default the live path uses
# — developmental_loop derives the real layout from the adapter — and it is
# deliberately not named after any engine, because a constant with an engine
# in its name is an invitation to reason from it.
FALLBACK_PROPRIO_LAYOUT = {"pitch": 9, "moved": 10, "head_sin": 11,
                           "head_cos": 12}


def ego_from_proprio(pp_t: torch.Tensor, pp_t1: torch.Tensor,
                     layout: Dict[str, int],
                     move_scale: float = 1.0) -> torch.Tensor:
    """Body motion between two steps, from stored proprioception alone.

    -> (B, 3) = [d_yaw_rad, d_pitch_rad, forward_distance]

    YAW COMES FROM THE SIN/COS PAIR, NOT A SUBTRACTION. Heading is stored as
    (sin, cos) precisely because it wraps, and `atan2(sin_t1, cos_t1) -
    atan2(sin_t, cos_t)` would jump by 2*pi once per revolution. The rotation
    between two unit vectors is obtained directly:

        sin(d) = sin_t1*cos_t - cos_t1*sin_t
        cos(d) = cos_t1*cos_t + sin_t1*sin_t

    which is continuous everywhere.

    ENGINE-INDEPENDENT BY CONSTRUCTION. This returns the rotation BETWEEN two
    stored headings, which is the same number whichever axis yaw 0 points
    along and whichever way the angle grows — the convention cancels. That is
    why no convention argument appears here, while DeadReckoner (which must
    turn a heading into a direction in the world) takes one. The contract in
    tests/perception/_perspective_smoke.py pins the sign with a known-answer case rather
    than trusting this paragraph.

    THE STORED PAIR IS RESCALED, NOT UNIT (fixed 2026-10-04). The env writes
    head_sin = 0.5*sin(yaw) + 0.5 and head_cos = 0.5*cos(yaw) + 0.5
    (minerl_env._proprio: every proprio entry lives in [0, 1]), so the pair
    is mapped back with 2x - 1 before the rotation formula. Feeding the
    rescaled values straight in — what this did until now — computed the
    angle between two vectors offset by (0.5, 0.5): a 90-degree turn read as
    ~37 degrees, and the error depended on the absolute heading. An unknown
    heading (0.5, 0.5) decodes to (0, 0) and yields d_yaw = 0. INERT LIVE:
    only flow_mode "depth" consumes ego, and the live config runs
    flow_mode: raw — so this fix changes no live number today.

    SIGN, pinned against the world (tests/unit/test_world_model_unit.py, and
    DeadReckoner's convention in tests/perception/_oracle_isolation_smoke.py F):
    Minecraft yaw grows CLOCKWISE seen from above (yaw 0 faces +z/south,
    90 faces -x/west), and d_yaw > 0 exactly when yaw grew — i.e. a turn to
    the RIGHT (south -> west) is positive.

    PITCH is a plain difference: it is clamped to [-90, 90] in the game and
    stored normalized to [0, 1], so it cannot wrap.

    `forward_distance` is `moved` (normalized by MOVE_SCALE in the env)
    re-expanded by `move_scale`. It is a MAGNITUDE — the body's direction of
    travel is its heading — which is correct for this action space: `forward`
    and `back` move along the look direction and there is no strafe macro.
    """
    ps, pm = layout.get("pitch"), layout.get("moved")
    hs, hc = layout.get("head_sin"), layout.get("head_cos")
    if None in (ps, pm, hs, hc):
        raise ValueError(f"proprio layout is missing a field: {layout}")
    # stored as 0.5*v + 0.5 (see above) -> back to [-1, 1]
    sin_t, cos_t = 2.0 * pp_t[:, hs] - 1.0, 2.0 * pp_t[:, hc] - 1.0
    sin_1, cos_1 = 2.0 * pp_t1[:, hs] - 1.0, 2.0 * pp_t1[:, hc] - 1.0
    d_yaw = torch.atan2(sin_1 * cos_t - cos_1 * sin_t,
                        cos_1 * cos_t + sin_1 * sin_t)
    # pitch is stored as (90 - pitch_deg)/180 style normalization in [0,1];
    # the DIFFERENCE is what matters and scales linearly either way.
    d_pitch = (pp_t1[:, ps] - pp_t[:, ps]) * math.pi
    fwd = pp_t1[:, pm] * float(move_scale)
    return torch.stack([d_yaw, d_pitch, fwd], dim=-1)


def flow_from_depth(inv_depth: torch.Tensor, ego: torch.Tensor,
                    fov_rad: float) -> torch.Tensor:
    """Analytic optical flow from inverse depth and known body motion.

    inv_depth: (B, 1, H, W) in (0, 1]   ego: (B, 3)   -> flow (B, 2, H, W)
    in the same normalized grid units flow_warp consumes.

    A deliberately SMALL-ANGLE pinhole model, and the approximation is stated
    rather than buried: per agent step the camera turns at most 15 degrees, so
    tan(theta) ~ theta holds to within ~2%, and the residual is exactly the
    kind of error the photometric loss is there to absorb.

        rotation    x += d_yaw / (fov/2)          — DEPTH-INDEPENDENT, which
                    y += d_pitch / (fov/2)          is the whole point: no
                                                    amount of turning tells you
                                                    how far anything is.
        translation x += fwd * inv_depth * x      — the radial expansion a
                    y += fwd * inv_depth * y        forward step produces, and
                                                    the ONLY depth-bearing term

    The translation term is the "things sweep outward as you advance, faster
    when near" fact the whole design rests on, written as geometry instead of
    left for a network to rediscover. Sign: this is the BACKWARD field
    (where did the content at p come from), matching flow_warp's convention.
    """
    b, _, h, w = inv_depth.shape
    ys = torch.linspace(-1.0, 1.0, h, device=inv_depth.device,
                        dtype=inv_depth.dtype)
    xs = torch.linspace(-1.0, 1.0, w, device=inv_depth.device,
                        dtype=inv_depth.dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    gx = gx.unsqueeze(0).unsqueeze(0)
    gy = gy.unsqueeze(0).unsqueeze(0)

    half_fov = max(float(fov_rad) * 0.5, 1e-6)
    d_yaw = ego[:, 0].view(b, 1, 1, 1)
    d_pitch = ego[:, 1].view(b, 1, 1, 1)
    fwd = ego[:, 2].view(b, 1, 1, 1)

    fx = d_yaw / half_fov + fwd * inv_depth * gx
    fy = d_pitch / half_fov + fwd * inv_depth * gy
    return torch.cat([fx, fy], dim=1)


class SensorImageEncoder(nn.Module):
    """A small conv encoder for one IMAGE sensor (the native foveal crop).

    WHY IMAGE SENSORS ARE NOT FLAT-CONCATENATED. The foveal crop is 3,072
    numbers; the body vector is 13. Concatenating them raw would drown the
    body outright — the config already flags a 17:1 compression through one
    Linear as a problem at far gentler ratios, and this would be 236:1.
    Each modality gets its own encoder so they arrive at comparable width and
    the RSSM posterior sees a balanced input rather than a pile of pixels
    with a rounding error attached.

    Deliberately SMALL (three stride-2 stages to 4x4). This is a 32x32 patch
    covering ~6 degrees, not a scene: its job is to report "cracks are
    appearing", "a wireframe is present", "particles are flying", and those
    are texture-scale facts a shallow stack resolves fine.
    """

    def __init__(self, in_channels: int, size: int, out_dim: int = 64,
                 width: Optional[int] = None):
        # NON-SQUARE SENSORS (fix 2026-10-11). This sized its Linear from
        # `size` alone and the caller passed only H, so any sensor with
        # H != W (audio is (2, 32, 16)) built a Linear for 4x4 features,
        # received 4x2, and crashed on its FIRST forward pass. It hid because
        # every sensor enabled until now was square. `width=None` keeps the
        # square layer byte-identical, so existing checkpoints still load.
        super().__init__()
        chans, c_in, layers = [32, 64, 64], in_channels, []
        cur_h, cur_w = int(size), int(size if width is None else width)
        for c_out in chans:
            layers += [nn.Conv2d(c_in, c_out, 3, stride=2, padding=1), nn.ELU()]
            c_in = c_out
            cur_h, cur_w = (cur_h + 1) // 2, (cur_w + 1) // 2
        self.conv = nn.Sequential(*layers)
        self.out_dim = int(out_dim)
        self.fc = nn.Sequential(nn.Linear(c_in * cur_h * cur_w, out_dim),
                                nn.ELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        return self.fc(h.reshape(h.shape[0], -1))


class FlowHead(nn.Module):
    """latent (+ action) -> the displacement field that action would produce.

    ZERO-INITIALIZED OUTPUT, on purpose: at step 0 the prediction is exactly
    zero flow, i.e. "the world is static". That is the correct prior for an
    agent that has not moved yet, and it means the warp starts as the identity
    instead of scrambling the first thousand frames with random resampling.

    `max_flow` bounds the field (via tanh) to a fraction of the half-image, so
    a single bad gradient cannot ask grid_sample for a wrap-around warp.
    """

    def __init__(self, latent_dim: int, action_dim: int, out_size: int = 32,
                 hidden_dim: int = 512, base_channels: int = 128,
                 max_flow: float = 0.5, film_conditioning: bool = True,
                 mode: str = "raw"):
        super().__init__()
        # MODE IS A PARAMETERIZATION, NOT A DIFFERENT HEAD. Both emit a field
        # that the identical warp/loss path consumes, so `raw` and `depth` are
        # A/B-able by one config line and either reverts without touching a
        # checkpoint's shape beyond this head's final conv.
        #   raw   — 2 channels: the displacement field directly.
        #   depth — 1 channel of inverse depth; flow is then computed
        #           analytically from the KNOWN body motion (flow_from_depth).
        if mode not in ("raw", "depth"):
            raise ValueError(f"flow mode must be 'raw' or 'depth', got {mode}")
        self.mode = mode
        out_ch = 2 if mode == "raw" else 1
        if out_size < 4 or (out_size & (out_size - 1)) != 0:
            raise ValueError(f"out_size must be a power of two >= 4, got {out_size}")
        self.out_size = int(out_size)
        self.max_flow = float(max_flow)

        self.fc = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
        )
        # Action conditions MULTIPLICATIVELY, matching the RSSM's own FiLM
        # path (see FiLMActionConditioner): "what would happen if I did THIS"
        # is a modulation of the scene representation, not a concatenated
        # afterthought a wide Linear can learn to ignore.
        self.film = (FiLMActionConditioner(
            action_dim, hidden_dim, hidden_dim=max(128, action_dim * 16))
            if film_conditioning else None)
        self._action_dim = action_dim
        if not film_conditioning:
            self.act_proj = nn.Linear(hidden_dim + action_dim, hidden_dim)

        self.proj = nn.Linear(hidden_dim, base_channels * 4 * 4)
        self._base_channels = base_channels
        n_up = int(math.log2(out_size // 4))
        layers, c = [], base_channels
        for _ in range(n_up):
            c_out = max(32, c // 2)
            layers += [
                nn.ConvTranspose2d(c, c_out, 3, stride=2, padding=1,
                                   output_padding=1),
                nn.ELU(),
            ]
            c = c_out
        self.deconv = nn.Sequential(*layers)
        self.out = nn.Conv2d(c, out_ch, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _trunk(self, latent: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        x = self.fc(latent)
        if self.film is not None:
            x = self.film(action, x)
        else:
            x = self.act_proj(torch.cat([x, action], dim=-1))
        x = self.proj(x).view(-1, self._base_channels, 4, 4)
        return self.out(self.deconv(x))

    def inv_depth(self, latent: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """-> (B, 1, out_size, out_size) inverse depth in (0, 1].

        SIGMOID-BOUNDED, so depth is always positive and finite — an
        unbounded head can and will emit a negative depth, which is a mirror
        world, and the photometric loss cannot tell it from the real one.

        The zero-init out layer means this starts at sigmoid(0) = 0.5
        everywhere: "the scene is at a uniform middle distance", which is the
        right prior for an agent that has not moved yet and, paired with
        ego = 0, still yields exactly zero flow.
        """
        if self.mode != "depth":
            raise RuntimeError("inv_depth requires mode='depth'")
        return torch.sigmoid(self._trunk(latent, action))

    def forward(self, latent: torch.Tensor, action: torch.Tensor,
                ego: Optional[torch.Tensor] = None,
                fov_rad: float = 1.221730476,
                range_scale: float = 1.0) -> torch.Tensor:
        """-> (B, 2, out_size, out_size), normalized grid units.

        In `depth` mode `ego` is REQUIRED — without the body motion there is
        no way to turn a depth map into a displacement field. Passing None
        there raises rather than silently falling back, because a silent
        fallback would make the mode switch look like it worked while the
        geometry it exists for was never applied.

        ---- range_scale, AND THE BUG IT EXISTS TO FIX (2026-09-18) --------
        `max_flow` bounds the field so one bad gradient cannot ask grid_sample
        for a wrap-around warp. But when the same head is asked to explain a
        STRIDE-k pair, the true displacement is k times larger — and at
        max_flow 0.5 on a 32px field, a 4-step gap in Minecraft is simply
        NOT REPRESENTABLE.

        MEASURED, on the two-plane synthetic: adding strides [1,2,4] with a
        fixed bound took the near/far ratio from 1.60x to 0.86x across three
        seeds — i.e. it did not merely fail to help, it INVERTED the depth
        ordering. An unlearnable stride term does not sit quietly; it drags
        the shared head to a compromise that destroys the stride the agent
        actually acts on.

        So the bound has to grow with the baseline it is bounding. Callers
        pass range_scale = k. This is exactly the kind of "the guard made the
        thing impossible" failure CLAUDE.md 4.1 is about, one level down in
        the tensor math.
        """
        cap = self.max_flow * float(max(range_scale, 1e-6))
        if self.mode == "raw":
            return torch.tanh(self._trunk(latent, action)) * cap
        if ego is None:
            raise ValueError(
                "flow mode 'depth' needs ego motion; pass ego=(B,3) from "
                "ego_from_proprio")
        d = torch.sigmoid(self._trunk(latent, action))
        # NOTE depth mode needs no range_scale in principle — a larger `fwd`
        # in ego already produces a proportionally larger field, which is the
        # factorisation doing its job. The cap still scales so that the clamp
        # does not become the binding constraint at long baselines.
        return flow_from_depth(d, ego, fov_rad).clamp(-cap, cap)


# ---------------------------------------------------------------------------
# Inverse Dynamics Head (auxiliary action-prediction loss)
# ---------------------------------------------------------------------------
# Forces the RSSM transition to encode action-distinguishable next states:
# given (latent_t, latent_{t+1}), predict the action that caused the
# transition. Without this, reconstruction loss alone lets the model
# mostly ignore actions (static backgrounds dominate MiniGrid's obs).

class InverseDynamicsHead(nn.Module):
    """Predict the action from consecutive latent states."""

    def __init__(self, latent_dim: int, action_dim: int, hidden_dim: int = 256,
                 discrete: bool = True):
        super().__init__()
        self.discrete = discrete
        self.action_dim = action_dim
        self.net = nn.Sequential(
            nn.Linear(2 * latent_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, latent_t: torch.Tensor,
                latent_t1: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([latent_t, latent_t1], dim=-1))


# ---------------------------------------------------------------------------
# Complete World Model (wraps RSSM + encoder/decoder/predictors)
# ---------------------------------------------------------------------------

class WorldModel(nn.Module):
    """
    Complete world model that combines the RSSM with observation encoder/decoder
    and reward/continue predictors.

    This is the main class you interact with. It handles:
    1. Encoding observations and feeding them to the RSSM
    2. Decoding latent states back to predicted observations
    3. Predicting rewards and episode continuation
    4. Computing all training losses (reconstruction, KL, reward, continue)
    5. Imagining future trajectories for planning

    The world model is trained on real experience from the replay buffer,
    then used to IMAGINE trajectories for training the policy without
    needing more real environment interaction.
    """

    # Diagnostics of the most recent train_step (see COLLECT_STATS); None
    # until the first step. Plain floats only.
    last_step_stats = None
    _stats_logits = None
    # GOV-025 MEM-1b (owner decision M5, 2026-11-08; world_model.cross_episode_windows, default OFF). A class attribute, so a
    # model built by growth, loaded from a checkpoint or deep-copied for the async trainer is off unless the loop turns it on
    # with set_cross_episode(). See compute_loss for what it changes.
    cross_episode = False

    # GOV-030 AF-17 (world_model.carry_across_death, default OFF): see set_carry_across_death.
    carry_across_death = False

    def set_terminal_step(self, on: bool) -> None:
        """RF-0 AU-03 (ASS-037 section 2.4; reward_fixes.terminal_training, default off = never called).

        THE DEFECT: under causal alignment row t's state predicts the continue and reward of ARRIVING at o_t, so the targets
        are shifted right by one and the last row's are dropped. The sampler admits a done only on a window's LAST row
        (anything earlier would splice two lives), and no terminal frame is stored (the next row is the respawn). So the
        continue head never sees a 0 target (0 of 24,000 windows, even at terminal_fraction 1.0) and the death step's reward
        is never a target either: dreams, life value and fear all read a head that can only say "continue".

        THE FIX: for every window whose last row is a done, one PRIOR step from that row's state under that row's (executed)
        action -- exactly the latent a dream reaches when it imagines that action -- is scored by the continue head against
        0 and by the reward head against the last row's reward. The inputs are detached, so only the two heads learn from it
        (the dynamics, encoder and posterior are untouched). The terms join the existing averages with the same class
        balancing (the done weight, capped at 50, as the continue loss uses). `terminal_stats` is the effect counter."""
        self.rf0_terminal_step = bool(on)
        self.terminal_stats = {"windows": 0, "terminal": 0, "trained": 0, "errors": 0, "cont_logit_sum": 0.0}

    def _rf0_terminal_step(self, states, actions, cont_last, rew_last, continue_ce, step_valid, rw_elem,
                           reward_per_elem, continue_loss, reward_loss):
        """RF-0 AU-03: see set_terminal_step. Returns (continue_loss, reward_loss) with the terminal step folded in."""
        st = self.terminal_stats
        dmask = cont_last.reshape(-1) < 0.5
        st["windows"] += int(dmask.numel())
        n_t = int(dmask.sum().item())
        st["terminal"] += n_t
        if n_t == 0:
            return continue_loss, reward_loss
        try:
            idx = dmask.nonzero(as_tuple=False).reshape(-1)
            prev = {"h": states["h"][idx, -1].detach(), "z": states["z"][idx, -1].detach()}
            with torch.no_grad():
                nxt = self.rssm.imagine_step(prev, actions[idx, -1].to(prev["z"].dtype))
            lat = torch.cat([nxt["h"], nxt["z"]], dim=-1).detach()
            # continue: target 0, weighted like the rare class of the main loss
            c_logit = self.continue_predictor(lat).reshape(-1, 1)
            c_ce = F.binary_cross_entropy_with_logits(c_logit, torch.zeros_like(c_logit), reduction="none")
            m = (step_valid.unsqueeze(-1) if step_valid is not None else torch.ones_like(continue_ce))
            n_main = m.sum()
            w_t = (n_main / float(n_t)).clamp(max=50.0)
            continue_loss = ((continue_ce * m).sum() + w_t * c_ce.sum()) / (n_main + float(n_t)).clamp(min=1e-8)
            # reward: the death step's reward, two-hot like every other reward target, weight 1 per element
            r_logp = F.log_softmax(self.reward_predictor(lat), dim=-1)
            r_tgt = twohot_encode(symlog(rew_last[idx].reshape(-1)), self.reward_bins)
            r_ce = -(r_tgt * r_logp).sum(dim=-1)
            with torch.autocast("cuda", enabled=False):
                reward_loss = ((rw_elem.float() * reward_per_elem.float()).sum() + r_ce.float().sum()) / (
                    rw_elem.float().sum() + float(n_t)).clamp(min=1e-8)
            st["trained"] += n_t
            st["cont_logit_sum"] += float(c_logit.detach().sum().item())
        except Exception:          # counted, never fatal: a failed extra term leaves the ordinary losses as they were
            st["errors"] += 1
            import logging
            logging.getLogger(__name__).exception("RF-0 terminal step failed")
        return continue_loss, reward_loss

    def set_carry_across_death(self, on: bool) -> None:
        """AF-17, WORKING MEMORY ACROSS DEATH (ADR-012 B1). Training windows that cross a death are sampled (the loop passes
        cross_episode to the sampler) and the model trains THROUGH the death: no reset of h, z or the carried action and no
        mask at the boundary, so the death and the respawn are a transition like any other, exactly as the acting loop now
        keeps h and z at a death. Refused together with MEM-1b's cross_episode_windows, whose rule is the opposite (reset and
        mask at every episode start): one arm cannot both reset and carry."""
        on = bool(on)
        if on and self.cross_episode:
            raise ValueError("world_model.carry_across_death and cross_episode_windows are not combined in one arm: one carries "
                             "the state through a death, the other resets it there (GOV-030 AF-17)")
        self.carry_across_death = on
        self.carry_stats = {"windows": 0, "crossing": 0}

    def set_cross_episode(self, on: bool) -> None:
        """MEM-1b: train on windows that cross an episode end, resetting the recurrent state at the boundary (DreamerV3's
        is_first). The boundary is read from each window's own `continues` column (done at t => row t+1 starts an episode),
        so no game label is involved. The four cross-step terms of this model are masked pair by pair (flow warp, residual
        weights, inverse dynamics, the k-step horizons); packages whose own losses span steps and have not been given that
        mask are refused here, at build time, with the combination named (a configuration error, not a runtime latch)."""
        on = bool(on)
        if on and self.carry_across_death:          # GOV-030 AF-17: refused in this order too (cold review 2026-11-18)
            raise ValueError("world_model.carry_across_death and cross_episode_windows are not combined in one arm: one carries "
                             "the state through a death, the other resets it there (GOV-030 AF-17)")
        if on:
            g = lambda name: getattr(self, name, None) is not None  # noqa: E731 - some packages are absent in older trees
            # GOV-029 PR-5 / GOV-030 step 0.7 (2026-11-11): slots and object dynamics now reset at an episode start and mask every
            # pair that straddles it (the slot loop and ObjectDynamics.loss below), so they are no longer refused here.
            clash = [n for n, v in (("latent_target", g("latent_target")), ("anchored_cycle", g("anchored_cycle")),
                                    ("confidence", g("confidence")), ("representation", g("repr_aux")),
                                    ("core: pc", type(self.rssm) is not RSSM or bool(getattr(self.rssm, "hebbian", False))),
                                    ("experimental", self.rssm.experiment is not None)) if v]
            if clash:
                raise ValueError("world_model.cross_episode_windows is not combined with %s in one arm: their losses span steps "
                                 "and are not masked at an episode start (GOV-025 section 13)" % ", ".join(clash))
        self.cross_episode = on

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        stochastic_size: int = 32,
        stochastic_classes: int = 32,
        deterministic_size: int = 512,
        hidden_dim: int = 256,
        learning_rate: float = 1e-4,
        pixel_obs: bool = False,
        image_channels: int = 3,
        image_size: int = 64,
        film_conditioning: bool = False,
        inverse_dynamics: bool = False,
        inverse_dynamics_scale: float = 1.0,
        discrete_actions: bool = True,
        # ---- PERSPECTIVE FROM MOTION (2026-09-18) ------------------------
        # All five default to the historical behaviour, so every config that
        # does not opt in builds the same model it built before.
        min_grid: int = 4,
        coord_channels: bool = False,
        readout_channels: int = 0,
        flow_head: bool = False,
        flow_size: int = 32,
        flow_photo_size: int = 0,
        flow_mode: str = "raw",
        flow_automask: bool = False,
        flow_scales: Optional[list] = None,
        flow_strides: Optional[list] = None,
        camera_fov_deg: float = 70.0,
        proprio_layout: Optional[Dict[str, int]] = None,
        move_scale: float = 1.0,
        flow_weight: float = 1.0,
        flow_smooth_weight: float = 0.05,
        recon_residual_lambda: float = 0.0,
        latent_horizons: Optional[list] = None,
        latent_horizon_weight: float = 1.0,
        slots: bool = False,
        num_slots: int = 6,
        slot_dim: int = 64,
        slot_iters: int = 3,
        slot_weight: float = 1.0,
        # GOV-026 OC-2 / GOV-030 step 0.7: "none" = slots start free (today); "mover" = one slot seeded at the peak of the mover
        # residual (where the frame changed in a way the agent's own action does not explain), at frame 0 of each window and at
        # each episode start inside it (PR-5). Where nothing moved, the slots start free as before.
        slot_seed: str = "none",
        # GOV-019 WP-24 / GOV-030 step 0.6: learned per-pixel precision. None / enabled false = plain MSE (today). On: a second
        # decoder predicts log sigma^2 per pixel, bounded to [vmin, vmax]; the TRAINING reconstruction term becomes the beta-NLL
        # (Seitzer et al. 2022). losses["reconstruction"] stays the plain MSE so every threshold and report reads the same number.
        precision: Optional[dict] = None,
        # GOV-026 OC-1 (object_dynamics.py): object-centric dynamics alongside the latent. None / enabled false = no module.
        object_dynamics: Optional[dict] = None,
        proprio_dim: int = 0,
        sensor_image_specs: Optional[list] = None,
        sensor_feature_dim: int = 64,
        # VRAM, not behaviour. See the block near self.optimizer below.
        # Defaults keep the CPU path (every test on the Mac) byte-identical.
        amp_dtype: Optional[str] = None,
        grad_checkpoint: bool = False,
        # ---- POSTERIOR COLLAPSE FIX (2026-10-17) — see compute_loss -------
        # Defaults reproduce the old model exactly (the legacy Minecraft brain
        # keeps its checkpoint shapes); configs/universal.yaml opts in.
        recon_reduction: str = "mean",
        inverse_input: str = "latent",
        fused_adam: bool = False,
        # WP-19 (GOV-011): contrastive / predictive auxiliary loss on the
        # encoder embeddings with encoder-only augmentation. None = off and
        # the model is exactly the old one (no module, no keys).
        repr_aux: Optional[dict] = None,
        # WP-20 (GOV-016): the latent core. "rssm" = the historical amortised posterior (default; every
        # existing config and checkpoint). "pc" = predictive_coding.PredictiveCodingCore (iterative,
        # precision-weighted settling). Both stay in the tree until the WP-20 comparison decides.
        core: str = "rssm",
        pc_iters: int = 4,
        pc_step: float = 0.5,
        pc_weight: float = 1.0,
        pc_prior_precision: float = 1.0,
        # WP-20: how the PC core's own networks learn. "hebbian" = local error x activity updates (buffers, no
        # autograd gradient on them); "backprop" = the earlier version (ordinary networks), kept as an ablation.
        pc_learning: str = "hebbian",
        pc_hebbian_lr: float = 0.01,
        pc_hebbian_iters: int = 6,
        pc_target_norm: bool = False,
        # WP-21 (GOV-019, ADR-009): objective repair. Every default reproduces the model before WP-21 exactly.
        kl_dyn_floor: str = "perfeature",
        kl_rep_floor: str = "perfeature",
        kl_rep_free_nats: float = 0.1,
        unimix: float = 0.0,
        z_sampler: str = "gumbel",
        # WP-22 (GOV-019 section 4, ADR-009): a JEPA-style latent-prediction target, modes aux | lead | free; None / off = the model before WP-22
        # (no module, no keys). See world_model/latent_target.py.
        latent_target: Optional[dict] = None,
        # WP-35 (GOV-021, RES-013 section 1): the price of a nat in the KL. None or mode off = no module, no keys, today's loss.
        # See world_model/rate_control.py.
        rate: Optional[dict] = None,
        # WP-29 (GOV-019 section 6, ADR-009): anchored forward-backward consistency, modes back | cycle; None / off = the model before WP-29
        # (no module, no keys). See world_model/anchored_cycle.py.
        anchored_cycle: Optional[dict] = None,
        # WP-28 (GOV-019 section 6, ADR-009 clause 9): confidence scores about the model's own predictions, OUTPUTS ONLY (stop-gradient everywhere, nothing
        # reads them); modes ens | err | both; None / off = the model before WP-28 (no module, no keys). See world_model/confidence.py.
        confidence: Optional[dict] = None,
        experimental: Optional[dict] = None,
        # GOV-024 item 5: keeping the whole world model able to learn (l2_init | shrink_perturb). None / mode off = the model
        # before this work (no module, no keys). See world_model/plasticity_keep.py.
        plasticity_keep: Optional[dict] = None,
        # FIX-5 (world_model.context_infer): {"dim": 16, "rate": 0.2}; None = off
        context_infer: Optional[dict] = None,
        # ASS-042 (world_model.feed_probs): the next h gets the categorical probabilities, "add" (as well as the sample) or
        # "replace" (instead of it); "off" / False / None = off
        feed_probs=False,
    ):
        super().__init__()
        # EVERY CONSTRUCTOR ARGUMENT, as given (2026-10-17, stage D). The
        # growth tool rebuilds this exact architecture at a new size from the
        # checkpoint alone (world_model_arch.json beside world_model.pt), so it
        # never re-derives the loop's ~40-argument construction and drifts.
        self.init_kwargs = {k: v for k, v in locals().items()
                            if k not in ("self", "__class__")}

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.pixel_obs = pixel_obs
        if recon_reduction not in ("mean", "sum"):
            raise ValueError(f"recon_reduction must be mean|sum, got {recon_reduction!r}")
        if inverse_input not in ("latent", "embed"):
            raise ValueError(f"inverse_input must be latent|embed, got {inverse_input!r}")
        self.recon_reduction = recon_reduction
        self.inverse_input = inverse_input
        self.image_channels = image_channels
        self.image_size = image_size

        # PROPRIOCEPTION INTO THE WORLD MODEL. The model used to see pixels
        # and the INTENDED action only, which makes "I turned my head" and
        # "the world spun around me" the same observation. Optical flow in a
        # first-person game is dominated by camera rotation, so a flow head
        # without a body sense is being asked to re-derive its own heading
        # from pixels every step. proprio_t (pitch, head_sin/cos, moved, ...)
        # enters the EMBED, i.e. the posterior only — imagination runs on the
        # prior and is therefore untouched by this.
        self.proprio_dim = int(proprio_dim or 0)
        # ---- IMAGE SENSORS (2026-09-19) ----------------------------------
        # [(offset, C, H, W)] into the transport vector. Everything BEFORE
        # the first offset is plain vector sensors and is concatenated
        # directly; each image slice is reshaped and run through its own
        # encoder. Empty list => the transport is all vectors and `embed`
        # behaves exactly as it did in Wave 1.
        self.sensor_image_specs = [tuple(int(x) for x in spec)
                                   for spec in (sensor_image_specs or [])]
        self.sensor_vector_dim = (
            min(spec[0] for spec in self.sensor_image_specs)
            if self.sensor_image_specs else self.proprio_dim)
        self.sensor_encoders = nn.ModuleList([
            SensorImageEncoder(c, h, sensor_feature_dim, width=w)
            for (_o, c, h, w) in self.sensor_image_specs])
        # What the RSSM actually receives from the sensor side: the vector
        # fields verbatim plus one feature block per image sensor.
        self.sensor_embed_dim = (
            self.sensor_vector_dim
            + sensor_feature_dim * len(self.sensor_image_specs))

        # Choose encoder/decoder based on observation type
        if pixel_obs:
            self.encoder = CNNEncoder(
                image_channels, hidden_dim, image_size,
                min_grid=min_grid, coord_channels=coord_channels,
                readout_channels=readout_channels)
            self.decoder = CNNDecoder(
                0, image_channels, hidden_dim, image_size, min_grid=min_grid
            )  # latent_dim set below after RSSM init
        else:
            self.encoder = ObservationEncoder(obs_dim, hidden_dim)

        if core not in ("rssm", "pc"):
            raise ValueError("world_model.core must be 'rssm' or 'pc', got %r" % (core,))
        self.core = core
        self.pc_weight = float(pc_weight)
        _core_cls, _core_kw = RSSM, {}
        if core == "pc":
            from developmental_ai.world_model.predictive_coding import PredictiveCodingCore
            _core_cls = PredictiveCodingCore
            _core_kw = dict(pc_iters=int(pc_iters), pc_step=float(pc_step),
                            pc_prior_precision=float(pc_prior_precision),
                            learning=str(pc_learning), hebbian_lr=float(pc_hebbian_lr),
                            hebbian_iters=int(pc_hebbian_iters), target_norm=bool(pc_target_norm))
        self.rssm = _core_cls(
            # Encoder output dim + proprio. NOTE this is why nothing may read
            # `rssm.obs_dim` as "the encoder's width" any more — read
            # `encoder.vec_dim` for that.
            obs_dim=hidden_dim + self.sensor_embed_dim,
            action_dim=action_dim,
            stochastic_size=stochastic_size,
            stochastic_classes=stochastic_classes,
            deterministic_size=deterministic_size,
            hidden_size=hidden_dim,
            film_conditioning=film_conditioning,
            **_core_kw,
        )

        if core == "pc" and float(unimix) > 0.0:
            raise ValueError("world_model.unimix is not supported with core: pc (the settling reads the unmixed softmax)")
        self.rssm.configure_objective(
            kl_dyn_floor=kl_dyn_floor, kl_rep_floor=kl_rep_floor, kl_rep_free_nats=kl_rep_free_nats,
            unimix=unimix, z_sampler=z_sampler)

        # Decoder needs latent_dim from RSSM — rebuild CNN decoder with correct dim
        if pixel_obs:
            self.decoder = CNNDecoder(
                self.rssm.latent_dim, image_channels, hidden_dim, image_size,
                min_grid=min_grid
            )
        else:
            self.decoder = ObservationDecoder(self.rssm.latent_dim, obs_dim, hidden_dim)
        _pc = dict(precision or {})
        self.precision_head = None
        self.precision_cfg = None
        if bool(_pc.get("enabled", False)):
            if not pixel_obs:
                raise ValueError("world_model.precision needs pixel observations")
            self.precision_cfg = {"beta": float(_pc.get("beta", 0.5)), "vmin": float(_pc.get("vmin", -6.0)),
                                  "vmax": float(_pc.get("vmax", 2.0))}
            if not self.precision_cfg["vmin"] < self.precision_cfg["vmax"]:
                raise ValueError("world_model.precision: vmin must be below vmax")
            # fork_rng: its initialisation must not shift the random stream the later modules start from (as OC-1)
            with torch.random.fork_rng(devices=[]):
                self.precision_head = CNNDecoder(self.rssm.latent_dim, image_channels, hidden_dim, image_size, min_grid=min_grid)

        self.reward_predictor = RewardPredictor(
            self.rssm.latent_dim, hidden_dim, num_bins=TWOHOT_BINS)
        self.continue_predictor = ContinuePredictor(self.rssm.latent_dim, hidden_dim)
        # Fixed symlog grid for the twohot reward head (not a learned parameter).
        self.register_buffer(
            "reward_bins", torch.linspace(TWOHOT_LOW, TWOHOT_HIGH, TWOHOT_BINS))

        # Causal action alignment (ON by default since the July 2026 audit —
        # see CODE_AUDIT_2026-07.md §A). When True, observe_sequence builds
        # state_t from the PREVIOUS action a_{t-1} (the action that CAUSED
        # o_t), so the prior/dynamics learn true action->next-state causality
        # and imagine_step(state_t, a_t) predicts o_{t+1}. The original
        # convention paired a_t with o_t, so the prior predicted the next obs
        # from the NEXT action (a policy-correlation leak) — set
        # world_model.causal_align=false in config to reproduce it.
        self.action_shift = True

        # --- Inverse dynamics head (auxiliary action-prediction loss) ---
        # Forces the RSSM latent transition to encode which action caused it.
        # From (latent_t, latent_{t+1}), predict the action that was taken.
        # This creates direct gradient pressure for action-distinguishable
        # transitions — without it, the model can satisfy reconstruction loss
        # while mostly ignoring actions (static backgrounds dominate obs).
        self.inverse_dynamics_enabled = inverse_dynamics
        self.inverse_dynamics_scale = inverse_dynamics_scale
        # INPUT: "latent" = [h, z] (the old head). h_{t+1} is computed FROM
        # a_t, so that head can read the answer off its own input — measured
        # 2026-10-17: its loss fell to 0.000 while the posterior carried 0.00
        # nats, i.e. it learned nothing about the world. "embed" = the
        # encoder's observation features (+ body senses), which never see the
        # action: an inverse model in the ICM sense. Different width, so it
        # is a new head (a checkpoint of the other kind is refused cleanly).
        _inv_dim = (self.rssm.latent_dim if inverse_input == "latent"
                    else hidden_dim + self.sensor_embed_dim)
        self.inverse_head = (
            InverseDynamicsHead(
                _inv_dim, action_dim, hidden_dim,
                discrete=discrete_actions)
            if inverse_dynamics else None
        )

        # --- Flow head (perspective from motion) ---------------------------
        # Pixel observations only: there is no image to warp otherwise.
        self.flow_enabled = bool(flow_head) and bool(pixel_obs)
        self.flow_weight = float(flow_weight)
        self.flow_smooth_weight = float(flow_smooth_weight)
        # PHOTOMETRIC RESOLUTION, separate from the field's own resolution.
        # The warp comparison is the memory hot spot in this loss: at B=16,
        # L=32 there are 496 frame pairs per batch, and holding warped+target
        # at full 128px would cost ~100 MB per tensor on top of the ~100 MB
        # the reconstruction already materializes. Parallax and depth ordering
        # are low-frequency facts — halving the resolution quarters the memory
        # and costs nothing that matters here. 0 -> min(64, image_size).
        self.flow_photo_size = int(flow_photo_size or min(64, image_size))
        # ---- WAVE 2 KNOBS, every default reproducing Wave 1 exactly -------
        self.flow_mode = str(flow_mode)
        self.flow_automask = bool(flow_automask)
        # Scales DIVIDE flow_photo_size; strides are frame gaps. [1] / [1] is
        # the Wave 1 loss term for term, which is what makes contract P
        # ("every switch reverts") assertable rather than aspirational.
        self.flow_scales = [int(x) for x in (flow_scales or [1]) if int(x) >= 1]
        self.flow_strides = [int(x) for x in (flow_strides or [1]) if int(x) >= 1]
        if not self.flow_scales:
            self.flow_scales = [1]
        if not self.flow_strides:
            self.flow_strides = [1]
        # Minecraft's default vertical FOV is 70 degrees. A DECLARED SENSOR
        # CONSTANT, and the honest note about it: getting this wrong rescales
        # every depth uniformly and PRESERVES ORDERING, and every consumer
        # (flow_fovea, flow_edge, flow_ratio) reads only relative magnitude —
        # so a mis-set FOV is invisible to everything downstream today. It
        # would matter the moment a metric distance is wanted.
        self.camera_fov = math.radians(float(camera_fov_deg))
        self.proprio_layout = dict(proprio_layout or FALLBACK_PROPRIO_LAYOUT)
        self.move_scale = float(move_scale)
        # RESIDUAL-WEIGHTED RECONSTRUCTION. Flat per-pixel MSE over a 128x128
        # frame is dominated by sky, ground and texture; a three-block trunk is
        # rounding error, which is the documented reason autoencoder world
        # models fail to perceive small objects. Weighting recon by where the
        # warp FAILED spends capacity where motion says something is there.
        #
        # ESCAPE PATH (CLAUDE.md 4.1): the weight is bounded in [1, 1+lambda]
        # and never reaches zero, so no region of the frame can ever become
        # permanently unlearnable — the failure mode a naive "only train on
        # the interesting pixels" mask would have. lambda=0 restores the
        # historical loss exactly and is the revert.
        self.recon_residual_lambda = float(recon_residual_lambda)
        # ---- MULTI-HORIZON LATENT PREDICTION (2026-09-19, roadmap P1) -----
        # The model is trained to predict ONE step ahead. Everything it knows
        # about the future beyond that is whatever one-step accuracy happens
        # to imply — and the policy trains on IMAGINED ROLLOUTS fifteen steps
        # long, so the horizon the dreams live at has never been supervised.
        #
        # This adds a term at each extra horizon k: roll the PRIOR forward k
        # steps with the actions actually taken, and charge the divergence
        # from the posterior that actually resulted. More supervision per
        # frame from unchanged data, which is the one answer to data
        # starvation that needs no new data.
        #
        # WHY THIS IS NOT THE MULTI-STRIDE WARP THAT FAILED. Wave 2 measured
        # that warping t->t+k from a shared flow head INVERTED depth ordering,
        # because one field cannot represent k times the displacement while
        # `max_flow` bounds it. Latent rollout has no such representability
        # bound — the RSSM's job already IS iterated transition, so a longer
        # horizon asks it to do more of exactly what it does.
        #
        # [] reproduces the one-step objective exactly.
        self.latent_horizons = sorted({
            int(k) for k in (latent_horizons or []) if int(k) >= 2})
        self.latent_horizon_weight = float(latent_horizon_weight)
        # ---- OBJECT SLOTS (2026-09-19, roadmap R1-R4) --------------------
        # Slots DECODE THE FLOW FIELD, never pixels: DINOSAUR found pixel
        # targets make slots latch onto colour and texture, and Minecraft is
        # maximally textured, so a pixel-target slot model here would
        # confidently segment grass noise. SAVi showed flow is the target
        # that works, because what moves together IS an object — which is
        # this project's own thesis one level down.
        #
        # THEREFORE GATED ON THE FLOW HEAD. Without a flow field that has
        # been shown to learn something on live frames there is no
        # reconstruction target, and this is a slot model trained on noise.
        # SAVi's own stated limitation is that fully-unsupervised
        # decomposition "still fails to scale to diverse realistic data".
        self.slots_enabled = bool(slots) and bool(pixel_obs) and self.flow_enabled
        self.num_slots = int(num_slots)
        self.slot_weight = float(slot_weight)
        self.slot_module = None
        if str(slot_seed) not in ("none", "mover"):
            raise ValueError(f"slots.seed must be 'none' or 'mover', got {slot_seed!r}")
        self.slot_seed = str(slot_seed)
        self.slot_seed_stats = {"asked": 0, "seeded": 0}       # effect counter (change-preflight rule 3)
        if self.slots_enabled:
            from developmental_ai.slots import SAViSlots
            self.slot_module = SAViSlots(
                feat_dim=self.encoder.map_channels,
                num_slots=num_slots, slot_dim=slot_dim, iters=slot_iters,
                grid=self.encoder.grid, flow_size=flow_size,
                max_flow=0.5)
        # GOV-026 OC-1: slots predicted forward from (slots, h, action). Refuses to build without slots: never a silent no-op.
        from . import object_dynamics as _od
        _od_cfg = _od.parse(object_dynamics)
        self.object_dynamics = None
        if _od_cfg is not None:
            if not self.slots_enabled:
                raise ValueError("world_model.object_dynamics needs slots.enabled, the flow head and pixel observations")
            # fork_rng: its initialisation must not shift the random stream every later module is initialised from, or the
            # rest of the model would start from different weights with the switch on (contract C of its suite)
            with torch.random.fork_rng(devices=[]):
                self.object_dynamics = _od.ObjectDynamics(slot_dim=slot_dim, deter_dim=self.rssm.deterministic_size,
                                                          action_dim=action_dim,
                                                          **{k: v for k, v in _od_cfg.items() if k != "enabled"})
        self.flow_head = (
            FlowHead(self.rssm.latent_dim, action_dim, out_size=flow_size,
                     hidden_dim=hidden_dim, film_conditioning=film_conditioning,
                     mode=self.flow_mode)
            if self.flow_enabled else None
        )

        # ---- MIXED PRECISION / CHECKPOINTING (2026-09-24) -----------------
        # There was NO mixed precision anywhere in this repo: training was
        # full fp32. On `main` (RTX 5050, 7.56 GiB usable) that does not fit --
        # torch held 6.66 GiB and the supervisor stopped the run after the same
        # CUDA OOM three times. bf16 halves activation memory (measured
        # 50.3 MB -> 25.2 MB for the same tensor).
        # bf16 AND NOT fp16: bf16 keeps fp32's EXPONENT RANGE, so the underflow
        # that GradScaler exists to fix does not arise and no scaler is needed.
        # CUDA-ONLY BY CONSTRUCTION. Every test on the Mac runs on CPU; if
        # autocast were live there, every contract asserting a loss value would
        # move for reasons unrelated to what it is testing.
        _amp = str(amp_dtype or "off").lower()
        self.amp_dtype = torch.bfloat16 if _amp in ("bf16", "bfloat16") else None
        # Time-for-memory on the decoder only, OFF by default: turn it on if
        # bf16 alone does not fit. 40-60% of activation memory for ~25-30%
        # more compute, and mathematically identical.
        self.grad_checkpoint = bool(grad_checkpoint)

        # WP-19: auxiliary representation heads (registered BEFORE the
        # optimizer so their parameters are trained with the model).
        self.repr_aux = None
        if repr_aux and bool(repr_aux.get("enabled", False)):
            if not pixel_obs:
                raise ValueError("representation aux loss needs pixel_obs")
            from developmental_ai.world_model.representation import (
                RepresentationAux)
            self.repr_aux = RepresentationAux(self.encoder.vec_dim, repr_aux)

        self.latent_target = None
        from developmental_ai.world_model import latent_target as _lt_mod
        _lt_cfg = _lt_mod.parse(latent_target)
        if _lt_cfg is not None:
            if not pixel_obs:
                raise ValueError("world_model.latent_target needs pixel_obs (the target is the encoder's embedding of the frame)")
            if core != "rssm":
                raise ValueError("world_model.latent_target is not combined with core: pc in one arm (ADR-009 3)")
            self.latent_target = _lt_mod.LatentTarget(self.encoder, self.rssm.latent_dim, _lt_cfg)

        self.anchored_cycle = None
        from developmental_ai.world_model import anchored_cycle as _ac_mod
        _ac_cfg = _ac_mod.parse(anchored_cycle)
        if _ac_cfg is not None:
            if core != "rssm":
                raise ValueError("world_model.anchored_cycle is not combined with core: pc (ADR-009 3)")
            # A measuring/control module must not advance the learner's RNG.
            # Construction is on CPU; its weights still draw from the caller's seed.
            with torch.random.fork_rng(devices=[]):
                self.anchored_cycle = _ac_mod.AnchoredCycle(
                    deterministic_size, stochastic_size, stochastic_classes, action_dim, _ac_cfg)

        self.confidence = None
        from developmental_ai.world_model import confidence as _cf_mod
        _cf_cfg = _cf_mod.parse(confidence)
        if _cf_cfg is not None:
            with torch.random.fork_rng(devices=[]):
                self.confidence = _cf_mod.Confidence(deterministic_size, stochastic_size, stochastic_classes, _cf_cfg)

        self.rate = None
        from developmental_ai.world_model import rate_control as _rate_mod
        _rate_cfg = _rate_mod.parse(rate)
        if _rate_cfg is not None:
            if core != "rssm":
                raise ValueError("world_model.rate is not combined with core: pc in one arm (ADR-009 3)")
            if experimental:
                raise ValueError("world_model.rate is not combined with an experimental package in one arm (ADR-009 3)")
            if not self.rssm._legacy_objective():
                raise ValueError("world_model.rate replaces the KL form, so it is not combined with the WP-21 KL options in one arm (ADR-009 3)")
            self.rate = _rate_mod.RateControl(_rate_cfg)

        from .experiments import parse as _parse_experiment, Experiment, BlockedGRU, GroupedPrior
        _ex = _parse_experiment(experimental)
        if _ex is not None:
            if core != "rssm" or any(x is not None for x in (self.latent_target,self.anchored_cycle,self.confidence,self.repr_aux)):
                raise ValueError("experimental packages run separately from other research packages")
            with torch.random.fork_rng(devices=[]):
                if _ex["name"] == "blocked_core":
                    self.rssm.gru = BlockedGRU(hidden_dim, deterministic_size, _ex["blocks"])
                if _ex["name"] == "dependent_prior":
                    self.rssm.prior_net = GroupedPrior(self.rssm.prior_net, deterministic_size,
                                                     stochastic_size, stochastic_classes, _ex["blocks"])
                self.rssm.experiment = Experiment(_ex,self.rssm,self.rssm.obs_dim)

        if context_infer:                                   # FIX-5: built BEFORE the optimizer, so its weights train
            self.rssm.enable_context(int(context_infer.get("dim", 16)), float(context_infer.get("rate", 0.2)))
        if feed_probs not in (None, False, "off"):          # ASS-042: built BEFORE the optimizer, so its weights train
            if core != "rssm":
                raise ValueError("world_model.feed_probs needs core: rssm")
            self.rssm.enable_feed_probs("add" if feed_probs is True else str(feed_probs))
        # FIX-1 and FIX-3 (world_model.recon_balance, world_model.slow_teacher): attributes the loop sets; off here
        self.recon_balance = False
        self.slow_teacher = None
        # Optimizer for all world model parameters (includes inverse head if present)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        # FUSED ADAM (2026-10-17, measured on main's RTX 5050, live size, batch
        # 8): 0.204 -> 0.184 s/step, +11 % frames trained per second, same
        # memory, same loss. Training is kernel-launch-bound, and the default
        # Adam issues several kernels per parameter tensor; fused issues one.
        # Built on the first CUDA step (the model is constructed on CPU and
        # moved), only while the optimizer has no state yet, so a CPU run —
        # every Mac test — is byte-identical. (torch.compile and CUDA graphs
        # were SLOWER here: 0.242 s/step, compile +1.9 GB.)
        self._want_fused = bool(fused_adam)

        # GOV-024 item 5 (plasticity_keep.py): built LAST, so theta0 is every learner parameter as constructed.
        from . import plasticity_keep as _pk
        _pk_cfg = _pk.parse(plasticity_keep)
        self.plasticity_keep = None
        if _pk_cfg is not None:
            if _ex is not None:
                raise ValueError("world_model.plasticity_keep is not combined with an experimental package in one arm (ADR-009 3)")
            self.plasticity_keep = _pk.PlasticityKeep(self, _pk_cfg)

    def _reward_symlog(self, latent: torch.Tensor) -> torch.Tensor:
        """Expected reward in SYMLOG space from the twohot head. (...,)."""
        return twohot_decode(self.reward_predictor(latent), self.reward_bins)

    def predict_reward(self, latent: torch.Tensor) -> torch.Tensor:
        """Real-scale reward prediction from the twohot head. (...,)."""
        return symexp(self._reward_symlog(latent))

    def as_images(self, observations: torch.Tensor) -> torch.Tensor:
        """Flat pixel rows -> (N, C, H, W). Raises on non-pixel observations."""
        if not self.pixel_obs:
            raise RuntimeError("as_images is only meaningful for pixel_obs models")
        return observations.reshape(-1, self.image_channels,
                                    self.image_size, self.image_size)

    def embed(self, observations: torch.Tensor,
              proprio: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Encoder vector (+ proprio) — exactly what the RSSM posterior reads.

        A model built with proprio_dim > 0 and handed no proprio reads NEUTRAL
        ZEROS rather than raising, the same convention every other missing
        sense in this project uses (see _augment_proprio). That keeps a scout
        stream, a test harness and a restored checkpoint from having to
        fabricate a body they do not have.
        """
        vec = self.encoder(observations)
        if self.proprio_dim <= 0:
            return vec
        if proprio is None:
            proprio = vec.new_zeros(vec.shape[0], self.proprio_dim)
        return self._fuse_sensors(vec, proprio)

    def _fuse_sensors(self, vec: torch.Tensor,
                      proprio: torch.Tensor) -> torch.Tensor:
        """Encoder vector + sensor transport -> the RSSM's observation.

        ONE implementation, two callers (embed and observe_sequence's
        map-capturing path). Splitting it would be the tensor-level form of
        the duplicated-body hazard: the ORDER here must match
        SensorBus.read_policy exactly, and two copies of that ordering is two
        chances to get it wrong.
        """
        if not self.sensor_image_specs:
            return torch.cat([vec, proprio], dim=-1)
        # Vector fields pass through; each image slice is reshaped to its
        # declared (C, H, W) and encoded. The ORDER here must match
        # SensorBus.read_policy (vectors first, then images in registration
        # order) — that ordering is what `layout_hash` pins.
        parts = [vec, proprio[:, :self.sensor_vector_dim]]
        for enc, (off, c, h, w) in zip(self.sensor_encoders,
                                       self.sensor_image_specs):
            sl = proprio[:, off:off + c * h * w]
            parts.append(enc(sl.reshape(-1, c, h, w)))
        return torch.cat(parts, dim=-1)

    @torch.no_grad()
    def flow_probe(self, latent: torch.Tensor, probe_action: torch.Tensor,
                   fovea_frac: float = 0.4,
                   ego: Optional[torch.Tensor] = None) -> Dict[str, float]:
        """THREE GEOMETRIC SENSES from one counterfactual query. Batch of 1.

        `probe_action` is a question, not a record: the loop passes a
        walk-forward action and asks "if I stepped forward from here, how
        would the scene sweep past me?".

          flow_fovea  magnitude at the CENTRE. Under a forward translation,
                      flow magnitude is inverse depth — near things sweep
                      fast. This is the counterfactual form of "walk at it and
                      watch it grow", available without walking.
          flow_edge   the same for the PERIPHERY. The centre/edge gradient is
                      the geometry of heading itself: content toward the
                      direction of travel barely moves while the edges sweep
                      hardest.
          flow_ratio  fovea / (fovea + edge). Figure-ground: 0.5 means the
                      attended thing is at the same depth as its surround,
                      higher means it stands nearer — an object, not backdrop.

        SENSES, NOT REWARDS. These enter proprioception and nothing else, on
        the doctrine _reach_sense states.
        """
        out = {"flow_fovea": 0.0, "flow_edge": 0.0, "flow_ratio": 0.5}
        if not self.flow_enabled or self.flow_head is None:
            return out
        if self.flow_mode == "depth" and ego is None:
            # THE PROBE IS A COUNTERFACTUAL, so its ego is the one the probe
            # ACTION would produce, not the one that just happened: "if I
            # walked one step forward from here". A unit forward translation
            # with no rotation is exactly that question, and it is also the
            # ego under which flow magnitude IS inverse depth.
            ego = latent.new_tensor([[0.0, 0.0, 1.0]])
        flow = self.flow_head(latent, probe_action, ego=ego,
                              fov_rad=self.camera_fov)            # (1, 2, S, S)
        mag = flow.norm(dim=1, keepdim=True) / max(self.flow_head.max_flow, 1e-6)
        s_side = mag.shape[-1]
        half = max(1, int(round(s_side * float(fovea_frac) / 2.0)))
        c0, c1 = s_side // 2 - half, s_side // 2 + half
        centre = mag[:, :, c0:c1, c0:c1]
        n_all, n_c = mag.numel(), centre.numel()
        # Periphery without materializing a mask: frame total minus centre.
        edge_mean = ((mag.sum() - centre.sum()) / max(1, n_all - n_c)).clamp(0, 1)
        fov_mean = centre.mean().clamp(0, 1)
        out["flow_fovea"] = float(fov_mean)
        out["flow_edge"] = float(edge_mean)
        out["flow_ratio"] = float(fov_mean / (fov_mean + edge_mean + 1e-6))
        return out

    @torch.no_grad()
    def probe_map(self, latent: torch.Tensor, probe_action: torch.Tensor,
                  ego: Optional[torch.Tensor] = None,
                  map_size: int = 16) -> Optional[torch.Tensor]:
        """"If I stepped forward, how fast would each part of the scene sweep
        past me?" -> (B, 1, map_size, map_size) in [0, 1]. Roadmap G1.

        WHY THIS WORKS IN BOTH MODES, which is what lets it ship before the
        depth factorisation has been validated on live frames:

          flow_mode: depth  the field IS pi(ego, depth), so magnitude under a
                            pure forward translation is inverse depth exactly.
          flow_mode: raw    the head predicts the field directly, and under a
                            forward probe the magnitude is whatever it has
                            LEARNED about how fast things sweep — the same
                            quantity, discovered rather than constructed.

        Either way the ordering is the useful part: near sweeps fast, far
        sweeps slow. `flow_probe` already reduces this to three scalars for
        proprioception; those three are a 341:1 compression of the first
        continuous, spatially-resolved quantity this system has ever had,
        which is the plurality failure happening to our own new sensor.
        """
        if not self.flow_enabled or self.flow_head is None:
            return None
        if self.flow_mode == "depth" and ego is None:
            # The counterfactual is "one step forward, no rotation" — which
            # is also the only ego under which magnitude IS inverse depth.
            ego = latent.new_tensor([[0.0, 0.0, 1.0]]).expand(
                latent.shape[0], 3)
        flow = self.flow_head(latent, probe_action, ego=ego,
                              fov_rad=self.camera_fov)
        mag = flow.norm(dim=1, keepdim=True) / max(self.flow_head.max_flow, 1e-6)
        if mag.shape[-1] != map_size:
            mag = F.adaptive_avg_pool2d(mag, map_size)
        return mag.clamp(0.0, 1.0)

    @torch.no_grad()
    def flow_residual(self, prev_obs: torch.Tensor, obs: torch.Tensor,
                      prev_latent: torch.Tensor, taken_action: torch.Tensor,
                      motion_floor: float = 0.004,
                      valid: Optional[torch.Tensor] = None,
                      ego: Optional[torch.Tensor] = None,
                      return_map: bool = False,
                      map_size: int = 8):
        """Per-sample fraction of the frame change the warp could NOT explain.

        -> (B,) in [0, 1]. 0 = the action-conditioned warp accounted for
        everything that changed (or nothing changed at all); 1 = the change is
        entirely unexplained by the agent's own movement, which is what a mover
        — another player, a mob, falling leaves — looks like.

        SCALE-FREE BY CONSTRUCTION. The numerator is the photometric error
        after warping, the denominator the error of NOT warping at all. A ratio
        rather than a magnitude, so a dim cave and a bright field are on the
        same footing and no exposure change can be farmed.

        THE ZERO CONTRACT, and why `motion_floor` is not a latch (CLAUDE.md
        4.1). If the image did not change, the denominator is ~0, there is
        nothing to explain, and this returns exactly 0. That is the property
        that makes this safe to feed the curiosity channel: no ego-motion ->
        no change -> no residual -> no income, structurally. `motion_floor`
        gates on an INSTANTANEOUS measurement and re-opens on the very next
        frame in which anything moves; nothing has to notice, and no human is
        in the loop.

        `valid` masks out streams whose previous frame belongs to a DIFFERENT
        WORLD (a reset, a death, a client rebuild). Without it, every episode
        boundary would report a near-total residual and read as the most
        interesting thing that ever happened.
        """
        b = obs.shape[0]
        zeros = obs.new_zeros(b)
        zmap = obs.new_zeros(b, 1, map_size, map_size)
        if (not self.flow_enabled or self.flow_head is None
                or not self.pixel_obs):
            return (zeros, zmap) if return_map else zeros
        ps = self.flow_photo_size
        a = self.as_images(prev_obs)
        c = self.as_images(obs)
        if ps != self.image_size:
            a = F.interpolate(a, size=(ps, ps), mode="area")
            c = F.interpolate(c, size=(ps, ps), mode="area")
        if self.flow_mode == "depth" and ego is None:
            # No body reading for this pair — the residual would be measured
            # against a geometry we cannot construct. Zero is the honest
            # answer ("no evidence of unexplained motion"), not a guess.
            return (zeros, zmap) if return_map else zeros
        f = self.flow_head(prev_latent, taken_action, ego=ego,
                           fov_rad=self.camera_fov)
        if f.shape[-1] != ps:
            f = F.interpolate(f, size=(ps, ps), mode="bilinear",
                              align_corners=True)
        # SAME HELPER THE TRAINING LOSS USES, so "how wrong was the warp" and
        # "how much changed at all" mean the same thing in both places.
        warp_err, id_err = photometric(a, c, f)
        # ---- THE CHARBONNIER FLOOR IS NOT MOTION (fixed 2026-09-19) ------
        # charbonnier(0) = eps = 1e-3, so a pixel where NOTHING changed
        # reports 1e-3 of "error" from both the warp and the identity, and
        # their ratio is 1e-3/(1e-3+1e-6) ~ 0.999. The scalar hid this behind
        # `motion_floor`, which gates on the frame mean; the per-cell map has
        # no such shelter, and reported 1.00 surprise for a completely static
        # region — manufacturing curiosity out of stillness, which is the one
        # failure mode this whole project keeps paying for.
        #
        # Subtracting the floor makes "nothing moved" read as zero MOTION
        # rather than as a small amount of unexplained motion.
        _floor = float(charbonnier(torch.zeros(1), CHARBONNIER_EPS).item())
        warp_err = (warp_err - _floor).clamp(min=0.0)
        id_err = (id_err - _floor).clamp(min=0.0)
        dims = (1, 2, 3)
        resid_warp = warp_err.mean(dim=dims)                          # (B,)
        resid_identity = id_err.mean(dim=dims)                        # (B,)
        out = (resid_warp / (resid_identity + 1e-6)).clamp(0.0, 1.0)
        gate = resid_identity >= float(motion_floor)
        out = torch.where(gate, out, zeros)
        if valid is not None:
            gate = gate & valid.reshape(-1).to(torch.bool)
            out = torch.where(valid.reshape(-1).to(torch.bool), out, zeros)
        if not return_map:
            return out
        # ---- WHERE the warp failed, not just how much (roadmap P4) -------
        # The per-pixel error is already computed above and was being
        # averaged away. Curiosity has therefore always been SCENE-LEVEL:
        # the agent could be surprised, but never surprised BY A PLACE IN
        # THE FRAME — which is why the vision magnet can only want a
        # category and never an instance.
        #
        # Same scale-free ratio as the scalar, per cell: the local warp error
        # over the local frame change. A cell where nothing moved reads 0 for
        # the same reason standing still pays nothing.
        # POOL FIRST, THEN DIVIDE. A per-pixel ratio averaged over a cell is
        # not the cell's ratio — one bright pixel with a tiny denominator
        # would dominate the average. Pooling the two errors and dividing the
        # pooled values is the cell-level version of the same scale-free
        # quantity the scalar uses frame-wide.
        we_p = F.adaptive_avg_pool2d(warp_err, map_size)
        ie_p = F.adaptive_avg_pool2d(id_err, map_size)
        pm = (we_p / (ie_p + 1e-6)).clamp(0.0, 1.0)
        # PER-CELL motion gate, the local form of the frame-level one: a cell
        # that did not change has nothing to explain and reads exactly 0.
        pm = torch.where(ie_p >= float(motion_floor), pm,
                         torch.zeros_like(pm))
        pm = pm * gate.reshape(-1, 1, 1, 1).to(pm.dtype)
        return out, pm

    @torch.no_grad()
    def perspective_senses(self, latent: torch.Tensor, probe_action: torch.Tensor,
                           prev_obs: Optional[torch.Tensor] = None,
                           obs: Optional[torch.Tensor] = None,
                           prev_latent: Optional[torch.Tensor] = None,
                           taken_action: Optional[torch.Tensor] = None,
                           fovea_frac: float = 0.4,
                           motion_floor: float = 0.004) -> Dict[str, float]:
        """flow_probe + flow_residual as one dict, for a batch of 1.

        The loop computes the two halves at different points in the step (the
        residual with the curiosity channel, the probe after the RSSM observe)
        and does NOT use this; it exists so a caller that just wants all four
        numbers — a test, a viewer, a probe script — has one entry point that
        cannot get the pairing wrong.
        """
        out = dict(self.flow_probe(latent, probe_action, fovea_frac))
        out["mover"] = 0.0
        if (prev_obs is not None and obs is not None
                and prev_latent is not None and taken_action is not None):
            out["mover"] = float(self.flow_residual(
                prev_obs, obs, prev_latent, taken_action,
                motion_floor=motion_floor)[0])
        return out

    def confidence_scores(self, h: torch.Tensor) -> Dict[str, torch.Tensor]:
        """WP-28: the confidence scores (u_ens, u_err, p_ens_mean) for deterministic states h [N, H], no gradient. Raises if the model has no
        confidence module. Read by the pilot's measurements and by nothing else (ADR-009 clause 9)."""
        if self.confidence is None:
            raise RuntimeError("this world model was built without world_model.confidence")
        return self.confidence.scores(h)

    def compare_actions(self,state,actions,seed=0,coupled=True):
        """Explicit counterfactual estimator (E13); never couples replay streams.
        Actions [N,A] share one starting state [1,H/Z]. No true alternative
        outcome is asserted; callers receive only model predictions.
        """
        ex=self.rssm.experiment
        if ex is None or ex.name!='coupled_sampling':raise ValueError('coupled_sampling experiment required')
        if state['h'].shape[0]!=1:raise ValueError('counterfactuals must share one starting state')
        devices=[actions.device.index or 0] if actions.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            sampling_was_training=self.rssm.categorical.training
            self.rssm.categorical.train()
            self.rssm.categorical._coupled=bool(coupled)
            try:
                shared={k:v.expand(len(actions),-1) for k,v in state.items() if torch.is_tensor(v)}
                return self.rssm.imagine_step(shared,actions)
            finally:
                self.rssm.categorical._coupled=False
                self.rssm.categorical.train(sampling_was_training)

    def observe_sequence(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        proprio: Optional[torch.Tensor] = None,
        return_maps: bool = False,
        elapsed: Optional[torch.Tensor] = None,
        is_first: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Process a sequence of real experience through the world model.

        is_first (GOV-025 MEM-1b, optional; (batch, seq_len), 1 where row t starts a new episode): at such a t > 0 the
        recurrent state is reset to the initial state and the action carried into it (the previous episode's last action)
        is zeroed, exactly as at t = 0. None (every caller before MEM-1b) = the loop below is unchanged.

        Args:
            observations: (batch, seq_len, obs_dim) — real observations
            actions: (batch, seq_len, action_dim) — actions taken
            proprio: (batch, seq_len, proprio_dim) — the agent's own body
                state at each step, or None for neutral zeros

        Returns:
            states: Dict with 'h' and 'z' tensors, each (batch, seq_len, dim)
            infos: Dict with prior/posterior logits for KL computation
        """
        batch_size, seq_len, _ = observations.shape
        device = observations.device
        if self.rssm.experiment is not None and self.rssm.experiment.name=='elapsed_time':
            if elapsed is None or elapsed.shape!=observations.shape[:2] or not torch.isfinite(elapsed).all() or (elapsed<=0).any():
                raise ValueError('elapsed_time requires aligned positive measured durations')

        # Causal alignment: build state_t from the action that CAUSED o_t, i.e.
        # a_{t-1} (shift actions right by one; a_{-1} = zeros). The GRU transition
        # into state_t then uses the causal action, so the prior learns true
        # dynamics and imagine_step(state_t, a_t) predicts o_{t+1}.
        if self.action_shift:
            shifted = torch.zeros_like(actions)
            shifted[:, 1:] = actions[:, :-1]
            actions = shifted

        # Encode all observations at once (more efficient)
        fmap = None
        if return_maps and self.pixel_obs:
            # The slot head needs the encoder's SPATIAL map, which embed()
            # discards. Captured here rather than by re-encoding, which would
            # double the encoder cost for the same tensor.
            _vec, fmap = self.encoder.encode_with_map(
                observations.reshape(-1, self.obs_dim))
            if self.proprio_dim > 0:
                _pp = (proprio.reshape(-1, self.proprio_dim)
                       if proprio is not None
                       else _vec.new_zeros(_vec.shape[0], self.proprio_dim))
                encoded = self._fuse_sensors(_vec, _pp)
            else:
                encoded = _vec
        else:
            encoded = self.embed(
                observations.reshape(-1, self.obs_dim),
                None if proprio is None
                else proprio.reshape(-1, self.proprio_dim))
        encoded = encoded.view(batch_size, seq_len, -1)

        # Step through the sequence
        state = self.rssm.initial_state(batch_size, device)
        if self.rssm.experiment is not None and self.rssm.experiment.name=='masked_observations':
            self.rssm.experiment._mask_run = None
        all_h, all_z = [], []
        all_zp = []                                      # ASS-042 feed_probs (off: stays empty)
        all_prior_logits, all_posterior_logits = [], []

        for t in range(seq_len):
            ex = self.rssm.experiment
            if ex is not None and ex.name == "elapsed_time":
                ex.elapsed = (elapsed[:,0]*0 if t==0 else elapsed[:,t-1])
            if ex is not None and ex.name == "burn_in" and t == ex.cfg["burn_in"]:
                state = {k:v.detach() for k,v in state.items()}
            a_t = actions[:, t]
            if is_first is not None and t > 0:
                # MEM-1b: a blend, not a branch, so rows that do not start an episode keep their values exactly (x*1 + 0*0)
                m = is_first[:, t].to(encoded.dtype).unsqueeze(-1)
                if bool((m > 0).any()):
                    init = self.rssm.initial_state(batch_size, device)
                    state = {k: (v * (1.0 - m.to(v.dtype)) + init[k] * m.to(v.dtype)) if k in init and v.dim() == 2 else v
                             for k, v in state.items()}
                    a_t = a_t * (1.0 - m.to(a_t.dtype))
            state, info = self.rssm.observe_step(state, a_t, encoded[:, t])
            all_h.append(state["h"])
            all_z.append(state["z"])
            if "zp" in state:                            # ASS-042 feed_probs (off: never present)
                all_zp.append(state["zp"])
            all_prior_logits.append(info["prior_logits"])
            all_posterior_logits.append(info["posterior_logits"])

        if self.rssm.experiment is not None:
            self.rssm.experiment.elapsed = None

        states = {
            "h": torch.stack(all_h, dim=1),
            "z": torch.stack(all_z, dim=1),
        }
        if all_zp:                                       # ASS-042: dream starts sliced from these keep their probabilities
            states["zp"] = torch.stack(all_zp, dim=1)
        infos = {
            "prior_logits": torch.stack(all_prior_logits, dim=1),
            "posterior_logits": torch.stack(all_posterior_logits, dim=1),
            # observation features BEFORE the RSSM (no action in them):
            # the leak-free inverse-dynamics input (inverse_input="embed")
            "embed": encoded,
        }

        if return_maps:
            infos["feature_map"] = fmap
        return states, infos

    def imagine_trajectory(
        self,
        initial_state: Dict[str, torch.Tensor],
        policy_fn,
        horizon: int = 15,
        knowledge: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Imagine a trajectory by rolling out the world model with a policy.

        This is how the agent "dreams" — it uses its learned world model to
        simulate what would happen if it followed a given policy, WITHOUT
        interacting with the real environment. The imagined trajectory is
        used to train the policy (actor-critic in latent space).

        Args:
            initial_state: Starting latent state
            policy_fn: Function that takes latent state → action
            horizon: How many steps to imagine
            knowledge: Optional (batch, knowledge_dim) vector from the GNN.
                       When provided, the RSSM GRU transition is conditioned
                       on symbolic knowledge at every imagination step,
                       so the world model's dreams respect learned facts.

        Returns:
            Dict with imagined latents, actions, rewards, continues
        """
        state = initial_state
        latents, actions, rewards, continues = [], [], [], []

        for _ in range(horizon):
            latent = self.rssm.get_latent(state)
            action = policy_fn(latent)

            # Predict reward (SYMLOG scale; caller applies symexp) and
            # continuation from current state. Reward via the twohot head.
            reward = self._reward_symlog(latent).unsqueeze(-1)
            cont = torch.sigmoid(self.continue_predictor(latent))

            latents.append(latent)
            actions.append(action)
            rewards.append(reward)
            continues.append(cont)

            # Imagine next state, conditioned on symbolic knowledge
            state = self.rssm.imagine_step(state, action, knowledge=knowledge)

        return {
            "latents": torch.stack(latents, dim=1),
            "actions": torch.stack(actions, dim=1),
            "rewards": torch.stack(rewards, dim=1),
            "continues": torch.stack(continues, dim=1),
        }

    def fresh_both_ways(self, observations, actions, rewards, continues, proprio=None, elapsed=None):
        """GOV-029 IP-1 (ASS-033 A-01): the held-out reading scored BOTH ways on one batch, in any arm. MEASUREMENT ONLY.

        The live `fresh=` follows the training flag: a MEM-1b arm resets h, z and the carried action at episode starts
        inside the window and a control arm rolls through them, so the two arms were scored by different instruments
        (and z_info never reset in either). This returns the reconstruction loss and z-info with the reset
        (`reset`, `z_reset`) and without it (`roll`, `z_roll`), whatever `cross_episode` is, plus `starts` (episode
        starts inside the windows; 0 = both ways are the same pass, computed once) and `windows`.

        No gradient; the RNG is forked so training's random stream is untouched (GOV-019 11i); the two cached
        attributes a compute_loss call overwrites are restored. Other side effects of a no-grad compute_loss are those
        of today's `fresh=` reading. A package that cannot take a reset raises; the caller prints "unavailable".
        """
        xf = _episode_starts(continues)
        starts = int((xf > 0).sum())
        S, C = self.rssm.stochastic_size, self.rssm.stochastic_classes
        _lsm = torch.nn.functional.log_softmax
        _saved = (getattr(self, "_stats_logits", None), getattr(self, "_experimental_objectives", None))
        _dev = observations.device
        _devs = [(_dev.index if _dev.index is not None else torch.cuda.current_device())] if _dev.type == "cuda" else []

        def _one(reset):
            L = self.compute_loss(observations, actions, rewards, continues, proprio=proprio, elapsed=elapsed,
                                  episode_reset=reset)
            _, infos = self.observe_sequence(observations, actions, proprio, elapsed=elapsed,
                                             is_first=(xf if reset else None))
            pri = _lsm(infos["prior_logits"].reshape(-1, S, C).float(), -1)
            post = _lsm(infos["posterior_logits"].reshape(-1, S, C).float(), -1)
            return float(L["reconstruction"]), float((post.exp() * (post - pri)).sum(-1).sum(-1).mean())

        try:
            with torch.no_grad(), torch.random.fork_rng(devices=_devs):
                roll, z_roll = _one(False)
                reset, z_reset = _one(True) if starts > 0 else (roll, z_roll)
        finally:
            self._stats_logits, self._experimental_objectives = _saved
        return {"reset": reset, "roll": roll, "z_reset": z_reset, "z_roll": z_roll,
                "starts": starts, "windows": int(observations.shape[0])}

    def compute_loss(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        continues: torch.Tensor,
        importance_weights: Optional[torch.Tensor] = None,
        return_per_sample: bool = False,
        proprio: Optional[torch.Tensor] = None,
        elapsed: Optional[torch.Tensor] = None,
        episode_reset: Optional[bool] = None,
    ):
        """
        Compute all world model training losses.

        The world model learns from four signals:
        1. Reconstruction loss: Can it reproduce the observations from latent state?
        2. KL loss: How surprised was it? (prior vs posterior divergence)
        3. Reward loss: Can it predict what reward the environment gives?
        4. Continue loss: Can it predict when episodes end?

        All predictions use symlog for scale-invariant learning.

        Prioritized Experience Replay support (opt-in, fully backward
        compatible — with importance_weights=None the math is identical to
        the original uniform path):
          - importance_weights: (batch,) IS weights applied per-sequence to the
            reconstruction and reward terms to correct PER's sampling bias.
          - return_per_sample: if True, also return the per-sequence
            reconstruction error (the priority signal) as a detached tensor.
        """
        # Forward pass through the sequence
        _collect = (getattr(self.rssm, "hebbian", False) and self.training and torch.is_grad_enabled())
        if _collect:
            self.rssm.begin_collect()          # WP-20: remember the steps the local update will learn from
        # ---- GOV-025 MEM-1b, WINDOWS ACROSS EPISODE ENDS (owner decision M5, 2026-11-08; default OFF) ----
        # Measured cause (GOV-025 section 10): a window with an episode end before its last step is never sampled, so a game
        # whose episodes are shorter than seq_len (FrozenLake: median 7 to 9 steps against 32) is almost never trained on once
        # any long-episode data is present (0.7 % of batches). With cross_episode on, such windows are sampled and the state is
        # reset where a new episode starts (read from the window's own done flags), and every term that pairs step t with a
        # later step is masked where the pair straddles that start. Off: xf is None and nothing below changes.
        xf = None
        # GOV-029 IP-1 (ASS-033 A-01): episode_reset None = follow the training flag (training byte-identical);
        # True / False = the caller's choice, used only by the no-grad measurement fresh_both_ways().
        if (self.cross_episode if episode_reset is None else bool(episode_reset)):
            xf = _episode_starts(continues)
            if not bool((xf > 0).any()):
                xf = None
        if self.carry_across_death and episode_reset is None and torch.is_grad_enabled():   # GOV-030 AF-17: TRAINING windows through a death
            _cs = self.carry_stats
            _cs["windows"] += int(continues.shape[0])
            _cs["crossing"] += int((continues[:, :-1] < 0.5).any(dim=1).sum().item())
        states, infos = self.observe_sequence(
            observations, actions, proprio,
            return_maps=self.slots_enabled, elapsed=elapsed, is_first=xf)
        if _collect:
            self.rssm.end_collect()

        ex = self.rssm.experiment
        if ex is not None and ex.name == "burn_in":
            n = ex.cfg["burn_in"]
            if observations.shape[1] <= n:
                raise ValueError("burn_in requires a context prefix and a loss-bearing suffix")
            old_b, old_t = observations.shape[:2]
            observations, actions, rewards, continues = [v[:,n:] for v in (observations,actions,rewards,continues)]
            if proprio is not None:proprio=proprio[:,n:]
            states={k:v[:,n:] for k,v in states.items()}
            for k,v in infos.items():
                if k=="feature_map" and v is not None:
                    infos[k]=v.reshape(old_b,old_t,*v.shape[1:])[:,n:].reshape(-1,*v.shape[1:])
                elif torch.is_tensor(v):infos[k]=v[:,n:]

        # Get latent representations
        batch_size, seq_len, _ = observations.shape
        latents = torch.cat([states["h"], states["z"]], dim=-1)
        latents_flat = latents.reshape(-1, latents.shape[-1])

        w = None
        if importance_weights is not None:
            w = importance_weights.detach().reshape(-1)

        # Causal alignment shifts the REWARD/CONTINUE targets to match the shifted
        # states: state_t (built from a_{t-1}, o_t) predicts the reward/continue for
        # ARRIVING at o_t — i.e. r_{t-1}, continue_{t-1}. Index 0 has no predecessor
        # action and is masked out of the reward/continue losses. Recon (state_t ->
        # o_t) and KL are unchanged.
        # RF-0 AU-03 (reward_fixes.terminal_training, default off): the last row's continue and reward, BEFORE the shift
        # below drops them (see the terminal step after the continue loss).
        _rf_term = bool(getattr(self, "rf0_terminal_step", False)) and self.action_shift
        if _rf_term:
            _rf_cont_last, _rf_rew_last = continues[:, -1], rewards[:, -1]
        if self.action_shift:
            rewards = torch.cat([rewards[:, :1] * 0.0, rewards[:, :-1]], dim=1)
            continues = torch.cat([continues[:, :1] * 0.0 + 1.0, continues[:, :-1]], dim=1)
            step_valid = torch.ones_like(rewards)
            step_valid[:, 0] = 0.0                                   # (B, L)
        else:
            step_valid = None
        if xf is not None:
            # MEM-1b: arriving at an episode's first frame is not a transition the model can predict (the reset, like row 0),
            # so the reward and continue targets there are masked exactly as row 0's are.
            step_valid = (torch.ones_like(rewards) if step_valid is None else step_valid) * (1.0 - xf.to(rewards.dtype))

        # 0. PERSPECTIVE FROM MOTION — the action-conditioned warp.
        #
        # For each consecutive pair (o_t, o_{t+1}) predict the displacement
        # field that action a_t produced, warp o_t through it, and charge the
        # photometric error. Nothing labels the flow; novel-view synthesis is
        # the supervision. See the FlowHead block above for why this replaces
        # the behavioural "walk at it and watch the radius grow" formulation.
        #
        # PAIRING. `actions` here is the CALLER's unshifted tensor —
        # observe_sequence shifts only its own local copy — so actions[:, t] is
        # the action taken AT t, which is the one that carries o_t to o_{t+1}.
        # This is the same alignment the causal comment above describes for
        # imagine_step(state_t, a_t) -> o_{t+1}. With causal_align=false the
        # RSSM's own pairing changes but this one does not, which is correct:
        # the warp is a fact about the frames, not about the RSSM's convention.
        flow_loss = observations.new_zeros(())
        flow_smooth_loss = observations.new_zeros(())
        resid_map = None
        mask_frac = 1.0
        if self.flow_enabled and seq_len >= 2:
            imgs = self.as_images(observations).view(
                batch_size, seq_len, self.image_channels,
                self.image_size, self.image_size)
            # Running action sums, so the stride-k window's action input is
            # SUM(a_t .. a_{t+k-1}) in one slice instead of a Python loop.
            # That sum encodes both WHICH actions and HOW MANY steps, and
            # reduces to the plain one-hot at k=1 — which is why enabling
            # longer baselines does not change what k=1 means.
            acts_cum = torch.cat(
                [actions.new_zeros(batch_size, 1, actions.shape[-1]),
                 torch.cumsum(actions, dim=1)], dim=1)
            pp = None
            if proprio is not None and self.flow_mode == "depth":
                pp = proprio

            n_terms = 0
            mask_keep, mask_total = 0.0, 0.0
            for k in self.flow_strides:
                if k < 1 or seq_len <= k:
                    continue
                lat_k = latents[:, :seq_len - k].reshape(-1, latents.shape[-1])
                act_k = (acts_cum[:, k:seq_len] - acts_cum[:, :seq_len - k]
                         ).reshape(-1, actions.shape[-1])
                # MEM-1b: 1 per (t, t+k) pair inside one episode; a pair across a start is not motion and is not charged
                pv_k = None if xf is None else _pairs_within_episode(xf, k).reshape(-1)
                ego_k = None
                if pp is not None:
                    ego_k = ego_from_proprio(
                        pp[:, :seq_len - k].reshape(-1, pp.shape[-1]),
                        pp[:, k:seq_len].reshape(-1, pp.shape[-1]),
                        self.proprio_layout, self.move_scale)
                # ONE head forward per stride; the scales below resample the
                # SAME field rather than predicting it again.
                # range_scale = k: the bound must grow with the baseline or
                # the stride term is unrepresentable and poisons the head.
                flow_k = self.flow_head(lat_k, act_k, ego=ego_k,
                                        fov_rad=self.camera_fov,
                                        range_scale=float(k))
                src_k = imgs[:, :seq_len - k].reshape(
                    -1, self.image_channels, self.image_size, self.image_size)
                tgt_k = imgs[:, k:seq_len].reshape(
                    -1, self.image_channels, self.image_size, self.image_size)

                for sc in self.flow_scales:
                    ps = max(8, self.flow_photo_size // max(1, int(sc)))
                    src = (src_k if ps == self.image_size else
                           F.interpolate(src_k, size=(ps, ps), mode="area"))
                    tgt = (tgt_k if ps == self.image_size else
                           F.interpolate(tgt_k, size=(ps, ps), mode="area"))
                    fl = (flow_k if flow_k.shape[-1] == ps else
                          F.interpolate(flow_k, size=(ps, ps), mode="bilinear",
                                        align_corners=True))
                    warp_err, id_err = photometric(src, tgt, fl)

                    if self.flow_automask:
                        # ---- AUTO-MASKING (monodepth2) -------------------
                        # A pixel whose error is WORSE after warping is better
                        # explained by "nothing moved": it is occluded, or it
                        # is texture that travels with the camera. Charging it
                        # as error supervises the field toward a wrong answer,
                        # and those pixels cluster at depth discontinuities —
                        # which in this world means trunk edges, the one place
                        # the geometry has to be right.
                        #
                        # `<=` AND A TIE EPSILON ARE NOT COSMETIC. At init the
                        # head emits zero flow, so warp_err == id_err exactly;
                        # a strict `<` would mask EVERY pixel, make the loss
                        # identically zero, and the head could never produce a
                        # gradient to escape with. That is a guard-becomes-
                        # latch (CLAUDE.md 4.1) of the purest kind. With `<=`
                        # the mask starts at 100% retained and only ever drops
                        # pixels the head has actively made worse.
                        #
                        # ESCAPE: the retained fraction is reported as
                        # `flow_mask` in the losses dict, so a collapse is
                        # visible in telemetry rather than silent. Setting
                        # flow_automask=false restores the unmasked loss.
                        keep = (warp_err <= id_err + 1e-6).to(warp_err.dtype)
                        if pv_k is not None:
                            keep = keep * pv_k.to(keep.dtype).view(-1, *([1] * (keep.dim() - 1)))
                        mask_keep += float(keep.sum().detach())
                        mask_total += float(keep.numel())
                        term = ((warp_err * keep).sum()
                                / keep.sum().clamp(min=1.0))
                    elif pv_k is not None:
                        term = _masked_rows_mean(warp_err, pv_k)
                    else:
                        term = warp_err.mean()
                    flow_loss = flow_loss + term
                    n_terms += 1

                    if sc == self.flow_scales[0]:
                        tgt_s = (tgt if tgt.shape[-1] == flow_k.shape[-1] else
                                 F.interpolate(tgt, size=flow_k.shape[-2:],
                                               mode="area"))
                        if pv_k is not None:      # MEM-1b: the field predicted for a pair across a start is not charged
                            _ok = pv_k > 0.5
                            if bool(_ok.any()):
                                flow_smooth_loss = flow_smooth_loss + edge_aware_smoothness(flow_k[_ok], tgt_s[_ok])
                        else:
                            flow_smooth_loss = flow_smooth_loss + \
                                edge_aware_smoothness(flow_k, tgt_s)
                    # THE RESIDUAL MAP IS STRIDE 1, FINEST SCALE, ALWAYS.
                    # It weights RECONSTRUCTION, which is a per-frame loss, so
                    # it has to describe adjacent frames at full resolution —
                    # a stride-4 residual would smear four steps of motion
                    # across one frame's weights.
                    if k == 1 and sc == self.flow_scales[0]:
                        resid_map = warp_err.detach().view(
                            batch_size, seq_len - 1, 1, ps, ps)
                        if pv_k is not None:      # MEM-1b: no residual across a start, so the weight there is the plain 1
                            resid_map = resid_map * pv_k.to(resid_map.dtype).view(batch_size, seq_len - 1, 1, 1, 1)

            if n_terms:
                flow_loss = flow_loss / n_terms
                flow_smooth_loss = flow_smooth_loss / max(
                    1, len(self.flow_strides))
            if mask_total > 0:
                mask_frac = mask_keep / mask_total

        # 1. Reconstruction loss: decode latent → predicted observation
        # OPTIONAL TIME-FOR-MEMORY ON THE DECODER (2026-09-24). Off unless
        # world_model.grad_checkpoint is set. Both fatal CUDA OOMs on `main`
        # landed in conv_transpose2d and the decoder is 71.7M of 120.5M params,
        # so this is where recomputation pays.
        # use_reentrant=False is REQUIRED: the reentrant path mishandles the
        # no-grad/eval calls this same decoder serves (imagination, below).
        # Safe to wrap ONLY the decoder -- CNNDecoder is deterministic, so
        # there is no RNG state to replay; the RSSM's stochastic sampling
        # happens outside this call.
        # WP-22 mode `free`: the decoder reads a DETACHED latent -- a probe that is still trained, whose pixel loss reaches no other parameter.
        _dec_in = (latents_flat.detach() if (self.latent_target is not None and self.latent_target.decoder_detached)
                   else latents_flat)
        if (self.grad_checkpoint and self.training and torch.is_grad_enabled()):
            # Non-reentrant checkpointing also trains parameters when the input
            # is detached (WP-22 free). Requiring input gradients disabled its
            # memory policy precisely for the probe decoder.
            from torch.utils.checkpoint import checkpoint as _ckpt
            _dec = _ckpt(self.decoder, _dec_in, use_reentrant=False)
        else:
            _dec = self.decoder(_dec_in)
        pred_obs = _dec.view(batch_size, seq_len, -1)
        self._recon_elems = int(pred_obs.shape[-1])   # values reconstructed per frame
        recon_target = observations if self.pixel_obs else symlog(observations)
        recon_per_elem = F.mse_loss(pred_obs, recon_target, reduction="none")
        # RESIDUAL-WEIGHTED RECONSTRUCTION. A flat per-pixel MSE over a 128px
        # frame is dominated by sky, ground and repeated texture; a three-block
        # trunk contributes rounding error, which is the documented reason
        # autoencoder world models fail to perceive small objects. Weighting by
        # where the warp FAILED spends capacity where motion says something is
        # there. The weight is bounded in [1, 1+lambda] and never reaches zero
        # (CLAUDE.md 4.1 — a mask that can reach zero is a region the model can
        # never recover), and the batch mean is divided out so lambda changes
        # the DISTRIBUTION of reconstruction effort, not its total magnitude
        # (otherwise lambda would silently double as a learning-rate knob).
        _rw = None                                  # GOV-019 WP-24: the residual weighting, if any, for the NLL below
        if (self.recon_residual_lambda > 0.0 and resid_map is not None
                and self.pixel_obs):
            r = resid_map
            # Robust per-frame scale: a pixel at >= 2x its frame's mean
            # residual gets the full weight. Not amax — one specular pixel
            # would flatten every other weight to nothing.
            scale = 2.0 * r.mean(dim=(2, 3, 4), keepdim=True) + 1e-6
            rn = (r / scale).clamp(0.0, 1.0)
            if rn.shape[-1] != self.image_size:
                rn = F.interpolate(
                    rn.view(-1, 1, rn.shape[-2], rn.shape[-1]),
                    size=(self.image_size, self.image_size),
                    mode="bilinear", align_corners=False
                ).view(batch_size, seq_len - 1, 1, self.image_size, self.image_size)
            wmap = rn.new_ones(batch_size, seq_len, 1,
                               self.image_size, self.image_size)
            # The residual of pair t is evidence about content in o_{t+1}, so
            # it weights FRAME t+1. Frame 0 has no pair and keeps weight 1.
            wmap[:, 1:] = 1.0 + self.recon_residual_lambda * rn
            # BROADCAST, DO NOT EXPAND-THEN-RESHAPE (2026-09-24).
            # `expand` is a free view, but `.reshape()` on an expanded tensor
            # FORCES A COPY -- and this weight is IDENTICAL across channels, so
            # the old line copied the same values 3x. With its two temporaries
            # that is ~300 MB transient at batch 16 (measured 50.3 MB x 3), on
            # the exact line the run died at:
            #   rssm.py:2095 recon_per_elem = recon_per_elem * (wflat/...)
            #   torch.OutOfMemoryError: Tried to allocate 96.00 MiB
            # MATHEMATICALLY identical, NOT bit-identical -- measured, after
            # this comment first claimed otherwise. `expand` replicates the
            # same values, so wflat.mean() and wmap.mean() are the same
            # quantity, but the old form reduces 3x MORE ELEMENTS and float32
            # rounds differently: max abs difference in the per-sequence loss
            # is 1.19e-07, i.e. fp32 epsilon. That is ~six orders of magnitude
            # below the bf16 change landing alongside it, and it is recorded
            # here rather than rounded up to "identical".
            # The reduction below takes the mean over every non-batch dim, so
            # the extra channel axis here needs no reshape back.
            _w = wmap.reshape(batch_size, seq_len, 1, -1)
            _rw = _w / wmap.mean()                  # kept for WP-24: the NLL gets the same residual weighting
            recon_per_elem = recon_per_elem.view(
                batch_size, seq_len, self.image_channels, -1
            ) * _rw
        per_seq_recon = recon_per_elem.mean(dim=tuple(range(1, recon_per_elem.dim())))
        if w is not None:
            recon_loss = (w * per_seq_recon).sum() / (w.sum() + 1e-8)
        else:
            recon_loss = per_seq_recon.mean()
        recon_train, _prec_metrics = recon_loss, {}
        _bal = None
        if getattr(self, "recon_balance", False):
            # FIX-1, PER-WINDOW BALANCE (world_model.recon_balance, default off): each window's reconstruction error is divided by
            # that window's own pixel variance (+ 10 % of the batch mean, so a near-blank window cannot explode), the weights
            # renormalised to mean 1. A visually busy game no longer outweighs a quiet one; no game label is used.
            _counting = torch.is_grad_enabled()          # count training calls only, not held-out readings (ASS-035 5a item 4)
            with torch.no_grad():
                _v = recon_target.float().reshape(batch_size, -1).var(dim=1)
                _bal = 1.0 / (_v + 0.1 * _v.mean() + 1e-8)
                _bal = _bal / _bal.mean()
                if _counting:
                    _st = getattr(self, "recon_balance_stats", None) or {"calls": 0, "w_min": 1e9, "w_max": 0.0}
                    _st["calls"] += 1
                    _st["w_min"] = min(_st["w_min"], float(_bal.min()))
                    _st["w_max"] = max(_st["w_max"], float(_bal.max()))
                    self.recon_balance_stats = _st
            _ps = per_seq_recon * _bal.to(per_seq_recon.dtype)
            recon_train = ((w * _ps).sum() / (w.sum() + 1e-8)) if w is not None else _ps.mean()
        if self.precision_head is not None:
            # GOV-019 WP-24: beta-NLL with a learned, bounded log-variance per pixel; the squared-error gradient is scaled by
            # sg[sigma^2]^beta so a high-variance pixel is neither ignored nor allowed to dominate (Seitzer et al. 2022)
            pc = self.precision_cfg
            v = pc["vmin"] + (pc["vmax"] - pc["vmin"]) * torch.sigmoid(
                self.precision_head(_dec_in).view(batch_size, seq_len, -1).float())
            err2 = (pred_obs.float() - recon_target.float()) ** 2
            nll = (err2 / (2.0 * v.exp()) + 0.5 * v) * v.exp().detach() ** pc["beta"]
            if _rw is not None:
                nll = nll.view(batch_size, seq_len, self.image_channels, -1) * _rw
            per_seq_nll = nll.mean(dim=tuple(range(1, nll.dim())))
            if _bal is not None:
                per_seq_nll = per_seq_nll * _bal.to(per_seq_nll.dtype)
            recon_train = ((w * per_seq_nll).sum() / (w.sum() + 1e-8)) if w is not None else per_seq_nll.mean()
            _prec_metrics = {"precision_nll": recon_train.detach(), "precision_logvar": v.detach().mean()}

        # 2. KL divergence loss: how surprised was the model?
        # ---- fp32 ISLAND (2026-09-24) -------------------------------------
        # The KL is where reduced mantissa bites: free_nats clamps at a FLOOR
        # of ~0.1, and a measurement pinned at exactly 0.1100 for every config
        # and seed is how the horizon defect hid last time. Differences that
        # small must not be an artefact of the dtype. `enabled=False` is a
        # no-op when autocast was never on (CPU), so this costs nothing there.
        with torch.autocast("cuda", enabled=False):
            if self.rate is not None:
                kl_loss = self.rate.kl(
                    infos["prior_logits"].reshape(-1, self.rssm.stoch_dim).float(),
                    infos["posterior_logits"].reshape(-1, self.rssm.stoch_dim).float(),
                    self.rssm.categorical, self.rssm.stochastic_size, self.rssm.stochastic_classes)
            else:
                kl_loss = self.rssm.compute_kl_loss(
                    infos["prior_logits"].reshape(-1, self.rssm.stoch_dim).float(),
                    infos["posterior_logits"].reshape(
                        -1, self.rssm.stoch_dim).float(),
                )
            if ex is not None and ex.name == "adaptive_capacity":
                pri = infos["prior_logits"].float().reshape(-1,self.rssm.stochastic_size,self.rssm.stochastic_classes)
                post = infos["posterior_logits"].float().reshape_as(pri)
                q,p=F.softmax(post,-1),F.softmax(pri,-1)
                raw=(q*(F.log_softmax(post,-1)-F.log_softmax(pri,-1))).sum((-1,-2)).mean()
                # Control only posterior compression; retain ordinary prior learning.
                dyn=(q.detach()*(torch.log(q.detach()+1e-8)-torch.log(p+1e-8))).sum(-1).clamp(min=.1).mean()
                rep=(q*(torch.log(q+1e-8)-torch.log(p.detach()+1e-8))).sum(-1).clamp(min=.1).mean()
                kl_loss=dyn+.1*ex.kl_coefficient.detach().clone()*rep
                self._experimental_raw_kl=raw.detach()
        if COLLECT_STATS and self.training:
            # Detached references only (no copy, no sync); train_step consumes
            # and clears them. Not part of `losses`, whose every value is
            # .item()'d by train_step.
            self._stats_logits = (
                infos["prior_logits"].detach(),
                infos["posterior_logits"].detach())

        # 2b. WP-20: the predictive-coding core's top-down prediction of the observation embedding. Absent for
        # the RSSM, so its loss dict and total are exactly the old ones.
        pc_loss = None
        if getattr(self.rssm, "is_predictive_coding", False):
            with torch.autocast("cuda", enabled=False):
                pc_loss = self.rssm.generative_loss(
                    states["h"].float(), states["z"].float(), infos["embed"])

        # 3. Reward prediction loss — TWOHOT distributional, CLASS-BALANCED.
        # The goal reward fires on ~1% of steps. A scalar MSE head collapses to
        # the majority mean (~0) and goes BLIND to the goal; the twohot head
        # predicts a categorical over a symlog grid and is trained by
        # cross-entropy to the two-hot target, keeping gradients sharp at the
        # rare nonzero reward. We still upweight nonzero-reward steps (weight =
        # #zero/#nonzero, capped) and pool the weighted mean GLOBALLY so a goal
        # step counts against the whole batch (per-sequence normalization would
        # dilute the ~1%-rare goal steps back toward zero).
        pred_reward_logits = self.reward_predictor(latents_flat).view(
            batch_size, seq_len, -1)
        reward_symlog_target = symlog(rewards)                       # (B, L)
        twohot_target = twohot_encode(reward_symlog_target, self.reward_bins)
        reward_logp = F.log_softmax(pred_reward_logits, dim=-1)      # (B, L, K)
        reward_per_elem = -(twohot_target * reward_logp).sum(dim=-1)  # (B, L) CE
        nonzero = rewards.abs() > 1e-3                               # (B, L)
        n_nz = nonzero.sum().float().clamp(min=1.0)
        n_z = (float(reward_symlog_target.numel()) - n_nz).clamp(min=1.0)
        nz_weight = (n_z / n_nz).clamp(max=100.0)
        rw_elem = torch.where(nonzero,
                              nz_weight * torch.ones_like(reward_per_elem),
                              torch.ones_like(reward_per_elem))      # (B, L)
        if w is not None:
            rw_elem = rw_elem * w.reshape(batch_size, 1)
        if step_valid is not None:
            rw_elem = rw_elem * step_valid
        # fp32 ISLAND: the twohot reward target interpolates between bin edges
        # (symlog buckets, top of this file), and the class-balancing weight
        # can reach 100x. A weighted sum over both in bf16 is exactly the kind
        # of reduction that loses the small-reward tail this agent lives on.
        with torch.autocast("cuda", enabled=False):
            reward_loss = ((rw_elem.float() * reward_per_elem.float()).sum()
                           / rw_elem.float().sum().clamp(min=1e-8))

        # 4. Continue prediction loss (binary cross-entropy with class balancing)
        # ContinuePredictor returns logits; we use BCE-with-logits for stability.
        # Termination events are rare (~1% of steps), so pos_weight amplifies them.
        pred_continue_logits = self.continue_predictor(latents_flat).view(batch_size, seq_len, 1)
        continue_targets = continues.unsqueeze(-1).float()
        n_total = continue_targets.numel()
        n_done = (continue_targets < 0.5).sum().float().clamp(min=1.0)
        n_cont = n_total - n_done
        done_weight = (n_cont / n_done).clamp(max=50.0)
        pos_weight = torch.ones_like(continue_targets)
        pos_weight[continue_targets < 0.5] = done_weight
        continue_ce = F.binary_cross_entropy_with_logits(
            pred_continue_logits, continue_targets,
            weight=pos_weight, reduction="none",
        )
        if step_valid is not None:
            m = step_valid.unsqueeze(-1)
            continue_loss = (continue_ce * m).sum() / m.sum().clamp(min=1e-8)
        else:
            continue_loss = continue_ce.mean()
        if _rf_term:
            continue_loss, reward_loss = self._rf0_terminal_step(
                states, actions, _rf_cont_last, _rf_rew_last, continue_ce, step_valid, rw_elem, reward_per_elem,
                continue_loss, reward_loss)

        # 5. Inverse dynamics loss: from consecutive latents, predict the action.
        #    This forces the RSSM transition to encode action-distinguishable
        #    states — the architectural complement to FiLM conditioning.
        if self.inverse_head is not None and seq_len >= 2:
            _src = infos["embed"] if self.inverse_input == "embed" else latents
            latent_t = _src[:, :-1].reshape(-1, _src.shape[-1])
            latent_t1 = _src[:, 1:].reshape(-1, _src.shape[-1])
            pred_action = self.inverse_head(latent_t, latent_t1)
            # The action that caused transition (t -> t+1) is the one fed to
            # observe_step at step t+1. observe_sequence right-shifts actions
            # internally when action_shift=True, so the action consumed at
            # step t+1 is a_t = actions[:, t] under causal alignment, and
            # a_{t+1} = actions[:, t+1] under the original convention. Using
            # the unshifted slice with action_shift=True would train the head
            # to predict the agent's NEXT action — a pure policy leak.
            true_actions = (
                actions[:, :-1] if self.action_shift else actions[:, 1:]
            )                                                     # (B, L-1, A)
            true_actions_flat = true_actions.reshape(-1, self.action_dim)
            if xf is not None:
                # MEM-1b: the pair (t, t+1) across an episode start carries no action (the reset did it); masked
                _pv1 = _pairs_within_episode(xf, 1).reshape(-1)
                if self.inverse_head.discrete:
                    _inv = F.cross_entropy(pred_action, true_actions_flat.argmax(dim=-1), reduction="none")
                else:
                    _inv = F.mse_loss(pred_action, true_actions_flat, reduction="none")
                inverse_loss = _masked_rows_mean(_inv.reshape(_inv.shape[0], -1), _pv1)
            elif self.inverse_head.discrete:
                inverse_loss = F.cross_entropy(
                    pred_action, true_actions_flat.argmax(dim=-1))
            else:
                inverse_loss = F.mse_loss(pred_action, true_actions_flat)
        else:
            inverse_loss = torch.tensor(0.0, device=latents.device)

        # ---- R1: what the SLOTS collectively explain ---------------------
        # The slots are trained by the SAME photometric warp the flow head
        # is: their combined field must carry frame t into frame t+1. No
        # segmentation label exists anywhere in this objective — a slot earns
        # its region by explaining the motion in it, which is the only kind
        # of objectness this project permits.
        slot_loss = observations.new_zeros(())
        od_loss, od_metrics, _od_slots, _od_attn = None, {}, [], None     # GOV-026 OC-1
        if (self.slots_enabled and self.slot_module is not None
                and seq_len >= 2 and infos.get("feature_map") is not None):
            fm = infos["feature_map"]
            g = self.encoder.grid
            fm = fm.view(batch_size, seq_len, -1, g, g)
            ps = self.flow_photo_size
            imgs_s = self.as_images(observations).view(
                batch_size, seq_len, self.image_channels,
                self.image_size, self.image_size)
            def _seed_state(t):
                """GOV-026 OC-2: the slots' starting state at row t; with seed 'mover', slot 0 starts at the mover peak."""
                st0 = self.slot_module.initial(fm[:, t])
                if self.slot_seed != "mover" or t + 1 >= seq_len:
                    return st0
                _a = actions[:, t] if self.action_shift else actions[:, t + 1]
                with torch.no_grad():
                    _, pm = self.flow_residual(observations[:, t], observations[:, t + 1], latents[:, t].detach(), _a,
                                               return_map=True)
                pk = pm.flatten(1).max(1)
                has = pk.values > 0
                self.slot_seed_stats["asked"] += int(has.numel())
                self.slot_seed_stats["seeded"] += int(has.sum())
                if not bool(has.any()):
                    return st0
                g = pm.shape[-1]
                iy, ix = (pk.indices // g).to(fm.dtype), (pk.indices % g).to(fm.dtype)
                xy = torch.stack([(ix + 0.5) / g * 2.0 - 1.0, (iy + 0.5) / g * 2.0 - 1.0], dim=-1).unsqueeze(1)
                sth = self.slot_module.initial(fm[:, t], hints=xy)
                m = has.view(-1, 1, 1).to(st0["slots"].dtype)
                return {"slots": m * sth["slots"] + (1.0 - m) * st0["slots"],
                        "identity": m * sth["identity"] + (1.0 - m) * st0["identity"]}

            st = _seed_state(0)
            n_s = 0
            for t in range(seq_len - 1):
                if xf is not None and t > 0:
                    # GOV-029 PR-5: a row that starts an episode starts its slots afresh, as frame 0 does (no carry from a dead life)
                    _m0 = xf[:, t].view(-1, 1, 1).to(st["slots"].dtype)
                    if bool((_m0 > 0).any()):
                        _s0 = _seed_state(t)
                        st = {"slots": _m0 * _s0["slots"] + (1.0 - _m0) * st["slots"],
                              "identity": _m0 * _s0["identity"] + (1.0 - _m0) * st["identity"]}
                out_t = self.slot_module.step(fm[:, t], st)
                st = {"slots": out_t["slots"], "identity": out_t["identity"]}
                if self.object_dynamics is not None:
                    _od_slots.append(out_t["slots"])
                    _od_attn = out_t["attn"]
                src = imgs_s[:, t]
                tgt = imgs_s[:, t + 1]
                if ps != self.image_size:
                    src = F.interpolate(src, size=(ps, ps), mode="area")
                    tgt = F.interpolate(tgt, size=(ps, ps), mode="area")
                fl = out_t["pred_flow"]
                if fl.shape[-1] != ps:
                    fl = F.interpolate(fl, size=(ps, ps), mode="bilinear",
                                       align_corners=True)
                we, ie = photometric(src, tgt, fl)
                # GOV-029 PR-5: the pair t -> t+1 that straddles an episode start has no motion to explain, only a cut; masked
                _pm = None if xf is None else (1.0 - xf[:, t + 1]).view(-1, 1, 1, 1).to(we.dtype)
                if _pm is not None and float(_pm.sum()) <= 0:
                    continue
                if self.flow_automask:
                    keep = (we <= ie + 1e-6).to(we.dtype)
                    if _pm is not None:
                        keep = keep * _pm
                    slot_loss = slot_loss + (we * keep).sum() / keep.sum().clamp(min=1.0)
                elif _pm is None:
                    slot_loss = slot_loss + we.mean()
                else:
                    slot_loss = slot_loss + (we * _pm).sum() / _pm.expand_as(we).sum().clamp(min=1.0)
                n_s += 1
            if n_s:
                slot_loss = slot_loss / n_s
            if self.object_dynamics is not None and len(_od_slots) >= 2:
                from .object_dynamics import slot_usage
                _S = torch.stack(_od_slots, dim=1)                       # slots of frames 0 .. T-2
                _n = _S.shape[1]
                # the action that drives t -> t+1: actions[:, t] under causal alignment (see the inverse head below)
                _A = actions if self.action_shift else torch.cat([actions[:, 1:], torch.zeros_like(actions[:, :1])], dim=1)

                def _photo_next(t, fl):
                    if t + 2 >= seq_len:
                        return None
                    _fm = None
                    if xf is not None:              # GOV-029 PR-5: the predicted slots t+1 and the warp t+1 -> t+2 in one episode
                        _fm = ((1.0 - xf[:, t + 1]) * (1.0 - xf[:, t + 2])).view(-1, 1, 1, 1)
                        if float(_fm.sum()) <= 0:
                            return None
                    a_, b_ = imgs_s[:, t + 1], imgs_s[:, t + 2]
                    if ps != self.image_size:
                        a_ = F.interpolate(a_, size=(ps, ps), mode="area")
                        b_ = F.interpolate(b_, size=(ps, ps), mode="area")
                    if fl.shape[-1] != ps:
                        fl = F.interpolate(fl, size=(ps, ps), mode="bilinear", align_corners=True)
                    we_, ie_ = photometric(a_, b_, fl)
                    if _fm is not None:
                        _fm = _fm.to(we_.dtype)
                    if self.flow_automask:
                        kp = (we_ <= ie_ + 1e-6).to(we_.dtype)
                        if _fm is not None:
                            kp = kp * _fm
                        return (we_ * kp).sum() / kp.sum().clamp(min=1.0)
                    if _fm is not None:
                        return (we_ * _fm).sum() / _fm.expand_as(we_).sum().clamp(min=1.0)
                    return we_.mean()

                od_loss, od_metrics = self.object_dynamics.loss(
                    _S, states["h"][:, :_n], _A[:, :_n], lambda sl, det: self.slot_module.decode(sl, det)[0], _photo_next,
                    pair_mask=(None if xf is None else 1.0 - xf[:, 1:_n + 1]))
                if _od_attn is not None:
                    od_metrics.update(slot_usage(_od_attn))

        # ---- P1: horizons beyond one step --------------------------------
        # STARTS ARE STRIDED BY k, not taken at every t. Every-t would cost
        # k times a full observe pass per horizon; striding costs about one,
        # and the starts still tile the sequence so no region goes unseen.
        horizon_loss = observations.new_zeros(())
        n_h = 0
        for k in self.latent_horizons:
            if seq_len <= k:
                continue
            starts = list(range(0, seq_len - k, k))
            if not starts:
                continue
            idx = (ex.horizon_starts(k,seq_len,latents.device) if ex is not None and ex.name=="randomized_starts"
                   else torch.tensor(starts, device=latents.device))
            if idx.numel()==0:continue
            state = {"h": states["h"][:, idx].reshape(-1, states["h"].shape[-1]),
                     "z": states["z"][:, idx].reshape(-1, states["z"].shape[-1])}
            # Roll the PRIOR forward with the actions actually taken. Under
            # causal alignment the action that carries state_t to state_{t+1}
            # is actions[:, t], which is the same pairing imagine_step and
            # the flow head use.
            for j in range(k):
                a_j = actions[:, idx + j].reshape(-1, actions.shape[-1])
                if ex is not None and ex.name=='elapsed_time':ex.elapsed=elapsed[:,idx+j].reshape(-1)
                state = self.rssm.imagine_step(state, a_j)
            if ex is not None:ex.elapsed=None
            # The posterior at t+k is what actually happened. Detached: this
            # term trains the TRANSITION to reach the right place, not the
            # encoder to make the place easier to reach — without the detach
            # the cheapest solution is a posterior that collapses toward
            # whatever the prior already predicts.
            tgt = infos["posterior_logits"][:, idx + k].reshape(
                -1, self.rssm.stoch_dim).detach()
            pri = self.rssm.prior_net(state["h"])
            if ex is not None and ex.name=='dependent_prior':
                pri=self.rssm.prior_net.conditional_logits(state['h'],states['z'][:,idx+k].reshape(-1,self.rssm.stoch_dim))
            # RAW divergence, not compute_kl_loss — see prior_divergence for
            # the measurement that forced the distinction.
            # MEM-1b: a rollout from t that would have to cross an episode start before t+k has no true end; masked.
            _hm = None if xf is None else _pairs_within_episode(xf, k)[:, idx].reshape(-1)
            horizon_loss = horizon_loss + self.rssm.prior_divergence(pri, tgt, mask=_hm)
            n_h += 1
        if n_h:
            horizon_loss = horizon_loss / n_h

        # ---- WP-22: the latent-prediction target (GOV-019 section 4). None unless world_model.latent_target is on.
        lt_loss = None
        if self.latent_target is not None:
            lt_loss = self.latent_target.loss(self.rssm, states, infos, observations, actions)
        # ---- WP-29: anchored forward-backward consistency (GOV-019 section 6). None unless world_model.anchored_cycle is on.
        ac_loss = None
        if self.anchored_cycle is not None:
            ac_loss = self.anchored_cycle.loss(self.rssm, states, infos, actions)
        # ---- WP-28: confidence scores, outputs only (GOV-019 section 6). Every input is detached; it moves only its own parameters. LAST of the
        # extra terms, and it draws its bootstrap masks from its own generator, so the global RNG stream the rest of the loss sees is untouched.
        cf_loss = None
        if self.confidence is not None:
            cf_loss = self.confidence.loss(states, infos)
        # FIX-3 (world_model.slow_teacher, default off): pull the prior toward a slow moving average of this model
        st_loss = None
        if getattr(self, "slow_teacher", None) is not None and torch.is_grad_enabled():     # training only (ASS-035 5a item 4)
            st_loss = self.slow_teacher.loss(self, infos, observations, actions, proprio, elapsed, xf)

        # POSTERIOR COLLAPSE (2026-10-17, measured on main). With the MEAN
        # over 49,152 pixel values the reconstruction term was ~0.035 with a
        # gradient to match, the KL sat at its free-nats floor (0.110, zero
        # gradient) and the inverse head dominated the total — nothing paid z
        # for carrying information, and the posterior carried 0.00-0.01 nats
        # per frame. DreamerV3 SUMS the image log-likelihood over pixels. At
        # step 500 on the same data, summing gave 9.74 nats in z and halved
        # the reconstruction error (0.0356 -> 0.0197). Applied to the WEIGHT
        # only: losses["reconstruction"] keeps the per-element mean, because
        # stage thresholds, PER priorities and telemetry read that number.
        recon_scale = (float(getattr(self, "_recon_elems", self.obs_dim))
                       if self.recon_reduction == "sum" else 1.0)
        if self.latent_target is not None:
            recon_scale = recon_scale * self.latent_target.pixel_scale      # WP-22 `lead`: the pixel loss at pixel_weight
        kl_scale = 0.3 if self.rate is None else 1.0      # WP-35: the rate module's terms already carry their price per nat
        reward_scale = 1.0
        continue_scale = 5.0
        inverse_scale = self.inverse_dynamics_scale if self.inverse_head is not None else 0.0

        flow_scale = self.flow_weight if self.flow_enabled else 0.0
        flow_smooth_scale = self.flow_smooth_weight if self.flow_enabled else 0.0

        total_loss = (
            recon_scale * recon_train
            + kl_scale * kl_loss
            + reward_scale * reward_loss
            + continue_scale * continue_loss
            + inverse_scale * inverse_loss
            + flow_scale * flow_loss
            + flow_smooth_scale * flow_smooth_loss
            + (self.latent_horizon_weight if n_h else 0.0) * horizon_loss
            + (self.slot_weight if self.slots_enabled else 0.0) * slot_loss
            + (self.pc_weight * pc_loss if pc_loss is not None else 0.0)
            + (lt_loss if lt_loss is not None else 0.0)
            + (ac_loss if ac_loss is not None else 0.0)
            + (cf_loss if cf_loss is not None else 0.0)
            + (od_loss if od_loss is not None else 0.0)
            + (st_loss if st_loss is not None else 0.0)
        )
        if ex is not None and ex.name == "hindsight_teacher":
            total_loss = total_loss + ex.teacher_loss(states,infos)
        if ex is not None and ex.name == "gradient_balance":
            self._experimental_objectives = [recon_scale*recon_loss, kl_scale*kl_loss,
                reward_scale*reward_loss+continue_scale*continue_loss+inverse_scale*inverse_loss
                +(self.latent_horizon_weight if n_h else 0.)*horizon_loss
                +flow_scale*flow_loss+flow_smooth_scale*flow_smooth_loss
                +(self.slot_weight if self.slots_enabled else 0.)*slot_loss]

        losses = {
            "total": total_loss,
            "reconstruction": recon_loss,
            **_prec_metrics,
            "kl": kl_loss,
            "reward": reward_loss,
            "continue": continue_loss,
            "inverse": inverse_loss,
            "flow": flow_loss,
            "flow_smooth": flow_smooth_loss,
            # Fraction of pixels the auto-mask RETAINED. 1.0 when masking is
            # off or nothing was dropped; a number trending toward 0 means the
            # loss is starving itself and is the thing to watch.
            "flow_mask": observations.new_tensor(mask_frac),
            # Divergence between an k-step rollout and what actually
            # happened. The number the dream substrate has always needed and
            # never had: if this does not fall, imagined trajectories are
            # fiction past step one.
            "horizon": horizon_loss,
            # How well the SLOTS' combined field explains the motion. If this
            # does not fall below what a single undifferentiated field
            # achieves, the decomposition is not buying anything.
            "slot": slot_loss,
        }
        if pc_loss is not None:
            losses["pc"] = pc_loss
        if od_loss is not None:                                   # GOV-026 OC-1: the loss and its read-outs
            losses["object_dynamics"] = od_loss
            for _k, _v in od_metrics.items():
                losses[_k] = od_loss.new_tensor(float(_v))
        if lt_loss is not None:
            losses["latent_target"] = lt_loss
        if ac_loss is not None:
            losses["anchored_cycle"] = ac_loss
        if cf_loss is not None:
            losses["confidence"] = cf_loss

        if return_per_sample:
            # Per-sequence reconstruction error is the PER priority signal.
            return losses, per_seq_recon.detach()
        return losses

    def train_step(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        continues: torch.Tensor,
        importance_weights: Optional[torch.Tensor] = None,
        return_per_sample: bool = False,
        proprio: Optional[torch.Tensor] = None,
        elapsed: Optional[torch.Tensor] = None,
    ):
        """One gradient update step. Returns loss values as plain floats for logging.

        If return_per_sample is True, returns (metrics, per_sequence_error) where
        per_sequence_error is a numpy array used to update PER priorities.
        """
        self.train()
        # ---- bf16 AUTOCAST, FORWARD ONLY (2026-09-24) ---------------------
        # Wraps the LOSS COMPUTATION only. backward(), clip_grad_norm_ and
        # optimizer.step() stay outside, so master weights and gradients remain
        # fp32 -- bf16 is used for activations, which is where the memory is.
        # `enabled=` IS LOAD-BEARING: on CPU (every test on the Mac) this must
        # be a hard no-op, or contracts asserting loss values move for reasons
        # that have nothing to do with what they test.
        _use_amp = (self.amp_dtype is not None
                    and torch.is_tensor(observations) and observations.is_cuda)
        with torch.autocast("cuda", dtype=self.amp_dtype or torch.bfloat16,
                            enabled=_use_amp):
            out = self.compute_loss(
                observations,
                actions,
                rewards,
                continues,
                importance_weights=importance_weights,
                return_per_sample=return_per_sample,
                proprio=proprio,
                elapsed=elapsed,
            )
        if return_per_sample:
            losses, per_sample = out
        else:
            losses = out

        if self.repr_aux is not None:
            # WP-19: auxiliary term on AUGMENTED COPIES of a few frames; the
            # main loss above saw the original batch (never augmented).
            with torch.autocast("cuda", dtype=self.amp_dtype or torch.bfloat16,
                                enabled=_use_amp):
                _ra = self.repr_aux.loss(self.encoder, observations)
            losses["repr_aux"] = _ra
            losses["total"] = losses["total"] + _ra

        if self.plasticity_keep is not None:
            # GOV-024 item 5: the l2_init pull (None in other modes). Outside autocast: a sum of squares in fp32.
            _pkl = self.plasticity_keep.loss(self)
            if _pkl is not None:
                losses["l2_init"] = _pkl
                losses["total"] = losses["total"] + _pkl

        if (self._want_fused and not self.optimizer.state
                and next(self.parameters()).is_cuda):
            _lr = self.optimizer.param_groups[0]["lr"]
            self.optimizer = torch.optim.Adam(self.parameters(), lr=_lr, fused=True)
            self._want_fused = False
        self.optimizer.zero_grad()
        _projected=None
        ex=self.rssm.experiment
        if ex is not None and ex.name=="gradient_balance":
            from .experiments import pcgrad
            shared=list(self.encoder.parameters())+[p for n,p in self.rssm.named_parameters() if not n.startswith('experiment.')]
            _projected,_fraction=pcgrad(self._experimental_objectives,shared,ex.last)
            ex.last['gradient_conflict_fraction']=_fraction
            ex.calls+=1
            ex.last['gradient_conflict_mean']=ex.last.get('gradient_conflict_mean',0.)+(_fraction-ex.last.get('gradient_conflict_mean',0.))/ex.calls
        losses["total"].backward()
        if _projected is not None:
            for p,g in zip(shared,_projected):p.grad=g
            self._experimental_objectives=None

        # Stop-gradient alone does not isolate learning: a detached probe's
        # gradient norm must not rescale the learner, nor may a broken probe
        # veto a finite learner update. Adam state remains per parameter.
        _groups = self._optimization_groups()
        _gn = torch.nn.utils.clip_grad_norm_(_groups.pop("learner"), max_norm=100.0)
        for _name, _params in _groups.items():
            _probe_norm = torch.nn.utils.clip_grad_norm_(_params, max_norm=100.0)
            if not bool(torch.isfinite(_probe_norm)):
                for _param in _params:
                    _param.grad = None  # Adam must skip its state and parameters
                _counter = _name + "_nonfinite_steps"
                setattr(self, _counter, getattr(self, _counter, 0) + 1)
                import logging
                logging.getLogger(__name__).warning("world model %s update refused: non-finite gradient", _name)
        # GOV-015 F-02: a non-finite observation gives a non-finite gradient;
        # one optimiser step on it makes every parameter NaN for good. Refuse
        # the step (parameters and optimiser state untouched). A finite
        # gradient takes the unchanged path.
        if bool(torch.isfinite(_gn)):
            self.optimizer.step()
            if getattr(self, "slow_teacher", None) is not None:      # FIX-3: the teacher follows slowly (default off)
                self.slow_teacher.update(self)
            if ex is not None:
                if ex.name=="adaptive_capacity":ex.update_capacity(self._experimental_raw_kl)
                if ex.name=="plasticity":ex.update_plasticity(self.rssm,self.optimizer)
                if ex.name=="elapsed_time":
                    with torch.no_grad():
                        if not torch.isfinite(ex.forecast_duration):ex.forecast_duration.copy_(elapsed.mean())
                        else:ex.forecast_duration.lerp_(elapsed.mean(),.01)
            if getattr(self.rssm, "hebbian", False):
                self.rssm.hebbian_update()       # WP-20: the latent core's local (Hebbian) learning step
            if self.latent_target is not None:
                self.latent_target.update_ema(self.encoder)      # WP-22: the target encoder follows the online one
            if self.rate is not None:
                self.rate.update()                               # WP-35: the bounded controller, in mode `target` only
            if self.plasticity_keep is not None:
                self.plasticity_keep.after_step(self, self.optimizer)   # GOV-024 item 5: shrink_perturb on its cadence
        else:
            self.optimizer.zero_grad()
            if getattr(self.rssm, "hebbian", False):
                self.rssm.discard_collected()
            self.nonfinite_steps = getattr(self, "nonfinite_steps", 0) + 1
            if self.nonfinite_steps in (1, 100) or self.nonfinite_steps % 1000 == 0:
                import logging
                logging.getLogger(__name__).warning("world model step refused: non-finite gradient "
                               "(%d so far); parameters unchanged",
                               self.nonfinite_steps)

        metrics = {k: v.item() for k, v in losses.items()}
        if ex is not None:metrics.update({"experiment_"+k:float(v) for k,v in ex.last.items()})
        if self.repr_aux is not None:
            metrics.update(self.repr_aux.last)
        if self.latent_target is not None:
            metrics.update({k: float(v) for k, v in self.latent_target.last.items()})
        if self.rate is not None:
            metrics.update({k: float(v) for k, v in self.rate.last.items()})
        if self.anchored_cycle is not None:
            metrics.update({k: float(v) for k, v in self.anchored_cycle.last.items()})
        if self.confidence is not None:
            metrics.update({k: float(v) for k, v in self.confidence.last.items()})
        if COLLECT_STATS:
            self.last_step_stats = self._step_stats(metrics, _gn)
        self._stats_logits = None
        if return_per_sample:
            return metrics, per_sample.detach().cpu().numpy()
        return metrics

    def _optimization_groups(self):
        """Independent clipping/finite guards for the learner and detached probes."""
        probes = {}
        if self.confidence is not None:
            probes["confidence"] = list(self.confidence.parameters())
        if self.anchored_cycle is not None:
            probes["reverse"] = list(self.anchored_cycle.parameters())
        ex=self.rssm.experiment
        if ex is not None and ex.name=='hindsight_teacher':
            probes['hindsight_teacher']=list(ex.teacher.parameters())+list(ex.teacher_head.parameters())
        _odm = getattr(self, "object_dynamics", None)
        if _odm is not None and _odm.probe:          # GOV-026 OC-1: its own clip and finite guard; never the learner's
            probes["object_dynamics"] = list(_odm.parameters())
        if self.latent_target is not None and self.latent_target.decoder_detached:
            probes["decoder_probe"] = list(self.decoder.parameters())
        excluded = {id(p) for params in probes.values() for p in params}
        return {"learner": [p for p in self.parameters() if id(p) not in excluded], **probes}

    def _step_stats(self, metrics, grad_norm):
        """Plain-float diagnostics of one gradient step. ONE device sync.
        Never raises: a failure yields the losses with the extras as None."""
        out = {}
        for k, v in metrics.items():
            out[_STAT_LOSS_NAMES.get(k, "loss_" + str(k))] = float(v)
        out.update({"kl_raw": None, "grad_norm": None,
                    "prior_entropy": None, "posterior_entropy": None})
        try:
            with torch.no_grad():
                vals = [grad_norm.detach().float().reshape(())]
                lg = self._stats_logits
                if lg is not None:
                    pri = lg[0].reshape(-1, self.rssm.stoch_dim).float()
                    post = lg[1].reshape(-1, self.rssm.stoch_dim).float()
                    S = self.rssm.stochastic_size
                    C = self.rssm.stochastic_classes
                    lp_pri = F.log_softmax(pri.view(-1, S, C), dim=-1)
                    lp_post = F.log_softmax(post.view(-1, S, C), dim=-1)
                    # Mean entropy PER categorical variable, nats; the
                    # ceiling is log(C). A posterior falling toward 0 is
                    # collapse; a prior stuck at log(C) has learned nothing.
                    ent_pri = -(lp_pri.exp() * lp_pri).sum(-1).mean()
                    ent_post = -(lp_post.exp() * lp_post).sum(-1).mean()
                    # Unclamped KL(post || prior): the loss_kl head is
                    # floored by free nats and cannot fall below 0.11.
                    kl_raw = self.rssm.prior_divergence(pri, post)
                    vals += [kl_raw.float(), ent_pri, ent_post]
                flat = torch.stack(vals).tolist()          # the one sync
            out["grad_norm"] = float(flat[0])
            if len(flat) == 4:
                out["kl_raw"] = float(flat[1])
                out["prior_entropy"] = float(flat[2])
                out["posterior_entropy"] = float(flat[3])
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(
                "world-model step stats failed: %s", e)
        return out

    def get_prediction_error(
        self,
        state: Dict[str, torch.Tensor],
        action: torch.Tensor,
        next_observation: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute prediction error for a single transition.
        This feeds into the curiosity engine — high prediction error = high novelty.

        Returns scalar prediction error per batch element.
        """
        with torch.no_grad():
            # Imagine what would happen
            imagined_state = self.rssm.imagine_step(state, action)
            imagined_latent = self.rssm.get_latent(imagined_state)

            # Predict what we'd observe
            pred_obs = self.decoder(imagined_latent)

            # Compare prediction to reality
            if self.pixel_obs:
                error = F.mse_loss(pred_obs, next_observation, reduction="none")
            else:
                error = F.mse_loss(pred_obs, symlog(next_observation), reduction="none")
            return error.mean(dim=-1)  # (batch,)
