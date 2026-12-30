"""
Policy — Goal-Conditioned Actor-Critic
========================================
The action selection layer. Uses Stable-Baselines3 (SB3) as the backbone
for policy optimization (PPO by default), but wraps it with:

  1. Curiosity reward integration: Blends intrinsic (curiosity) and extrinsic
     (environment) rewards to drive exploration
  2. World model integration: Can use imagined trajectories from the RSSM
     to train the policy without real environment interaction
  3. Goal conditioning: The policy receives a goal description alongside
     observations, enabling it to pursue different objectives

The policy operates in the standard RL loop:
  observation → policy → action → environment → reward → update policy

But with the developmental AI additions:
  - Reward = (intrinsic_weight * curiosity_reward) + (extrinsic_weight * env_reward)
  - Policy also trains on imagined trajectories from the world model
  - Goals are set by the curiosity engine, not by an external task specification

Reference: Stable-Baselines3 uses PyTorch and supports PPO, SAC, A2C, etc.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional, Tuple, Any
import gymnasium as gym
import logging

# The world model already solved "one reward stream spanning four orders of
# magnitude" for its own reward head (symlog + twohot, rssm.py). The PPO
# critic never got the treatment; see `value_space` in PPOAgent.
from developmental_ai.world_model.rssm import symlog, symexp

logger = logging.getLogger(__name__)

# ---- PPO UPDATE TELEMETRY (2026-10-07, measurement only) -------------------
# When True, StandaloneActorCritic.train_step fills `last_update_stats` with
# final-epoch means of the PPO diagnostics. Everything it computes is
# detached, under no_grad, and draws NO random numbers, so parameters and RNG
# state after an update are byte-identical with it on or off
# (tests/infra/_ml_stats_smoke.py flips this flag to prove exactly that). The
# per-minibatch values stay on-device and are pulled back with ONE .tolist()
# after the loop: one extra device sync per update, not per minibatch.
COLLECT_STATS = True


def explained_variance(pred, target) -> float:
    """1 - Var(target - pred) / Var(target), the SB3/CleanRL definition.

    1.0 = perfect value fit, 0.0 = no better than predicting the mean,
    negative = worse than the mean. NaN when the target has zero variance
    (undefined, not "perfect")."""
    pred = np.asarray(pred, dtype=np.float64).ravel()
    target = np.asarray(target, dtype=np.float64).ravel()
    var_t = float(np.var(target))
    if not np.isfinite(var_t) or var_t <= 0.0:
        return float("nan")
    return float(1.0 - np.var(target - pred) / var_t)

# SB3 is optional — we provide a standalone actor-critic as fallback
try:
    from stable_baselines3 import PPO, SAC, A2C
    from stable_baselines3.common.callbacks import BaseCallback
    SB3_AVAILABLE = True
except ImportError:
    SB3_AVAILABLE = False
    logger.warning("Stable-Baselines3 not installed. Using standalone actor-critic.")


# ---------------------------------------------------------------------------
# Reward Mixer — blends curiosity and environment rewards
# ---------------------------------------------------------------------------

class RewardMixer:
    """
    Blends intrinsic curiosity reward with extrinsic environment reward.

    The mix ratio changes over time:
    - Early training: mostly curiosity reward (explore widely)
    - Later training: more environment reward (exploit learned knowledge)

    This implements a simple version of H-GRAIL's bandit-based mechanism
    for balancing exploration vs. exploitation.

    The mixed reward is what the policy actually optimizes. By starting
    with high intrinsic weight, the agent explores even in environments
    with sparse or no extrinsic rewards.
    """

    def __init__(
        self,
        intrinsic_weight: float = 0.7,
        extrinsic_weight: float = 0.3,
        decay_rate: float = 0.0001,
        min_intrinsic: float = 0.1,
        gated: bool = False,
        reentry_bump: float = 0.2,
        adaptive_gating: bool = False,
        adaptive_rate: float = 5e-5,
        solve_ema_beta: float = 0.05,
        solve_threshold: float = 0.1,
        return_ratio_cap: float = 0.0,
        ret_ema_alpha: float = 1e-4,
        min_intrinsic_scale: float = 0.1,
        hold_without_extrinsic: bool = False,
    ):
        self.intrinsic_weight = intrinsic_weight
        # WP-8 (GOV-011): multiplier owned by the competence controller via the
        # coefficient registry; 1.0 = old behaviour exactly. Not in state_dict.
        self.intrinsic_gain = 1.0
        # RW-7 (GOV-012): multiplier written by the relation registry (ST-20,
        # learnability frontier -> objective); 1.0 = old behaviour exactly.
        self.frontier_gain = 1.0
        self.extrinsic_weight = extrinsic_weight
        self.initial_intrinsic_weight = intrinsic_weight
        self.decay_rate = decay_rate
        self.min_intrinsic = min_intrinsic
        self.reentry_bump = reentry_bump
        self.step_count = 0
        # ---- Signal-driven (adaptive) gating ----
        # When on, the curiosity->task anneal is driven by HOW RELIABLY the agent
        # is earning EXTRINSIC reward (a per-episode solve-rate EMA), not just the
        # wall-clock/milestone clock. On a findable-reward task the solve rate
        # climbs -> intrinsic weight (and its floor) fall toward ~0, so the system
        # behaves like plain PPO instead of paying a curiosity tax. On a sparse /
        # reward-free task the solve rate stays ~0 -> curiosity is retained. This
        # is a NATURAL, reward-driven anneal, not a hand-fixed ratio. Off by
        # default so every prior run is byte-for-byte unchanged.
        self.adaptive_gating = bool(adaptive_gating)
        self.adaptive_rate = float(adaptive_rate)
        self.solve_ema_beta = float(solve_ema_beta)
        self.solve_threshold = float(solve_threshold)
        self._solve_ema = 0.0
        # When ``gated`` is True the anneal is HELD until a developmental
        # milestone calls ``start_anneal()`` — this re-anchors the
        # curiosity->task drift to a *learned* EXPLORE->EXPLOIT transition
        # instead of wall-clock t=0. When False the mixer anneals from the
        # start (original open-loop behavior), so existing callers/tests are
        # unaffected.
        self.gated = gated
        self.annealing = not gated
        # ---- RETURN NORMALIZATION (2026-07-27) ---------------------------
        # Slow EMAs of each stream's magnitude, used by mix() to keep the
        # two RETURNS within `target_ratio` instead of letting a dense
        # per-step signal bury a sparse per-segment one (measured 1922:1).
        # alpha is deliberately slow: the extrinsic stream is sparse, so a
        # fast EMA would collapse to ~0 between spikes and the guard would
        # oscillate. target_ratio 3.0 keeps curiosity DOMINANT (it is the
        # exploration engine) while leaving the task signal visible.
        self._ret_ema_alpha = float(ret_ema_alpha)
        # target_ratio <= 0 DISABLES normalization entirely (old behaviour).
        self.target_ratio = float(return_ratio_cap)
        self.min_intrinsic_scale = float(min_intrinsic_scale)
        self._int_ema = 0.0
        self._ext_ema = 0.0
        # ---- NO TASK, NO ANNEAL (2026-10-18) -----------------------------
        # The anneal shifts weight from curiosity to the task reward. In a
        # game whose extrinsic reward is 0 BY DESIGN (Doom in the universal
        # brain: no engine reads), that shift moved weight onto a stream that
        # is always 0 — w_int fell ~0.005 per segment (0.695 -> 0.649 in 10
        # segments on main) toward ZERO total reward after ~8 h, with nothing
        # to replace it. With this on, the weights are held until the first
        # extrinsic reward is ever earned; from then on the anneal runs as
        # before. One rule for every game: a game that pays a task reward
        # anneals, one that does not keeps its drive. Off = old behaviour.
        self.hold_without_extrinsic = bool(hold_without_extrinsic)
        self._ext_seen = False

    def state_dict(self) -> Dict[str, Any]:
        """Everything the schedule has learned, for a full-policy resume
        (2026-10-18): before this a relaunch reset the weights to their
        config values while the policy kept training."""
        return {"intrinsic_weight": float(self.intrinsic_weight),
                "extrinsic_weight": float(self.extrinsic_weight),
                "step_count": int(self.step_count),
                "solve_ema": float(self._solve_ema),
                "annealing": bool(self.annealing),
                "int_ema": float(self._int_ema),
                "ext_ema": float(self._ext_ema),
                "ext_seen": bool(self._ext_seen)}

    def load_state_dict(self, st: Dict[str, Any]) -> None:
        self.intrinsic_weight = float(st.get("intrinsic_weight", self.intrinsic_weight))
        self.extrinsic_weight = float(st.get("extrinsic_weight", self.extrinsic_weight))
        self.step_count = int(st.get("step_count", self.step_count))
        self._solve_ema = float(st.get("solve_ema", self._solve_ema))
        self.annealing = bool(st.get("annealing", self.annealing))
        self._int_ema = float(st.get("int_ema", self._int_ema))
        self._ext_ema = float(st.get("ext_ema", self._ext_ema))
        self._ext_seen = bool(st.get("ext_seen", self._ext_seen))

    def mix(self, intrinsic_reward: float, extrinsic_reward: float,
            update_stats: bool = True) -> float:
        """
        Combine intrinsic and extrinsic rewards into a single training signal.

        RETURN-NORMALIZED (2026-07-27 stall assessment). The weights used to
        blend a DENSE per-step intrinsic against a SPARSE per-segment
        extrinsic, so the *weights* said 0.45/0.55 while the *returns* were
        1922:1 curiosity — measured over the stalled run: weighted intrinsic
        return 9179.4 vs weighted extrinsic 4.78. The anneal was cosmetic:
        shifting a weight cannot matter when one stream fires every step and
        the other fires four times in 60 segments. PPO optimised curiosity
        and never saw the task.

        The fix rescales intrinsic so the two RETURNS sit at a bounded ratio
        before the weights apply. Both streams are tracked as slow EMAs of
        their magnitude; intrinsic is divided by (its scale / extrinsic
        scale) whenever that would otherwise exceed `target_ratio`.

        DELIBERATELY ONE-SIDED: it only ever shrinks intrinsic, never
        amplifies it. With no extrinsic yet seen (`_ext_ema` ~ 0) the guard
        is inert and behaviour is the old blend — otherwise a task-free
        warmup would divide by ~0 and detonate the intrinsic drive, which is
        the exploration engine this project depends on.
        """
        # `update_stats=False` (2026-09-01): mix WITHOUT advancing the return
        # EMAs. Scout streams pass False. The EMAs are a per-STEP clock —
        # `ret_ema_alpha` 1e-4 was chosen against one stream's step rate — so
        # letting N bodies each tick it would silently multiply the anneal
        # rate by N and retune the return-ratio damper by changing the fleet
        # size. The primary stream remains the single clock; scouts read the
        # damping it has learned without voting on it.
        i_abs, e_abs = abs(float(intrinsic_reward)), abs(float(extrinsic_reward))
        if update_stats:
            a = self._ret_ema_alpha
            self._int_ema = (1 - a) * self._int_ema + a * i_abs
            self._ext_ema = (1 - a) * self._ext_ema + a * e_abs
            if e_abs > 1e-8:
                self._ext_seen = True
        scaled = float(intrinsic_reward)
        if (self.target_ratio > 0.0
                and self._ext_ema > 1e-8 and self._int_ema > 1e-8):
            ratio = self._int_ema / self._ext_ema
            if ratio > self.target_ratio:
                # FLOOR IS LOAD-BEARING. With a genuinely sparse task signal
                # (4 spikes in 60k steps) the raw correction is ~1/1000 and
                # would ZERO the intrinsic drive — killing the exploration
                # engine this project depends on, in the name of making the
                # task visible. Bound the correction so curiosity is damped,
                # never deleted.
                scaled *= max(self.min_intrinsic_scale,
                              self.target_ratio / ratio)
        mixed = (self.intrinsic_weight * self.intrinsic_gain
                 * self.frontier_gain * scaled +
                 self.extrinsic_weight * extrinsic_reward)
        if update_stats:
            self.step_count += 1
        return mixed

    def decay(self, steps: int = 1) -> None:
        """
        Gradually shift from curiosity-driven to reward-driven behavior.

        Decays by ``decay_rate`` per timestep. Pass ``steps`` (e.g. the
        episode length) so the natural high-curiosity -> high-task drift
        advances by elapsed timesteps rather than episode count. This keeps
        the anneal schedule consistent regardless of how long episodes get —
        otherwise, once episodes lengthen, far fewer per-episode decay calls
        occur and the shift toward task stalls mid-way.

        When the mixer is ``gated`` (closed-loop developmental control), this
        is a no-op until ``start_anneal()`` fires at the EXPLORE->EXPLOIT
        milestone — so intrinsic weight is held high throughout exploration.
        """
        if self.hold_without_extrinsic and not self._ext_seen:
            return          # no task reward has ever been earned: keep the drive
        if self.adaptive_gating:
            # Signal-driven anneal (active from the start, independent of the
            # milestone gate): the more reliably extrinsic reward is being earned,
            # the faster intrinsic weight falls AND the lower its floor drops
            # (toward 0 -> plain PPO). At solve-rate 0 it reduces to the slow base
            # anneal with the usual min_intrinsic floor (curiosity retained).
            s = max(0.0, min(1.0, self._solve_ema))
            floor = self.min_intrinsic * (1.0 - s)
            rate = self.decay_rate + self.adaptive_rate * s
            self.intrinsic_weight = max(floor, self.intrinsic_weight - rate * steps)
            self.extrinsic_weight = 1.0 - self.intrinsic_weight
            return
        if not self.annealing:
            return
        self.intrinsic_weight = max(
            self.min_intrinsic,
            self.intrinsic_weight - self.decay_rate * steps
        )
        self.extrinsic_weight = 1.0 - self.intrinsic_weight

    def observe_episode(self, extrinsic_return: float) -> None:
        """Update the per-episode solve-rate EMA that drives adaptive gating.
        Call once per episode with the episode's EXTRINSIC return. No-op effect
        unless ``adaptive_gating`` is on (the EMA is only read there)."""
        solved = 1.0 if extrinsic_return > self.solve_threshold else 0.0
        self._solve_ema += self.solve_ema_beta * (solved - self._solve_ema)

    def start_anneal(self) -> None:
        """Begin the curiosity->task anneal. Called once the developmental
        stage controller detects EXPLORE->EXPLOIT, re-anchoring the drift to a
        learned milestone rather than wall-clock t=0."""
        self.annealing = True

    def restore_exploration(self) -> None:
        """Re-ignite curiosity on an EXPLOIT->EXPLORE re-entry with a PARTIAL
        bump: nudge intrinsic weight UP by ``reentry_bump`` (capped at its
        initial high value) and pause the anneal until the next plateau.

        A full reset to the initial high value made a single transient WM-error
        blip erase the entire curiosity->task schedule built up over the run.
        A bounded bump still re-engages exploration in proportion to how far
        the anneal had progressed, but the drift resumes from near where it
        left off rather than from scratch."""
        self.intrinsic_weight = min(
            self.initial_intrinsic_weight,
            self.intrinsic_weight + self.reentry_bump,
        )
        self.extrinsic_weight = 1.0 - self.intrinsic_weight
        self.annealing = False

    @property
    def weights(self) -> Dict[str, float]:
        return {
            "intrinsic": self.intrinsic_weight,
            "extrinsic": self.extrinsic_weight,
        }


# ---------------------------------------------------------------------------
# Standalone Actor-Critic (no SB3 dependency)
# ---------------------------------------------------------------------------

class ActorNetwork(nn.Module):
    """
    Actor network: maps observations to action probabilities (discrete)
    or action parameters (continuous).

    For discrete action spaces, outputs a probability distribution over actions.
    For continuous action spaces, outputs mean and log_std of a Gaussian.
    """

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 256, continuous: bool = False):
        super().__init__()
        self.continuous = continuous

        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
        )

        if continuous:
            self.mean_head = nn.Linear(hidden_dim, action_dim)
            self.log_std = nn.Parameter(torch.zeros(action_dim))
        else:
            self.action_head = nn.Linear(hidden_dim, action_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        features = self.shared(obs)
        if self.continuous:
            return self.mean_head(features)
        else:
            return F.softmax(self.action_head(features), dim=-1)

    def get_action(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample an action (or take the mode when deterministic=True) and
        return it with its log probability. deterministic=True gives the
        greedy/argmax action for honest evaluation (July 2026 audit H4 —
        eval previously SAMPLED while claiming to be deterministic)."""
        features = self.shared(obs)

        if self.continuous:
            mean = self.mean_head(features)
            std = self.log_std.exp()
            dist = torch.distributions.Normal(mean, std)
            action = mean if deterministic else dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)
            return action, log_prob
        else:
            logits = self.action_head(features)
            dist = torch.distributions.Categorical(logits=logits)
            action = logits.argmax(dim=-1) if deterministic else dist.sample()
            log_prob = dist.log_prob(action)
            return action, log_prob


class CriticNetwork(nn.Module):
    """
    Critic network: estimates the value of being in a given state.

    The critic's estimate is used to:
    1. Compute advantage estimates (how much better/worse than expected)
    2. Guide the actor toward higher-value states
    3. Reduce variance in policy gradient estimates
    """

    def __init__(self, obs_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


class KnowledgeConditioner(nn.Module):
    """
    Learned gate that conditions the policy on the (detached) knowledge graph
    vector — the load-bearing half of "Path A" (feature-conditioning).

    Before this, the symbolic knowledge vector was blended into an RSSM latent
    that only ever fed a fact-extractor (a closed self-feeding loop), under
    torch.no_grad(), so it could never change the agent's actions and the gate
    received no training signal. Here the knowledge vector enters the policy as
    an INPUT FEATURE, and this gate — whose parameters live in the policy
    optimizer — learns *how much* of it to admit from the policy/value loss.

    The gate is initialized near-closed (bias = -3 -> sigmoid ~= 0.047) so the
    policy starts behaviorally identical to the obs-only baseline and only
    *opens* the gate if the symbolic knowledge measurably reduces the loss.
    That keeps the symbolic-on vs symbolic-off ablation honest: if knowledge
    does not help, the gate stays shut and the two conditions converge.

    The knowledge vector itself is passed in detached (a feature, not a
    backprop path into the GNN), so the GNN keeps learning on graph structure
    while the policy learns to *exploit* the resulting features.
    """

    GATE_MODES = ("learned", "open")

    def __init__(self, obs_dim: int, knowledge_dim: int, gate_mode: str = "learned"):
        super().__init__()
        assert gate_mode in self.GATE_MODES, f"unknown gate_mode {gate_mode!r}"
        self.knowledge_dim = knowledge_dim
        self.gate_mode = gate_mode
        self.gate_net = nn.Sequential(
            nn.Linear(obs_dim + knowledge_dim, knowledge_dim),
            nn.Sigmoid(),  # per-dim gate in [0,1]
        )
        with torch.no_grad():
            self.gate_net[0].bias.fill_(-3.0)  # start ~closed

    def forward(
        self, obs: torch.Tensor, knowledge: torch.Tensor
    ) -> torch.Tensor:
        # "open" force-concat: the gate is fixed fully open so the knowledge
        # vector reaches the policy unattenuated. This DECOUPLES two questions
        # the learned gate conflates — "is the knowledge useful" vs "did the
        # policy choose to admit it". For the cross-task transfer test we WANT
        # the source policy to wire the knowledge in unconditionally, so that
        # lesioning its content at transfer time genuinely bites.
        if self.gate_mode == "open":
            return knowledge
        gate = self.gate_net(torch.cat([obs, knowledge], dim=-1))
        return gate * knowledge


class HybridEncoder(nn.Module):
    """policy.arch='hybrid' (owner 2026-11-27: "do a, give the policy its own encoder beside or instead of the latent";
    ASS-037 section 3.6). Features = [ CNNFeatureEncoder(frame) trained by the PPO loss, exactly as arch 'conv',
    | LayerNorm(world-model latent [h, z]) ], the latent DETACHED here so no gradient can reach the world model from any
    call site. The LayerNorm is policy-owned and learnable, on the latent part only, so the latent's scale cannot swamp
    the conv features. ASS-037 3.2-3.5: every policy that read FIXED features failed ViZDoom basic (SB3 with a frozen
    random CNN included); only a policy that trains its own encoder learned. h stays beside it as the memory across
    frames a one-frame CNN lacks.

    use_latent=False is the ablation: conv features only, through the same code path; the conv is built first and the
    LayerNorm draws no random numbers, so under one seed its conv weights equal arch 'conv''s.
    latent_dropout > 0 drops latent entries only in forwards that build a graph (the PPO update), never when acting."""

    def __init__(self, image_size: int, conv_dim: int, latent_dim: int,
                 use_latent: bool = True, latent_dropout: float = 0.0):
        super().__init__()
        from developmental_ai.curiosity.icm import CNNFeatureEncoder
        self.conv = CNNFeatureEncoder(in_channels=3, image_size=int(image_size),
                                      feature_dim=int(conv_dim))
        self.conv_dim = int(conv_dim)
        self.latent_dim = int(latent_dim)
        self.use_latent = bool(use_latent)
        self.latent_dropout = float(latent_dropout or 0.0)
        self.norm = nn.LayerNorm(self.latent_dim) if self.use_latent else None
        self.out_dim = self.conv_dim + (self.latent_dim if self.use_latent else 0)

    def forward(self, obs: torch.Tensor, latent: Optional[torch.Tensor] = None) -> torch.Tensor:
        f = self.conv(obs)
        if not self.use_latent:
            return f
        if latent is None:
            raise RuntimeError(
                "arch='hybrid' needs the world model's latent beside the frame: h is recurrent and "
                "cannot be recomputed from one observation. Pass feats= when acting and store it "
                "with every transition.")
        lat = torch.as_tensor(latent).detach().to(device=f.device, dtype=f.dtype).reshape(f.shape[0], -1)
        if int(lat.shape[1]) != self.latent_dim:
            raise ValueError(f"hybrid latent width {int(lat.shape[1])} != {self.latent_dim}")
        lat = self.norm(lat)
        if self.latent_dropout > 0.0 and torch.is_grad_enabled():
            lat = F.dropout(lat, p=self.latent_dropout, training=True)
        return torch.cat([f, lat], dim=-1)


class StandaloneActorCritic:
    """
    A simple PPO-style actor-critic that works without SB3.

    This is a minimal but functional implementation for prototyping.
    For production use, prefer the SB3-based CuriosityPolicy below.

    Implements:
      - Clipped surrogate objective (PPO)
      - Generalized Advantage Estimation (GAE)
      - Entropy bonus for exploration

    arch="conv" (2026-07-26): a shared conv trunk in front of the SAME MLP
    stack. Measured motivation: with flat pixel input, 30.1 of a stored
    skill's 30.2M params were THREE separate copies of a (·, 49250) matrix
    reading raw pixels (actor.shared.0, critic.net.0, conditioner.gate_net.0)
    — 116 MB per minted skill, ~99% of it near-duplicate across the whole
    bank. The conv trunk encodes pixels ONCE into `enc_dim` features shared
    by actor, critic and conditioner: ~1.7M params (~7 MB) per skill, a
    spatial prior instead of a flat one, and the conditioner shrinks from
    4.8M to ~44k params. The encoder is the ICM's CNNFeatureEncoder — the
    proven in-repo conv that accepts the SAME flat CHW [0,1] vectors the
    pipeline passes everywhere (it reshapes internally), so nothing upstream
    changes shape. Default "flat" keeps every existing env, test and stored
    skill byte-identical.

    arch="wm" (2026-08-01): ONE VENTRAL STREAM, MANY READERS. Perception is
    not the policy's own module at all — it is the WORLD MODEL's CNNEncoder,
    shared by reference and read DETACHED.

    Measured motivation: with arch="flat" the agent carried TWO independent
    visual systems. The world model's encoder is trained on every frame from
    all four streams by reconstruction + KL; the policy's own 50 MB pixel
    layer is trained only by PPO gradients, a far weaker signal. Inspecting a
    stored skill, 86% of that layer's weights were still inside their
    initialization bound and the 98 knowledge columns sat at 1.009x init —
    i.e. the policy was acting on a near-random projection of the screen
    while a well-trained representation of the same pixels already existed
    one module away.

    Under "wm" the policy consumes the world model's features and its own
    first layer becomes the READOUT (Linear(enc_dim + kdim + proprio, hidden))
    — the small, trainable, per-consumer part. The dream actor already reads
    the world model's latents; this makes the waking policy do the same.

    GRADIENT ISOLATION IS LOAD-BEARING: the shared encoder is excluded from
    the policy optimizer AND its output is detached, so PPO can never reach
    into the world model. Perception is shaped by prediction (what the world
    is actually like), never by reward (what the agent currently wants) —
    which is both the safe choice and the biologically honest one.
    """

    # Bound on the symlog-space value before symexp decodes it. See _value_of.
    _VALUE_SYMLOG_CLAMP = 20.0

    ARCHS = ("flat", "conv", "wm", "rssm", "hybrid")
    MEMORIES = ("none", "lstm")      # GOV-036: policy.memory
    MEMORY_HIDDEN = 128              # LSTM width (GOV-036 section 3)
    MEMORY_CHUNK = 32                # longest stretch trained through time in one piece (GOV-036 3.1)

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        continuous: bool = False,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        knowledge_dim: int = 0,
        knowledge_gate_mode: str = "learned",
        device: Optional[torch.device] = None,
        arch: str = "flat",
        enc_dim: int = 256,
        proprio_dim: int = 0,
        minibatch_size: int = 0,
        target_kl: float = 0.0,
        logit_range: float = 0.0,
        min_rows_per_update: int = 0,
        max_env_steps_per_update: int = 0,
        max_rows_per_update: int = 0,
        rollout_uint8: bool = False,
        logit_bound_valid_only: bool = False,
        # WP-30 (RES-012 INS-07, ASS-027 M-07): measure split-half preference agreement once per update; measurement only.
        split_half: bool = False,
        # WP-33 (ADR-011 clause 3): act uniformly over the valid actions. Only in a diagnostic arm; core/diagnostic.py guards it.
        diagnostic_random: bool = False,
        # IMP-07, IMP-08 (RES-015): a fixed, state-blind action mix instead of uniform: {slot: weight}, others 1.0, 0.0 removes a slot. Needs diagnostic_random.
        diagnostic_action_weights: Optional[Dict[Any, float]] = None,
        # IMP-03: PPO trains on real rows with advantages shuffled within each stream, its policy acting as usual: what does an update do with no signal?
        diagnostic_shuffle_advantages: bool = False,
        # IMP-49 finding (2026-11-21): a within-stream shuffle keeps each stream's MEAN advantage, so a stream that chose the paid
        # action more keeps more pay and the null still learns; "all" shuffles across every row of the rollout (default "stream")
        diagnostic_shuffle_scope: str = "stream",
        # IMP-09: for this many updates act uniformly and discard the rollout, so the world model trains first and the policy starts untouched.
        diagnostic_warmup_updates: int = 0,
        kl_check: str = "minibatch",
        kl_check_every: int = 32,
        # RES-019 (owner 2026-12-06: "Do all of T-1 to T-6"), all default off = byte-identical:
        # T-3: 'tanh' bounds the logits by (R/2) tanh(2c/R) on the centred logits, the same bound as 'rescale' but with a
        #      gradient everywhere ('rescale' has none past the cap with two valid actions: RES-019 F-1)
        logit_bound_mode: str = "rescale",
        # GOV-037 5.6 A2, continuous actions only. 'tanh': the body receives tanh(u) of the drawn u, so it is always inside
        #      [-1, 1]; u itself is stored and is what PPO's ratio is about (the squash cancels in it). 'gauss' (default) is
        #      the unbounded draw, unchanged: its mean can drift past the joint's limit and stay there (A1b, 2026-12-18)
        continuous_draw: str = "gauss",
        # T-6: 'valid' takes the advantage mean and SD over rows with at least 2 valid actions only (one-action rows carry
        #      no policy gradient but set the scale for those that do)
        adv_norm_scope: str = "all",
        # F-4 / F-5: measurement only (no RNG, no parameter change): the whole-rollout KL before the first step, and the
        #      encoder's gradient split into its value and policy parts plus how often the actor clip binds
        ppo_telemetry: bool = False,
        # RES-015 IMP-49 (owner 2026-11-21; TA-GRPO, arXiv 2611.18397, adapted): where the ACTOR's advantage comes from.
        # {"source": "gae"} (default) = the critic, today; "segment_group" = no critic in the actor's update (see
        # _ta_segment_advantages). The critic is trained either way (the appraisal's V channel reads it).
        advantage: Optional[Dict[str, Any]] = None,
        # ASS-037 3.6: arch 'hybrid' options {latent: true, latent_dropout: 0.0, conv_dim: 256}; read only by arch 'hybrid'
        hybrid: Optional[Dict[str, Any]] = None,
        # GOV-036 (L1): 'lstm' adds a working memory of the policy's own, an LSTM(128) over the full input row, stepped once
        # per decision per stream and trained by PPO through time; its output is appended to the actor's and critic's
        # input. 'none' (default) builds nothing and changes nothing.
        memory: str = "none",
    ):
        assert arch in self.ARCHS, f"unknown policy arch {arch!r}"
        assert kl_check in ("minibatch", "rollout"), f"unknown kl_check {kl_check!r}"
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.entropy_coef = entropy_coef
        # EXPLORATION BOOST after a feature-only resume (2026-10-17): the
        # entropy coefficient starts at `factor` x and decays linearly back to
        # 1 x over `updates` PPO updates (see start_entropy_boost). 1.0 / 0 =
        # off, so every existing caller is byte-identical.
        self._ent_boost_factor = 1.0
        self._ent_boost_total = 0
        self._ent_boost_left = 0
        # KICKSTARTING (Schmitt et al. 2018; 2026-10-17): a frozen copy of the
        # OLD policy as teacher; the PPO loss adds w x KL(teacher || student)
        # with w decaying linearly to 0 over `updates` PPO updates, after
        # which the teacher is dropped. Off (None) by default.
        self._teacher = None
        self._ks_w0 = 0.0
        # GOV-032 FL-3a: consolidation, fast into slow. Weight of the imitation term toward the fast learner's trusted choice on the
        # rows that carry one (rollout_advice >= 0); 0 = off, and the loss is exactly the one without it.
        self.distill_weight = 0.0
        self.last_distill = {"rows": 0.0, "ce": 0.0, "agree": 0.0}
        self.distill_stats = {"updates": 0, "rows": 0, "ce_sum": 0.0, "agree_sum": 0.0}
        self._ks_total = 0
        self._ks_left = 0
        self.value_coef = value_coef
        # ---- MINIBATCHING (2026-08-02) -----------------------------------
        # `policy.batch_size` shipped in every config from the start and had
        # NO reader: train_step did `n_epochs` FULL-batch passes and nothing
        # else, so a 1024-step rollout bought ~10 gradient steps where standard
        # PPO takes ~10 x 16 = 160. Learning was ~16x slower than the config
        # claimed, which is most of why the policy looked frozen between
        # segments. 0 keeps the old full-batch behaviour exactly.
        self.minibatch_size = int(minibatch_size or 0)
        # See should_update(). 0/0 = the historical env-step-only trigger.
        self.min_rows_per_update = int(min_rows_per_update or 0)
        self.max_env_steps_per_update = int(max_env_steps_per_update or 0)
        self.max_rows_per_update = int(max_rows_per_update or 0)
        self.last_update_forced = False
        # See store_transition. Pixel envs only — a vector env's normalized
        # obs can be negative and unbounded, where x255-and-round is nonsense.
        self._rollout_uint8 = bool(rollout_uint8)
        # ---- KL EARLY STOPPING (2026-08-05) ------------------------------
        # THE MISSING TRUST REGION. PPO's clip bounds the SURROGATE
        # OBJECTIVE, not how far the policy actually moves — so running
        # n_epochs passes over one batch lets the policy walk arbitrarily far
        # from the one that collected the data. Every reference PPO (SB3,
        # CleanRL, Spinning Up) stops epochs early once approximate KL
        # exceeds ~0.01-0.02. This codebase had no such check at all.
        #
        # MEASURED consequence, on every single restart: entropy 90% -> 0.00
        # within one or two segments and max_prob EXACTLY 1.000 (a one-hot
        # softmax), independent of entropy_coef (tried 0.01 and 0.03) and
        # independent of minibatching (tried on and off). Neither of those
        # knobs could ever have fixed it, because neither bounds policy
        # movement — which is why two rounds of tuning them failed.
        # 0.0 = off = byte-identical for every config that does not set it.
        self.target_kl = float(target_kl or 0.0)
        # ---- SATURATION IS A ONE-WAY DOOR (2026-08-05) -------------------
        # MEASURED directly on the softmax:
        #   max_prob 0.174 -> |d(entropy)/d(logits)| = 2.88e-01
        #   max_prob 0.920 -> 4.41e-01   (the bonus pushes back hardest here)
        #   max_prob 1.000 -> 9.54e-07   (five orders of magnitude gone)
        # An entropy bonus can PREVENT collapse but can never REVERSE it, and
        # every entropy_coef tuned this session (0.01, then 0.03) was applied
        # to a policy already at max_prob = 1.000 — where the knob has no
        # leverage at all. That is why each attempt failed.
        #
        # Prevention needs a HARD bound. `_bound_logits` rescales the action
        # logits so their spread never exceeds this, preserving their ORDER
        # (learning is unaffected) while capping the best/worst probability
        # ratio at e^logit_range. The policy may become confident; it cannot
        # become certain, so gradient and sampling always remain.
        # 0.0 = off = byte-identical for every config that omits it.
        self.logit_range = float(logit_range or 0.0)
        # ---- THE BOUND COUNTS ONLY ACTIONS THAT EXIST (2026-10-18) -------
        # The spread was measured over ALL head columns before masking: a
        # Doom stream's head is 72 wide (48 primitive slots + 24 option
        # slots) and 56 of them are masked on every Doom row, yet their
        # logits — untrained, and pulled up by the 48-way distillation —
        # counted toward the 5.0 budget and could squeeze the 16 live ones.
        # With this on, mean/spread are taken over the row's VALID actions
        # (mask applied first); identical when nothing is masked. The
        # unmasked acting path is bounded the same way, so acting and
        # training agree (it used to skip the bound while train_step applied
        # it). Off = old behaviour exactly.
        self.logit_bound_valid_only = bool(logit_bound_valid_only)
        self.split_half = bool(split_half)
        self.diagnostic_random = bool(diagnostic_random)
        self.diagnostic_action_weights = {int(k): float(v) for k, v in (diagnostic_action_weights or {}).items()}
        self.diagnostic_shuffle_advantages = bool(diagnostic_shuffle_advantages)
        self.diagnostic_shuffle_scope = str(diagnostic_shuffle_scope)
        assert self.diagnostic_shuffle_scope in ("stream", "all"), f"unknown diagnostic.shuffle_scope {diagnostic_shuffle_scope!r}"
        self._diag_shuffle_rng = np.random.default_rng(20261102)     # its own stream, so nothing else's draws move
        self.diagnostic_warmup_left = int(diagnostic_warmup_updates)
        _ta = dict(advantage or {})
        self.ta_source = str(_ta.get("source", "gae"))
        assert self.ta_source in ("gae", "segment_group"), f"unknown policy.advantage.source {self.ta_source!r}"
        self.ta_segment = max(1, int(_ta.get("segment", 8)))          # decisions per segment
        self.ta_horizon = max(self.ta_segment, int(_ta.get("horizon", 32)))   # decisions of own pay a segment is judged on
        self.ta_min_group = max(2, int(_ta.get("min_group", 4)))      # fewer comparable segments = no advantage, never a fake one
        self.ta_bins = max(1, int(_ta.get("bins", 16)))               # life-age groups; older segments share the last one
        self.ta_history = max(0, int(_ta.get("history", 64)))         # earlier rollouts' returns kept per group
        self._ta_hist: Dict[int, Any] = {}
        self._ta_age: Dict[int, int] = {}                             # decisions since this stream's life began
        self.last_ta: Dict[str, float] = {}
        self.ta_stats = ({"updates": 0, "rows": 0, "rows_valid": 0, "segments": 0, "segments_scored": 0,
                          "segments_flat": 0, "group_n_sum": 0.0, "shuffled": 0, "fallback": 0, "skipped": 0}
                         if self.ta_source == "segment_group" else None)
        self.last_split_half: Dict[str, float] = {}
        # ---- WHERE THE TRUST REGION IS MEASURED (2026-10-18) -------------
        # "minibatch" (old): k3 KL of the 32 rows just stepped on, tested
        # after every minibatch; the FIRST noisy 32-row estimate above
        # target_kl froze the actor, so a segment moved ~0.02 nats and the
        # live Doom policy stayed ~97 % uniform. "rollout": the k3 KL of the
        # current policy against the act-time policy over the WHOLE rollout,
        # every `kl_check_every` minibatch steps and at each epoch end —
        # the quantity the trust region is about, not a 32-row sample of it.
        # The minibatch KL stays as a diagnostic (max reported).
        self.kl_check = str(kl_check)
        self.kl_check_every = max(1, int(kl_check_every))
        assert logit_bound_mode in ("rescale", "tanh"), f"unknown logit_bound_mode {logit_bound_mode!r}"
        assert adv_norm_scope in ("all", "valid"), f"unknown adv_norm_scope {adv_norm_scope!r}"
        self.logit_bound_mode = str(logit_bound_mode)
        assert continuous_draw in ("gauss", "tanh"), f"unknown continuous_draw {continuous_draw!r}"
        self.continuous_draw = str(continuous_draw)
        self.squashed = bool(continuous) and self.continuous_draw == "tanh"
        self.adv_norm_scope = str(adv_norm_scope)
        self.ppo_telemetry = bool(ppo_telemetry)
        # fixed policy probe for the I(S;A) / drift readout (measurement
        # only; captured at the first update of the process, never saved)
        self._probe = None
        self.last_approx_kl = 0.0
        self.last_epochs_run = 0
        # PPO diagnostics of the most recent update (see COLLECT_STATS).
        # None until the first update; L logs null for it.
        self.last_update_stats: Optional[Dict[str, Any]] = None
        # WP-9 (GOV-011): optional return-range normaliser. None / 1.0 = the
        # value loss is exactly the old one. Set by policy/adaptive_optim.py.
        self.return_normalizer = None
        self.return_scale = 1.0
        # PPO update-rate forensics (2026-08-23). Under options a stored ROW
        # spans tau env steps, so the row count — not the env-step count —
        # is what the collapse guard divides by. Kept on the object so the
        # loop's segment print can distinguish a starved update from a
        # healthy one; see train_step's guard block.
        # largest observed |carried - recomputed| feature delta while the A2
        # self-check is on; ~0 means no encoder update fell between the two
        self.last_feat_drift = 0.0
        self.last_epochs_requested = 0
        self.last_epochs_capped = False
        self.last_rows = 0
        self.last_rows_option = 0
        self.last_rows_primitive = 0
        self.last_tau_mean = 1.0
        self.last_env_steps = 0
        self.continuous = continuous
        # Device (July 2026 audit H-GPU fix): StandaloneActorCritic is a plain
        # class, not an nn.Module, so it was never `.to(device)`'d and built all
        # input tensors on CPU — crashing on CUDA when its submodules or the WM
        # latents live on the GPU. We now move the submodules to `device` and
        # create every input tensor on it. Defaults to CUDA if available.
        self.device = device if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")

        # ---- Perception trunk (arch="conv") ----
        # `feat_dim` is what the MLP stack sees: raw obs for flat, encoder
        # features for conv. The encoder is SHARED by actor/critic/conditioner
        # and trained end-to-end by the PPO loss (single optimizer below).
        self.arch = arch
        self.enc_dim = int(enc_dim)
        self.encoder = None
        # arch="wm": perception is the WORLD MODEL's encoder, attached after
        # construction via attach_shared_encoder(). It is deliberately NOT a
        # submodule (no self.encoder assignment) so it never enters
        # self.parameters(), the policy optimizer, or state_dict() by
        # accident — the sharing is by reference, and the gradient isolation
        # has to survive someone later writing `params = self.parameters()`.
        self._shared_encoder = None
        if arch == "rssm":
            # ---- THE POLICY SEES THE WORLD MODEL'S STATE (2026-09-01) ----
            # arch='wm' feeds the actor DETACHED ENCODER FEATURES OF THE
            # CURRENT FRAME. The 2048-d deterministic RSSM state h — the
            # entire reason for having an RSSM — never reached it, so the
            # policy was memoryless on a task whose defining difficulty is
            # sustaining one action through ~60 ticks of no visible feedback.
            # A frame mid-swing and a frame at rest look nearly identical
            # (the crack overlay is a few pixels at 128px); h does not.
            #
            # `enc_dim` here is the LATENT width the caller must pass:
            # deterministic_size + stochastic_size * stochastic_classes.
            # There is no encoder to attach — the loop already computes this
            # latent every step for the RSSM and hands it over via
            # select_action(feats=...).
            feat_dim = self.enc_dim
        elif arch == "wm":
            side = int(round((obs_dim / 3) ** 0.5))
            if 3 * side * side != int(obs_dim):
                raise ValueError(
                    f"arch='wm' needs flat CHW pixel obs (3*s*s); "
                    f"obs_dim={obs_dim} is not. Use arch='flat'.")
            # enc_dim MUST equal the world model's encoder output width
            # (world_model.encoder_hidden). The caller is responsible for
            # passing it; attach_shared_encoder re-checks and raises rather
            # than letting a silent shape mismatch reach the first forward.
            feat_dim = self.enc_dim
        elif arch == "conv":
            # pixel obs are flat CHW: obs_dim must be 3 * s * s
            side = int(round((obs_dim / 3) ** 0.5))
            if 3 * side * side != int(obs_dim):
                raise ValueError(
                    f"arch='conv' needs flat CHW pixel obs (3*s*s); "
                    f"obs_dim={obs_dim} is not. Use arch='flat'.")
            from developmental_ai.curiosity.icm import CNNFeatureEncoder
            self.encoder = CNNFeatureEncoder(
                in_channels=3, image_size=side,
                feature_dim=self.enc_dim).to(self.device)
            feat_dim = self.enc_dim
        elif arch == "hybrid":
            # ASS-037 3.6: the policy's OWN conv (trained by PPO, as 'conv') BESIDE the world model's latent (stored like
            # 'rssm'). `enc_dim` is the LATENT width, as for rssm (select_action's feats check reads it); the conv width
            # is hybrid.conv_dim.
            side = int(round((obs_dim / 3) ** 0.5))
            if 3 * side * side != int(obs_dim):
                raise ValueError(
                    f"arch='hybrid' needs flat CHW pixel obs (3*s*s); "
                    f"obs_dim={obs_dim} is not.")
            _hy = dict(hybrid or {})
            self.encoder = HybridEncoder(
                side, int(_hy.get("conv_dim", 256) or 256), self.enc_dim,
                use_latent=bool(_hy.get("latent", True)),
                latent_dropout=float(_hy.get("latent_dropout", 0.0) or 0.0)).to(self.device)
            feat_dim = self.encoder.out_dim
        else:
            feat_dim = obs_dim
        # perception width (what the knowledge gate reads; a skill's `enc_dim` for arch 'hybrid')
        self.percept_dim = int(feat_dim)
        # ---- PROPRIOCEPTION (2026-07-27, rung 0) --------------------------
        # Self-state (hunger, health, depth, holding-something, in-a-menu,
        # just-hurt, carrying) concatenated UNGATED. Deliberately not routed
        # through the KnowledgeConditioner: that gate initialises near-closed
        # (bias -3, sigmoid ~0.047) so symbolic knowledge has to earn its way
        # in, which is right for a KG feature and wrong for a body. An agent
        # should not have to learn that it is allowed to feel hungry.
        self.proprio_dim = int(proprio_dim)
        feat_dim = feat_dim + self.proprio_dim
        self.feat_dim = feat_dim

        # ---- Symbolic feature-conditioning (Path A) ----
        # When knowledge_dim > 0 the policy consumes [feats, gated_knowledge];
        # the gate is trained by the policy loss so symbolic knowledge can
        # actually shape behavior. When 0, the policy is the original
        # feats-only baseline (so the symbolic-off ablation is a clean A/B).
        # Under conv the gate reads ENCODER FEATURES, not raw pixels — that is
        # where the 4.8M -> ~44k conditioner shrink comes from.
        self.knowledge_dim = knowledge_dim
        self.knowledge_gate_mode = knowledge_gate_mode
        input_dim = feat_dim + knowledge_dim
        # the gate conditions on PERCEPTION, not on the body — keeping its
        # input width independent of proprio means adding a sense never
        # reshapes the knowledge gate.
        self.conditioner = (
            KnowledgeConditioner(feat_dim - self.proprio_dim, knowledge_dim,
                                 gate_mode=knowledge_gate_mode).to(self.device)
            if knowledge_dim > 0
            else None
        )

        # Networks (input is augmented with the gated knowledge feature).
        # Moved to self.device so forward passes match the input-tensor device.
        self.actor = ActorNetwork(input_dim, action_dim, hidden_dim, continuous).to(self.device)
        self.critic = CriticNetwork(input_dim, hidden_dim).to(self.device)
        # ---- WORKING MEMORY (GOV-036 3.1) ----------------------------------
        # Built AFTER the heads so 'none' draws exactly the random numbers it always drew. Under 'lstm' the heads read
        # [row, memory]: the memory columns are appended at the END, so every reader of the row's leading blocks (the
        # knowledge gate, growth's latent columns) is unchanged.
        assert memory in self.MEMORIES, f"unknown policy.memory {memory!r}"
        self.memory = str(memory)
        self.mem_hidden = self.MEMORY_HIDDEN if self.memory == "lstm" else 0
        self.mem_lstm = None
        if self.memory == "lstm":
            self.base_input_dim = int(input_dim)
            self.actor = ActorNetwork(input_dim + self.mem_hidden, action_dim, hidden_dim, continuous).to(self.device)
            self.critic = CriticNetwork(input_dim + self.mem_hidden, hidden_dim).to(self.device)
            self.mem_lstm = nn.LSTM(input_dim, self.mem_hidden).to(self.device)
            self._mem_state: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}   # stream -> (h, c), each (1, 1, H)
            self._mem_t: Dict[Any, int] = {}             # stream -> index of its latest LSTM step (+1 extra per reset)
            self._mem_pend: Dict[Any, Tuple] = {}        # stream -> (h_in, c_in, t) of its latest step, until a row takes it
            self._mem_last_t: Dict[Any, Optional[int]] = {}   # stream -> t of its latest STORED row
            self.rollout_mem_h = []                      # per row: h before its step (H,)
            self.rollout_mem_c = []                      # per row: c before its step (H,)
            self.rollout_mem_cont = []                   # per row: its step directly follows this stream's previous row

        # Single optimizer for actor + critic (+ encoder, + the knowledge
        # gate) so the whole stack is trained end-to-end by the policy loss
        params = list(self.actor.parameters()) + list(self.critic.parameters())
        if self.encoder is not None:
            params += list(self.encoder.parameters())
        if self.conditioner is not None:
            params += list(self.conditioner.parameters())
        if self.mem_lstm is not None:
            params += list(self.mem_lstm.parameters())
        # NOTE (arch="wm"): _shared_encoder is intentionally absent here. The
        # world model's encoder is trained by PREDICTION (reconstruction+KL on
        # every frame of every stream), never by REWARD. Adding it to this
        # optimizer would let PPO reshape the agent's perception to suit its
        # current policy — the failure mode where an agent learns to see what
        # pays rather than what is there.
        self.optimizer = torch.optim.Adam(params, lr=learning_rate)
        # GOV-015 F-19: the configured rate, kept apart from the optimizer's live
        # (scaled, restorable) one, so a schedule always applies to the base.
        self.base_lr = float(learning_rate)
        # Clip groups, built ONCE. The actor and the critic are clipped
        # SEPARATELY (see train_step): with one shared clip, a value-loss
        # spike consumed the whole norm budget and scaled the policy gradient
        # toward zero — in exactly the update that carried the run's only real
        # signal. On this task a felled log is ~51 in one row against a
        # typical ~0.1, so `value_loss` jumps ~4 orders of magnitude on the
        # single most informative rollout the agent will ever collect.
        self._clip_actor = list(self.actor.parameters())
        if self.conditioner is not None:
            self._clip_actor += list(self.conditioner.parameters())
        if self.encoder is not None:
            # the shared trunk serves both heads; clipped with the actor so
            # perception is never starved by a value spike either
            self._clip_actor += list(self.encoder.parameters())
        if self.mem_lstm is not None:
            # the memory serves both heads, clipped with the actor like the encoder
            self._clip_actor += list(self.mem_lstm.parameters())
        self._clip_critic = list(self.critic.parameters())

        # ---- VALUE SPACE (2026-09-01) ------------------------------------
        # "symlog": the critic predicts symlog(return) and every READ decodes
        # with symexp, so the head is scale-free and a 51.0 return is a target
        # of ~3.95 instead of 51. "linear": the pre-2026-09-01 raw-return
        # head, kept so a checkpoint written before this change can be
        # identified rather than silently mis-scaled by a factor of e^|v|.
        self.value_space = "symlog"
        self._value_clamp_hits = 0
        self._value_clamp_n = 0
        # Rollout storage
        self.rollout_obs = []
        self.rollout_actions = []
        self.rollout_rewards = []
        self.rollout_dones = []
        self.rollout_log_probs = []
        self.rollout_values = []
        self.rollout_knowledge = []  # per-step KG feature (empty if knowledge_dim==0)
        self.rollout_proprio = []    # per-step self-state (empty if proprio_dim==0)
        # SMDP extensions (skills-as-options, July 2026): tau = how many env
        # steps decision t spanned (1 for primitives, k for options); mask =
        # the action mask AT SELECTION TIME (slots flip empty->bound at
        # episode boundaries mid-rollout, and a masked softmax changes the
        # normalizer, so ratios must be computed on the selection-time
        # support). Empty/all-ones when options are off -> byte-identical.
        self.rollout_taus = []
        self.rollout_masks = []
        # ---- WHICH BODY PRODUCED THIS ROW (2026-09-01) -------------------
        # All rows used to come from stream 0; the scouts' experience reached
        # the world model and never the policy. Rows now carry their stream
        # so _compute_gae can run its recursion PER TRAJECTORY — interleaving
        # two streams in one reversed pass would splice one body's future
        # onto another body's present, which is a worse error than the
        # missing data it would be fixing.
        self.rollout_stream = []
        # RES-015 IMP-41/42: truncated importance weight min(1, pi(a)/mu(a)) of a row acted under the explore drive; 1.0 otherwise.
        self.rollout_is_w = []
        # GOV-032 FL-3a: the fast learner's trusted choice at this decision (-1 = none); read only when distill_weight > 0
        self.rollout_advice = []
        # RES-015 IMP-49: decisions since this row's life began (its stream's own end-of-life flag); read only by segment_group
        self.rollout_age = []
        # ---- arch='rssm': the FEATURES the decision was made on -----------
        # For flat/conv/wm the update recomputes features from the stored
        # observation. For rssm it cannot — h is recurrent — so the latent
        # that was actually acted on is stored alongside the row. Empty on
        # every other arch, so nothing else changes shape or cost.
        self.rollout_feats = []

    def _prep_knowledge(self, knowledge: Optional[np.ndarray]) -> Optional[torch.Tensor]:
        """Coerce a knowledge feature to a (1, knowledge_dim) tensor, or None
        when conditioning is disabled. Missing knowledge -> zeros (gate sees a
        null feature and the augmented input reduces to ~[obs, 0])."""
        if self.knowledge_dim == 0:
            return None
        if knowledge is None:
            vec = np.zeros(self.knowledge_dim, dtype=np.float32)
        else:
            vec = np.asarray(knowledge, dtype=np.float32).reshape(-1)
        return torch.FloatTensor(vec).unsqueeze(0).to(self.device)

    def attach_shared_encoder(self, encoder: nn.Module) -> None:
        """Point arch='wm' perception at the world model's encoder.

        Called once by the loop after BOTH modules exist (the world model is
        built long before the policy, but the policy must be constructed with
        the right feat_dim, so the wiring is a second step rather than a
        constructor argument).

        Validates the output width against enc_dim with a real forward pass:
        a mismatch here would otherwise surface as a confusing shape error
        inside the actor on the first real observation, thousands of steps
        into a run.
        """
        if self.arch != "wm":
            raise ValueError(
                f"attach_shared_encoder is only meaningful for arch='wm' "
                f"(this policy is arch='{self.arch}')")
        encoder = encoder.to(self.device)
        with torch.no_grad():
            probe = torch.zeros(1, self.obs_dim, device=self.device)
            out_dim = int(encoder(probe).reshape(1, -1).shape[1])
        if out_dim != self.enc_dim:
            raise ValueError(
                f"shared encoder emits {out_dim} features but the policy was "
                f"built for enc_dim={self.enc_dim}. Set policy.enc_dim to "
                f"world_model.encoder_hidden.")
        self._shared_encoder = encoder

    def _encode(self, obs_tensor: torch.Tensor,
                latent: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Perception hop: identity for flat, conv features for conv, and the
        WORLD MODEL's features for wm.

        For flat/conv this runs WITH grad inside train_step (the encoder
        learns from the PPO loss) and under the caller's no_grad during action
        selection.

        For wm the result is DETACHED unconditionally: the shared encoder is
        the world model's, and PPO must not backpropagate into it from any
        call site — including the ones inside train_step that deliberately run
        with grad enabled. Detaching here rather than at each caller means a
        future call site cannot reintroduce the leak by forgetting.

        `latent` is read only by arch='hybrid' (the world model's [h, z] for
        the same rows, detached inside HybridEncoder); every other arch
        ignores it.
        """
        if self.arch == "hybrid":
            return self.encoder(obs_tensor, latent)
        if self.arch == "rssm":
            # THERE IS NOTHING TO COMPUTE HERE, AND THAT IS THE POINT.
            # h is recurrent: it depends on the whole history, not on this
            # observation, so no function of `obs_tensor` can produce it.
            # Every caller must hand the latent over explicitly
            # (select_action(feats=...), or the stored rollout_feats at update
            # time). Raising is the same refusal arch='wm' already makes when
            # no encoder is attached — a silent obs-shaped fallback would
            # look like it worked and quietly train the policy on the wrong
            # input.
            raise RuntimeError(
                "arch='rssm' policy cannot encode an observation: the "
                "deterministic state h is recurrent and is not a function of "
                "one frame. Pass the latent explicitly — select_action(..., "
                "feats=latent) when acting, rollout_feats when training.")
        if self.arch == "wm":
            if self._shared_encoder is None:
                raise RuntimeError(
                    "arch='wm' policy has no shared encoder attached — call "
                    "attach_shared_encoder(world_model.encoder) before acting. "
                    "Refusing to silently fall back to raw pixels, which would "
                    "look like it worked and quietly train on a 49152-wide "
                    "input the network was never built for.")
            with torch.no_grad():
                feats = self._shared_encoder(obs_tensor)
            return feats.reshape(obs_tensor.shape[0], -1).detach()
        if self.encoder is None:
            return obs_tensor
        return self.encoder(obs_tensor)

    def _feats_of(self, obs: torch.Tensor,
                  feats_t: Optional[torch.Tensor]) -> torch.Tensor:
        """Policy features of rollout rows: the stored latent (rssm), the
        policy's conv of the stored frame beside the stored latent (hybrid),
        else the encoded frame. One place, so no update path can read the
        hybrid latent as if it were the whole input."""
        if self.arch == "hybrid":
            return self._encode(obs, latent=feats_t)
        return feats_t if feats_t is not None else self._encode(obs)

    def _value_of(self, aug: torch.Tensor) -> torch.Tensor:
        """V(s) in REWARD SPACE, whatever space the head is trained in.

        THE ONE DECODE SITE. Every consumer of a value — action selection,
        the GAE bootstrap, the option decision record — reads through here,
        so the head's parameterization can never disagree with the arithmetic
        performed on its output. Putting the symexp at each call site instead
        is how you get one path that forgets, and a value function that is
        wrong by a factor of e^|v| on exactly that path.
        """
        v = self.critic(aug)
        if self.value_space != "symlog":
            return v
        # CLAMP BEFORE symexp. The critic head is an unbounded MLP, and
        # symexp is sign(v)*(exp(|v|)-1): a head output of 20 is 4.8e8, 90 is
        # inf. That value flows into _compute_gae as both `values` and the
        # bootstrap, so ONE diverging update turns every advantage into NaN,
        # NaNs the weights, and poisons the checkpoint — on a brain that
        # lives only on the training host. Before symlog a divergence grew linearly and
        # was survivable; this makes it exponential, so the bound comes with
        # it. Sizing: the largest single-row reward here is ~51 (a felled
        # log) and a discounted option-horizon return stays well under 1e3,
        # i.e. symlog ~6.9. 20 is ~3x beyond anything legitimate, so it never
        # binds in normal operation and only ever catches divergence —
        # `value_clamped_frac` says which.
        _c = v.clamp(-self._VALUE_SYMLOG_CLAMP, self._VALUE_SYMLOG_CLAMP)
        if torch.is_grad_enabled() is False:
            self._value_clamp_hits += int((v != _c).sum().item())
            self._value_clamp_n += int(v.numel())
        return symexp(_c)

    def _bound_logits(self, logits: torch.Tensor,
                      mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Cap the SPREAD of the action logits, preserving their order.

        Rescales (not clips) so relative preferences are kept intact and only
        their magnitude is bounded: the best/worst probability ratio can never
        exceed e^logit_range. The policy stays free to become confident; it
        cannot become certain, so some gradient and some sampling always
        remain. Identity when logit_range <= 0 or the spread is already under
        it — so this is a no-op on every config that does not ask for it, and
        on any well-behaved policy.

        MUST be applied identically when ACTING and when TRAINING, or the
        stored log_probs would not match the ones PPO recomputes and every
        importance ratio would be wrong.

        `mask` (bool, broadcastable to logits) is used only when
        logit_bound_valid_only is on: the centre and spread are then taken
        over the valid columns; masked columns are rescaled too but the
        caller masks them out afterwards anyway.
        """
        if self.logit_range <= 0.0:
            return logits
        if self.logit_bound_valid_only and mask is not None:
            m = mask.to(torch.bool).expand_as(logits)
            n = m.sum(dim=-1, keepdim=True).clamp_min(1)
            mean = (logits * m).sum(dim=-1, keepdim=True) / n
            _c = logits - mean
            big = torch.finfo(logits.dtype).max
            hi = _c.masked_fill(~m, -big).max(dim=-1, keepdim=True).values
            lo = _c.masked_fill(~m, big).min(dim=-1, keepdim=True).values
            _scale = torch.clamp(self.logit_range / (hi - lo + 1e-8), max=1.0)
            if getattr(self, "logit_bound_mode", "rescale") == "tanh":      # RES-019 T-3
                return (self.logit_range / 2.0) * torch.tanh(2.0 * _c / self.logit_range)
            return _c * _scale
        _c = logits - logits.mean(dim=-1, keepdim=True)
        _spread = (_c.max(dim=-1, keepdim=True).values
                   - _c.min(dim=-1, keepdim=True).values)
        _scale = torch.clamp(self.logit_range / (_spread + 1e-8), max=1.0)
        if getattr(self, "logit_bound_mode", "rescale") == "tanh":          # RES-019 T-3
            return (self.logit_range / 2.0) * torch.tanh(2.0 * _c / self.logit_range)
        return _c * _scale

    def _fit_proprio_width(self, proprio) -> np.ndarray:
        """One row of self-state, exactly proprio_dim wide.

        A SHORT vector is a MISSING SENSE (a reset or client rebuild handing
        back the env's raw width before loop-computed senses are appended),
        and the convention throughout this project is that a missing sense
        reads NEUTRAL rather than being fatal. Pad with zeros; truncate an
        over-long one rather than guessing which field to drop.
        """
        if proprio is None:
            return np.zeros(self.proprio_dim, dtype=np.float32)
        v = np.asarray(proprio, dtype=np.float32).reshape(-1)
        if v.shape[0] < self.proprio_dim:
            v = np.concatenate([v, np.zeros(
                self.proprio_dim - v.shape[0], dtype=np.float32)])
        elif v.shape[0] > self.proprio_dim:
            v = v[:self.proprio_dim]
        return v

    def _prep_proprio(self, proprio, n: int = 1) -> Optional[torch.Tensor]:
        """Coerce self-state to (n, proprio_dim); missing -> neutral zeros."""
        if self.proprio_dim == 0:
            return None
        if proprio is None:
            v = np.zeros((n, self.proprio_dim), dtype=np.float32)
        else:
            # WIDTH-TOLERANT (fix 2026-08-02). proprio is assembled by
            # several paths — the env's own vector, plus loop-computed senses
            # appended on the primary stream — and a reset or client rebuild
            # can hand back the env's raw width. A hard reshape turned that
            # into "cannot reshape array of size 9 into shape (10)" and KILLED
            # a live multi-day run. A SHORT vector is a MISSING SENSE, and the
            # convention everywhere else in this project is that a missing
            # sense reads NEUTRAL, never fatal. Pad with zeros; truncate an
            # over-long one rather than guessing which field to drop.
            v = np.asarray(proprio, dtype=np.float32).reshape(1, -1)
            w = int(v.shape[1])
            if w < self.proprio_dim:
                v = np.concatenate(
                    [v, np.zeros((1, self.proprio_dim - w), dtype=np.float32)],
                    axis=1)
            elif w > self.proprio_dim:
                v = v[:, :self.proprio_dim]
            if v.shape[0] != n:
                v = np.repeat(v[:1], n, axis=0)
        return torch.from_numpy(v).to(self.device)

    def _augment(
        self, feats_tensor: torch.Tensor,
        knowledge_tensor: Optional[torch.Tensor],
        proprio_tensor: Optional[torch.Tensor] = None,
        mem: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """The heads' input. memory 'none': the row from _augment_base, exactly as before. memory 'lstm': the row with
        the memory columns appended, `mem` (N, H) if given, else ZEROS: every flat-row reader that has no stored state
        (dream distillation, consolidation, prospection, probes) acts with a zero memory input (GOV-036 3.1)."""
        row = self._augment_base(feats_tensor, knowledge_tensor, proprio_tensor)
        if self.mem_lstm is None:
            return row
        if mem is None:
            mem = torch.zeros(row.shape[0], self.mem_hidden, device=row.device, dtype=row.dtype)
        return torch.cat([row, mem.to(device=row.device, dtype=row.dtype)], dim=-1)

    def _augment_base(
        self, feats_tensor: torch.Tensor,
        knowledge_tensor: Optional[torch.Tensor],
        proprio_tensor: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Build the policy input: [features, proprio, gated_knowledge].

        ORDER MATTERS AND IS FIXED: the knowledge gate is constructed to read
        PERCEPTION ONLY (feat_dim - proprio_dim wide), so the gate must see
        `feats_tensor` before proprio is appended. Proprio then rides
        UNGATED — a body is not a hypothesis to be admitted, it is the state
        the policy acts from.
        """
        gated = None
        if self.conditioner is not None and knowledge_tensor is not None:
            gated = self.conditioner(feats_tensor, knowledge_tensor)
        parts = [feats_tensor]
        # FAIL-SAFE, NOT FAIL-CRASH (2026-07-27). A caller that forgets the
        # body channel used to build a vector 8 columns too narrow and raise
        # `mat1 and mat2 shapes cannot be multiplied (8x354 and 362x256)`.
        # Every such caller (prospection, imagination, dream-distill) is
        # inside a try/except, so the crash did not stop the run — it
        # SILENTLY KILLED those subsystems, which is strictly worse than a
        # slightly-wrong input. Missing self-state now pads to NEUTRAL, the
        # same convention the env uses for an unavailable sense.
        if self.proprio_dim > 0:
            if proprio_tensor is None:
                proprio_tensor = torch.zeros(
                    feats_tensor.shape[0], self.proprio_dim,
                    device=feats_tensor.device, dtype=feats_tensor.dtype)
            elif proprio_tensor.shape[0] != feats_tensor.shape[0]:
                proprio_tensor = proprio_tensor[:1].expand(
                    feats_tensor.shape[0], -1)
        if proprio_tensor is not None:
            parts.append(proprio_tensor)
        if gated is not None:
            parts.append(gated)
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

    # ---- WORKING MEMORY (GOV-036 3.1): acting, rows, chunks -----------------
    def _mem_zero(self) -> Tuple[torch.Tensor, torch.Tensor]:
        z = torch.zeros(1, 1, self.mem_hidden, device=self.device)
        return z, z.clone()

    def _mem_act(self, row: torch.Tensor, stream) -> torch.Tensor:
        """One LSTM step of `stream` on this decision's row (1, D); returns [row, memory]. stream None = a reader with
        no state of its own: zero memory, nothing stepped. Records (h, c) BEFORE the step for the row that will store
        this decision."""
        if stream is None:
            return torch.cat([row, torch.zeros(1, self.mem_hidden, device=row.device, dtype=row.dtype)], dim=-1)
        h, c = self._mem_state.get(stream) or self._mem_zero()
        out, (h2, c2) = self.mem_lstm(row.unsqueeze(0), (h, c))
        t = self._mem_t.get(stream, -1) + 1
        self._mem_t[stream] = t
        self._mem_pend[stream] = (h.reshape(-1).cpu().numpy().copy(), c.reshape(-1).cpu().numpy().copy(), t)
        self._mem_state[stream] = (h2, c2)
        return torch.cat([row, out[0]], dim=-1)

    def _mem_peek(self, row: torch.Tensor, stream) -> torch.Tensor:
        """[row, memory] for `stream`'s NEXT step without taking it (the GAE bootstrap reads it)."""
        if stream is None:
            return torch.cat([row, torch.zeros(1, self.mem_hidden, device=row.device, dtype=row.dtype)], dim=-1)
        h, c = self._mem_state.get(stream) or self._mem_zero()
        out, _ = self.mem_lstm(row.unsqueeze(0), (h, c))
        return torch.cat([row, out[0]], dim=-1)

    def reset_memory(self, stream=None) -> None:
        """Zero a stream's working memory (every stream when None) wherever its world-model state is reset (episode
        start, death without carry, a scout's reset, a new world). The next row cannot continue across it."""
        if self.mem_lstm is None:
            return
        for s in (list(set(self._mem_state) | set(self._mem_t)) if stream is None else [stream]):
            self._mem_state.pop(s, None)
            self._mem_t[s] = self._mem_t.get(s, -1) + 1      # a gap: the next step does not follow the last stored row

    def mem_get_state(self, stream):
        """(h, c) of a stream, or None (zero). The standby actor hands it back to the loop."""
        if self.mem_lstm is None:
            return None
        st = self._mem_state.get(stream)
        return None if st is None else (st[0].clone(), st[1].clone())

    def mem_set_state(self, stream, st) -> None:
        """Carry a stream's memory over steps this policy did not record (the standby actor's): no row continues across."""
        if self.mem_lstm is None:
            return
        if st is None:
            self._mem_state.pop(stream, None)
        else:
            self._mem_state[stream] = (st[0].to(self.device).clone(), st[1].to(self.device).clone())
        self._mem_t[stream] = self._mem_t.get(stream, -1) + 1

    def mem_take(self, stream):
        """The state the latest decision of `stream` was made from, consumed by the row that stores it: (h_in, c_in, t).
        No pending decision (a row acted by something else): the stream's current state and t None (no continuity)."""
        if self.mem_lstm is None:
            return None
        rec = self._mem_pend.pop(stream, None)
        if rec is not None:
            return rec
        h, c = self._mem_state.get(stream) or self._mem_zero()
        return (h.reshape(-1).cpu().numpy().copy(), c.reshape(-1).cpu().numpy().copy(), None)

    def _mem_chunks(self):
        """Rows grouped per stream in time order into pieces of at most MEMORY_CHUNK, split wherever continuity breaks."""
        chunks, open_ = [], {}
        for i, (s, cont) in enumerate(zip(self.rollout_stream, self.rollout_mem_cont)):
            j = open_.get(s)
            if cont and j is not None and len(chunks[j]) < self.MEMORY_CHUNK:
                chunks[j].append(i)
            else:
                open_[s] = len(chunks)
                chunks.append([i])
        return [np.asarray(c, dtype=np.int64) for c in chunks]

    def _mem_ctx(self):
        """(h_all, c_all, chunks) of the current rollout, or None under memory 'none'."""
        if self.mem_lstm is None or not self.rollout_mem_h:
            return None
        h = torch.from_numpy(np.stack(self.rollout_mem_h).astype(np.float32, copy=False)).to(self.device)
        c = torch.from_numpy(np.stack(self.rollout_mem_c).astype(np.float32, copy=False)).to(self.device)
        return h, c, self._mem_chunks()

    def _mem_seq(self, rows: torch.Tensor, h0: torch.Tensor, c0: torch.Tensor, lens) -> torch.Tensor:
        """Re-run the LSTM over chunks laid out back to back in `rows` (sum(lens), D), each from its first row's stored
        (h0, c0) (B, H). Returns the memory output (sum(lens), H) in the same order. Padding sits after each chunk's
        end, so it never reaches an output that is kept."""
        lens = [int(n) for n in lens]
        x = nn.utils.rnn.pad_sequence(list(torch.split(rows, lens)))     # (T, B, D)
        out, _ = self.mem_lstm(x, (h0.unsqueeze(0).contiguous(), c0.unsqueeze(0).contiguous()))
        L = torch.as_tensor(lens, device=out.device)
        keep = torch.arange(out.shape[0], device=out.device)[None, :] < L[:, None]   # (B, T)
        return out.transpose(0, 1)[keep]

    def _mem_rollout(self, rows: torch.Tensor, ctx) -> torch.Tensor:
        """Memory output for rows in ROLLOUT order, re-run chunk by chunk (ctx = (h_all, c_all, chunks))."""
        h_all, c_all, chunks = ctx
        order = torch.as_tensor(np.concatenate(chunks), device=rows.device)
        first = torch.as_tensor([int(c[0]) for c in chunks], device=rows.device)
        out_o = self._mem_seq(rows[order], h_all[first], c_all[first], [len(c) for c in chunks])
        out = torch.empty_like(out_o)
        out[order] = out_o
        return out

    def select_action(
        self, obs: np.ndarray, knowledge: Optional[np.ndarray] = None,
        deterministic: bool = False,
        action_mask: Optional[np.ndarray] = None,
        proprio: Optional[np.ndarray] = None,
        feats: Optional[torch.Tensor] = None,
        verify_feats: bool = False,
        explore: Optional[Tuple[float, Optional[int]]] = None,
        stream: Any = 0,
    ) -> Tuple[int, Dict[str, float]]:
        """
        Select an action given an observation (and optional KG knowledge vector).

        deterministic=True takes the policy mode (argmax / Gaussian mean) —
        use for evaluation; training must keep the default sampling.

        `stream` (memory 'lstm' only): whose working memory this decision steps; None acts with a zero memory and
        steps nothing. Ignored under memory 'none'.

        Returns:
            action: The chosen action (int for discrete, array for continuous)
            info: Dict with log_prob and value for later training
        """
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            knowledge_tensor = self._prep_knowledge(knowledge)
            # ---- REUSE THE ENCODER FORWARD THE LOOP ALREADY DID (A2) ------
            # For arch='wm' this is the world model's encoder, and the loop
            # ran it on THIS SAME FRAME one step ago (as `encoded_next`, for
            # the RSSM). Recomputing it here is a duplicate forward on every
            # env step. `feats` lets the caller hand the result over.
            #
            # EXPLICIT DATAFLOW, NOT A CACHE, ON PURPOSE: a cache keyed on
            # anything but exact provenance could serve one env's features
            # for another's frame, or a pre-reset frame after a world
            # rebuild — silent, and indistinguishable from a bad policy.
            # Passing them in means they are right by construction, and the
            # caller is the only place that knows whether the frame carried.
            _feat = None
            if feats is not None:
                _f = feats if feats.dim() == 2 else feats.reshape(1, -1)
                if _f.shape[0] != 1 or _f.shape[1] != int(self.enc_dim):
                    raise ValueError(
                        f"select_action got feats of shape {tuple(_f.shape)}, "
                        f"expected (1, {self.enc_dim}) — refusing to act on a "
                        f"feature vector that is not this observation's")
                if verify_feats and self.arch not in ("rssm", "hybrid"):
                    # arch='rssm' EXEMPT, and not as a convenience: the check
                    # recomputes features from the observation, and h is
                    # recurrent, so there is nothing to recompute and
                    # _encode would raise. The failure this check exists to
                    # catch — a carried feature from the wrong frame or the
                    # wrong env — cannot occur there either: the latent is
                    # produced fresh from that env's own RSSM row every step
                    # and never carried across a step boundary.
                    # LIVE SELF-CHECK: recompute and compare. The tolerance is
                    # deliberate, not sloppy — the shared encoder TRAINS
                    # asynchronously (wm_train_every 250), so features carried
                    # one step can legitimately differ by one optimizer step
                    # of drift. A WRONG FRAME or a wrong env index differs by
                    # O(1) in conv features, so this separates the two rather
                    # than pretending drift is a bug.
                    _ref = self._encode(obs_tensor)
                    _d = float((_f - _ref).abs().max().item())
                    self.last_feat_drift = max(
                        float(getattr(self, "last_feat_drift", 0.0)), _d)
                    if _d > 1e-2:
                        raise RuntimeError(
                            f"carried features do not match this observation "
                            f"(max|delta| {_d:.4f}) — far beyond one optimizer "
                            f"step of encoder drift. The frame or the env "
                            f"index is wrong. Refusing to act.")
                # arch='hybrid': the latent rides BESIDE this frame's conv
                _feat = (self._encode(obs_tensor, latent=_f)
                         if self.arch == "hybrid" else _f)
            if _feat is None:
                _feat = self._encode(obs_tensor)
            if self.mem_lstm is None:
                aug = self._augment(_feat, knowledge_tensor,
                                    self._prep_proprio(proprio))
            else:                                   # GOV-036: one step of this stream's memory per decision
                aug = self._mem_act(self._augment_base(_feat, knowledge_tensor,
                                                       self._prep_proprio(proprio)), stream)
            _eps = float(explore[0]) if explore is not None else 0.0
            if (_eps > 0.0 and not deterministic and not self.continuous
                    and not (self.diagnostic_random or self.diagnostic_warmup_left > 0)):
                return self._select_exploring(aug, action_mask, _eps, explore[1])
            if (self.diagnostic_random or self.diagnostic_warmup_left > 0) and not self.continuous:
                logits = torch.zeros(1, self.actor.action_head.out_features, device=aug.device)
                for _slot, _w in (self.diagnostic_action_weights.items() if self.diagnostic_random else ()):
                    logits[0, _slot] = float(np.log(_w)) if _w > 0 else -1e9
                if action_mask is not None:
                    mask_t = torch.as_tensor(np.asarray(action_mask, dtype=bool), device=aug.device).reshape(1, -1)
                    logits = logits.masked_fill(~mask_t, -1e9)
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()
                log_prob = dist.log_prob(action)
            elif action_mask is not None and not self.continuous:
                # masked meta-head (options): sample from the renormalized
                # distribution over VALID actions only
                feats = self.actor.shared(aug)
                _raw = self.actor.action_head(feats)
                mask_t = torch.as_tensor(
                    np.asarray(action_mask, dtype=bool),
                    device=_raw.device).reshape(1, -1)
                logits = self._bound_logits(_raw, mask_t)
                logits = logits.masked_fill(~mask_t, -1e9)
                dist = torch.distributions.Categorical(logits=logits)
                action = (logits.argmax(dim=-1) if deterministic
                          else dist.sample())
                log_prob = dist.log_prob(action)
            elif self.logit_bound_valid_only and not self.continuous:
                # bounded exactly as train_step bounds it (see __init__)
                logits = self._bound_logits(
                    self.actor.action_head(self.actor.shared(aug)))
                dist = torch.distributions.Categorical(logits=logits)
                action = (logits.argmax(dim=-1) if deterministic
                          else dist.sample())
                log_prob = dist.log_prob(action)
            else:
                action, log_prob = self.actor.get_action(
                    aug, deterministic=deterministic)
            value = self._value_of(aug)

        # ---- ONE DEVICE->HOST TRANSFER, NOT THREE (2026-08-23) -----------
        # Every `.item()` is a full pipeline drain: the CPU blocks until the
        # GPU has finished all queued work. This path ran three of them
        # (action, log_prob, value) on EVERY env step, and the drains are
        # worst exactly when they hurt most — the VLM shares this device, so
        # a sync can wait behind a 1.5s inference rather than a kernel.
        # Measured context: ~2350 aten ops and ~25 syncs per step at 2% GPU
        # utilisation; the device is idle and we are paying latency.
        #
        # Stacking is exact: the action INDEX is a small integer (action_dim
        # is tens), far inside float32's exactly-representable range, so the
        # int(...) round-trip cannot lose it.
        if self.continuous:
            action_np = action.squeeze(0).cpu().numpy()
            _lp, _v = log_prob.reshape(-1)[0], value.reshape(-1)[0]
            _scalars = torch.stack((_lp, _v)).tolist()   # 1 sync
            info = {"log_prob": float(_scalars[0]),
                    "value": float(_scalars[1])}
            if self.squashed:                    # the body moves by tanh(u); u goes back with the row (store_transition)
                info["raw_action"] = action_np
                return np.tanh(action_np), info
            return action_np, info
        _scalars = torch.stack((
            action.reshape(-1)[0].to(value.dtype),
            log_prob.reshape(-1)[0].to(value.dtype),
            value.reshape(-1)[0],
        )).tolist()                                       # 1 sync, not 3
        return int(_scalars[0]), {
            "log_prob": float(_scalars[1]),
            "value": float(_scalars[2]),
        }

    def imagined_action(self, aug: torch.Tensor) -> torch.Tensor:
        """Continuous actions: one draw per row for the world model to imagine, exactly what the body would receive (GOV-037 A2)."""
        f = self.actor.shared(aug)
        u = torch.distributions.Normal(self.actor.mean_head(f), self.actor.log_std.exp()).sample()
        return torch.tanh(u) if self.squashed else u

    @torch.no_grad()
    def _select_exploring(self, aug: torch.Tensor, action_mask, eps: float, held: Optional[int]) -> Tuple[int, Dict[str, float]]:
        """RES-015 IMP-41/42: act from mu = (1 - eps) pi + eps [a == held] (core/explore_drive.py). pi is the distribution the update
        recomputes, built exactly as the branches of `select_action` build it. The row carries pi's own log-probability, so the PPO
        ratio and its trust region are what they always were, and is_weight = min(1, pi(a) / mu(a)) corrects for the mixture."""
        raw = self.actor.action_head(self.actor.shared(aug))
        mask_t = None
        if action_mask is not None:
            mask_t = torch.as_tensor(np.asarray(action_mask, dtype=bool), device=raw.device).reshape(1, -1)
            logits = self._bound_logits(raw, mask_t).masked_fill(~mask_t, -1e9)
        elif self.logit_bound_valid_only:
            logits = self._bound_logits(raw)
        else:
            logits = raw
        dist = torch.distributions.Categorical(logits=logits)
        pi = dist.probs[0]
        h = int(held) % int(pi.shape[0]) if held is not None else 0
        if mask_t is not None and not bool(mask_t[0, h]):
            valid = torch.nonzero(mask_t[0]).reshape(-1)
            h = int(valid[h % int(valid.numel())])
        mu = (1.0 - eps) * pi
        mu[h] = mu[h] + eps
        action = torch.multinomial(mu, 1)
        log_prob = dist.log_prob(action)
        value = self._value_of(aug)
        a, lp, v, p_a, m_a = torch.stack((action.reshape(-1)[0].to(value.dtype), log_prob.reshape(-1)[0].to(value.dtype),
                                          value.reshape(-1)[0], pi[action[0]].to(value.dtype), mu[action[0]].to(value.dtype))).tolist()
        return int(a), {"log_prob": float(lp), "value": float(v), "is_weight": min(1.0, float(p_a) / max(float(m_a), 1e-12)), "explore_eps": float(eps)}

    def compute_last_value(self, obs: np.ndarray,
                           knowledge: Optional[np.ndarray] = None,
                           proprio: Optional[np.ndarray] = None,
                           feats: Optional[np.ndarray] = None,
                           stream: Any = 0) -> float:
        """V(s) for the state AFTER the last stored transition — the GAE
        bootstrap for a rollout that ends MID-trajectory (a lifelong segment
        boundary). Mirrors select_action's value path; stores nothing, no
        grad. Not used on the episodic path (which ends on real terminals)."""
        with torch.no_grad():
            knowledge_tensor = self._prep_knowledge(knowledge)
            if feats is not None:
                _f = torch.as_tensor(
                    np.asarray(feats, dtype=np.float32)
                ).reshape(1, -1).to(self.device)
                if self.arch == "hybrid":       # the frame's conv beside the latent
                    _f = self._encode(torch.FloatTensor(obs).unsqueeze(0).to(self.device), latent=_f)
            else:
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                _f = self._encode(obs_tensor)   # raises for arch='rssm'
            if self.mem_lstm is None:
                aug = self._augment(_f, knowledge_tensor,
                                    self._prep_proprio(proprio))
            else:                               # GOV-036: the memory the next decision would read, not taken
                aug = self._mem_peek(self._augment_base(_f, knowledge_tensor,
                                                        self._prep_proprio(proprio)), stream)
            return float(self._value_of(aug).item())

    def store_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        done: bool,
        log_prob: float,
        value: float,
        knowledge: Optional[np.ndarray] = None,
        tau: int = 1,
        action_mask: Optional[np.ndarray] = None,
        proprio: Optional[np.ndarray] = None,
        stream: int = 0,
        feats: Optional[np.ndarray] = None,
        is_weight: Optional[float] = None,
        advice: Optional[int] = None,
        mem: Optional[Tuple] = None,
        raw_action: Optional[np.ndarray] = None,
    ) -> None:
        """Store a transition (tau = env steps this decision spanned).

        `raw_action` (continuous_draw 'tanh' only, and then required): info["raw_action"] of the decision, the draw BEFORE
        the squash. The log-probability belongs to it, not to what the body received.

        `stream` names the body this row came from. Rows from different
        streams may be interleaved in the buffer in any order; GAE segments
        them before running its recursion. Default 0 keeps every existing
        caller single-stream and byte-identical.

        `mem` (memory 'lstm' only): (h_in, c_in, t) from mem_take at the decision; absent = taken here.
        """
        if self.squashed:                      # checked before any column grows: a refused row leaves the rollout whole
            if raw_action is None:
                raise ValueError("continuous_draw='tanh' store_transition needs raw_action (info['raw_action']): the squashed "
                                 "action cannot give back the draw its log-probability belongs to")
            raw_action = np.asarray(raw_action, dtype=np.float32).reshape(-1)
            if not np.allclose(np.tanh(raw_action), np.asarray(action, dtype=np.float32).reshape(-1), atol=1e-4):
                raise ValueError("store_transition: raw_action is not the draw behind this action (another decision's?)")
            action = raw_action
        if self.mem_lstm is not None:          # GOV-036: the state this decision was acted from, and its continuity
            _h, _c, _t = mem if mem is not None else self.mem_take(int(stream))
            _last = self._mem_last_t.get(int(stream))
            self.rollout_mem_h.append(np.asarray(_h, dtype=np.float32).reshape(-1))
            self.rollout_mem_c.append(np.asarray(_c, dtype=np.float32).reshape(-1))
            self.rollout_mem_cont.append(bool(_t is not None and _last is not None and _t == _last + 1))
            self._mem_last_t[int(stream)] = _t
        if self.arch in ("rssm", "hybrid"):
            if feats is None:
                raise ValueError(
                    f"arch='{self.arch}' store_transition needs `feats` (the latent "
                    "the decision was made on) — it cannot be recovered from "
                    "the observation at update time")
            self.rollout_feats.append(
                np.asarray(feats, dtype=np.float32).reshape(-1))
        self.rollout_stream.append(int(stream))
        self.rollout_is_w.append(1.0 if is_weight is None else float(is_weight))
        self.rollout_advice.append(-1 if advice is None else int(advice))
        _age = self._ta_age.get(int(stream), 0)
        self.rollout_age.append(_age)
        self._ta_age[int(stream)] = 0 if done else _age + 1
        self.rollout_taus.append(int(tau))
        self.rollout_masks.append(
            None if action_mask is None
            else np.asarray(action_mask, dtype=bool))
        # ---- QUANTIZED ROLLOUT OBSERVATIONS (2026-09-01) ------------------
        # Same convention the replay buffer has always used for pixels
        # (`ReplayBuffer._obs_uint8`) — deliberately the SAME one, so this
        # codebase has one quantization scheme rather than two that can drift.
        # A row is 49152 floats = 196 KB; as uint8 it is 48 KB. That matters
        # now that rows arrive from every stream and the row floor can hold a
        # rollout open across segments: 2048 rows goes from ~400 MB to
        # ~100 MB, plus the same saving again on the np.stack copy at update
        # time. Quantization error is 1/255, far below the encoder's noise
        # floor, and the agent still SEES full-precision pixels — this is
        # only how the decision is carried to the update.
        # Gated on obs_uint8 (pixel envs only): a vector env's normalized obs
        # can be negative and unbounded, where x255-and-round is nonsense.
        self.rollout_obs.append(
            np.clip(np.round(np.asarray(obs, np.float32) * 255.0),
                    0, 255).astype(np.uint8)
            if self._rollout_uint8 else obs)
        self.rollout_actions.append(action)
        self.rollout_rewards.append(reward)
        self.rollout_dones.append(done)
        self.rollout_log_probs.append(log_prob)
        self.rollout_values.append(value)
        if self.knowledge_dim > 0:
            if knowledge is None:
                knowledge = np.zeros(self.knowledge_dim, dtype=np.float32)
            self.rollout_knowledge.append(
                np.asarray(knowledge, dtype=np.float32).reshape(-1)
            )
        if self.proprio_dim > 0:
            # a step with no self-state recorded gets NEUTRAL zeros, never a
            # dropped row — the rollout arrays must stay index-aligned
            # WIDTH-NORMALISED AT THE WRITE (fix 2026-08-02). Coercing only
            # at the READ was not enough: the rollout buffer is a plain list,
            # so mixed-width rows survived until `np.array(...)` at PPO-update
            # time produced a RAGGED array and killed the run —
            # "inhomogeneous shape after 1 dimensions". Every row must be
            # proprio_dim wide going IN, so the buffer can never become
            # ragged regardless of which path supplied the vector.
            self.rollout_proprio.append(
                self._fit_proprio_width(proprio))

    def _clear_rollout(self) -> None:
        """Drop every rollout column. ONE place, so a column added later
        cannot be cleared on the normal path and forgotten on the skip path —
        a half-cleared rollout is ragged on the next update, and that failure
        surfaces as advantages attached to the wrong observations."""
        for _c in (self.rollout_obs, self.rollout_actions,
                   self.rollout_rewards, self.rollout_dones,
                   self.rollout_log_probs, self.rollout_values,
                   self.rollout_knowledge, self.rollout_proprio,
                   self.rollout_taus, self.rollout_masks,
                   self.rollout_stream, self.rollout_feats, self.rollout_is_w, self.rollout_advice, self.rollout_age,
                   *((self.rollout_mem_h, self.rollout_mem_c, self.rollout_mem_cont) if self.mem_lstm is not None else ())):
            _c.clear()

    def should_update(self, env_step_target: int) -> bool:
        """Is the rollout ready for a PPO update?

        ---- WHY THIS IS NOT JUST `env_steps >= n_steps` (2026-09-01) ------
        The env-step trigger was correct as far as it went: counting
        DECISIONS would have let option use delay updates indefinitely. But
        it made the opposite error — it fires on schedule while the number of
        stored ROWS collapses with the option mix. At mean tau ~40 a
        1024-env-step rollout holds ~25 rows, and 25 rows is below any
        sensible minibatch, so the update degenerates to a single full-batch
        gradient step. Rows are scarce EXACTLY when options are used, which
        is the regime this project is trying to get into.

        So both conditions must hold: enough env steps to be on schedule AND
        enough rows to make a real update out of. `max_env_steps_per_update`
        is the escape path — a rollout that somehow never accumulates rows
        (every decision a maximal option) still updates rather than waiting
        forever, so this gate cannot become a latch. Memory is bounded by
        construction: the ceiling is only reachable while rows are FEW, and
        rows are what cost memory.

        Both bounds off (0) == the historical behaviour exactly.
        """
        _steps = self.rollout_env_steps()
        _rows = len(self.rollout_obs)
        # ROW CEILING (2026-09-01). Each row holds a full observation — at
        # 128px RGB that is ~196 KB — and three things now compound: rows come
        # from every stream, the row FLOOR can hold a rollout open across
        # several segments, and the trigger is only evaluated at segment end.
        # Two streams of all-primitive decisions reach ~2048 rows in one
        # segment (~400 MB), plus a second full copy at np.stack time in
        # train_step. That is survivable at 2 clients and not at 4, and 4 is a
        # configuration this repo has run.
        if self.max_rows_per_update > 0 and _rows >= self.max_rows_per_update:
            self.last_update_forced = True
            return True
        if self.max_env_steps_per_update > 0 and \
                _steps >= self.max_env_steps_per_update:
            self.last_update_forced = True
            return True
        self.last_update_forced = False
        if _steps < int(env_step_target):
            return False
        return _rows >= self.min_rows_per_update

    def rollout_env_steps(self) -> int:
        """ENV steps represented by the rollout buffer (sum of taus). The
        update trigger must count env steps, not decisions: under heavy
        option use 1024 decisions could span ~25k env steps. Equals
        len(rollout_obs) whenever all tau == 1 (options off) — parity."""
        if self.rollout_taus:
            return int(sum(self.rollout_taus))
        return len(self.rollout_obs)

    def start_entropy_boost(self, factor: float, updates: int) -> None:
        """Explore harder for the first `updates` PPO updates after resuming
        only the feature layers: the action head is fresh, and a fresh head
        on trained features would otherwise commit fast (the measured history
        of this project is entropy collapse, not too much exploration)."""
        self._ent_boost_factor = max(1.0, float(factor))
        self._ent_boost_total = self._ent_boost_left = max(0, int(updates))

    def effective_entropy_coef(self) -> float:
        if self._ent_boost_left <= 0 or self._ent_boost_total <= 0:
            return float(self.entropy_coef)
        frac = self._ent_boost_left / self._ent_boost_total
        return float(self.entropy_coef) * (1.0 + (self._ent_boost_factor - 1.0) * frac)

    def start_kickstart(self, actor_state: Dict, weight: float, updates: int) -> None:
        """Make the stored OLD actor a frozen teacher. Refuses (ValueError)
        before changing anything if its shapes do not match this policy."""
        import copy as _copy
        live = self.actor.state_dict()
        bad = [k for k, v in actor_state.items()
               if k not in live or tuple(v.shape) != tuple(live[k].shape)]
        if bad or set(live) - set(actor_state):
            raise ValueError(f"kickstart teacher: shape/key mismatch {bad[:3]} — "
                             f"refusing before copy")
        t = _copy.deepcopy(self.actor)
        t.load_state_dict(actor_state)
        for q in t.parameters():
            q.requires_grad_(False)
        t.eval()
        self._teacher = t
        self._ks_w0 = max(0.0, float(weight))
        self._ks_total = self._ks_left = max(0, int(updates))

    def kickstart_weight(self) -> float:
        if self._teacher is None or self._ks_left <= 0 or self._ks_total <= 0:
            return 0.0
        return self._ks_w0 * self._ks_left / self._ks_total

    def _check_draw(self, state_dict, who: str) -> None:
        """The same weights move the body differently under another draw (gauss | tanh): refused before anything is copied."""
        kept = state_dict.get("continuous_draw", "gauss")
        if self.continuous and kept != self.continuous_draw:
            raise ValueError(f"{who}: continuous_draw stored={kept} live={self.continuous_draw}")

    def _check_hybrid_layout(self, state_dict: Dict, what: str) -> None:
        """arch 'hybrid' only: refuse, before any copy, a stored policy whose
        latent switch or widths differ (a latent:false ablation is not a
        latent:true policy, and the reverse)."""
        if self.arch != "hybrid":
            return
        hy = state_dict.get("hybrid") or {}
        live = {"conv_dim": int(self.encoder.conv_dim), "latent_dim": int(self.encoder.latent_dim),
                "latent": bool(self.encoder.use_latent)}
        stored = {"conv_dim": int(hy.get("conv_dim", -1)), "latent_dim": int(hy.get("latent_dim", -1)),
                  "latent": bool(hy.get("latent", not live["latent"]))}
        if stored != live:
            raise ValueError(f"{what}: hybrid layout stored={stored} live={live} — refusing before any copy")

    def load_features(self, state_dict: Dict) -> Dict[str, str]:
        """Resume ONLY the representation: actor.shared.*, the knowledge
        conditioner, and a conv encoder if the policy owns one. The action
        head and the critic stay freshly initialised — they hold the old
        reward's preferences, which is exactly what made a full resume a
        latch (entropy collapse under a changed reward). Refuses BEFORE any
        copy on an arch or shape mismatch. Returns what was loaded/skipped."""
        sd_arch = state_dict.get("arch", "conv" if "encoder" in state_dict else "flat")
        if sd_arch != self.arch:
            raise ValueError(f"policy features: arch stored={sd_arch} live={self.arch}")
        self._check_hybrid_layout(state_dict, "policy features")
        state_dict = self._mem_adopt(state_dict, "policy features")
        actor_sd = {k: v for k, v in (state_dict.get("actor") or {}).items()
                    if k.startswith("shared.")}
        live = self.actor.state_dict()
        if not actor_sd:
            raise ValueError("policy features: checkpoint has no actor.shared layers")
        bad = [k for k, v in actor_sd.items()
               if k not in live or tuple(v.shape) != tuple(live[k].shape)]
        if bad:
            raise ValueError(f"policy features: shape/key mismatch {bad[:3]} — the "
                             f"input changed (world-model size?); refusing before copy")
        plan = {"actor.shared": "loaded"}
        cond = state_dict.get("conditioner")
        cond_ok = (self.conditioner is not None and cond is not None and all(
            k in self.conditioner.state_dict()
            and tuple(v.shape) == tuple(self.conditioner.state_dict()[k].shape)
            for k, v in cond.items()))
        enc = state_dict.get("encoder")
        enc_ok = (self.encoder is not None and enc is not None and all(
            k in self.encoder.state_dict()
            and tuple(v.shape) == tuple(self.encoder.state_dict()[k].shape)
            for k, v in enc.items()))
        # every check passed: copy
        self.actor.load_state_dict({**live, **actor_sd})
        if cond_ok:
            self.conditioner.load_state_dict(cond)
            plan["conditioner"] = "loaded"
        elif self.conditioner is not None:
            plan["conditioner"] = "fresh (absent or reshaped)"
        if enc_ok:
            self.encoder.load_state_dict(enc)
            plan["encoder"] = "loaded"
        if self.mem_lstm is not None:
            plan["memory_lstm"] = self._mem_load(state_dict)
        plan["action_head"] = "fresh"
        plan["critic"] = "fresh"
        return plan

    def load_full(self, state_dict: Dict,
                  optimizer_state: Optional[Dict] = None) -> Dict[str, str]:
        """Resume the WHOLE policy — actor (incl. action head), critic,
        conditioner, a conv encoder, and Adam's moments if given.

        Only for a checkpoint written under the SAME reward function (the
        loop checks a reward fingerprint before calling this; see
        DevelopmentalAI._reward_fingerprint). The rule that refuses the bare
        `policy` component exists because a converged head resumes its
        optimum under a reward that has since changed; with the reward
        unchanged that optimum is still the right one, and throwing it away
        on every relaunch (deploy, crash, scale restart) was what kept the
        head and critic perpetually fresh.

        Every shape is checked BEFORE any copy; a mismatch raises ValueError
        and nothing changes. A critic in a different value space is refused
        too (the features-only path handles that case). The optimizer state
        is loaded only if its parameter groups match; otherwise Adam starts
        fresh and the plan says so."""
        sd_arch = state_dict.get("arch", "conv" if "encoder" in state_dict else "flat")
        if sd_arch != self.arch:
            raise ValueError(f"policy full: arch stored={sd_arch} live={self.arch}")
        self._check_hybrid_layout(state_dict, "policy full")
        state_dict = self._mem_adopt(state_dict, "policy full")
        if state_dict.get("value_space") != self.value_space:
            raise ValueError(f"policy full: value_space stored="
                             f"{state_dict.get('value_space')} live={self.value_space}")

        self._check_draw(state_dict, "policy full")

        def _check(name, sd, mod):
            if mod is None:
                return
            if sd is None:
                raise ValueError(f"policy full: checkpoint has no {name}")
            live = mod.state_dict()
            bad = [k for k, v in sd.items()
                   if k not in live or tuple(v.shape) != tuple(live[k].shape)]
            missing = sorted(set(live) - set(sd))
            if bad or missing:
                raise ValueError(f"policy full: {name} shape/key mismatch "
                                 f"{(bad + missing)[:3]}; refusing before copy")

        _check("actor", state_dict.get("actor"), self.actor)
        _check("critic", state_dict.get("critic"), self.critic)
        _check("conditioner", state_dict.get("conditioner"), self.conditioner)
        if self.encoder is not None:
            _check("encoder", state_dict.get("encoder"), self.encoder)
        if self.mem_lstm is not None and isinstance(state_dict.get("memory_lstm"), dict):
            _check("memory_lstm", state_dict["memory_lstm"], self.mem_lstm)
        # every check passed: copy
        self.actor.load_state_dict(state_dict["actor"])
        self.critic.load_state_dict(state_dict["critic"])
        plan = {"actor": "loaded", "critic": "loaded"}
        if self.conditioner is not None:
            self.conditioner.load_state_dict(state_dict["conditioner"])
            plan["conditioner"] = "loaded"
        if self.encoder is not None:
            self.encoder.load_state_dict(state_dict["encoder"])
            plan["encoder"] = "loaded"
        if self.mem_lstm is not None:
            plan["memory_lstm"] = self._mem_load(state_dict)
        plan["optimizer"] = "fresh"
        if optimizer_state is not None:
            try:
                _groups = optimizer_state.get("param_groups") or []
                _live = self.optimizer.state_dict()["param_groups"]
                _params = [p for g in self.optimizer.param_groups
                           for p in g["params"]]
                # moments must fit the parameters they belong to (a grown
                # input layer leaves Adam's exp_avg at the OLD width, and
                # torch would only fail at the first step)
                _fits = all(
                    int(i) < len(_params) and all(
                        tuple(t.shape) == tuple(_params[int(i)].shape)
                        for k, t in (st or {}).items()
                        if torch.is_tensor(t) and t.dim() > 0)
                    for i, st in (optimizer_state.get("state") or {}).items())
                if ([len(g["params"]) for g in _groups]
                        == [len(g["params"]) for g in _live]) and _fits:
                    self.optimizer.load_state_dict(optimizer_state)
                    plan["optimizer"] = "loaded"
            except Exception as _e:   # weights are in; Adam simply restarts
                logger.warning("policy full: optimizer state not loaded (%s)", _e)
        return plan

    def train_step(self, n_epochs: int = 10,
                   last_value=0.0) -> Dict[str, float]:
        """
        PPO update using collected rollout data.

        Returns training metrics (policy loss, value loss, entropy).
        """
        if len(self.rollout_obs) < 2:
            return {"policy_loss": 0.0, "value_loss": 0.0}
        if self.diagnostic_warmup_left > 0:          # IMP-09: no update at all, and these rows were never the policy's own
            self.diagnostic_warmup_left -= 1
            _n = len(self.rollout_obs)
            self._clear_rollout()
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "n_updates": 0, "rows": _n, "warmup_skip": True}

        # ---- EPOCHS SCALE WITH SAMPLE COUNT (2026-07-25 collapse fix) ------
        # The update TRIGGER counts env steps (rollout_env_steps, sum of taus)
        # so option use cannot delay updates — correct. But under heavy option
        # use one stored ROW spans tau~40 env steps, so a 1024-env-step update
        # can fire on as few as ~25 rows. This method has NO minibatching (the
        # configured policy.batch_size is not read here), so `n_epochs` full
        # passes over ~25 samples is ~10 near-identical gradient steps on a
        # tiny, advantage-normalized batch. Measured consequence: the option
        # logits were crushed and the meta-policy stopped selecting options
        # ENTIRELY — ~38,940 masked draws with zero option picks — which then
        # SELF-LOCKS, because a policy that never invokes an option generates
        # no option experience to learn from. Options fired 219 times and then
        # never again for 32,800 steps.
        # Bound the reuse instead: one epoch per ROWS_PER_EPOCH rows, capped at
        # the configured n_epochs. Large batches are unaffected (parity with
        # the old behaviour whenever rows >= n_epochs * ROWS_PER_EPOCH).
        # ---- THE CAP IS FOR THE FULL-BATCH PATH ONLY (2026-09-01) ---------
        # The collapse this guard was written for (2026-07-25) happened with
        # NO minibatching: `n_epochs` full-batch passes over ~25 rows is ~10
        # near-identical gradient steps on one advantage-normalized batch, and
        # it crushed the option logits. That is a property of REUSING one
        # batch, not of taking many steps — and the cap's cure was to remove
        # updates, which on the live config left ONE gradient step per 1024
        # env steps (~5 minutes of wall clock per policy update).
        #
        # So the cap now applies exactly where its evidence came from: the
        # un-minibatched path keeps it, byte-identical. When minibatching is
        # on, each step sees a DIFFERENT 64-row slice, reuse is bounded by
        # n_epochs directly, and the budget below is what bounds total
        # movement — with target_kl as the guard that actually watches the
        # policy rather than counting rows.
        _ROWS_PER_EPOCH = 32
        _rows = len(self.rollout_obs)
        _req = int(n_epochs)
        _mb_cfg = int(self.minibatch_size or 0)
        _will_mb = 0 < _mb_cfg < _rows
        if not _will_mb:
            n_epochs = max(1, min(_req, _rows // _ROWS_PER_EPOCH))
        # Gradient-step budget for the minibatched path. Bounds total movement
        # per rollout independently of how the rows happen to split, so a
        # segment that is mostly options (few, long rows) and one that is
        # mostly primitives (many, short rows) get comparable amounts of
        # learning instead of differing by 40x.
        _max_updates = max(4, _rows // 8) if _will_mb else 10 ** 9
        # ---- MAKE THE GUARD VISIBLE (2026-08-23) --------------------------
        # This cap prevents the collapse above by REMOVING UPDATES, and it
        # reported that at DEBUG — i.e. never, in production. Worse, the
        # loop's segment print annotated any epochs_run < n_epochs as
        # "stopped early (good: the policy hit its movement budget)", which
        # describes target_kl early-stopping. target_kl is 0.0 (withdrawn
        # 2026-08-05), so the ONLY reachable cause is this row cap — and a
        # starved policy was being reported as a healthy one.
        #
        # Under SMDP options one row spans tau env steps, so rows are scarce
        # exactly when options are used: at tau~40 a 1024-env-step update
        # holds ~25 rows -> 25//32 = 0 -> ONE full-batch gradient step. The
        # composition below is what distinguishes "options are eating the
        # rows" from "there simply was not much experience".
        _taus = list(self.rollout_taus) if self.rollout_taus else []
        _opt_rows = sum(1 for t in _taus if int(t) > 1)
        self.last_rows = int(_rows)
        self.last_rows_option = int(_opt_rows)
        self.last_rows_primitive = int(_rows - _opt_rows)
        self.last_tau_mean = (float(sum(_taus)) / len(_taus)) if _taus else 1.0
        self.last_env_steps = int(self.rollout_env_steps())
        self.last_epochs_requested = _req
        self.last_epochs_capped = bool(n_epochs < _req and not _will_mb)
        if self.last_epochs_capped:
            logger.warning(
                "PPO STARVED: %d rows (%d env steps, %d option rows, mean "
                "tau %.1f) -> %d/%d epochs. The tiny-batch collapse guard is "
                "removing updates; this is NOT target_kl early-stopping "
                "(target_kl is off).",
                _rows, self.last_env_steps, _opt_rows, self.last_tau_mean,
                n_epochs, _req)

        # Convert rollout data to tensors (all on self.device). GAE is computed
        # in numpy, so keep a CPU copy of the values (a CUDA tensor's .numpy()
        # would raise) and build the device tensors alongside it.
        # from_numpy shares the stacked array's memory (FloatTensor(np.array())
        # made a second full CPU copy — ~250-500MB per update on 128px obs).
        # DEQUANTIZE HERE, once, for the whole rollout. `.astype(np.float32)`
        # on a uint8 stack already makes the copy this line always made, so
        # the /255 rides along for free.
        _obs_np = np.stack(self.rollout_obs)
        if self._rollout_uint8:
            _obs_np = _obs_np.astype(np.float32) / 255.0
        else:
            _obs_np = _obs_np.astype(np.float32, copy=False)
        obs = torch.from_numpy(_obs_np).to(self.device)
        # arch='rssm': features come from the rollout, not from `obs`. `obs`
        # is still stored and stacked because the forensics (obs_spread) and
        # every other arch need it; it just is not the policy's input here.
        feats_t = (torch.from_numpy(
            np.stack(self.rollout_feats).astype(np.float32, copy=False)
        ).to(self.device) if self.arch in ("rssm", "hybrid") else None)
        actions = (torch.LongTensor(self.rollout_actions) if not self.continuous
                   else torch.from_numpy(np.stack(self.rollout_actions).astype(np.float32))).to(self.device)
        old_log_probs = torch.FloatTensor(self.rollout_log_probs).to(self.device)
        old_values_np = np.array(self.rollout_values, dtype=np.float32)
        old_values = torch.FloatTensor(old_values_np).to(self.device)
        rewards = np.array(self.rollout_rewards, dtype=np.float32)
        dones = np.array(self.rollout_dones, dtype=np.float32)
        # Knowledge features stored alongside each transition (Path A). Kept as
        # a tensor so the augmented input is rebuilt WITH gradient each epoch —
        # that is what lets the knowledge gate learn from the policy loss.
        knowledge = (
            torch.FloatTensor(np.array(self.rollout_knowledge)).to(self.device)
            if self.knowledge_dim > 0
            else None
        )
        proprio_t = (
            torch.FloatTensor(np.array(self.rollout_proprio)).to(self.device)
            if self.proprio_dim > 0 and self.rollout_proprio
            else None
        )
        # GOV-036: (stored h, stored c, chunks) of this rollout; None under memory 'none'
        _mctx = self._mem_ctx()

        # Compute GAE advantages (numpy on the CPU values copy).
        # taus: SMDP decision spans (all-ones == shipped behaviour).
        taus_np = (np.array(self.rollout_taus, dtype=np.float32)
                   if self.rollout_taus else None)
        streams_np = (np.array(self.rollout_stream, dtype=np.int64)
                      if self.rollout_stream else None)
        # The rollout arrays must stay index-aligned or the advantages get
        # attached to the wrong observations — the failure mode is silent and
        # looks like "PPO just isn't learning".
        assert streams_np is None or len(streams_np) == len(self.rollout_obs)
        advantages_np = self._compute_gae(rewards, old_values_np, dones,
                                          taus=taus_np, last_value=last_value,
                                          streams=streams_np)
        returns_np = advantages_np + old_values_np
        # RES-015 IMP-49: the critic keeps training on the GAE returns above; only the ACTOR's advantage is replaced below
        _ta_adv = _ta_valid = None
        if self.ta_source == "segment_group" and streams_np is not None and len(self.rollout_age) == len(self.rollout_obs):
            _ta_adv, _ta_valid = self._ta_segment_advantages(rewards, dones, streams_np, np.asarray(self.rollout_age, dtype=np.int64))
        elif self.ta_source == "segment_group":       # review 2026-11-21: never fall back to the critic silently
            self.ta_stats["fallback"] += 1
            logger.warning("policy/ta_grpo: FALLBACK to the critic's advantage this update (streams %s, age column %d of %d rows)",
                           streams_np is not None, len(self.rollout_age), len(self.rollout_obs))

        # ---- NEVER TRAIN ON NaN (2026-09-01) ----------------------------
        # A skipped update costs one rollout; a NaN gradient costs the run AND
        # the checkpoint, because Adam's moments go NaN with the weights and
        # every later update inherits it. The rollout is cleared either way so
        # the next segment starts clean rather than re-feeding the same bad
        # rows. Loud, because a silently skipped update looks exactly like a
        # policy that has stopped learning.
        if not (np.isfinite(advantages_np).all()
                and np.isfinite(returns_np).all()):
            logger.error(
                "PPO update SKIPPED: non-finite advantages/returns "
                "(%d rows, %d bad adv, %d bad ret). The value head is "
                "diverging — check value_clamped_frac and value_loss.",
                len(advantages_np),
                int((~np.isfinite(advantages_np)).sum()),
                int((~np.isfinite(returns_np)).sum()))
            if self.ta_stats is not None:
                self.ta_stats["skipped"] += 1            # so a null's shuffle count is read against the updates that ran
            self._clear_rollout()
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
                    "n_updates": 0, "rows": int(len(advantages_np)),
                    "nonfinite_skip": True}

        # Selection-time action masks (options): build ONE (N, A) bool
        # tensor; rows stored as None -> all-True. Skipped entirely when no
        # mask was ever stored (flag off) -> byte-identical.
        masks_t = None
        if (not self.continuous
                and any(m is not None for m in self.rollout_masks)):
            n_act = self.actor.action_head.out_features
            mrows = np.ones((len(self.rollout_masks), n_act), dtype=bool)
            for i, m in enumerate(self.rollout_masks):
                if m is not None:
                    mrows[i, :len(m)] = m[:n_act]
            masks_t = torch.from_numpy(mrows).to(self.device)

        advantages = torch.FloatTensor(advantages_np).to(self.device)
        returns = torch.FloatTensor(returns_np).to(self.device)
        if self.return_normalizer is not None:
            self.return_scale = float(self.return_normalizer.update(returns_np))

        # ---- ENTROPY-COLLAPSE FORENSICS (2026-08-03) --------------------
        # Entropy falls to EXACTLY 0.00/2.48 within a couple of segments of
        # every restart, through minibatching on AND off and entropy_coef
        # 0.01 AND 0.03. That is not a tuning problem. Three candidates, and
        # they are told apart by measurement, not argument:
        #
        #   NOISE AMPLIFICATION — the reward stream is near-constant, so the
        #     RAW advantage spread is ~0; dividing by (std + 1e-8) rescales
        #     what is essentially noise to unit variance and PPO then takes a
        #     full-size gradient step on it every single update.
        #   STATE COLLAPSE — a stationary agent sees ~one observation, so a
        #     deterministic policy is genuinely OPTIMAL for that state and
        #     entropy 0 is correct behaviour, not a bug. Self-reinforcing:
        #     one action -> one state -> one action.
        #   SATURATION — logits already driven so far apart that the softmax
        #     is one-hot and no bounded entropy bonus can pull them back.
        #
        # raw_adv_std distinguishes the first, obs_spread the second,
        # max_prob the third. All three are cheap and computed once per
        # update, never in the step loop.
        _raw_adv_std = float(np.std(advantages_np))
        _raw_adv_absmean = float(np.mean(np.abs(advantages_np)))
        try:
            _obs_spread = float(obs.float().std(dim=0).mean().item())
        except Exception:
            _obs_spread = float("nan")

        # Normalize advantages
        _adv_clipped_frac = 0.0
        _adv_norm_rows = None
        if _ta_adv is not None:                      # RES-015 IMP-49: rows with no group score carry no actor gradient
            _vt = torch.as_tensor(_ta_valid, device=self.device)
            advantages = torch.zeros_like(advantages)
            if int(_vt.sum()) > 1:
                _a = torch.as_tensor(_ta_adv, device=self.device, dtype=advantages.dtype)[_vt]
                _a = (_a - _a.mean()) / (_a.std() + 1e-8) if float(_a.std()) > 1e-8 else torch.zeros_like(_a)
                _adv_clipped_frac = float((_a.abs() > 5.0).float().mean().item())
                advantages[_vt] = _a.clamp(-5.0, 5.0)
        elif len(advantages) > 1:
            _ref = advantages
            if self.adv_norm_scope == "valid" and masks_t is not None:      # RES-019 T-6
                _sel = masks_t.sum(dim=-1) >= 2
                if int(_sel.sum()) >= 2:
                    _ref = advantages[_sel]
            _adv_norm_rows = int(_ref.numel())
            advantages = (advantages - _ref.mean()) / (_ref.std() + 1e-8)
            # ---- WINSORIZE (2026-09-01) ---------------------------------
            # Z-normalization is computed over the batch, so ONE huge row
            # drags the mean and inflates the std for everything else. On a
            # ~25-row rollout containing the first log break the outlier
            # lands near +4.9 and EVERY OTHER ROW GOES UNIFORMLY NEGATIVE —
            # a segment containing the run's first success actively
            # suppresses every other action taken in it, including the
            # approach and the swing that produced it. Bounding at +-5
            # leaves the log break the largest advantage in the batch
            # (nothing about the ordering changes) while stopping one row
            # from setting the sign of all the others.
            _ADV_LIMIT = 5.0
            _adv_clipped_frac = float(
                (advantages.abs() > _ADV_LIMIT).float().mean().item())
            advantages = advantages.clamp(-_ADV_LIMIT, _ADV_LIMIT)

        if self.diagnostic_shuffle_advantages and streams_np is not None:     # IMP-03
            _adv = advantages.detach().cpu().numpy().copy()
            _groups = [None] if self.diagnostic_shuffle_scope == "all" else np.unique(streams_np)
            for _s in _groups:
                # IMP-49's null: shuffled among the rows that HAVE a group score, so the null moves no row with none
                _ix = np.flatnonzero(((streams_np == _s) if _s is not None else np.ones(len(streams_np), bool))
                                     & (_ta_valid if _ta_valid is not None else True))
                _adv[_ix] = _adv[self._diag_shuffle_rng.permutation(_ix)]
            advantages = torch.as_tensor(_adv, device=advantages.device, dtype=advantages.dtype)
            if self.ta_stats is not None and _ta_valid is not None:
                self.ta_stats["shuffled"] += 1           # IMP-49's null: the effect counter its dry-run check asks for

        if self.split_half and not self.continuous and streams_np is not None:
            try:
                self.last_split_half = self._split_half_stats(feats_t, obs, knowledge, proprio_t, masks_t, actions, advantages, streams_np,
                                                              old_values_np, returns_np, mem_ctx=_mctx)
                self.last_split_half.update(self._critic_heldout_stats(rewards, dones, taus_np, streams_np, old_values_np))
                if self.last_split_half:
                    logger.info("policy/split_half: %s", " ".join(f"{k}={v:.4f}" for k, v in sorted(self.last_split_half.items())))
            except Exception as _e:                  # measurement only: never into the update
                logger.warning("split-half telemetry failed: %s", _e)

        # PPO update epochs
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0

        # MINIBATCHED when policy.batch_size is set and smaller than the
        # rollout; otherwise `_chunks = [None]` and every tensor below is used
        # whole, which is the original full-batch path unchanged (no randperm
        # is drawn, so the RNG stream is untouched too).
        _n_rows = obs.shape[0]
        _mb = int(self.minibatch_size or 0)
        _use_mb = 0 < _mb < _n_rows
        _n_updates = 0
        _ent_coef = self.effective_entropy_coef()     # boosted after a feature resume
        _ks_w = self.kickstart_weight()               # > 0 only while kickstarting
        _ks_sum, _ks_n = 0.0, 0
        _stop = False
        _epochs_run = 0
        # ACTOR-ONLY KL STOP (2026-09-01). The 2026-08-05 rollback of
        # target_kl diagnosed two faults; this is the second one's fix. Once
        # the policy has moved its budget, the ACTOR freezes but the CRITIC
        # keeps fitting to the end of the schedule. Previously the stop
        # abandoned the whole update, so a guard aimed at the policy left the
        # value function underfit — "larger advantage errors, bigger policy
        # moves" — which made the next update worse, i.e. the guard fed the
        # problem it existed to prevent.
        _actor_frozen = False
        _kl_stopped = False
        _kl_trip = None          # (epoch, update) where the actor froze
        _kl_rollout = None       # last whole-rollout k3 KL measured
        _mb_kl_max = 0.0         # largest per-minibatch k3 KL (diagnostic)
        # actor grad norms of the steps that actually UPDATED the actor
        # (2026-10-18, RES-001 in docs/research): last_update_stats reduces
        # grad_norm_actor over the FINAL epoch only, so 0 there can mean the
        # actor froze epochs earlier. Device tensors, one sync at the end.
        _gn_applied = []
        _rollout_mode = (self.kl_check == "rollout" and _use_mb
                         and (not self.continuous or self.squashed))

        def _rollout_kl() -> float:
            """k3 KL(act-time policy || current) over EVERY rollout row,
            no grad, no RNG — the same masked, bounded distribution the
            update and the acting path use."""
            if self.continuous:
                nl = self._rollout_logp(obs, feats_t, knowledge, proprio_t, None, mem_ctx=_mctx, taken=actions)
            else:
                lp = self._rollout_logp(obs, feats_t, knowledge, proprio_t,
                                        masks_t, mem_ctx=_mctx)
                nl = lp.gather(-1, actions.reshape(-1, 1)).reshape(-1)
            lr = nl - old_log_probs
            return float(((lr.exp() - 1.0) - lr).mean().item())

        # RES-015 IMP-41/42: rows acted under the explore drive carry min(1, pi/mu); every other row 1.0, and with no such row the
        # loss below is the unweighted one, unchanged. A ragged column (a caller that cleared the others and not this) is not used.
        _isw_all = None
        if len(self.rollout_is_w) == len(self.rollout_obs) and any(w != 1.0 for w in self.rollout_is_w):
            _isw_all = torch.tensor(self.rollout_is_w, dtype=torch.float32, device=self.device)
        # GOV-032 FL-3a: the fast learner's choices as imitation targets; None (the loss unchanged) when off, when no row carries
        # one, or when the column is ragged
        _adv_all = None
        _ds_sum, _ds_agree, _ds_n, _ds_rows = 0.0, 0.0, 0, 0
        if (self.distill_weight > 0.0 and not self.continuous and len(self.rollout_advice) == len(self.rollout_obs)
                and any(a >= 0 for a in self.rollout_advice)):
            _adv_all = torch.tensor(self.rollout_advice, dtype=torch.long, device=self.device)
            _ds_rows = int((_adv_all >= 0).sum())
        self.last_explore_rows = {"rows_weighted": float(sum(w != 1.0 for w in self.rollout_is_w)), "is_w_mean": float(np.mean(self.rollout_is_w)) if self.rollout_is_w else 1.0}
        _collect = bool(COLLECT_STATS)
        # RES-019 F-4 / F-5 telemetry (measurement only)
        _kl_pre = (_rollout_kl() if (self.ppo_telemetry and not self.continuous) else None)
        _tel_enc = [p_ for p_ in (self.encoder.parameters() if self.encoder is not None else []) if p_.requires_grad]
        _tel_gv, _tel_gp, _tel_clip = [], [], []
        _st_rows = []   # final-epoch per-minibatch stat tensors (on device)
        _st_vals = []   # final-epoch (pred, target) pairs, value space
        for _ in range(n_epochs):
            if _stop:
                break
            _epochs_run += 1
            if _collect:
                _st_rows = []
                _st_vals = []
            if _mctx is not None:
                # GOV-036: minibatches are whole chunks (a chunk is trained through time from its first row's state)
                _cl = _mctx[2]
                _co = torch.randperm(len(_cl)).tolist() if _use_mb else list(range(len(_cl)))
                _chunks, _cur, _nr = [], [], 0
                for _j in _co:
                    _cur.append(_j)
                    _nr += len(_cl[_j])
                    if _use_mb and _nr >= _mb:
                        _chunks.append(_cur)
                        _cur, _nr = [], 0
                if _cur:
                    _chunks.append(_cur)
                _chunks = [c for c in _chunks if sum(len(_cl[j]) for j in c) >= 8] or _chunks[:1]
            elif _use_mb:
                _perm = torch.randperm(_n_rows, device=self.device)
                _chunks = [_perm[i:i + _mb] for i in range(0, _n_rows, _mb)]
                # A trailing slice of 1-7 rows is noise, not a gradient: its
                # advantage mean is dominated by whichever rows happened to
                # land in it. Fold it away rather than taking a full-size Adam
                # step on it. (`or _chunks[:1]` keeps at least one chunk when
                # the whole rollout is shorter than the floor.)
                _chunks = [c for c in _chunks if len(c) >= 8] or _chunks[:1]
            else:
                _chunks = [None]
            for _ix in _chunks:
                _mb_mem = None
                if _mctx is not None:
                    _ixn = np.concatenate([_mctx[2][j] for j in _ix])
                    _first = torch.as_tensor([int(_mctx[2][j][0]) for j in _ix], device=self.device)
                    _mb_mem = (_mctx[0][_first], _mctx[1][_first], [len(_mctx[2][j]) for j in _ix])
                    _ix = torch.as_tensor(_ixn, device=self.device)
                _obs = obs if _ix is None else obs[_ix]
                _act = actions if _ix is None else actions[_ix]
                _olp = old_log_probs if _ix is None else old_log_probs[_ix]
                _adv = advantages if _ix is None else advantages[_ix]
                _ret = returns if _ix is None else returns[_ix]
                _kn = (knowledge if (knowledge is None or _ix is None)
                       else knowledge[_ix])
                _pro = (proprio_t if (proprio_t is None or _ix is None)
                        else proprio_t[_ix])
                _msk = (masks_t if (masks_t is None or _ix is None)
                        else masks_t[_ix])
                _ft = (None if feats_t is None
                       else (feats_t if _ix is None else feats_t[_ix]))

                # Rebuild the (optionally knowledge-augmented) policy input.
                # The gate — and under arch='conv' the encoder — runs WITH
                # gradient here so the whole stack is trained by the PPO loss.
                # arch='rssm' uses the STORED latent: h cannot be recomputed
                # from an observation, and the update must see exactly the
                # input the action was sampled from or every importance ratio
                # is against a different distribution.
                if _mb_mem is None:
                    aug = self._augment(self._feats_of(_obs, _ft), _kn, _pro)
                else:                   # GOV-036: the row, then its chunk's memory re-run through time
                    _row = self._augment_base(self._feats_of(_obs, _ft), _kn, _pro)
                    aug = torch.cat([_row, self._mem_seq(_row, *_mb_mem)], dim=-1)

                # For discrete actions, we need log_prob of the TAKEN action
                features = self.actor.shared(aug)
                if not self.continuous:
                    logits = self._bound_logits(
                        self.actor.action_head(features), _msk)
                    if _msk is not None:
                        logits = logits.masked_fill(~_msk, -1e9)
                    dist = torch.distributions.Categorical(logits=logits)
                    new_log_probs = dist.log_prob(_act)
                    entropy = dist.entropy().mean()
                    _ks_term = 0.0
                    if _ks_w > 0.0:
                        # KL(teacher || student) on the SAME input the student
                        # acted on; the teacher is frozen (no gradient)
                        with torch.no_grad():
                            _tl = self._bound_logits(self._teacher.action_head(
                                self._teacher.shared(aug)), _msk)
                            if _msk is not None:
                                _tl = _tl.masked_fill(~_msk, -1e9)
                            _tlp = torch.log_softmax(_tl, dim=-1)
                        _slp = torch.log_softmax(logits, dim=-1)
                        _ks_kl = (_tlp.exp() * (_tlp - _slp)).sum(-1).mean()
                        _ks_term = _ks_w * _ks_kl
                        _ks_sum += float(_ks_kl.detach())
                        _ks_n += 1
                    if _adv_all is not None:
                        _ta = _adv_all if _ix is None else _adv_all[_ix]
                        _m = _ta >= 0
                        if _msk is not None:     # advice the mask forbids in this row is dropped (its logit is -1e9)
                            _m = _m & _msk.gather(-1, _ta.clamp(min=0).reshape(-1, 1)).reshape(-1)
                        if bool(_m.any()):
                            _slp = torch.log_softmax(logits, dim=-1)
                            _ce = -_slp[_m].gather(-1, _ta[_m].reshape(-1, 1)).mean()
                            _ks_term = _ks_term + self.distill_weight * _ce
                            _ds_sum += float(_ce.detach())
                            _ds_agree += float((logits[_m].argmax(-1) == _ta[_m]).float().mean())
                            _ds_n += 1
                else:
                    _ks_term = 0.0
                    mean = self.actor.mean_head(features)
                    std = self.actor.log_std.exp()
                    dist = torch.distributions.Normal(mean, std)
                    new_log_probs = dist.log_prob(_act).sum(dim=-1)
                    entropy = dist.entropy().sum(dim=-1).mean()

                new_values = self.critic(aug)

                # PPO clipped objective
                _logratio = new_log_probs - _olp
                ratio = _logratio.exp()
                surr1 = ratio * _adv
                surr2 = torch.clamp(ratio, 1 - self.clip_range,
                                    1 + self.clip_range) * _adv
                if _isw_all is None:
                    policy_loss = -torch.min(surr1, surr2).mean()
                else:
                    policy_loss = -(torch.min(surr1, surr2) * (_isw_all if _ix is None else _isw_all[_ix])).mean()

                # ---- VALUE LOSS IN SYMLOG SPACE (2026-09-01) -------------
                # The head is compared against symlog(return), not the raw
                # return. WHY, in this task's numbers: a felled log pays
                # log_break_reward 20 plus 0.5/tick capped at 300 ticks, so a
                # single stored row can carry ~170 extrinsic -> ~51 after the
                # 0.3 extrinsic weight, against a typical mixed reward of
                # ~0.1. Against a prediction near 0 that is an MSE of ~2600
                # on the one rollout that matters, and at value_coef 0.5 it
                # buried the policy term completely. symlog turns 51 into
                # ~3.95 and 0.1 into ~0.095 — the rare event stays the
                # LARGEST target without being the ONLY one.
                # NOT a change to the incentive: the reward the agent is
                # optimizing is untouched, and GAE still runs entirely in
                # reward space (see _value_of). This is the estimator.
                value_loss = F.mse_loss(
                    new_values,
                    symlog(_ret) if self.value_space == "symlog" else _ret)
                if self.return_scale != 1.0:       # WP-9: scale-free value loss
                    value_loss = value_loss / (self.return_scale ** 2)

                # ACTOR FROZEN once the KL budget is spent, critic still
                # learning — see `_actor_frozen` above. Dropping the policy
                # and entropy terms (rather than breaking out) is what lets
                # the value function finish fitting.
                if _actor_frozen:
                    loss = self.value_coef * value_loss
                else:
                    loss = (policy_loss + self.value_coef * value_loss
                            - _ent_coef * entropy + _ks_term)

                if self.ppo_telemetry and _tel_enc and not _actor_frozen:      # RES-019 F-5, measurement only
                    _gv = torch.autograd.grad(self.value_coef * value_loss, _tel_enc, retain_graph=True, allow_unused=True)
                    _gp = torch.autograd.grad(policy_loss - _ent_coef * entropy, _tel_enc, retain_graph=True,
                                              allow_unused=True)
                    _tel_gv.append(float(torch.sqrt(sum((g * g).sum() for g in _gv if g is not None))))
                    _tel_gp.append(float(torch.sqrt(sum((g * g).sum() for g in _gp if g is not None))))
                self.optimizer.zero_grad()
                loss.backward()
                # ---- TWO CLIPS, NOT ONE (2026-09-01) ---------------------
                # A single clip_grad_norm_ over actor+critic normalises them
                # TOGETHER, so a large value gradient shrinks the policy
                # gradient in the same proportion. With the raw-return head
                # that happened precisely on the first log break: the update
                # carrying the run's only real signal became a value-fitting
                # step with the policy term scaled to near zero. Clipping the
                # groups separately gives each its own budget; the symlog
                # target above makes the spike small in the first place, and
                # this makes it structurally unable to steal the actor's step
                # even if it were not.
                _gn_a = torch.nn.utils.clip_grad_norm_(self._clip_actor,
                                                       max_norm=0.5)
                _gn_c = torch.nn.utils.clip_grad_norm_(self._clip_critic,
                                                       max_norm=0.5)
                if self.ppo_telemetry and not _actor_frozen:
                    _tel_clip.append(float(_gn_a) > 0.5)
                self.optimizer.step()
                if not _actor_frozen:          # this step updated the actor
                    _gn_applied.append(_gn_a.detach().float().reshape(()))
                if _collect:
                    try:
                        with torch.no_grad():
                            _cf = ((ratio.detach() - 1.0).abs()
                                   > self.clip_range).float().mean()
                            _st_rows.append(torch.stack([
                                policy_loss.detach().float(),
                                value_loss.detach().float(),
                                entropy.detach().float(),
                                ((ratio.detach() - 1.0)
                                 - _logratio.detach()).mean().float(),
                                _cf,
                                _gn_a.detach().float().reshape(()),
                                _gn_c.detach().float().reshape(()),
                            ]))
                            _st_vals.append((
                                new_values.detach().reshape(-1),
                                (symlog(_ret) if self.value_space == "symlog"
                                 else _ret).detach().reshape(-1)))
                    except Exception as _e:  # never into the update
                        _collect = False
                        logger.warning("PPO stats collection off: %s", _e)

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()
                _n_updates += 1
                # Schulman's k3 estimator: low-variance and non-negative,
                # unlike the naive mean(-logratio) which can go negative and
                # trip an early stop on noise.
                with torch.no_grad():
                    _kl = float(((ratio - 1.0) - _logratio).mean().item())
                self.last_approx_kl = _kl
                _mb_kl_max = max(_mb_kl_max, _kl)
                if _rollout_mode:
                    # the trust region measured where it lives: the whole
                    # rollout, every kl_check_every steps (see __init__)
                    if (self.target_kl > 0.0 and not _actor_frozen
                            and _n_updates % self.kl_check_every == 0):
                        _kl_rollout = _rollout_kl()
                        if _kl_rollout > self.target_kl:
                            _actor_frozen = True
                            _kl_stopped = True
                            _kl_trip = (_epochs_run, _n_updates)
                elif (self.target_kl > 0.0 and _kl > self.target_kl
                        and not _actor_frozen):
                    _kl_trip = (_epochs_run, _n_updates)
                    _actor_frozen = True
                    _kl_stopped = True
                    if not _use_mb:
                        # full-batch path: there is no finer granularity to
                        # continue at, so preserve the historical behaviour
                        # exactly (stop the update) rather than spending the
                        # remaining epochs on critic-only full-batch steps.
                        _stop = True
                        break
                # GRADIENT-STEP BUDGET (minibatched path only; +inf
                # otherwise). Bounds total movement per rollout so the amount
                # of learning does not swing 40x with the option mix.
                if _n_updates >= _max_updates:
                    _stop = True
                    break
            # epoch end: one more whole-rollout check if the last minibatch
            # step did not just make one
            if (_rollout_mode and self.target_kl > 0.0 and not _actor_frozen
                    and _n_updates % self.kl_check_every != 0):
                _kl_rollout = _rollout_kl()
                if _kl_rollout > self.target_kl:
                    _actor_frozen = True
                    _kl_stopped = True
                    _kl_trip = (_epochs_run, _n_updates)

        # Clear rollout buffer
        _mem_cont_n = list(self.rollout_mem_cont) if _mctx is not None else []
        self._clear_rollout()

        self.last_epochs_run = _epochs_run
        if COLLECT_STATS:
            # A failed collection publishes None (L logs null), never the
            # previous update's numbers as if they were this one's.
            self.last_update_stats = (self._final_epoch_stats(
                _st_rows, _st_vals, advantages_np, returns_np,
                int(_n_rows), int(_epochs_run)) if _collect else None)
        # actor gradient over the steps applied to it, plus where it froze
        _applied_gn = {"actor_updates_applied": len(_gn_applied),
                       "grad_norm_actor_applied_mean": None,
                       "grad_norm_actor_applied_max": None}
        if _gn_applied:
            _g = torch.stack(_gn_applied).cpu()
            _applied_gn["grad_norm_actor_applied_mean"] = float(_g.mean())
            _applied_gn["grad_norm_actor_applied_max"] = float(_g.max())
        if COLLECT_STATS and self.last_update_stats is not None:
            self.last_update_stats.update(_applied_gn)
            if _mctx is not None:
                self.last_update_stats.update({"memory": self.memory, "mem_chunks": len(_mctx[2])})
            self.last_update_stats.update({
                "kl_trip_epoch": (None if _kl_trip is None else int(_kl_trip[0])),
                "kl_trip_update": (None if _kl_trip is None else int(_kl_trip[1]))})
        # ---- WHAT THE POLICY HAS LEARNED, MEASURED (2026-10-18) ----------
        # Measurement only: no grad, no RNG, nothing written to the learner.
        _pol = {}
        if COLLECT_STATS and not self.continuous:
            try:
                _pol = self._policy_info_stats(obs, feats_t, knowledge,
                                               proprio_t, masks_t, mem_ctx=_mctx)
            except Exception as _e:              # never into the update
                logger.warning("policy info stats failed: %s", _e)
                _pol = {}
            if self.last_update_stats is not None:
                self.last_update_stats.update(_pol)
        _vcf = (self._value_clamp_hits / self._value_clamp_n
                if self._value_clamp_n else 0.0)
        self._value_clamp_hits = self._value_clamp_n = 0
        # How deterministic is the policy NOW, on the states it just trained
        # on? mean max-probability: 1.0 == one-hot == nothing left to sample.
        _max_prob = float("nan")
        try:
            with torch.no_grad():
                _f = self.actor.shared(self._augment(
                    self._feats_of(obs, feats_t),
                    knowledge, proprio_t,
                    mem=(None if _mctx is None else self._rollout_mem_out(obs, feats_t, knowledge, proprio_t, _mctx))))
                _lg = self._bound_logits(self.actor.action_head(_f), masks_t)
                if masks_t is not None:
                    _lg = _lg.masked_fill(~masks_t, -1e9)
                _pr = torch.softmax(_lg, dim=-1)
                _max_prob = float(_pr.max(dim=-1).values.mean().item())
        except Exception:
            pass

        # per-UPDATE means: with minibatching there are n_epochs * n_chunks
        # gradient steps, and dividing by n_epochs would inflate every metric
        # by the chunk count (the entropy readout drives the "<-- COLLAPSED"
        # diagnostic, so a scaled value there is actively misleading).
        _d = max(1, _n_updates)
        if self._ent_boost_left > 0:
            self._ent_boost_left -= 1              # one PPO update (segment) spent
        if self._teacher is not None:
            self._ks_left -= 1
            if self._ks_left <= 0:
                self._teacher = None               # weaned: the teacher is dropped
        self.last_distill = {"rows": float(_ds_rows), "ce": (_ds_sum / _ds_n) if _ds_n else 0.0,
                             "agree": (_ds_agree / _ds_n) if _ds_n else 0.0}
        if _ds_n:
            self.distill_stats["updates"] += 1
            self.distill_stats["rows"] += int(_ds_rows)
            self.distill_stats["ce_sum"] += _ds_sum / _ds_n
            self.distill_stats["agree_sum"] += _ds_agree / _ds_n
        return {
            "entropy_coef_eff": _ent_coef,
            "kickstart_weight": _ks_w,
            "kickstart_kl": (_ks_sum / _ks_n) if _ks_n else 0.0,
            "policy_loss": total_policy_loss / _d,
            "value_loss": total_value_loss / _d,
            "entropy": total_entropy / _d,
            "n_updates": _n_updates,
            "approx_kl": self.last_approx_kl,
            "epochs_run": _epochs_run,
            "raw_adv_std": _raw_adv_std,
            "raw_adv_absmean": _raw_adv_absmean,
            "obs_spread": _obs_spread,
            "max_prob": _max_prob,
            "rows": int(_n_rows),
            # update-rate forensics (2026-08-23): `epochs_capped` is the one
            # that matters — it says the collapse guard removed updates,
            # which reads identically to KL early-stopping without it
            "epochs_requested": int(self.last_epochs_requested),
            "epochs_capped": bool(self.last_epochs_capped),
            "rows_option": int(self.last_rows_option),
            "rows_primitive": int(self.last_rows_primitive),
            "tau_mean": float(self.last_tau_mean),
            "env_steps": int(self.last_env_steps),
            # update-budget forensics (2026-09-01). `epochs_capped` used to be
            # the only signal and it conflated three causes; these separate
            # them: kl_stopped = the policy hit its movement budget (the
            # HEALTHY stop), max_updates = the rollout's step budget ran out,
            # epochs_capped = the full-batch tiny-row guard removed updates
            # (the STARVED case). adv_clipped_frac says how often one row was
            # trying to set the sign of the whole batch.
            "kl_stopped": bool(_kl_stopped),
            "max_updates": int(_max_updates if _max_updates < 10 ** 9 else 0),
            "minibatched": bool(_use_mb),
            "adv_clipped_frac": float(_adv_clipped_frac),
            "value_space": self.value_space,
            # Fraction of value READS that hit the symlog clamp since the last
            # update. Zero is the normal reading and the clamp is a pure
            # safety net; anything non-zero means the critic is diverging and
            # is the finding, not a nuisance to tune away.
            "value_clamped_frac": _vcf,
            # trust-region forensics (2026-10-18): where the actor froze,
            # how it was measured, and the noisy per-minibatch maximum
            "kl_check": self.kl_check if _rollout_mode else "minibatch",
            "kl_trip_epoch": (None if _kl_trip is None else int(_kl_trip[0])),
            "kl_trip_update": (None if _kl_trip is None else int(_kl_trip[1])),
            "approx_kl_rollout": _kl_rollout,
            "approx_kl_mb_max": float(_mb_kl_max),
            # RES-019: the switches' effect counters and the F-4 / F-5 telemetry
            "logit_bound_mode": self.logit_bound_mode,
            # GOV-037 A2: the squashed draw's effect counters (None on buttons)
            "continuous_draw": (self.continuous_draw if self.continuous else None),
            "log_std": (self.actor.log_std.detach().cpu().tolist() if self.continuous else None),
            "action_at_bound": (float((torch.tanh(actions).abs() >= 0.96).float().mean()) if self.squashed else None),
            "adv_norm_scope": self.adv_norm_scope,
            "adv_norm_rows": _adv_norm_rows,
            "kl_pre": _kl_pre,
            "enc_grad_value_mean": (float(np.mean(_tel_gv)) if _tel_gv else None),
            "enc_grad_policy_mean": (float(np.mean(_tel_gp)) if _tel_gp else None),
            "actor_clip_bound_frac": (float(np.mean(_tel_clip)) if _tel_clip else None),
            **_applied_gn,
            "explained_variance": ((self.last_update_stats or {}).get(
                "explained_variance") if COLLECT_STATS else None),
            "clip_frac": ((self.last_update_stats or {}).get("clip_frac")
                          if COLLECT_STATS else None),
            **_pol,
            # GOV-036 effect counters (absent under memory 'none')
            **({"memory": self.memory, "mem_chunks": len(_mctx[2]),
                "mem_rows_cont": int(sum(_mem_cont_n))} if _mctx is not None else {}),
        }

    # ---- rollout-wide policy reads (no grad, no RNG) ----------------------
    def _split_half_stats(self, feats_t, obs, knowledge, proprio_t, masks_t, actions, advantages, streams_np, values_np, returns_np,
                          lr: float = 0.01, cap: int = 2048, mem_ctx=None) -> Dict[str, float]:
        """WP-30, ASS-027 M-07, M-08. Can two independent halves of a rollout agree on what to prefer? Streams are split by stream index mod 3:
        two folds each drive ONE detached policy-gradient step on a COPY of the actor, the third fold's states measure the change. Neither copy
        is kept, and no RNG is drawn, so the live update is untouched. Also the critic's explained variance BEFORE this update's fit: the
        logged EV is read on rows being fitted, and ASS-003 found that no reassurance about action differences."""
        import copy
        fold = torch.as_tensor(np.asarray(streams_np) % 3, device=advantages.device)
        rows = {k: torch.nonzero(fold == k).reshape(-1) for k in range(3)}
        if min(len(v) for v in rows.values()) < 8:
            return {}
        mem_all = None if mem_ctx is None else self._rollout_mem_out(obs, feats_t, knowledge, proprio_t, mem_ctx)

        def inputs(ix):
            ix = ix[:: max(1, len(ix) // cap)][:cap]
            with torch.no_grad():
                f = self._feats_of(obs[ix], None if feats_t is None else feats_t[ix])
                a = self._augment(f, None if knowledge is None else knowledge[ix], None if proprio_t is None else proprio_t[ix],
                                  mem=None if mem_all is None else mem_all[ix])
            return ix, a.detach(), (None if masks_t is None else masks_t[ix])

        def logits_of(actor, aug, m):
            lg = self._bound_logits(actor.action_head(actor.shared(aug)), m)
            return lg if m is None else lg.masked_fill(~m, -1e9)
        _, probe, pm = inputs(rows[2])
        with torch.no_grad():
            base = logits_of(self.actor, probe, pm)
        deltas = []
        for k in (0, 1):
            ix, aug, m = inputs(rows[k])
            actor = copy.deepcopy(self.actor)
            logp = torch.log_softmax(logits_of(actor, aug, m), dim=-1).gather(-1, actions[ix].reshape(-1, 1)).reshape(-1)
            loss = -(logp * advantages[ix].detach()).mean()
            grads = torch.autograd.grad(loss, list(actor.parameters()), allow_unused=True)
            with torch.no_grad():
                for p, g in zip(actor.parameters(), grads):
                    if g is not None:
                        p.add_(g, alpha=-lr)
                d = logits_of(actor, probe, pm) - base
                valid = torch.ones_like(d, dtype=torch.bool) if pm is None else pm
                d = (d - (d * valid).sum(-1, keepdim=True) / valid.sum(-1, keepdim=True).clamp_min(1)) * valid
                deltas.append(d)

        def corr(a, b):
            a, b = a - a.mean(), b - b.mean()
            den = float(a.norm() * b.norm())
            return float((a * b).sum()) / den if den > 1e-12 else 0.0
        valid = torch.ones_like(deltas[0], dtype=torch.bool) if pm is None else pm
        var_ret = float(np.var(returns_np))
        out = {"split_half_r": corr(deltas[0][valid], deltas[1][valid]),
               "split_half_mean_pref_r": corr(deltas[0].mean(0), deltas[1].mean(0)),
               "ev_before_fit": (1.0 - float(np.var(returns_np - values_np)) / var_ret) if var_ret > 1e-12 else 0.0}
        out.update(self._split_half_repaired(inputs, logits_of, advantages, actions, streams_np, corr, lr))
        return out

    def _split_half_repaired(self, inputs, logits_of, advantages, actions, streams_np, corr, lr: float, repeats: int = 6) -> Dict[str, float]:
        """IMP-01 (RES-015 PF-07). Each fold's advantages are centred on that fold's own mean, so a fold on a good stretch does not push toward its action histogram. The
        logit change is split into a per-action mean (`mean_r`: "prefer this button everywhere") and what is left per state (`state_r`: "prefer this button HERE"), and
        they are reported apart. Six stream partitions, from a local generator so no RNG moves, give the median and the range. `null_state_r` repeats it with advantages
        shuffled inside each fold, which is the value this measure reads when there is nothing to agree on."""
        import copy
        rng = np.random.default_rng(int(len(streams_np)))
        uniq = np.unique(streams_np)
        if len(uniq) < 3:
            return {}

        def one(folds, shuffle):
            ix2, probe, pm = inputs(torch.nonzero(folds == 2).reshape(-1))
            with torch.no_grad():
                base = logits_of(self.actor, probe, pm)
            ds = []
            for k in (0, 1):
                ix, aug, m = inputs(torch.nonzero(folds == k).reshape(-1))
                adv = advantages[ix].detach()
                adv = adv - adv.mean()
                if shuffle:
                    adv = adv[torch.as_tensor(rng.permutation(len(adv)), device=adv.device)]
                actor = copy.deepcopy(self.actor)
                logp = torch.log_softmax(logits_of(actor, aug, m), dim=-1).gather(-1, actions[ix].reshape(-1, 1)).reshape(-1)
                grads = torch.autograd.grad(-(logp * adv).mean(), list(actor.parameters()), allow_unused=True)
                with torch.no_grad():
                    for p, g in zip(actor.parameters(), grads):
                        if g is not None:
                            p.add_(g, alpha=-lr)
                    d = logits_of(actor, probe, pm) - base
                    valid = torch.ones_like(d, dtype=torch.bool) if pm is None else pm
                    ds.append((d - (d * valid).sum(-1, keepdim=True) / valid.sum(-1, keepdim=True).clamp_min(1)) * valid)
            valid = torch.ones_like(ds[0], dtype=torch.bool) if pm is None else pm
            means = [d.mean(0, keepdim=True) for d in ds]
            return corr(means[0].reshape(-1), means[1].reshape(-1)), corr((ds[0] - means[0])[valid], (ds[1] - means[1])[valid])

        mean_r, state_r, null_r = [], [], []
        for _ in range(repeats):
            perm = rng.permutation(uniq)
            fold_of = {int(s): i % 3 for i, s in enumerate(perm)}
            folds = torch.as_tensor([fold_of[int(s)] for s in streams_np], device=advantages.device)
            if min(int((folds == k).sum()) for k in range(3)) < 8:
                continue
            m, s = one(folds, False)
            mean_r.append(m)
            state_r.append(s)
            null_r.append(one(folds, True)[1])
        if not state_r:
            return {}
        return {"sh_mean_r": float(np.median(mean_r)), "sh_state_r": float(np.median(state_r)), "sh_state_r_lo": float(np.min(state_r)), "sh_state_r_hi": float(np.max(state_r)),
                "sh_null_state_r": float(np.median(null_r))}

    def _critic_heldout_stats(self, rewards, dones, taus, streams_np, values_np, horizon_mult: float = 3.0) -> Dict[str, float]:
        """IMP-02 (RES-015 PF-08). Can the critic predict what actually came next? Values are from act time, so these rows are in no earlier fit. The target is the discounted sum of
        REWARD only, with no value in it, so it cannot agree with the critic by construction. A row counts only if its episode ended inside the rollout or at least 3 / (1 - gamma)
        decisions follow, where the sum is within 5 % of complete. `critic_mc_within_r` removes each stream's mean, because a stream on an easier map can raise r by itself."""
        gamma = float(self.gamma)
        H = int(round(horizon_mult / max(1e-6, 1.0 - gamma)))
        vs, gs, ws = [], [], []
        for s in np.unique(streams_np):
            ix = np.flatnonzero(streams_np == s)
            r, d, v = np.asarray(rewards)[ix], np.asarray(dones)[ix], np.asarray(values_np)[ix]
            t = np.ones_like(r) if taus is None else np.asarray(taus)[ix]
            n = len(ix)
            G = np.zeros(n)
            g, to_done = 0.0, None
            keep = np.zeros(n, dtype=bool)
            for i in range(n - 1, -1, -1):
                if d[i]:
                    g, to_done = 0.0, 0
                g = float(r[i]) + gamma ** float(t[i]) * g
                G[i] = g
                keep[i] = to_done is not None or (n - 1 - i) >= H
            if keep.sum() >= 8:
                vs.append(v[keep])
                gs.append(G[keep])
                ws.append(gs[-1] - gs[-1].mean())
                ws[-1] = np.stack([vs[-1] - vs[-1].mean(), ws[-1]])
        if not vs:
            return {}
        V, G = np.concatenate(vs), np.concatenate(gs)
        W = np.concatenate(ws, axis=1)

        def r_of(a, b):
            return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-9 and np.std(b) > 1e-9 else 0.0
        var = float(np.var(G))
        return {"critic_mc_r": r_of(V, G), "critic_mc_within_r": r_of(W[0], W[1]), "critic_mc_ev": (1.0 - float(np.var(G - V)) / var) if var > 1e-12 else 0.0, "critic_mc_rows": float(len(G))}

    def _rollout_mem_out(self, obs, feats_t, knowledge, proprio_t, mem_ctx,
                         chunk: int = 2048) -> torch.Tensor:
        """GOV-036: the memory output (N, H) of every rollout row, re-run chunk by chunk from the stored states (the
        same path the update trains through). No grad."""
        n = int(obs.shape[0]) if feats_t is None else int(feats_t.shape[0])
        rows = []
        with torch.no_grad():
            for i in range(0, n, chunk):
                sl = slice(i, i + chunk)
                _f = self._feats_of(None if obs is None else obs[sl], None if feats_t is None else feats_t[sl])
                rows.append(self._augment_base(_f, None if knowledge is None else knowledge[sl],
                                               None if proprio_t is None else proprio_t[sl]))
            return self._mem_rollout(torch.cat(rows, dim=0), mem_ctx)

    def _rollout_logp(self, obs, feats_t, knowledge, proprio_t, masks_t,
                      chunk: int = 2048, mem_ctx=None, taken=None) -> torch.Tensor:
        """log pi(.|s) for every rollout row, exactly as train_step builds it
        (stored latent / encoded obs, knowledge, proprio, bounded, masked).
        Shape (N, A). `mem_ctx` (memory 'lstm'): the rows' memory through the
        chunk path. Continuous: `taken` holds the stored draws; the result is their log-density, shape (N,)."""
        out = []
        n = int(obs.shape[0]) if feats_t is None else int(feats_t.shape[0])
        mem_all = (None if mem_ctx is None
                   else self._rollout_mem_out(obs, feats_t, knowledge, proprio_t, mem_ctx, chunk))
        with torch.no_grad():
            for i in range(0, n, chunk):
                sl = slice(i, i + chunk)
                _f = self._feats_of(None if obs is None else obs[sl],
                                    None if feats_t is None else feats_t[sl])
                a = self._augment(_f, None if knowledge is None else knowledge[sl],
                                  None if proprio_t is None else proprio_t[sl],
                                  mem=None if mem_all is None else mem_all[sl])
                if self.continuous:
                    d = torch.distributions.Normal(self.actor.mean_head(self.actor.shared(a)), self.actor.log_std.exp())
                    out.append(d.log_prob(taken[sl]).sum(-1))
                    continue
                m = None if masks_t is None else masks_t[sl]
                lg = self._bound_logits(self.actor.action_head(self.actor.shared(a)), m)
                if m is not None:
                    lg = lg.masked_fill(~m, -1e9)
                out.append(torch.log_softmax(lg, dim=-1))
        return torch.cat(out, dim=0)

    @staticmethod
    def _info_from_probs(p: torch.Tensor, masks: Optional[torch.Tensor]) -> Dict[str, float]:
        """I(S;A) of a policy on a set of states (rows of p).

        cond = mean_s H(pi(.|s)); marg = H(mean_s pi(.|s)); I = marg - cond.
        Rows are grouped by their valid-action set (pi only competes inside
        it) and the groups weighted by row count; both entropies are also
        reported normalised by ln(#valid). I > 0 means the action depends on
        the state; a policy that plays the same (even non-uniform)
        distribution everywhere has I = 0."""
        n = int(p.shape[0])
        if n == 0:
            return {}
        if masks is None:
            groups = [(torch.ones(n, dtype=torch.bool, device=p.device),
                       int(p.shape[1]))]
        else:
            uniq, inv = torch.unique(masks.to(torch.uint8), dim=0,
                                     return_inverse=True)
            groups = [(inv == g, int(uniq[g].sum().item()))
                      for g in range(int(uniq.shape[0]))]
        c = mg = cn = mn = nv = 0.0
        for sel, nvalid in groups:
            q = p[sel].clamp_min(1e-12)
            w = float(sel.sum().item()) / n
            h_c = float((-(q * q.log()).sum(-1)).mean().item())
            pm = q.mean(0)
            h_m = float(-(pm * pm.log()).sum().item())
            lnv = float(np.log(max(2, nvalid)))
            c += w * h_c
            mg += w * h_m
            cn += w * h_c / lnv
            mn += w * h_m / lnv
            nv += w * nvalid
        return {"cond_entropy": c, "marg_entropy": mg,
                "mutual_info": mg - c,
                "cond_entropy_norm": cn, "marg_entropy_norm": mn,
                "n_valid_mean": nv}

    def _policy_info_stats(self, obs, feats_t, knowledge, proprio_t,
                           masks_t, mem_ctx=None) -> Dict[str, Any]:
        """Per-update policy readouts (measurement only, see train_step):
        the rollout's I(S;A) and valid-action-normalised entropy, plus a
        FIXED probe captured at the process's first update — up to 1024
        rows chosen by stride (no RNG) — re-read every update:
        probe_mutual_info, probe_cond_entropy_norm and probe_kl_from_first =
        mean KL(pi_first || pi_now). Nothing here is persisted."""
        lp = self._rollout_logp(obs, feats_t, knowledge, proprio_t, masks_t, mem_ctx=mem_ctx)
        out = self._info_from_probs(lp.exp(), masks_t)
        n = int(lp.shape[0])
        if self._probe is None and n > 0:
            # a latent row is ~KB; a raw pixel row is 196 KB, so a policy
            # that reads pixels keeps a smaller probe
            cap = 1024 if (feats_t is not None and self.arch != "hybrid") else 128
            k = max(1, n // cap)
            idx = torch.arange(0, n, k, device=lp.device)[:cap]
            self._probe = {
                "obs": (obs[idx].detach().clone() if (feats_t is None or self.arch == "hybrid") else None),
                "feats": (None if feats_t is None else feats_t[idx].detach().clone()),
                "knowledge": (None if knowledge is None else knowledge[idx].detach().clone()),
                "proprio": (None if proprio_t is None else proprio_t[idx].detach().clone()),
                "masks": (None if masks_t is None else masks_t[idx].detach().clone()),
                "logp0": lp[idx].detach().clone(),
            }
            if mem_ctx is not None:
                # GOV-036: each probe row reads ONE memory step from its own stored state, the first reading included
                _pi = idx.cpu().numpy()
                self._probe["mem"] = (mem_ctx[0][idx].clone(), mem_ctx[1][idx].clone(),
                                      [np.asarray([i]) for i in range(len(_pi))])
                self._probe["logp0"] = self._rollout_logp(
                    self._probe["obs"], self._probe["feats"], self._probe["knowledge"], self._probe["proprio"],
                    self._probe["masks"], mem_ctx=self._probe["mem"]).detach().clone()
        pr = self._probe
        if pr is not None:
            try:
                plp = self._rollout_logp(pr["obs"], pr["feats"], pr["knowledge"],
                                         pr["proprio"], pr["masks"], mem_ctx=pr.get("mem"))
                pi = self._info_from_probs(plp.exp(), pr["masks"])
                p0 = pr["logp0"]
                kl0 = float((p0.exp() * (p0 - plp)).sum(-1).mean().item())
                out.update({"probe_mutual_info": pi.get("mutual_info"),
                            "probe_cond_entropy_norm": pi.get("cond_entropy_norm"),
                            "probe_kl_from_first": kl0,
                            "probe_rows": int(p0.shape[0])})
            except Exception as _e:
                # a probe whose shapes no longer fit (e.g. a resize between
                # updates in one process) is dropped, never fatal
                logger.warning("policy probe dropped: %s", _e)
                self._probe = None
        return out

    def _final_epoch_stats(self, rows, vals, adv_np, ret_np,
                           n_samples: int, epochs: int):
        """Reduce the final epoch's per-minibatch stat tensors to plain
        floats. ONE device sync (the .tolist()). Never raises."""
        try:
            lr = float(self.optimizer.param_groups[0].get("lr", float("nan")))
        except Exception:
            lr = float("nan")
        out = {
            "policy_loss": None, "value_loss": None, "entropy": None,
            "approx_kl": None, "clip_frac": None, "explained_variance": None,
            "grad_norm": None, "grad_norm_actor": None,
            "grad_norm_critic": None, "grad_norm_clipped": None,
            "lr": lr,
            # Raw (pre-normalisation) advantages: the normalised ones are
            # ~0/1 by construction and carry no information.
            "adv_mean": float(np.mean(adv_np)) if len(adv_np) else None,
            "adv_std": float(np.std(adv_np)) if len(adv_np) else None,
            "ret_mean": float(np.mean(ret_np)) if len(ret_np) else None,
            "n_samples": int(n_samples), "epochs": int(epochs),
            "minibatches": int(len(rows)),
        }
        if not rows:
            return out
        try:
            k = len(rows)
            with torch.no_grad():
                pred = torch.cat([v[0] for v in vals]).float()
                targ = torch.cat([v[1] for v in vals]).float()
                payload = torch.cat([torch.stack(rows).reshape(-1),
                                     pred, targ]).cpu()
            flat = payload.numpy()                         # the one sync
            m = flat[:k * 7].reshape(k, 7).astype(np.float64)
            n = pred.numel()
            p_np = flat[k * 7:k * 7 + n]
            t_np = flat[k * 7 + n:k * 7 + 2 * n]
            gn = np.sqrt(m[:, 5] ** 2 + m[:, 6] ** 2)  # global norm
            clipped = int(np.sum((m[:, 5] > 0.5) | (m[:, 6] > 0.5)))
            out.update({
                "policy_loss": float(m[:, 0].mean()),
                "value_loss": float(m[:, 1].mean()),
                "entropy": float(m[:, 2].mean()),
                "approx_kl": float(m[:, 3].mean()),
                "clip_frac": float(m[:, 4].mean()),
                "explained_variance": explained_variance(p_np, t_np),
                "grad_norm": float(gn.mean()),
                "grad_norm_actor": float(m[:, 5].mean()),
                "grad_norm_critic": float(m[:, 6].mean()),
                # Minibatch steps in the final epoch whose pre-clip norm
                # (actor or critic group) exceeded max_norm=0.5.
                "grad_norm_clipped": clipped,
            })
        except Exception as e:
            logger.warning("PPO stats reduction failed: %s", e)
        return out

    def _ta_segment_advantages(self, rewards: np.ndarray, dones: np.ndarray, streams: np.ndarray, ages: np.ndarray):
        """RES-015 IMP-49, TA-GRPO adapted (arXiv 2611.18397, miHoYo 2026): the actor's advantage with NO critic.

        Each stream's rows are cut into SEGMENTS of `ta_segment` decisions of one life (a segment starts where the life-age bin
        age // segment changes, or a new life begins). A segment's score R is SkyBot's own pay summed from its first decision over
        `ta_horizon` decisions, stopping at the life's end (the game's own end-of-life flag; nothing else is read). A segment whose
        horizon runs past the rollout's last row of its stream, with the life still going, is NOT scored (no fake score).

        GROUP = segments that began at the same LIFE AGE (bin age // segment, the last bin `ta_bins - 1` holding every older one),
        pooled over every stream of this rollout plus up to `ta_history` earlier scores of that bin. The paper's groups start from
        the same game state, reached by restarting a scenario; a lifelong body cannot restart, so age since birth is the universal
        stand-in, and its group mean is an age-indexed Monte Carlo baseline, not a same-state one (stated in RES-015 IMP-49).
        A segment's advantage is (R - group mean) / group std, given to each of its rows (uniform temporal weights, mean one). A
        group with fewer than `ta_min_group` members, or no spread, scores nothing. Returns (advantage per row, valid per row)."""
        n = len(rewards)
        adv = np.zeros(n, dtype=np.float64)
        valid = np.zeros(n, dtype=bool)
        L, H = self.ta_segment, self.ta_horizon
        segs = []                                    # (rows, bin, score or None)
        for s in np.unique(streams):
            ix = np.flatnonzero(streams == s)
            start = 0
            while start < len(ix):
                a0 = int(ages[ix[start]])
                end = start + 1
                while (end < len(ix) and int(ages[ix[end]]) == int(ages[ix[end - 1]]) + 1
                       and int(ages[ix[end]]) // L == a0 // L):
                    end += 1
                score, k = 0.0, start
                while k < len(ix) and k - start < H:
                    score += float(rewards[ix[k]])
                    if dones[ix[k]] > 0.5:
                        break
                    k += 1
                # review 2026-11-21: scored only when the WHOLE horizon window lies inside this rollout, so a segment near the
                # rollout's end is never scored just because it died (that censoring biased scores toward dying, the measure)
                complete = start + H <= len(ix)
                segs.append((ix[start:end], min(a0 // L, self.ta_bins - 1), score if complete else None))
                start = end
        by_bin: Dict[int, list] = {}
        for _, b, sc in segs:
            if sc is not None:
                by_bin.setdefault(b, []).append(sc)
        scored = flat = 0
        gsum = 0.0
        for rows, b, sc in segs:
            if sc is None:
                continue
            pool = by_bin[b] + list(self._ta_hist.get(b, ()))
            if len(pool) < self.ta_min_group:
                continue
            mu, sd = float(np.mean(pool)), float(np.std(pool))
            gsum += len(pool)
            if sd > 1e-8:
                valid[rows] = True
                adv[rows] = (sc - mu) / sd
                scored += 1
            else:
                flat += 1                                # a group with no spread teaches nothing: not counted as working
        if self.ta_history > 0:
            import collections
            for b, v in by_bin.items():
                h = self._ta_hist.setdefault(b, collections.deque(maxlen=self.ta_history))
                h.extend(v)
        n_seg = len(segs)
        self.last_ta = {"rows": float(n), "rows_valid_frac": float(valid.mean()) if n else 0.0, "segments": float(n_seg),
                        "segments_scored": float(scored), "segments_flat": float(flat),
                        "group_n_mean": gsum / max(1, scored + flat), "adv_raw_std": float(adv[valid].std()) if valid.any() else 0.0}
        if self.ta_stats is not None:
            st = self.ta_stats
            st["updates"] += 1
            st["rows"] += int(n)
            st["rows_valid"] += int(valid.sum())
            st["segments"] += n_seg
            st["segments_scored"] += scored
            st["segments_flat"] += flat
            st["group_n_sum"] += gsum
        logger.info("policy/ta_grpo: %s", " ".join(f"{k}={v:.4f}" for k, v in sorted(self.last_ta.items())))
        return adv, valid

    def _compute_gae(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        taus=None,
        last_value: float = 0.0,
        streams=None,
    ) -> np.ndarray:
        """
        Generalized Advantage Estimation (GAE).

        Balances bias vs. variance in advantage estimation:
        - lambda=1: high variance, low bias (Monte Carlo-like)
        - lambda=0: low variance, high bias (TD-like)
        - lambda=0.95: good balance (standard choice)

        MULTI-STREAM (2026-09-01): when `streams` is given, rows are grouped
        by stream and the recursion below runs INDEPENDENTLY per group, in
        that group's own chronological order, with that stream's own
        bootstrap from `last_value`. The advantage trace is a statement
        about one trajectory's future; running it over interleaved bodies
        would credit env 0's reward to env 1's action and vice versa — the
        rows are adjacent in a list, not in time. Results are scattered back
        to the original row positions so every other array stays aligned.

        `streams=None` (or a single distinct stream) takes the original
        single-pass path unchanged.
        """
        if streams is not None:
            _st = np.asarray(streams)
            _uniq = np.unique(_st)
            if len(_uniq) > 1:
                out = np.zeros_like(rewards)
                _lv = last_value if isinstance(last_value, dict) else {}
                for s in _uniq:
                    _m = np.flatnonzero(_st == s)
                    _bv = (float(_lv.get(int(s), 0.0)) if _lv
                           else (float(last_value) if int(s) == 0 else 0.0))
                    out[_m] = self._compute_gae(
                        rewards[_m], values[_m], dones[_m],
                        taus=None if taus is None else taus[_m],
                        last_value=_bv, streams=None)
                return out
        if isinstance(last_value, dict):
            last_value = float(last_value.get(0, 0.0))
        # SMDP form (Sutton-Precup-Singh): decision t spanned tau_t env
        # steps and stored the ONLINE-ACCUMULATED discounted reward
        # R_t = sum over i<tau of gamma^i * r_(t+i). Bootstrapping uses
        # gamma^tau, and the GAE trace compounds (gamma*lambda)^tau so the
        # estimator's credit horizon stays fixed in PRIMITIVE time as the
        # option mix drifts. taus all-ones is arithmetically identical to
        # the shipped recursion (regression-anchored in the options smoke).
        if taus is None:
            taus = np.ones_like(rewards)
        advantages = np.zeros_like(rewards)
        last_advantage = 0.0

        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                # bootstrap: 0.0 on the episodic path (the last transition is a
                # real terminal, and (1-dones[t]) zeroes it anyway) -> BYTE-
                # IDENTICAL. In a lifelong segment that ends mid-trajectory,
                # the loop passes V(s_last) so the advantage trace is unbiased.
                next_value = float(last_value)
            else:
                next_value = values[t + 1]

            g_tau = self.gamma ** taus[t]
            gl_tau = (self.gamma * self.gae_lambda) ** taus[t]
            delta = rewards[t] + g_tau * next_value * (1 - dones[t]) - values[t]
            advantages[t] = (delta
                             + gl_tau * (1 - dones[t]) * last_advantage)
            last_advantage = advantages[t]

        return advantages

    def get_state_dict(self) -> Dict:
        """Get policy weights for saving to skill bank. Conv policies carry
        the encoder + an explicit arch marker so a loader can never confuse
        the two families by accident."""
        sd = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            # WHICH SPACE THE CRITIC SPEAKS (2026-09-01). Absent = a
            # pre-symlog checkpoint. Reading a linear head as symlog is wrong
            # by e^|v| and would look like a plausible value function rather
            # than a broken one, which is exactly the kind of silent
            # mis-scaling this project keeps paying for.
            "value_space": self.value_space,
        }
        if self.continuous:
            sd["continuous_draw"] = self.continuous_draw       # the same numbers mean other movements under another draw
        if self.conditioner is not None:
            sd["conditioner"] = self.conditioner.state_dict()
        if self.arch == "hybrid":
            # ASS-037 3.6: the policy's own conv + latent LayerNorm (one module, `encoder`); a skill copy is
            # self-contained for the frame half and reads the LIVE latent for the other, as an rssm skill does.
            # enc_dim = PERCEPTION width (conv + latent), the meaning the skill registry and option binding use.
            sd["encoder"] = self.encoder.state_dict()
            sd["arch"] = "hybrid"
            sd["enc_dim"] = int(self.percept_dim)
            sd["hybrid"] = {"conv_dim": int(self.encoder.conv_dim),
                            "latent_dim": int(self.encoder.latent_dim),
                            "latent": bool(self.encoder.use_latent),
                            "latent_dropout": float(self.encoder.latent_dropout)}
        elif self.encoder is not None:
            sd["encoder"] = self.encoder.state_dict()
            sd["arch"] = "conv"
            sd["enc_dim"] = int(self.enc_dim)
        elif self.arch == "wm" and self._shared_encoder is not None:
            # SNAPSHOT the shared encoder into the skill. The LIVE system has
            # exactly one encoder (that is the whole point), but a stored skill
            # has to be self-contained: it is loaded into a frozen option slot
            # possibly runs after the world model has moved on, and must keep
            # seeing what it saw when it was competent. ~3.6 MB, against the
            # ~116 MB a flat skill spent on three untrained pixel layers.
            sd["encoder"] = self._shared_encoder.state_dict()
            sd["arch"] = "wm"
            sd["enc_dim"] = int(self.enc_dim)
        elif self.arch == "rssm":
            # RSSM POLICIES MUST MARK THEMSELVES (fix 2026-09-02).
            # arch="rssm" has no `self.encoder` (it reads RSSM latents) and is
            # not "wm", so it fell through BOTH branches above and produced a
            # state dict with no `arch` key at all. Two failures followed, both
            # silent until something tried to use a skill:
            #   * load_state_dict defaults a missing marker to "flat", so
            #     "flat" != "rssm" raised `policy arch mismatch` — an rssm
            #     policy could not even reload its OWN weights;
            #   * skill_bank.save_skill derives arch from this marker, so every
            #     minted skill was registered arch='flat', and _bind reads the
            #     registry and refuses the skill. With arch: rssm live that
            #     disables skills-as-options entirely, with no error at mint
            #     time — the skill banks fine and is simply never invokable.
            # NOTE no encoder snapshot, unlike "wm": an rssm skill reads the
            # LIVE world model's latents, so there is nothing self-contained to
            # store. That makes it dependent on a world model that keeps
            # training — a real property of this arch, not an oversight.
            sd["arch"] = "rssm"
            sd["enc_dim"] = int(self.enc_dim)
        if self.mem_lstm is not None:
            # GOV-036: the memory's weights and its width (a skill copy reads the width to append zero columns)
            sd["memory"] = {"kind": self.memory, "hidden": int(self.mem_hidden)}
            sd["memory_lstm"] = self.mem_lstm.state_dict()
        return sd

    def _mem_adopt(self, state_dict: Dict, what: str) -> Dict:
        """GOV-036 R-8: make a stored policy fit this one's memory layout, BEFORE any copy.
        live 'none': a stored memory policy is refused. live 'lstm' and a stored policy without memory: its first
        actor/critic layers gain ZERO columns for the memory (so it computes exactly what it did) and the LSTM stays
        fresh. Returns the (possibly widened) copy; never mutates the argument."""
        stored = (state_dict.get("memory") or {}).get("kind", "none")
        if self.mem_lstm is None:
            if stored != "none":
                raise ValueError(f"{what}: stored policy has memory {stored!r}, live has none — refusing before any copy")
            return state_dict
        if stored == "none":
            sd = dict(state_dict)
            for part, key in (("actor", "shared.0.weight"), ("critic", "net.0.weight")):
                if isinstance(sd.get(part), dict) and key in sd[part]:
                    W = sd[part][key]
                    if W.dim() == 2 and int(W.shape[1]) == self.base_input_dim:
                        sd[part] = dict(sd[part])
                        sd[part][key] = torch.cat([W, W.new_zeros(W.shape[0], self.mem_hidden)], dim=1)
            return sd
        if stored != self.memory or int((state_dict.get("memory") or {}).get("hidden", -1)) != self.mem_hidden:
            raise ValueError(f"{what}: stored memory {state_dict.get('memory')} live {self.memory}/{self.mem_hidden} — "
                             f"refusing before any copy")
        return state_dict

    def _mem_load(self, state_dict: Dict) -> str:
        """Load the stored LSTM if present (shapes checked by torch); absent = fresh."""
        if self.mem_lstm is None:
            return "none"
        if isinstance(state_dict.get("memory_lstm"), dict):
            self.mem_lstm.load_state_dict(state_dict["memory_lstm"])
            return "loaded"
        return "fresh"

    def load_state_dict(self, state_dict: Dict) -> None:
        """Load policy weights from skill bank.

        ARCH GUARD FIRST (2026-07-26): a flat sd loaded into a conv policy
        (or vice versa) must raise BEFORE any submodule load starts — torch
        >= 2.6 copies matching params before raising on the first mismatch,
        so a late failure leaves a franken-policy. The caller's snapshot/
        restore guard handles the raise; this makes the raise happen at
        param zero. Shape mismatches (knowledge_dim drift) still raise from
        the submodule loads and are handled the same way."""
        # arch="wm" also ships an "encoder" (a snapshot of the shared world
        # model encoder), so the family test is "does this sd carry an
        # encoder" vs "does this policy read encoded features" — NOT
        # `self.encoder is not None`, which is None for wm by design.
        sd_arch = state_dict.get("arch", "conv" if "encoder" in state_dict
                                 else "flat")
        live_encoded = (self.encoder is not None) or (self.arch == "wm")
        if ("encoder" in state_dict) != live_encoded or sd_arch != self.arch:
            raise ValueError(
                f"policy arch mismatch: stored={sd_arch} live={self.arch} "
                f"— refusing before any partial copy")
        self._check_hybrid_layout(state_dict, "policy load")
        self._check_draw(state_dict, "policy load")
        state_dict = self._mem_adopt(state_dict, "policy load")
        if self.mem_lstm is not None and isinstance(state_dict.get("memory_lstm"), dict):
            self.mem_lstm.load_state_dict(state_dict["memory_lstm"])    # before the heads: a bad shape changes nothing
        self.actor.load_state_dict(state_dict["actor"])
        # ---- VALUE-SPACE MIGRATION (2026-09-01) --------------------------
        # A checkpoint with no `value_space` marker holds a critic trained on
        # RAW returns. Loading it into a symlog policy would silently
        # mis-scale every value by e^|v| — the bootstrap, the advantages and
        # every option's stored value at once — and it would look like a
        # working value function, not a broken one.
        #
        # RE-INITIALISE rather than fall back. The alternative (keep the head
        # linear for the rest of that run) is safe but means the live brain
        # never gets the fix, which is the same as not shipping it. The
        # critic is the single most re-learnable module in the stack — two
        # linear layers refit within a few thousand updates — while the
        # actor, the conditioner and the world-model perception it reads are
        # all preserved untouched. Weigh that against what the linear head is
        # actually worth here: it has been fitting a target that spans 1e-3
        # to 1.7e2 with one gradient step per five minutes.
        _sd_space = state_dict.get("value_space")
        if _sd_space == self.value_space:
            self.critic.load_state_dict(state_dict["critic"])
        else:
            logger.warning(
                "critic value_space mismatch (stored=%s live=%s) — the value "
                "HEAD is re-initialised; actor/conditioner/encoder are loaded "
                "unchanged. Expect value_loss to be large for the first few "
                "updates while V refits; nothing else is lost.",
                _sd_space or "linear(pre-2026-09-01)", self.value_space)
        if self.conditioner is not None and "conditioner" in state_dict:
            self.conditioner.load_state_dict(state_dict["conditioner"])
        if self.encoder is not None:
            self.encoder.load_state_dict(state_dict["encoder"])
        # wm: the stored encoder snapshot is deliberately NOT loaded into the
        # shared module. Writing a skill's frozen perception back into the
        # live world model would let an old skill overwrite the agent's
        # current eyes — the encoder belongs to the world model, and only
        # prediction is allowed to change it.


# ---------------------------------------------------------------------------
# Dream Actor-Critic (latent-space policy for imagination-based training)
# ---------------------------------------------------------------------------

class DreamActorCritic(nn.Module):
    """
    Latent-space actor-critic trained on imagined trajectories (DreamerV3-style).

    Instead of training on real transitions (like PPO above), this trains on
    thousands of "dreamed" trajectories generated by the world model. One real
    environment step can generate many imagined training steps, making this
    massively more sample-efficient.

    Architecture:
      - Actor: latent_state → action distribution
      - Critic: latent_state → scalar value estimate
      - Slow target critic: EMA copy for stable lambda-return targets

    Training loop (called from DevelopmentalAI._dream_train_policy):
      1. Sample posterior states from replay buffer via world model
      2. Imagine H-step trajectory using this actor + world model dynamics
      3. Predict rewards/continues at each imagined step
      4. Compute lambda-returns from imagined rewards
      5. Actor: maximize lambda-returns via REINFORCE
      6. Critic: predict lambda-returns via MSE
    """

    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        hidden_dim: int = 400,
        continuous: bool = False,
        actor_lr: float = 3e-5,
        critic_lr: float = 3e-5,
        gamma: float = 0.997,
        lambda_: float = 0.95,
        entropy_scale: float = 3e-4,
        target_ema: float = 0.98,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.continuous = continuous
        self.gamma = gamma
        self.lambda_ = lambda_
        self.entropy_scale = entropy_scale
        self.target_ema = target_ema

        # ---- Actor network ----
        self.actor_net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
        )
        if continuous:
            self.actor_mean = nn.Linear(hidden_dim, action_dim)
            self.actor_log_std = nn.Parameter(torch.zeros(action_dim))
        else:
            self.actor_head = nn.Linear(hidden_dim, action_dim)

        # ---- Critic network ----
        self.critic_net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )

        # ---- Slow target critic (EMA for stable training) ----
        self.target_net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.target_net.load_state_dict(self.critic_net.state_dict())
        for p in self.target_net.parameters():
            p.requires_grad = False

        # ---- Separate optimizers (DreamerV3-style) ----
        actor_params = list(self.actor_net.parameters())
        if continuous:
            actor_params += list(self.actor_mean.parameters()) + [self.actor_log_std]
        else:
            actor_params += list(self.actor_head.parameters())
        self.actor_optimizer = torch.optim.Adam(actor_params, lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(
            self.critic_net.parameters(), lr=critic_lr
        )

    def _update_target(self):
        """Exponential moving average update of target critic."""
        for p, tp in zip(self.critic_net.parameters(), self.target_net.parameters()):
            tp.data.lerp_(p.data, 1.0 - self.target_ema)

    def get_action_dist(self, latent: torch.Tensor):
        """Get action distribution from latent state."""
        features = self.actor_net(latent)
        if self.continuous:
            mean = self.actor_mean(features)
            std = self.actor_log_std.exp().expand_as(mean)
            return torch.distributions.Normal(mean, std)
        else:
            logits = self.actor_head(features)
            return torch.distributions.Categorical(logits=logits)

    def select_action(self, latent: torch.Tensor) -> Tuple[Any, Dict[str, float]]:
        """Select action for real environment interaction from RSSM latent."""
        with torch.no_grad():
            dist = self.get_action_dist(latent)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            if self.continuous:
                log_prob = log_prob.sum(-1)
            value = self.critic_net(latent).squeeze(-1)

        if self.continuous:
            return action.squeeze(0).cpu().numpy(), {
                "log_prob": log_prob.item(),
                "value": value.item(),
            }
        else:
            return int(action.item()), {
                "log_prob": log_prob.item(),
                "value": value.item(),
            }

    def policy_fn(self, latent: torch.Tensor) -> torch.Tensor:
        """Action selection for world model imagination — returns tensor."""
        dist = self.get_action_dist(latent)
        action = dist.sample()
        if not self.continuous:
            action = F.one_hot(action, self.action_dim).float()
        return action

    def compute_lambda_returns(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        continues: torch.Tensor,
    ) -> torch.Tensor:
        """
        DreamerV3-style lambda-returns for imagined trajectories.

        V_λ(s_t) = r_t + γ * c_t * ((1-λ) * v(s_{t+1}) + λ * V_λ(s_{t+1}))
        Bootstrap: V_λ(s_{H-1}) = r_{H-1} + γ * c_{H-1} * v(s_{H-1})
        """
        horizon = rewards.shape[1]
        returns = torch.zeros_like(rewards)
        next_return = values[:, -1:]

        for t in reversed(range(horizon)):
            if t == horizon - 1:
                next_val = values[:, t : t + 1]
            else:
                next_val = values[:, t + 1 : t + 2]
            returns[:, t : t + 1] = rewards[:, t : t + 1] + self.gamma * continues[
                :, t : t + 1
            ] * ((1 - self.lambda_) * next_val + self.lambda_ * next_return)
            next_return = returns[:, t : t + 1]

        return returns

    def dream_training_step(
        self, imagined: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        """
        Train actor and critic on a single batch of imagined trajectories.

        Args:
            imagined: dict with 'latents' (B,H,D), 'actions' (B,H,A),
                      'rewards' (B,H,1), 'continues' (B,H,1)
                      Rewards should be in real scale (not symlog).
        """
        latents = imagined["latents"].detach()
        actions = imagined["actions"].detach()
        rewards = imagined["rewards"].detach()
        continues = imagined["continues"].detach()
        batch_size, horizon, _ = latents.shape

        # ---- Compute lambda-return targets ----
        with torch.no_grad():
            target_values = self.target_net(latents)
            lambda_returns = self.compute_lambda_returns(
                rewards, target_values, continues
            )

        # ---- Train critic ----
        values = self.critic_net(latents)
        critic_loss = F.mse_loss(values, lambda_returns)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic_net.parameters(), 100.0)
        self.critic_optimizer.step()

        # ---- Train actor (REINFORCE on imagined advantages) ----
        with torch.no_grad():
            advantages = lambda_returns - self.critic_net(latents)
            adv_flat = advantages.reshape(-1)
            if adv_flat.numel() > 1:
                adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)

        latents_flat = latents.reshape(-1, self.latent_dim)
        dist = self.get_action_dist(latents_flat)

        if self.continuous:
            actions_flat = actions.reshape(-1, self.action_dim)
            log_probs = dist.log_prob(actions_flat).sum(-1)
            entropy = dist.entropy().sum(-1).mean()
        else:
            actions_flat = actions.reshape(-1, self.action_dim)
            action_indices = actions_flat.argmax(-1)
            log_probs = dist.log_prob(action_indices)
            entropy = dist.entropy().mean()

        actor_loss = -(log_probs * adv_flat).mean() - self.entropy_scale * entropy

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        actor_params = list(self.actor_net.parameters())
        if self.continuous:
            actor_params += list(self.actor_mean.parameters()) + [self.actor_log_std]
        else:
            actor_params += list(self.actor_head.parameters())
        torch.nn.utils.clip_grad_norm_(actor_params, 100.0)
        self.actor_optimizer.step()

        # ---- Update slow target critic ----
        self._update_target()

        return {
            "dream_actor_loss": actor_loss.item(),
            "dream_critic_loss": critic_loss.item(),
            "dream_entropy": entropy.item(),
            "dream_returns_mean": lambda_returns.mean().item(),
        }
