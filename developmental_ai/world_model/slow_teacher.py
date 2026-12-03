"""FIX-3, the SLOW TEACHER (world_model.slow_teacher, default off): distillation toward the model's own past.

A copy of the world model is kept as a slow exponential moving average of its weights (decay per training step, e.g. 0.999). On
every training batch the student's prior (its prediction of the next latent) is pulled toward the teacher's prior on the same
windows: weight x KL(teacher prior || student prior), summed over the latent's variables and averaged over batch and time. What
the model knew a while ago is held by its own predictions, not by freezing weights, so it can still learn; nothing is labelled.

The copy is made at the FIRST loss (lazily), so it starts equal to the model as resumed, never to a fresh one. The teacher
gets no gradient, has no optimiser and is moved to the student's device when needed. Counters (`stats`): calls, the summed KL,
updates. Not the experimental `hindsight_teacher` (GOV-020), which is a learned future-seeing posterior.
"""
from __future__ import annotations

import copy
from typing import Optional

import torch


class SlowTeacher:
    def __init__(self, decay: float = 0.999, weight: float = 1.0):
        self.decay, self.weight = float(decay), float(weight)
        self.model = None
        self.stats = {"calls": 0, "kl_sum": 0.0, "updates": 0}

    def _ensure(self, student) -> None:
        if self.model is None:
            keep, student.slow_teacher = student.slow_teacher, None            # never copy the teacher into itself
            opt, student.optimizer = student.optimizer, None                     # nor the optimiser's state
            try:
                m = copy.deepcopy(student)
            finally:
                student.slow_teacher, student.optimizer = keep, opt
            for p in m.parameters():
                p.requires_grad_(False)
            m.train()            # the student's own mode (sampled latents); eval would take the argmax (ASS-035 5a item 3)
            self.model = m
        dev = next(student.parameters()).device
        if next(self.model.parameters()).device != dev:
            self.model.to(dev)

    def loss(self, student, infos, observations, actions, proprio=None, elapsed=None, is_first=None) -> Optional[torch.Tensor]:
        self._ensure(student)
        with torch.no_grad():
            _, t_inf = self.model.observe_sequence(observations, actions, proprio, elapsed=elapsed, is_first=is_first)
        S, C = student.rssm.stochastic_size, student.rssm.stochastic_classes
        lsm = torch.nn.functional.log_softmax
        pt = lsm(t_inf["prior_logits"].reshape(-1, S, C).float(), -1)
        ps = lsm(infos["prior_logits"].reshape(-1, S, C).float(), -1)
        kl = (pt.exp() * (pt - ps)).sum(-1).sum(-1).mean()
        self.stats["calls"] += 1
        self.stats["kl_sum"] += float(kl.detach())
        return self.weight * kl

    @torch.no_grad()
    def update(self, student) -> None:
        """After each optimiser step: teacher <- decay * teacher + (1 - decay) * student."""
        if self.model is None:
            return
        sp = dict(student.named_parameters())                  # by NAME, never by position (ASS-035 5a item 5)
        for name, pt in self.model.named_parameters():
            ps = sp.get(name)
            if ps is not None and pt.shape == ps.shape:
                pt.mul_(self.decay).add_(ps.detach().to(pt.device), alpha=1.0 - self.decay)
        self.stats["updates"] += 1
