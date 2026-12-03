"""GOV-023 CP-8a: curiosity training overlapped with the rest of the acting step, the reward unchanged. Default OFF
(`curiosity.train_overlap`).

THE OWNER'S CONDITION (2026-11-05): moving curiosity training off the acting path must not change the reward or lose drive. The
live profile (RES-015 section 6) put `curiosity.icm.train_step` at 28.6 s of a 233 s segment on the acting thread.

WHY NOT A LATE REWARD. An audit of `_collect_segment` (GOV-023 section 3.1) found four act-time decisions that read the curiosity
reward's value in the same step: the farm detector's income EMA, the reward mixer's running scale, the scouts' own farm damp and
the stuck watch (which can rewind a stream next step). A reward delivered late would change them, so the reward is still computed
on the acting thread exactly as before.

WHAT MOVES. Only the gradient step. The step's order stays: reward for step t with weights W_t, then train on step t -> W_{t+1},
then reward for step t+1 with W_{t+1}. Here the training for step t runs on a background thread (its own CUDA stream on a GPU)
WHILE the acting thread does the rest of step t (episodic novelty, PPO storage, the game step, the world model's observe); the
first call that reads the module's weights again (`compute_intrinsic_reward`, `forward`, `state_dict`, ...) waits for it. Every
reward is computed with the same weights as without the overlap, so the reward sequence is the same (bit-identical on CPU,
`tests/curiosity/_train_overlap_smoke.py`).

MEMORY. No second copy of the model and no second CUDA context: the same parameters, the same optimizer, on the same device. The
only extra memory is one clone of the step's inputs (8 streams x 2 frames of 49,152 floats, ~3 MB) so a later in-place edit by the
acting thread cannot reach the batch being trained on.

NOT DONE HERE: a separate process. Python's GIL is shared by the two threads, so the overlap is real only while one of them waits on
the GPU, the game or I/O. If the stage on `main` shows the GIL eating the gain, the next step is a process that trains the same
parameters through CUDA IPC (GOV-023 CP-8).
"""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Dict, Optional

import torch

logger = logging.getLogger(__name__)

# methods that read or write the weights or the optimizer: each waits for a pending training step first
WAIT_ON = ("compute_intrinsic_reward", "forward", "state_dict", "load_state_dict", "train_step", "get_novelty_score",
           "parameters", "named_parameters", "zero_grad")


class TrainOverlap:
    def __init__(self, module: torch.nn.Module, device=None, clone_inputs: bool = True):
        self.module = module
        self.device = torch.device(device) if device is not None else next(module.parameters()).device
        self._train = module.train_step                    # the original bound method; the worker calls this one
        self._exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="curiosity-train")
        self._worker = self._exec.submit(threading.get_ident).result()
        self._stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None
        self._pending: Optional[Future] = None
        self._lock = threading.Lock()
        self.clone_inputs = bool(clone_inputs)
        self.barrier = True                                 # tests only: False reproduces the stale-weight (lagged) reward
        self.last_metrics: Dict[str, float] = {}
        self.submitted = 0
        self.log_every = 1024
        self.waits = 0
        self.wait_s = 0.0
        for name in WAIT_ON:
            orig = getattr(module, name, None)
            if callable(orig):
                object.__setattr__(module, name, self._waiting(orig))

    # --------------------------------------------------------------- barrier
    def _waiting(self, fn):
        def wrapped(*a, **k):
            if self.barrier:
                self.wait()
            return fn(*a, **k)
        wrapped.__wrapped__ = fn
        return wrapped

    def wait(self) -> Dict[str, float]:
        """Block until the pending training step has finished (no-op on the worker thread itself and when nothing is pending)."""
        if threading.get_ident() == self._worker:
            return self.last_metrics
        with self._lock:
            fut, self._pending = self._pending, None
        if fut is None:
            return self.last_metrics
        t0 = time.perf_counter()
        try:
            self.last_metrics = fut.result()               # a failed step raises here, as it would have raised in line
        finally:
            if self._stream is not None:
                torch.cuda.current_stream(self.device).wait_stream(self._stream)
            self.waits += 1
            self.wait_s += time.perf_counter() - t0
        return self.last_metrics

    # ---------------------------------------------------------------- submit
    def submit(self, obs: torch.Tensor, action: torch.Tensor, next_obs: torch.Tensor) -> Dict[str, float]:
        """Start the training step for these rows; returns the previous step's metrics (the log line reads those)."""
        self.wait()                                        # at most one step in flight: the order of updates is kept
        args = (obs, action, next_obs)
        if self.clone_inputs:
            args = tuple(t.detach().clone() for t in args)
        if self._stream is not None:
            self._stream.wait_stream(torch.cuda.current_stream(self.device))
            for t in args:
                t.record_stream(self._stream)
        with self._lock:
            self._pending = self._exec.submit(self._run, *args)
        self.submitted += 1
        if self.submitted % self.log_every == 0:          # the dry-run check reads this line (tools/compute_bench.py check)
            logger.info("curiosity overlap: submitted %d waits %d mean_wait_ms %.3f", self.submitted, self.waits,
                        1000.0 * self.wait_s / max(1, self.waits))
        return self.last_metrics

    def _run(self, *args) -> Dict[str, float]:
        if self._stream is not None:
            with torch.cuda.stream(self._stream):
                return self._train(*args)
        return self._train(*args)

    def stats(self) -> Dict[str, Any]:
        return {"submitted": self.submitted, "waits": self.waits, "wait_s": round(self.wait_s, 3),
                "mean_wait_ms": round(1000.0 * self.wait_s / max(1, self.waits), 3)}

    def close(self) -> None:
        try:
            self.wait()
        finally:
            self._exec.shutdown(wait=True)
