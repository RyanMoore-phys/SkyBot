"""WP-31 (GOV-021, RES-012 CMP-01, CMP-03, FIX-08, FIX-15): where the acting step's time goes, and how much of the host it uses. BUILT, UNTESTED
ON `main`. Default OFF: `infra.profile_detail.enabled` false builds nothing and the loop calls the segment directly.

The loop's phase timer says curiosity 26 %, store_ppo 19 %, vlm 9 % of 220 ms, but not which calls those are. On chosen segments this wraps the
acting thread in cProfile and prints the top functions by cumulative time into the run log (the logs are what a pruned run keeps). cProfile
inflates Python-heavy code, so it ranks calls and is not a timing; the phase timer stays the timing. Off those segments there is only the host
sampler: GPU utilisation and memory every `sample_s`, plus the load average, as one line per segment. One snapshot read 20 % of the GPU and a
load of 1.9 of 12; this replaces that one reading with a whole run (ASS-027 section 6). Nothing here gates anything.
"""
from __future__ import annotations

import cProfile
import io
import logging
import os
import pstats
import subprocess
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)
QUERY = ("nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits")


def parse_gpu(text: str) -> Optional[Tuple[float, float, float]]:
    try:
        util, used, total = [float(x) for x in text.strip().splitlines()[0].split(",")[:3]]
    except (ValueError, IndexError):
        return None
    return util, used, total


class HostSampler:
    """A daemon thread polling the GPU. A missing or failing nvidia-smi simply yields no samples: never fatal to a run."""

    def __init__(self, sample_s: float = 2.0, query: Sequence[str] = QUERY, reader: Optional[Callable[[], str]] = None):
        self.sample_s, self.query, self.reader = float(sample_s), tuple(query), reader
        self.samples: List[Tuple[float, float, float]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _read(self) -> str:
        if self.reader is not None:
            return self.reader()
        return subprocess.run(self.query, capture_output=True, text=True, timeout=5).stdout

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                got = parse_gpu(self._read())
            except Exception:
                got = None
            if got is not None:
                with self._lock:
                    self.samples.append(got)
            self._stop.wait(self.sample_s)

    def start(self) -> "HostSampler":
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="host-sampler", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def drain(self) -> Dict[str, float]:
        with self._lock:
            s, self.samples = self.samples, []
        out: Dict[str, float] = {"gpu_samples": float(len(s))}
        if s:
            out.update(gpu_util_mean=sum(x[0] for x in s) / len(s), gpu_util_max=max(x[0] for x in s),
                       gpu_mem_mean=sum(x[1] for x in s) / len(s), gpu_mem_max=max(x[1] for x in s), gpu_mem_total=s[-1][2])
        try:
            out["load1"], out["load5"] = os.getloadavg()[:2]
            out["cpus"] = float(os.cpu_count() or 0)
        except OSError:
            pass
        return out


class SegmentProfiler:
    def __init__(self, cfg: Optional[dict] = None, reader: Optional[Callable[[], str]] = None):
        cfg = dict(cfg or {})
        self.enabled = bool(cfg.get("enabled", False))
        self.segments = {int(x) for x in cfg.get("segments", [4, 12])}
        self.top = int(cfg.get("top", 40))
        self.seen = 0
        self.last_report = ""
        self.sampler = HostSampler(float(cfg.get("sample_s", 2.0)), reader=reader).start() if self.enabled else None

    def run(self, fn: Callable):
        """Run one segment. Off: exactly `fn()`."""
        if not self.enabled:
            return fn()
        self.seen += 1
        t0 = time.perf_counter()
        if self.seen in self.segments:
            prof = cProfile.Profile()
            result = prof.runcall(fn)
            buf = io.StringIO()
            pstats.Stats(prof, stream=buf).sort_stats("cumulative").print_stats(self.top)
            self.last_report = buf.getvalue()
            logger.info("infra/step_profile segment %d, cumulative, inflated by cProfile (ranks calls, not a timing):\n%s", self.seen,
                        self.last_report)
        else:
            result = fn()
        host = self.sampler.drain()
        logger.info("infra/host segment %d: %.1f s %s", self.seen, time.perf_counter() - t0,
                    " ".join(f"{k}={v:.1f}" for k, v in sorted(host.items())))
        return result

    def close(self) -> None:
        if self.sampler is not None:
            self.sampler.stop()
