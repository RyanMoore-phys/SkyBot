"""Step-timeout grace: a suspended host is not a hung client (GOV-036 section 4.1, L4 read, 2026-12-15).

Incident: during GOV-036 L4 Slurm suspended jobs on `main` (AI mode 2026-12-14, gaming mode 2026-12-15). On waking, the
loop's wait for the env step had passed its 120 s deadline, so it logged "env 0 step hung/failed () — restart" and cut a
healthy episode: `none` seed 5 (2 events) and twin 1003 (1 event) failed forced_check's audit (an action at phase index
6, 21,846 / 21,845 trials against 21,844); the suspended runs without the event (twin 1002, `none` seed 4) passed.
Fix: `parallel_envs.step_timeout_grace_s` (code default 0 = old behaviour): after a timeout, wait once more; a step that
completes within the grace is kept.

  A  a step that completes after the timeout but within the grace is KEPT (late=True, the real result)
  B  FALSIFIER: grace 0 raises TimeoutError on the same step (the old behaviour, which cut the L4 episodes)
  C  a step still running after timeout + grace raises TimeoutError (a real hang is still caught)
  D  a prompt step returns late=False
  E  both stepping bodies wait through _await_step with the grace and none calls f.result(timeout=_step_to) directly
     (duplicated stepping bodies, CLAUDE.md section 4); both count real hangs
  F  the shipped config sets a positive grace
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FTimeout
from pathlib import Path

import yaml

from developmental_ai.core.developmental_loop import _await_step

ROOT = Path(__file__).resolve().parents[2]


def step(seconds):
    time.sleep(seconds)
    return ("obs", 1.0, False, False, {"k": seconds})


def main() -> int:
    with ThreadPoolExecutor(max_workers=4) as pool:
        r, late = _await_step(pool.submit(step, 0.4), 0.1, 2.0)
        assert late is True and r[4] == {"k": 0.4}, (r, late)
        print("[A] late step kept within the grace: PASS")

        try:
            _await_step(pool.submit(step, 0.4), 0.1, 0)
            raise AssertionError("grace 0 did not raise")
        except FTimeout:
            pass
        print("[B] falsifier: grace 0 raises as before: PASS")

        t0 = time.time()
        try:
            _await_step(pool.submit(step, 2.0), 0.1, 0.3)
            raise AssertionError("a hung step was kept")
        except FTimeout:
            pass
        assert time.time() - t0 < 1.5
        print("[C] a real hang still raises after timeout + grace: PASS")

        r, late = _await_step(pool.submit(step, 0.0), 1.0, 5.0)
        assert late is False and r[0] == "obs"
        print("[D] prompt step: late=False: PASS")

    src = (ROOT / "developmental_ai/core/developmental_loop.py").read_text()
    assert src.count("_await_step(f, _step_to, _step_grace)") == 2, "both stepping bodies must use _await_step"
    assert src.count('"step_timeout_grace_s", 0) or 0)') == 2, "both bodies must read the grace"
    assert "f.result(timeout=_step_to)" not in src
    assert src.count('self._step_hung = getattr(self, "_step_hung", 0) + 1') == 2
    print("[E] both stepping bodies wait through _await_step and count hangs: PASS")

    cfg = yaml.safe_load((ROOT / "configs/minecraft_skybot.yaml").read_text())
    g = float(cfg["parallel_envs"]["step_timeout_grace_s"])
    assert g > 0, g
    print(f"[F] shipped config grace {g:.0f}s: PASS")
    print("[step-timeout-grace] ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
