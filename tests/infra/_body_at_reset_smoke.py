"""A new life begins with its own body (`loop.body_at_reset`; GOV-039 8.1; on by default since 2026-12-23, the owner).

  A  the composed default is on, in a game and in the body's world.
  B  at a reset the remembered body becomes the new life's; also before any memory exists, after a client is rebuilt, and as "not felt"
     (None) when the new world never came up. FALSIFIER: with the switch off the last life's body stays.
  C  every reset in the two stepping bodies and in the healing path hands its body over.
"""
import re
import sys
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path[:0] = [".", "tools"]
from developmental_ai.core.developmental_loop import DevelopmentalAI as L  # noqa: E402


class World:
    def __init__(self, body, fail=0):
        self.body, self.fail = np.full(3, body, np.float32), fail

    def reset(self):
        if self.fail:
            self.fail -= 1
            raise RuntimeError("the client is gone")
        return np.zeros(4), {"sensors": self.body}

    def close(self):
        pass


def loop(on, prev, rebuilt=None):
    s = types.SimpleNamespace(config={"loop": {"body_at_reset": on}, "parallel_envs": {"reset_timeout_s": 5}}, obs_dim=4, env=None,
                              _env_pool=ThreadPoolExecutor(2), _wm_proprio_prev=prev, _make_one_env=lambda i: rebuilt or World(9, fail=9))
    s._body_at_reset = types.MethodType(L._body_at_reset, s)
    return s


def main() -> int:
    from brain_portability import compose
    for g in ("cartpole", "taxi"):
        assert compose(g)["loop"]["body_at_reset"] is True, g
    print("[A] on in what a run is given: PASS")
    old = [np.full(3, 7.0), np.full(3, 8.0)]
    s = loop(True, list(old))
    L._parallel_reset(s, [World(1), World(2)])
    assert s._wm_proprio_prev[0][0] == 1 and s._wm_proprio_prev[1][0] == 2
    s = loop(False, list(old))
    L._parallel_reset(s, [World(1), World(2)])
    assert s._wm_proprio_prev[0][0] == 7 and s._wm_proprio_prev[1][0] == 8, "the falsifier"
    s = loop(True, None)
    L._parallel_reset(s, [World(1), World(2)])
    assert s._wm_proprio_prev is None and s._first_info[1]["sensors"][0] == 2
    s = loop(True, list(old), rebuilt=World(5))
    L._parallel_reset(s, [World(1), World(2, fail=9)])
    assert s._wm_proprio_prev[1][0] == 5, "a rebuilt client's body"
    s = loop(True, list(old))
    L._parallel_reset(s, [World(1), World(2, fail=9)])
    assert s._wm_proprio_prev[1] is None, "a world that never came up was given a body"
    print("[B] own body at a reset, a rebuild and a first life; not felt when no world came up; falsifier (off): the last life's body stays: PASS")
    src = open("developmental_ai/core/developmental_loop.py").read()
    lone = [m.group(0) for m in re.finditer(r"envs\[\w+\]\.reset\)\.result\([^)]*\)\[0\]|o, _ = envs\[\w+\]\.reset\(\)|_rf\.result\(timeout=_reset_to\)\[0\]", src)]
    assert not lone and src.count("self._body_at_reset(") >= 6, lone
    print("[C] no reset throws its body away: PASS")
    print("[body_at_reset] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
