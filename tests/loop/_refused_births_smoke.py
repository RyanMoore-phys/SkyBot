"""What the loop refuses when it is built, before anything is lived or written (CodeRabbit on PR #5, 2026-12-29). The real loop.

  A  `loop.refuse_brain_loss` with a stored brain and an EMPTY `loop.resume_components`: refused, the stored files untouched. FALSIFIERS: switch off, or nothing stored: built.
  B  `curiosity.wm_progress` in the single-stream body, which never pays it: refused; with two streams it is built.
  C  `diary.enabled` without pixels: refused, since a page holds a picture's bytes.
"""
import os
import sys
import tempfile
import types

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests", "world_model")]
import _pc_loop_smoke as P  # noqa: E402
import developmental_ai.core.developmental_loop as DL  # noqa: E402

torch.set_num_threads(2)
real = DL.DevelopmentalAI


def born(tmp, change):
    """The harness's own brain, its configuration changed just before it is built."""
    def build(config):
        change(config)
        return real(config=config)
    DL.DevelopmentalAI = build
    try:
        return P.make("rssm", tmp)
    finally:
        DL.DevelopmentalAI = real


def refused(tmp, change, why):
    try:
        born(tmp, change).close()
    except (DL.BrainLossRefused, ValueError) as e:
        assert why in str(e), e
        return True
    return False


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        def loop(**kw):
            return lambda c: c["loop"].update(kw)
        assert not refused(tmp, loop(refuse_brain_loss=True, resume_components=[]), ""), "a birth is not a loss"
        ck = os.path.join(tmp, "logs", "checkpoints")
        os.makedirs(ck, exist_ok=True)
        for f in ("world_model.pt", "policy.pt"):
            open(os.path.join(ck, f), "w").write("a brain")
        assert refused(tmp, loop(refuse_brain_loss=True, resume_components=[]), "resume_components is empty")
        assert open(os.path.join(ck, "policy.pt")).read() == "a brain"
        assert not refused(tmp, loop(refuse_brain_loss=False, resume_components=[]), "")
        print("[A] a stored brain nobody asked for is not lived over: PASS")

    def drive(one):
        def change(c):
            c["world_model"].update(kind="wm2")
            c.setdefault("curiosity", {})["wm_progress"] = {"enabled": True}
            c["async_wm"] = {"enabled": False}
            if one:
                c["parallel_envs"], c["lifelong"]["enabled"] = {"enabled": False, "num_envs": 1}, False
        return change
    import developmental_ai.curiosity.wm_progress as W
    keep, W.from_config = W.from_config, lambda cur, kind: types.SimpleNamespace(lag=1, dead_zone=0.0) if (cur.get("wm_progress") or {}).get("enabled") else None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            off = lambda c: (drive(True)(c), c["world_model"].pop("kind"))
            assert refused(tmp, off, "num_envs >= 2")
            two = lambda c: (drive(False)(c), c["world_model"].pop("kind"))
            assert not refused(tmp, two, "")
    finally:
        W.from_config = keep
    print("[B] a drive that would never pay is refused: PASS")

    s = types.SimpleNamespace(config={"diary": {"enabled": True, "root": "/nowhere"}}, pixel_obs=False)
    try:
        real._open_diary(s, 1)
        raise AssertionError("numbers were written down as a picture")
    except ValueError as e:
        assert "pixel_obs" in str(e)
    print("[C] a diary keeps pictures only: PASS")
    print("[refused_births] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
