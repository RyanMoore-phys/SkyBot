"""The lifelong flag chooses the stepping body (2026-11-04, ASS-029 Result 3; RES-016 section 3.4).

THE DEFECT THIS ENCODES. `self._lifelong` is the lifelong-MODE flag: set from `lifelong.enabled` early in __init__ and read by
run() to choose the stepping body (`_collect_segment`, the body SkyBot runs, against `_run_episode_parallel`, the episodic one).
RES-015 IMP-39 to IMP-42 (2026-11-02, snapshot revision 3 onward) reused the same name for the lifetime-novelty object and set
it to None when IMP-40 is off. So every run with IMP-40 off ran the EPISODIC body, plus one extra world-model block per episode
on the acting thread from run()'s episodic branch, and with IMP-40 on the object happened to be truthy.

Measured locally before the fix: config `lifelong.enabled: true`, `ai._lifelong = None`, run() called `_run_episode_parallel`
twice and `_collect_segment` never. On the gym tours a FrozenLake leg (9-step lives) trained the world model on 98,304 frames
against 8,192 for a CliffWalking leg (200-step episodes), and legs overran their decision budget to an episode end. In the
finished `novelty` stage on `main`, nov_life and nov_persist ran the episodic body and the six arms with IMP-40 on ran the
lifelong one.

Contracts:
  A. Source: `self._lifelong` is assigned exactly once, from `lifelong.enabled`; the novelty object has its own name.
  B. The real trainer, IMP-40 off: `_lifelong` is True and run() steps `_collect_segment` only.
  C. IMP-40 on: the same body, and the novelty object is `_lifelong_novelty`.
  D. The falsifier: with the old defect re-created (`_lifelong = None`), run() takes the episodic body, so B would catch it.

Run: PYTHONPATH=. python tests/loop/_lifelong_body_smoke.py     (about a minute on CPU)
"""
import os
import re
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
os.environ.update(PORT_SEG="16", PORT_SEGS="1", PORT_TRAIN_ITERS="2", PORT_PORTABLE="0", PORT_DEVICE="cpu", CUDA_VISIBLE_DEVICES="",
                  SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")

N = [0]
TMP = tempfile.mkdtemp(prefix="lifelong_body_")


def ok(msg):
    N[0] += 1
    print(f"  {N[0]}. ok    {msg}")


def bodies(ai, steps=32):
    calls = {"_collect_segment": 0, "_run_episode_parallel": 0, "_run_episode": 0}
    for name in calls:
        real = getattr(ai, name)

        def wrap(*a, _r=real, _n=name, **k):
            calls[_n] += 1
            return _r(*a, **k)
        setattr(ai, name, wrap)
    ai.run(total_timesteps=steps, verbose=0, log_interval=10 ** 9)
    return calls


def contract_a():
    print("A. source")
    src = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    sets = re.findall(r"self\._lifelong\s*=(?!=)\s*([^\n]+)", src)
    assert len(sets) == 1 and sets[0].startswith("bool("), sets
    assert "self._lifelong_novelty = LifelongNovelty(" in src
    ok("`self._lifelong` is assigned once, from lifelong.enabled; the novelty object is `_lifelong_novelty`")


def contract_bcd():
    import brain_portability as B
    print("B. IMP-40 off")
    ai = B.build(B.runnable("cartpole", os.path.join(TMP, "off")))
    assert ai.config["lifelong"]["enabled"] is True and ai._lifelong is True and ai._lifelong_novelty is None, (ai._lifelong,)
    c = bodies(ai)
    assert c["_collect_segment"] > 0 and c["_run_episode_parallel"] == 0 and c["_run_episode"] == 0, c
    ok(f"lifelong mode on, `_lifelong` True, run() stepped _collect_segment {c['_collect_segment']} times and the episodic body never")
    B._close(ai)
    print("C. IMP-40 on")
    cfg = B.runnable("cartpole", os.path.join(TMP, "on"))
    cfg.setdefault("curiosity", {})["lifelong"] = {"enabled": True}
    ai = B.build(cfg)
    c = bodies(ai)
    # the novelty object is built lazily, with the episodic memory at the first bonus: read it after the run
    assert ai._lifelong is True and type(ai._lifelong_novelty).__name__ == "LifelongNovelty", (ai._lifelong, ai._lifelong_novelty)
    assert c["_collect_segment"] > 0 and c["_run_episode_parallel"] == 0, c
    ok("with lifetime novelty on: the same body, and the novelty object under its own name")
    B._close(ai)
    print("D. falsifier")
    ai = B.build(B.runnable("cartpole", os.path.join(TMP, "falsifier")))
    ai._lifelong = None                       # the defect, re-created
    c = bodies(ai)
    assert c["_run_episode_parallel"] > 0 and c["_collect_segment"] == 0, c
    ok("with `_lifelong = None` run() takes the episodic body, so contract B would have caught the defect")
    B._close(ai)


if __name__ == "__main__":
    try:
        contract_a()
        contract_bcd()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print("[_lifelong_body_smoke] ALL PASS")
