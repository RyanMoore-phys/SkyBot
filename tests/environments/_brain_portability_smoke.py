"""One saved brain carries unchanged across small gym games (ASS-029, owner 2026-11-04).

Born 2026-11-04 with the brain-portability program. Three things were added that day and are pinned here:
    1. `environments/gym_pixels.py` (GymPixelsAdapter, a WP-16 template game playing any discrete gymnasium env from
       its rendered picture: slot 0 keeps the held input, slot k >= 1 presses native action k - 1, reward 0.0, proprio
       neutral zeros, return/length on info["evaluator"]) and six YAMLs in configs/games/gym/.
    2. FINDING F-1: two log lines in `core/developmental_loop.py` read `self._proprio_source.PROPRIO_KEYS` bare, so ANY
       template game (which has no PROPRIO_KEYS) stopped the REAL trainer at construction with AttributeError. WP-16 had
       only ever been exercised through make_env, never through DevelopmentalAI, which is how it survived.
    3. `loop.portable_brain` (default OFF): the reward fingerprint leaves out the games list, and when the stored
       fingerprint equals today's the world model keeps its reward head and two gated components resume,
       `curiosity_full` and `dream_actor_full`. Off must be byte-identical to the old behaviour; a changed reward
       economy must drop them exactly as before.

Contracts:
    A. GAMES. All six gym YAMLs validate (48 slots), compose into a universal run config, and through make_env give
       Discrete(48), a 3*S*S observation, reward exactly 0.0 over 100 random steps, evaluator keys never in info["world"].
    B. F-1 REGRESSION. A template game builds the real trainer without AttributeError; by source, no bare
       `_proprio_source.PROPRIO_KEYS` read is left in developmental_loop.py.
    C. DEFAULT UNCHANGED. Switch off: the reward fingerprint differs between cartpole and taxi (games list included);
       `curiosity_full` named in resume_components is refused (skip reason "refused"); the reward head is dropped.
    D. PORTABLE. Switch on: the fingerprint is equal across cartpole and taxi; a brain trained one segment in cartpole
       and saved, resumed by a taxi trainer and saved again with no step, is identical on every learned file (the
       paired-progress probe clock, reset on load by design, is listed and excused; nothing else is).
    E. FALSIFIER FOR D. A changed reward economy (curiosity.episodic_weight x2 for the resuming trainer, switch on)
       refuses curiosity_full and dream_actor_full cleanly and drops the reward head, exactly as the default does.

Run:  PYTHONPATH=. python tests/environments/_brain_portability_smoke.py      (CPU; a few minutes on a Mac)
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import sys
import tempfile
import time

os.environ.setdefault("PORT_SEG", "64")
os.environ.setdefault("PORT_STREAMS", "2")
os.environ.setdefault("PORT_DEVICE", "cpu")
os.environ.setdefault("PORT_TRAIN_ITERS", "2")
os.environ["PORT_PORTABLE"] = "0"          # each arm sets the switch itself, in the dict, before build

import numpy as np
import yaml

NAME = "brain-portability"
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tools"))
GYM_DIR = os.path.join(REPO, "configs", "games", "gym")
GAMES = ["cartpole", "acrobot", "mountaincar", "frozenlake", "cliffwalking", "taxi"]
S = 32
N = [0]
# Per-process clocks that a load resets ON PURPOSE, never learned state: ProbeSetProgress.load_state_dict restores the
# evidence and starts its clock fresh (the 2026-10-05 latch fix: a restored _last_eval_step against a step counter that
# restarts at 0 kept every probe from being re-evaluated). Found by contract D on its first run (126 -> 0). Anything else
# that differs across the resume is a finding. tools/brain_portability.compare does not exclude these (yet).
PROCESS_CLOCKS = {("progress_probes.pkl", ".state." + k) for k in (
    "_step", "_last_eval_step", "_last_success_step", "_last_version", "last_event", "last_error", "_rate",
    "last_progress")}


def _fail(msg):
    print("[%s] FAIL: %s" % (NAME, msg))
    sys.exit(1)


def check(cond, msg):
    if not cond:
        _fail(msg)


def ok(msg):
    N[0] += 1
    print("  %d. ok    %s" % (N[0], msg))


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.lines = []

    def emit(self, record):
        try:
            self.lines.append(record.getMessage())
        except Exception:
            pass


CAP = _Capture()
_LG = logging.getLogger("developmental_ai.core.developmental_loop")
_LG.addHandler(CAP)
_LG.setLevel(logging.INFO)


def resume_line():
    lines = [l for l in CAP.lines if l.startswith("RESUMED")]
    return lines[-1] if lines else ""


def skipped(line):
    return line.split("| skipped:", 1)[1] if "| skipped:" in line else ""


def arm(bp, game, root, seed, portable, extra=(), mutate=None):
    cfg = bp.runnable(game, root, size="tiny", seed=seed)
    lp = cfg.setdefault("loop", {})
    if portable:
        lp["portable_brain"] = True
        lp["resume_components"] = list(lp.get("resume_components") or []) + ["curiosity_full", "dream_actor_full"]
    else:
        lp.pop("portable_brain", None)
        lp["resume_components"] = list(lp.get("resume_components") or []) + list(extra)
    if mutate:
        mutate(cfg)
    CAP.lines.clear()
    return bp.build(cfg)


def head(sd):
    import torch
    return {k: v.detach().cpu().clone() for k, v in sd.items()
            if str(k).startswith(("reward_predictor", "reward_bins")) and isinstance(v, torch.Tensor)}


def same(a, b):
    import torch
    return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


# ---------------------------------------------------------------- A
def contract_a():
    from developmental_ai.game_template.config_schema import validate_game_config
    from developmental_ai.environments.wrappers import make_env
    import compose_run_config as C
    for g in GAMES:
        doc = yaml.safe_load(open(os.path.join(GYM_DIR, g + ".yaml")))
        p = validate_game_config(doc, 48, g)
        check(not p, "A: %s.yaml does not validate: %s" % (g, p))
        cfg = C.compose([g], os.path.join(REPO, "configs/minecraft_skybot.yaml"),
                        os.path.join(REPO, "configs/universal.yaml"), GYM_DIR)
        s = cfg["parallel_envs"]["streams"][0]
        env, _ = make_env(env_name=s["env_name"], curriculum=False, image_size=S,
                          universal=dict(cfg["universal"], enabled=True, image_size=S),
                          game_cfg=s["game_cfg"], stream_index=0, seed=3)
        check(getattr(env.action_space, "n", None) == 48, "A: %s action space %s" % (g, env.action_space))
        obs, info = env.reset(seed=3)
        check(np.asarray(obs).shape == (3 * S * S,), "A: %s obs shape %s" % (g, np.asarray(obs).shape))
        rng = np.random.default_rng(7)
        native = len(s["game_cfg"]["controller"])
        rewards, ev_seen = [], 0
        for _ in range(100):
            obs, r, te, tr, info = env.step(int(rng.integers(0, native)))
            rewards.append(r)
            check(np.asarray(obs).shape == (3 * S * S,), "A: %s step obs shape" % g)
            ev = info.get("evaluator") or {}
            world = info.get("world") or {}
            ev_seen += bool(ev)
            leak = set(ev) & set(world)
            check(not leak, "A: %s evaluator keys in info['world']: %s" % (g, sorted(leak)))
            if te or tr:
                obs, info = env.reset()
        env.close()
        check(all(float(r) == 0.0 for r in rewards), "A: %s paid a nonzero reward: %s" % (g, sorted(set(map(float, rewards)))))
        check(ev_seen == 100, "A: %s info['evaluator'] missing on %d of 100 steps" % (g, 100 - ev_seen))
        ok("A. %s: validates, composes, Discrete(48), obs %d, reward 0.0 x100, evaluator kept out of world" % (g, 3 * S * S))


# ---------------------------------------------------------------- B
def contract_b(bp, tmp):
    src = open(os.path.join(REPO, "developmental_ai/core/developmental_loop.py")).read()
    bare = [m.start() for m in re.finditer(r"_proprio_source\.PROPRIO_KEYS", src)]
    check(not bare, "B: %d bare `_proprio_source.PROPRIO_KEYS` read(s) left in developmental_loop.py" % len(bare))
    ok("B. no bare _proprio_source.PROPRIO_KEYS read left (getattr form: %d)"
       % src.count('getattr(self._proprio_source, "PROPRIO_KEYS"'))
    try:
        # An indexed CPU exercises explicit placement even on hosts without a GPU.
        ai = arm(bp, "frozenlake", os.path.join(tmp, "b"), 0, portable=False,
                 mutate=lambda cfg: cfg.update(device="cpu:0"))
        check(str(ai.device) == "cpu:0", "B: the trainer ignored the explicitly requested device")
    except AttributeError as e:
        _fail("B: the real trainer raised AttributeError on a template game (F-1 is back): %s" % e)
    bp._close(ai)
    ok("B. a template game (frozenlake) builds the real DevelopmentalAI without AttributeError")


# ---------------------------------------------------------------- C, D, E
def contract_cde(bp, tmp):
    import torch
    # C1: switch off, the fingerprint differs between games
    a = arm(bp, "cartpole", os.path.join(tmp, "fp_c"), 0, portable=False)
    b = arm(bp, "taxi", os.path.join(tmp, "fp_t"), 0, portable=False)
    (fa, pa), (fb, pb) = a._reward_fingerprint(), b._reward_fingerprint()
    bp._close(a); bp._close(b)
    check(fa != fb, "C: switch OFF, the fingerprint is equal across cartpole and taxi (games list ignored)")
    check(pa["games"] and pb["games"] and pa["games"] != pb["games"], "C: games list %r / %r" % (pa["games"], pb["games"]))
    ok("C. switch off: fingerprint differs across cartpole/taxi; games %s vs %s" % (pa["games"], pb["games"]))

    # D1: switch on, equal
    a = arm(bp, "cartpole", os.path.join(tmp, "fpp_c"), 0, portable=True)
    b = arm(bp, "taxi", os.path.join(tmp, "fpp_t"), 0, portable=True)
    (fa, pa), (fb, pb) = a._reward_fingerprint(), b._reward_fingerprint()
    bp._close(a); bp._close(b)
    if fa != fb:
        diff = sorted(k for k in set(pa) | set(pb) if pa.get(k) != pb.get(k))
        _fail("D: switch ON, the fingerprint still differs across cartpole/taxi in %s" % diff)
    check(pa["games"] is None, "D: games not dropped from the payload: %r" % pa["games"])
    ok("D. switch on: fingerprint equal across cartpole/taxi (games -> None)")

    # the brain: one segment in cartpole (portable trainer), saved
    root = os.path.join(tmp, "brain")
    t0 = time.time()
    ai = arm(bp, "cartpole", root, 0, portable=True)
    ai._collect_segment()
    ai._save_checkpoint()
    ck = bp.ckpt_dir(ai)
    bp._close(ai)
    files = sorted(os.listdir(ck))
    for need in ("world_model.pt", "curiosity.pt", "policy_meta.json"):
        check(need in files, "D: %s not written by _save_checkpoint (have %s)" % (need, files))
    has_dream = "dream_actor.pt" in files
    saved_head = head(torch.load(os.path.join(ck, "world_model.pt"), map_location="cpu", weights_only=False))
    check(saved_head, "D: no reward-head tensors in world_model.pt (prefixes changed?)")
    ok("D. trained one cartpole segment and saved in %.0fs: %d files (dream_actor.pt %s)"
       % (time.time() - t0, len(files), "present" if has_dream else "ABSENT"))
    copies = {}
    for k in ("c", "e"):
        copies[k] = os.path.join(tmp, "brain_" + k)
        shutil.copytree(root, copies[k])

    # C2: switch off, curiosity_full refused, reward head dropped (the reference behaviour for E)
    ai = arm(bp, "taxi", copies["c"], 1000, portable=False, extra=("curiosity_full", "dream_actor_full"))
    line_c = resume_line()
    head_c = head(ai.world_model.state_dict())
    bp._close(ai)
    sk = skipped(line_c)
    check("world_model" in line_c.split("| skipped:")[0], "C: world model did not restore: %s" % line_c)
    check(re.search(r"curiosity_full\(refused", sk), "C: curiosity_full not refused with the switch off: %s" % line_c)
    if has_dream:
        check(re.search(r"dream_actor_full\(refused", sk), "C: dream_actor_full not refused with the switch off: %s" % line_c)
    check(not same(head_c, saved_head), "C: switch off, the reward head was restored (default must drop it)")
    ok("C. switch off: skipped = %s; reward head dropped" % sk.strip())

    # D2: resume in taxi (portable), save with no step, every learned file identical
    bp.PORTABLE = True                      # resave_check builds via runnable(), which reads this module global
    try:
        res, saved = bp.resave_check("taxi", root, "tiny", 1000, os.path.join(tmp, "resaved"))
    finally:
        bp.PORTABLE = False
    line_d = resume_line()
    sk_d = skipped(line_d)
    for comp in ("world_model", "curiosity_full") + (("dream_actor_full",) if has_dream else ()):
        check(comp in line_d.split("| skipped:")[0], "D: %s did not resume in the portable arm: %s" % (comp, line_d))
    diffs = bp.compare(saved, bp.fingerprint(os.path.join(root, "logs", "checkpoints")))
    clocks = [d for d in diffs if d[0] == "entry" and (d[1], d[2]) in PROCESS_CLOCKS]
    real = [d for d in diffs if d not in clocks]
    if real:
        print("[%s] D differing entries (%d):" % (NAME, len(real)))
        for x in real[:60]:
            print("      ", list(map(str, x)))
        _fail("D: the brain changed across the cartpole -> taxi resume (%d of %d entries differ)"
              % (len(real), res["entries"]))
    check(res["entries"] > 0, "D: no learned entries compared")
    ok("D. cartpole brain resumed by taxi and re-saved: %d learned entries in %d files, 0 differ beyond %d documented "
       "per-process clock(s) %s (resumed: %s; skipped: %s)"
       % (res["entries"], len(res["files"]), len(clocks), [d[2] for d in clocks],
          line_d.split(" from ")[0][len("RESUMED "):], sk_d.strip() or "none"))

    # E: changed economy, switch on -> refused cleanly, reward head dropped, exactly as default
    def double_episodic(cfg):
        cu = cfg.setdefault("curiosity", {})
        cu["episodic_weight"] = float(cu.get("episodic_weight", 0.07) or 0.07) * 2.0
    ai = arm(bp, "taxi", copies["e"], 1000, portable=True, mutate=double_episodic)
    line_e = resume_line()
    head_e = head(ai.world_model.state_dict())
    bp._close(ai)
    sk_e = skipped(line_e)
    check("world_model" in line_e.split("| skipped:")[0], "E: world model did not restore: %s" % line_e)
    check("curiosity_full(refused:CLEAN)" in sk_e, "E: curiosity_full not refused cleanly: %s" % line_e)
    if has_dream:
        check("dream_actor_full(refused:CLEAN)" in sk_e, "E: dream_actor_full not refused cleanly: %s" % line_e)
    check(not same(head_e, saved_head), "E: a changed economy kept the stored reward head")
    check(same(head_e, head_c), "E: the reward head is not the same fresh one the default arm builds")
    ok("E. changed economy: skipped = %s; reward head dropped, identical to the default arm" % sk_e.strip())


def main():
    import torch
    torch.set_num_threads(int(os.environ.get("PORT_THREADS", 4)))
    import brain_portability as bp
    bp.PORTABLE = False
    t0 = time.time()
    print("[%s] seg=%d streams=%d image=%d device=%s" % (NAME, bp.SEG, bp.STREAMS, bp.IMAGE, bp.DEVICE))
    contract_a()
    tmp = tempfile.mkdtemp(prefix="brain_port_smoke_")
    try:
        contract_b(bp, tmp)
        contract_cde(bp, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("[%s] ALL PASS (%d contracts, %.0fs)" % (NAME, N[0], time.time() - t0))


if __name__ == "__main__":
    main()
