"""With saved skills off, SkyBot must still know which actions a game has (ASS-047 8.2).

2026-12-29, job 1539: switching saved skills off also took away the list of real actions, because only the skill executor was ever handed
it. SkyBot chose among all 48 columns of a 5-action game, every other column is played as the no-op, and it stood idle nine times in ten
(`basic` -180.2 against +77.5; entropy 3.85 against 1.51). The test of that change had asked only whether the switches were off.

  A  Choosing: a 48-column policy on a 5-action game, called with what the loop hands it (`_act_kw`), never picks a column the game lacks,
     in 400 draws, with the working memory on and off. Falsifier: without the list more than half the draws fall outside.
  B  Learning: every row `_ppo_store` keeps carries the same list, so the update's entropy is over 5 actions (at most ln 5). Falsifier:
     rows stored without it give an entropy above ln 5.
  C  Not touched: skills on (the executor applies its own), a body with joints, a game without a list -> None, and the kwargs are {}.
  D  A list that forgets the no-op still allows it; a list shorter or longer than the head fits.
  E  Both live bodies: the no-skills path is called with `_act_kw` in 2 places, and rows are stored only through `_ppo_store` there.

Run: PYTHONPATH=. ./venv/bin/python tests/policy/_plain_mask_smoke.py
"""
import math
import os
import sys
import types

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from developmental_ai.core.developmental_loop import DevelopmentalAI as Loop  # noqa: E402
from developmental_ai.policy.actor_critic import StandaloneActorCritic  # noqa: E402

FAILS = []
HEAD, NATIVE, OBS = 48, 5, 16


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def game_mask(n=NATIVE, width=HEAD):
    m = np.zeros(width, dtype=bool)
    m[:n] = True
    return m


def loop(masks, executor=None, discrete=True, memory="none"):
    """The real methods on a stand-in that holds only what they read."""
    torch.manual_seed(0)
    p = StandaloneActorCritic(obs_dim=OBS, action_dim=HEAD, hidden_dim=32, device="cpu", minibatch_size=32,
                              logit_range=5.0, **({"memory": memory} if memory != "none" else {}))
    s = types.SimpleNamespace(policy=p, option_executor=executor, is_discrete=discrete, _stream_masks=masks, _explore=None, _fast=None,
                              _fast_advice=None, _num_envs=2, _rt_store_rows=lambda n: [False] * n)
    for f in ("_plain_mask", "_act_kw", "_mem_kw", "_ppo_store"):
        setattr(s, f, types.MethodType(getattr(Loop, f), s))
    return s


def play(s, n, with_list=True):
    g, out = np.random.default_rng(0), []
    for t in range(n):
        o, e = g.random(OBS).astype(np.float32), t % 2
        kw = s._act_kw(e)
        if not with_list:
            kw.pop("action_mask", None)
        a, info = s.policy.select_action(o, **kw)
        out.append(int(a))
        row = dict(obs=o, action=a, reward=float(g.random()), done=(t + 1) % 20 == 0, log_prob=info["log_prob"], value=info["value"])
        if not with_list:
            row["action_mask"] = None
        s._ppo_store(e, row)
    return np.array(out)


for mem in ("none", "lstm"):
    s = loop([game_mask(), game_mask()], memory=mem)
    a = play(s, 400)
    off = loop([game_mask(), game_mask()], memory=mem)
    b = play(off, 400, with_list=False)
    check(f"A-{mem}", int((a >= NATIVE).sum()) == 0 and len(set(a.tolist())) == NATIVE and (b >= NATIVE).mean() > 0.5,
          f"{int((a >= NATIVE).sum())} of 400 draws fall on a column the game lacks; without the list {int((b >= NATIVE).sum())}")
    kept = [m is not None and int(np.asarray(m).sum()) == NATIVE for m in s.policy.rollout_masks]
    ea, eb = s.policy.train_step(n_epochs=1)["entropy"], off.policy.train_step(n_epochs=1)["entropy"]
    check(f"B-{mem}", len(kept) == 400 and all(kept) and ea <= math.log(NATIVE) + 1e-4 < eb,
          f"all {len(kept)} rows carry the list; entropy {ea:.2f} (ln 5 = {math.log(NATIVE):.2f}), without it {eb:.2f}")

on = loop([game_mask()], executor=object())
joints = loop([game_mask()], discrete=False)
free = loop([None, game_mask()])
none = loop(None)
check("C", on._plain_mask(0) is None and joints._plain_mask(0) is None and free._plain_mask(0) is None and none._plain_mask(0) is None
      and free._plain_mask(1) is not None and free._plain_mask(7) is None
      and on._act_kw(0) == {} and joints._act_kw(0) == {} and none._act_kw(0) == {},
      "skills on, joints, no list: nothing is added; a mixed fleet is asked stream by stream")

noop = game_mask()
noop[0] = False
short, long_ = loop([noop[:10]])._plain_mask(0), loop([game_mask(NATIVE, 60)])._plain_mask(0)
check("D", bool(short[0]) and short.shape == (HEAD,) and int(short.sum()) == NATIVE and long_.shape == (HEAD,) and int(long_.sum()) == NATIVE,
      "the no-op is always allowed; short and long lists fit the head")

src = open(os.path.join(ROOT, "developmental_ai/core/developmental_loop.py")).read()
check("E", src.count("**self._act_kw(e_i))") == 2 and src.count('_pi["log_prob"]') == src.count("self._ppo_store(_e, dict(\n                        obs=obs_list[_e]")
      and src.count('log_prob=primary_pol["log_prob"]') == 2, "both live bodies choose and store through the mended calls")

print("[plain_mask_smoke] ALL PASS" if not FAILS else f"[plain_mask_smoke] FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)
