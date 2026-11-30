"""GOV-030 AF-17, working memory across death (owner, 2026-11-18: "start building the next phase and queue it"; ASS-034
Amendment 13). Mac-ok, a few seconds.

    PYTHONPATH=. python tests/world_model/_carry_across_death_smoke.py

WHY. GOV-030 5.1 / ADR-012 B1: a death is an experience, not an erasure. Today a stream's world-model state (h, z) is zeroed at
every death while acting, and a training window never crosses a death (or, with MEM-1b, resets at it). With
world_model.carry_across_death ONE switch makes both sides keep the state: acting keeps h, z at a death (an engine crash still
resets), training samples windows across deaths and trains THROUGH them with no reset and no mask. If acting carried while
training reset (or the reverse), the model would be trained on a different process than the one it runs: the contract below
fails then.

Contracts:
  A  Acting: death_reset(row, keep_state=True) keeps that row's h and z; the default still zeroes them (today unchanged); other
     rows are untouched either way.
  B  Training: with carry on, a window holding a death is observed with NO episode start (is_first None) and is counted as
     crossing; with MEM-1b on, the same window resets at the death (is_first marks the row after it); with both off, nothing
     resets and nothing is counted.
  C  The two rules are refused together, in both orders (the loop sets carry first; cold review 2026-11-18).
  D  Training and acting agree: one key read into one variable drives the acting keep (not on a crash), the model's switch, and
     the sampler at BOTH world-model training paths; falsifier: the same check FAILS on a source where one sampling path does
     not pass it (acting carries, training does not sample across deaths). Since the cold review also: acting re-observes a death
     step with the RESPAWN frame (the frame the replay stores and the trainer observes; the terminal frame is never stored), a
     loop-level restart (step timeout, heal) resets like a crash, and the switch is refused in the episodic body (each a
     falsifier); the counter counts training windows only (held-out scoring runs without gradients).
  E  The real effect in the model: with carry on, the state after a death in a training window CONTINUES from the one before
     (it differs from a fresh start), and equals the state computed with no reset at all.
  F  Off: configs/universal.yaml ships carry_across_death false and affect.log_actions false; with log_actions off the
     appraisal dump rows carry no action; on, each row carries `a`.
"""
import json
import os
import sys
import tempfile

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from developmental_ai.affect.appraisal import Appraisal  # noqa: E402
from developmental_ai.core.lifelong_state import LifelongState  # noqa: E402
from developmental_ai.world_model.rssm import WorldModel  # noqa: E402

FAILS = []
IMG = 16


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def wm(seed=3):
    torch.manual_seed(seed)
    return WorldModel(obs_dim=3 * IMG * IMG, action_dim=4, stochastic_size=4, stochastic_classes=4, deterministic_size=32,
                      hidden_dim=32, pixel_obs=True, image_size=IMG)


def batch(B=2, L=8, seed=5):
    g = torch.Generator().manual_seed(seed)
    obs = torch.rand(B, L, 3 * IMG * IMG, generator=g)
    act = F.one_hot(torch.randint(0, 4, (B, L), generator=g), 4).float()
    cont = torch.ones(B, L)
    cont[0, 3] = 0.0                                   # window 0 holds a death at step 3; window 1 none
    return obs, act, cont


def spy_first(m, obs, act, cont, grad=False):
    seen = {}
    orig = m.observe_sequence

    def spy(*a, **k):
        seen["is_first"] = k.get("is_first")
        return orig(*a, **k)
    m.observe_sequence = spy
    with torch.set_grad_enabled(grad):
        m.compute_loss(obs, act, torch.zeros(obs.shape[:2]), cont)
    m.observe_sequence = orig
    return seen.get("is_first")


def agreement(src):
    """True when one variable drives the acting keep, the model's switch and both world-model sampling paths."""
    key = 'self._carry_death = bool(wm_cfg.get("carry_across_death", False))'
    keep = 'bool(getattr(self, "_carry_death", False)) and not _crashed     # GOV-030 AF-17: a death is lived through'
    model = "if self._carry_death:\n            self.world_model.set_carry_across_death(True)"
    samp = src.count('cross_episode=bool(getattr(self, "_cross_episode", False) or getattr(self, "_carry_death", False))')
    reobs = 'the replay stores the RESPAWN frame as the row after a death'
    restart = "and not bool(restarted[e_i]))"
    episodic = "world_model.carry_across_death needs the lifelong body"
    return (src.count(key) == 1 and src.count(keep) == 1 and model in src and "keep_state=_keep" in src and samp == 2
            and src.count(reobs) == 1 and src.count(restart) == 1 and episodic in src)


def main():
    print("[carry-across-death] A: acting")
    st = {"h": torch.ones(3, 5), "z": torch.ones(3, 4)}
    ls = LifelongState(st)
    ls.death_reset(1, keep_state=True)
    kept = bool(st["h"][1].eq(1).all() and st["z"][1].eq(1).all())
    ls.death_reset(2)
    zeroed = bool(st["h"][2].eq(0).all() and st["z"][2].eq(0).all())
    check(kept and zeroed and bool(st["h"][0].eq(1).all()), f"A keep_state keeps the row ({kept}); default zeroes ({zeroed}); others untouched")

    print("[carry-across-death] B: training")
    obs, act, cont = batch()
    m = wm()
    m.set_carry_across_death(True)
    spy_first(m, obs, act, cont)                     # no-grad (the held-out scoring): not counted (cold review)
    held = dict(m.carry_stats)
    f_carry = spy_first(m, obs, act, cont, grad=True)
    cs = dict(m.carry_stats)
    m2 = wm()
    m2.set_cross_episode(True)
    f_mem = spy_first(m2, obs, act, cont)
    m3 = wm()
    f_off = spy_first(m3, obs, act, cont)
    check(held == {"windows": 0, "crossing": 0} and f_carry is None and cs == {"windows": 2, "crossing": 1} and f_mem is not None and float(f_mem[0, 4]) > 0
          and f_off is None and getattr(m3, "carry_stats", None) is None,
          f"B carry: is_first {f_carry}, counters {cs}; MEM-1b: start marked at row 4 ({None if f_mem is None else float(f_mem[0, 4])}); off: {f_off}")

    print("[carry-across-death] C: the two rules are refused together")
    m4 = wm()
    m4.set_cross_episode(True)
    try:
        m4.set_carry_across_death(True)
        refused = False
    except ValueError as e:
        refused = "carry_across_death" in str(e) and "cross_episode_windows" in str(e)
    m6 = wm()
    m6.set_carry_across_death(True)
    try:
        m6.set_cross_episode(True)                   # the loop's own order (cold review: this order did not raise)
        refused2 = False
    except ValueError as e:
        refused2 = "carry_across_death" in str(e)
    check(refused and refused2, f"C refused in both orders ({refused}, {refused2})")

    print("[carry-across-death] D: training and acting agree (one switch)")
    src = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    broken = src.replace('cross_episode=bool(getattr(self, "_cross_episode", False) or getattr(self, "_carry_death", False))',
                         'cross_episode=bool(getattr(self, "_cross_episode", False))', 1)
    no_reobs = src.replace("the replay stores the RESPAWN frame as the row after a death", "(removed)")
    no_guard = src.replace("and not bool(restarted[e_i]))", "and True)")
    check(agreement(src) and not agreement(broken) and not agreement(no_reobs) and not agreement(no_guard),
          f"D agreement holds on the loop ({agreement(src)}); fails without one sampling path ({not agreement(broken)}), without the "
          f"respawn re-observe ({not agreement(no_reobs)}), without the restart guard ({not agreement(no_guard)})")
    i_re = src.find("the replay stores the RESPAWN frame as the row after a death")
    i_ll = src.find("obs_list[e_i] = next_obs_list[e_i]  # (no truncation in LL)")
    check(0 < i_ll < i_re < i_ll + 400, "D the respawn re-observe sits in the lifelong body, right after its obs-advance loop")

    print("[carry-across-death] E: the state carries through the death in a training window")
    obs, act, cont = batch(B=1)
    m5 = wm(7)
    m5.eval()
    with torch.no_grad():
        torch.manual_seed(1)
        s_none, _ = m5.observe_sequence(obs, act, None, is_first=None)
        xf = torch.zeros(1, obs.shape[1])
        xf[0, 4] = 1.0
        torch.manual_seed(1)
        s_reset, _ = m5.observe_sequence(obs, act, None, is_first=xf)
    same_before = torch.allclose(s_none["h"][0, :4], s_reset["h"][0, :4])
    differs_after = not torch.allclose(s_none["h"][0, 4], s_reset["h"][0, 4])
    m5.set_carry_across_death(True)
    f5 = spy_first(m5, obs, act, cont)
    check(same_before and differs_after and f5 is None, f"E before the death equal ({same_before}); after it the carried state differs "
                                                       f"from a reset ({differs_after}); carry trains on the carried one (is_first {f5})")

    print("[carry-across-death] F: off, and the action column")
    import yaml
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "universal.yaml")))
    off = (cfg["world_model"].get("carry_across_death") is False and (cfg.get("affect") or {}).get("log_actions") is False)
    d = tempfile.mkdtemp()
    ap = Appraisal(1, dump=os.path.join(d, "a.jsonl"), report_every=10)
    ap.step({"S": [1.0]}, [""], None)
    ap.step({"S": [1.0]}, [""], None, actions=[3])
    ap.close()
    rows = [json.loads(x) for x in open(os.path.join(d, "a.jsonl"))]
    check(off and "a" not in rows[0] and rows[1].get("a") == 3, f"F shipped off ({off}); rows {rows}")

    print("[carry-across-death] " + ("ALL PASS" if not FAILS else f"FAILED {len(FAILS)}"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
