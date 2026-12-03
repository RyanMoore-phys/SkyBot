"""RES-015 IMP-44 and IMP-45 (owner, 2026-11-04): the agent's own prediction of its remaining life, its pain and its imagined fear.

The owner asked for a pain signal that is NOT a hard-wired cue ("the pain signal NOT hard-wired red-flash pain ... the agent predicting
its own life ... make sure this is universal across any game or experience"), and for a fear link: "seeing a mob might trigger pain
despite there not being any pain". core/life_value.py learns v(s), the share of a horizon the agent expects to live, from the end of
its own lives only; pain is the plain difference of log v; fear is a drop of log v foreseen in the world model's imagined futures.
These contracts would catch each way it could be wrong:

    A. Universal: the module names no game, engine variable, colour or cue, and the loop decides a death by one rule for every game.
    B. A cue that comes before death is learned to lower v, and a cue that does not is not ("a cow that never hurts").
    C. Pain is the plain difference: exactly 0 while v holds, it telescopes over a life, nothing is paid before the warm-up,
       across a break that is not a death, or for being reborn.
    D. The shifted control pays the same values, later.
    E. Fear: the imagined value's arithmetic; a foreseen drop costs, the usual bias does not, and no foreseen drop costs 0.
    F. True labels reach a life's transitions at its death and never an overwritten slot.
    G. The loop: one helper called from both stepping bodies, off when the block is absent, the config key declared.
    H. The head saves and reloads, and a head of another width starts fresh.
    I. In the REAL loop (CartPole with a body, the harness of `_policy_bench_loop_smoke`, whose episodes end when the pole falls, a
       terminated episode with no death flag): the head trains on both streams, fear imagines with the live actor, pain and fear
       are paid, and nothing fails. A part can pass alone and die in the trainer (the PC core's first boot).

Run: PYTHONPATH=. python tests/curiosity/_life_value_smoke.py
"""
import ast
import math
import os
import re
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np
import torch

from developmental_ai.core.life_value import LifeValue

LOOP = os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")
SRC = os.path.join(ROOT, "developmental_ai", "core", "life_value.py")
PASS = []


def ok(name):
    PASS.append(name)
    print(f"  PASS {name}")


def code_only(path):
    """The module's source without its docstrings and comments, so the universality check reads what runs."""
    tree = ast.parse(open(path).read())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and node.body and isinstance(node.body[0], ast.Expr) \
                and isinstance(getattr(node.body[0], "value", None), ast.Constant) and isinstance(node.body[0].value.value, str):
            node.body = node.body[1:] or [ast.Pass()]
    return ast.unparse(tree)


def test_a_universal():
    src = code_only(SRC).lower()
    for word in ("doom", "vizdoom", "minecraft", "minerl", "health", "damage", "red", "flash", "screen_fx", "monster", "enemy", "kill", "map0", "evaluator"):
        assert not re.search(rf"\b{word}\b", src), f"the life value must not name {word!r}: it would not be universal"
    loop = open(LOOP).read()
    body = loop[loop.index("def _life_events"):loop.index("def _life_value_step")]
    assert 'w.get("died")' in body and "if \"died\" in w else not rst" in body, "one rule: the game interface's death flag, else gymnasium's terminated"
    for word in ("doom", "minecraft", "game ==", "evaluator", "HEALTH"):
        assert word not in body, f"the death rule must not branch on {word!r}"
    from developmental_ai.core.developmental_loop import DevelopmentalAI as DL
    ev = DL._life_events
    infos = [{"world": {"died": True}}, {"world": {"died": False}}, {"env_restarted": True, "rewind": True}, {}, {}, {}]
    died, broke = ev([True, True, True, True, False, False], [False, False, False, False, True, False], infos, 6)
    assert died == [True, False, False, True, False, False], died
    assert broke == [False, True, True, False, True, False], broke
    ok("A: names no game, engine value, colour or cue; a death is the game's own flag, else a terminated episode; exits, rewinds and restarts are breaks")


def life_stream(lv, rng, n_lives=60, with_cue=True):
    """One stream's lives: a 6-d latent, feature 0 = a cue. With the cue, it appears 20 decisions before every death; feature 1 is a
    distractor that appears as often but has nothing to do with death."""
    for _ in range(n_lives):
        T = int(rng.integers(150, 260))
        for t in range(T):
            x = rng.normal(0, 0.1, 6).astype(np.float32)
            if with_cue and t >= T - 20:
                x[0] += 2.0
            if (t // 20) % 7 == 3:
                x[1] += 2.0
            lv.observe(torch.from_numpy(x).unsqueeze(0), [False], [False])
        lv.observe(torch.from_numpy(rng.normal(0, 0.1, 6).astype(np.float32)).unsqueeze(0), [True], [False])


def test_b_learned_cue():
    torch.manual_seed(0)
    # near=20: the cue appears 20 decisions before a death, so only those can be told apart; with the default 32, 12 of the "near"
    # decisions come before any cue and a perfect head reads about 0.8 (the first pre-flight, 2026-11-04, was this test's defect)
    lv = LifeValue(6, 1, "cpu", gamma=0.99, hidden=32, lr=3e-3, batch=128, train_every=4, steps=2, capacity=40000, warmup=10 ** 9, near=20)
    life_stream(lv, np.random.default_rng(0))
    base = np.zeros((1, 6), np.float32)
    cue, dis = base.copy(), base.copy()
    cue[0, 0] = 2.0
    dis[0, 1] = 2.0
    lb, lc, ld = (float(lv.log_v(torch.from_numpy(a))) for a in (base, cue, dis))
    s = lv.summary()
    assert lc < lb - 1.0, f"the cue that comes before death must lower the predicted life: {lc:.2f} vs {lb:.2f}"
    assert abs(ld - lb) < 0.5 * abs(lc - lb), f"a distractor that never comes before death must not: {ld:.2f} vs {lb:.2f}"
    assert s["death_auc"] > 0.8 and s["life_r"] > 0.5, s
    ok(f"B: the cue that precedes death lowers log v by {lb - lc:.2f}, the distractor by {lb - ld:.2f}; AUC {s['death_auc']:.2f}, r {s['life_r']:.2f} on finished lives")


class Frozen(LifeValue):
    """A head with a fixed answer, so the pay is checked by arithmetic: log v = -a * feature 0."""
    def __init__(self, a=1.0, **kw):
        super().__init__(2, 1, "cpu", warmup=0, train_every=10 ** 9, **kw)
        self.a = a
        self.trained = 1

    def log_v(self, latent, target=False):
        return torch.clamp(-self.a * latent[:, 0].float(), min=math.log(self.v_min), max=0.0)


def lat(x):
    return torch.tensor([[float(x), 0.0]])


def test_c_pain_is_a_plain_difference():
    lv = Frozen(pain_weight=0.5)
    pays = [lv.observe(lat(0.2), [False], [False])[0] for _ in range(50)]
    assert all(p == 0.0 for p in pays), "holding still where the predicted life holds pays exactly 0"
    path = [0.2, 0.5, 1.5, 0.9, 2.5]
    pays = [lv.observe(lat(x), [False], [False])[0] for x in path]
    assert all(abs(p - 0.5 * -(b - a)) < 1e-6 for p, a, b in zip(pays, [0.2] + path[:-1], path)), pays
    assert pays[3] > 0, "a recovery refunds"
    death = lv.observe(lat(0.0), [True], [False])[0]
    assert abs(death - 0.5 * (math.log(lv.v_min) - (-2.5))) < 1e-6
    total = sum(pays) + death
    assert abs(total - 0.5 * (math.log(lv.v_min) - (-0.2))) < 1e-6, "a life telescopes to w * (log(1 - g) - log v(start))"
    assert lv.observe(lat(0.0), [False], [False])[0] == 0.0, "nothing is paid for being reborn"
    lv.observe(lat(0.1), [False], [False])
    assert lv.observe(lat(3.0), [False], [True])[0] == 0.0, "nothing across a break that is not a death"
    cold = Frozen(pain_weight=0.5)
    cold.warmup, cold.trained = 100, 0
    cold.observe(lat(0.1), [False], [False])
    assert cold.observe(lat(2.0), [False], [False])[0] == 0.0, "nothing before the warm-up"
    ok("C: 0 while v holds; pays the fall, refunds a recovery; a life telescopes; no pay for rebirth, across a break or before warm-up")


def test_d_shift():
    rng = np.random.default_rng(1)
    xs = rng.uniform(0, 3, 400)
    a, b = Frozen(pain_weight=0.5), Frozen(pain_weight=0.5, shift=37)
    pa = [a.observe(lat(x), [False], [False])[0] for x in xs]
    pb = [b.observe(lat(x), [False], [False])[0] for x in xs]
    assert pb[:37] == [0.0] * 37 and np.allclose(pb[37:], pa[:-37]), "the control pays the same values 37 decisions late"
    ok("D: the shifted control pays exactly the same values, 37 decisions later")


class FakeWM(torch.nn.Module):
    """A world model whose imagined continue probability is low wherever feature 0 is high; the state does not change."""
    def __init__(self):
        super().__init__()
        object.__setattr__(self, "rssm", self)        # not a child module, or train() would recurse into itself

    def get_latent(self, s):
        return torch.cat([s["h"], s["z"]], dim=-1)

    def imagine_trajectory(self, s0, policy_fn, horizon, knowledge=None):
        lats, conts = [], []
        for _ in range(horizon):
            l = self.get_latent(s0)
            policy_fn(l)
            lats.append(l)
            conts.append(torch.where(l[:, :1] > 1.0, torch.full_like(l[:, :1], 0.5), torch.ones_like(l[:, :1])))
        return {"latents": lats, "continues": conts}


def test_e_fear():
    lv = Frozen(fear_weight=0.2, fear_horizon=4, fear_samples=2, fear_every=1, fear_ema=0.9)
    c = torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.5, 0.5, 0.5, 0.5]])
    v = lv.imagined_value(c, torch.tensor([0.5, 0.5]))
    g = lv.g
    want0 = (1 - g) * (1 + g + g ** 2) + g ** 3 * 0.5
    want1 = (1 - g) * (1 + g * 0.5 + g ** 2 * 0.25) + g ** 3 * 0.125 * 0.5
    assert torch.allclose(v, torch.tensor([want0, want1]), atol=1e-6), (v, want0, want1)
    wm = FakeWM()
    calls = []
    state = {"h": torch.tensor([[0.0], [2.0]]), "z": torch.tensor([[0.0], [0.0]])}
    lv.n = 2
    lv._fear_now, lv._dev_mean = [0.0, 0.0], [None, None]
    lv.fear_probe(wm, state, lambda l: calls.append(l.shape[0]))
    assert calls and calls[0] == 4, "every stream imagines fear_samples futures, batched"
    assert lv._fear_now == [0.0, 0.0], "the first probe sets the stream's usual bias, so nothing is felt yet"
    lv._dev_mean = [0.0, 0.0]
    lv.fear_probe(wm, state, lambda l: None)
    assert lv._fear_now[0] == 0.0 and lv._fear_now[1] > 0.1, lv._fear_now
    for _ in range(200):
        lv.fear_probe(wm, state, lambda l: None)
    assert lv._fear_now[1] < 0.01, "a drop that is always foreseen is the model's usual bias, and stops being felt"
    one = Frozen(fear_weight=0.2)
    one._fear_now = [0.4]
    one.observe(lat(0.0), [False], [False])
    assert abs(one.observe(lat(0.0), [False], [False])[0] - (-0.08)) < 1e-6, "fear is felt now, as a cost"
    ok(f"E: imagined value exact; a foreseen drop is felt ({lv.tel['fear_probes']} probes), the usual bias fades to 0, no drop costs 0")


def test_f_labels():
    lv = LifeValue(2, 1, "cpu", capacity=8, warmup=10 ** 9, train_every=10 ** 9)
    for k in range(5):
        lv.observe(lat(k), [False], [False])
    lv.observe(lat(9), [True], [False])
    y = lv._y[:lv._fill].tolist()
    g = lv.g
    assert np.allclose(y, [1 - g ** 5, 1 - g ** 4, 1 - g ** 3, 1 - g ** 2, 1 - g], atol=1e-6), y
    lv2 = LifeValue(2, 1, "cpu", capacity=4, warmup=10 ** 9, train_every=10 ** 9)
    for k in range(7):
        lv2.observe(lat(k), [False], [False])
    lv2.observe(lat(0), [True], [False])
    assert int((lv2._y >= 0).sum()) == 4 and np.isclose(float(lv2._y[(lv2._ptr - 1) % 4]), 1 - lv2.g), "only slots still holding this life are labelled"
    ok("F: a death labels its life's transitions 1 - g^(decisions left); an overwritten slot keeps no stale label")


def test_g_loop():
    src = open(LOOP).read()
    assert src.count("self._life_value_step(latent, rssm_state, intrinsic, dones, restarted, step_infos)") == 2, "both stepping bodies (CLAUDE.md 4.2)"
    body = src[src.index("def _life_value_step"):src.index("def _life_policy_fn")]
    assert 'if not _c.pop("enabled", False):' in body and "self._lv = False" in body, "absent block = off"
    grouped = os.path.join(ROOT, "tests", "infra", "_config_keys_smoke.py")
    keys = open(grouped if os.path.exists(grouped) else os.path.join(ROOT, "tests", "_config_keys_smoke.py")).read()
    assert '"life_value"' in keys, "the config key is declared optional"
    import yaml
    for cfg in ("configs/universal.yaml", "configs/minecraft_skybot.yaml"):
        assert "life_value" not in (yaml.safe_load(open(os.path.join(ROOT, cfg))) or {}), f"{cfg}: default off means absent"
    ok("G: one helper, called from both bodies; absent block = off; the key is declared")


def test_h_state():
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "life_value.pt")
        a = LifeValue(6, 1, "cpu", path=p, warmup=10 ** 9)
        a.trained = 1234
        a.save()
        b = LifeValue(6, 1, "cpu", path=p)
        x = torch.randn(3, 6)
        assert torch.allclose(a.log_v(x), b.log_v(x)) and b.trained == 1234
        c = LifeValue(7, 1, "cpu", path=p)
        assert c.trained == 0, "another latent width starts fresh"
    ok("H: saves and reloads; another width starts fresh")


def test_i_real_loop():
    import logging
    import shutil
    import yaml
    sys.path.insert(0, os.path.join(ROOT, "tests", "policy"))
    import _policy_bench_loop_smoke as H                     # its CartPole-with-a-body env; importing it changes the cwd to the root
    import developmental_ai.core.developmental_loop as dl
    from developmental_ai.environments.wrappers import DevelopmentalEnvWrapper
    tmp = tempfile.mkdtemp(prefix="life_value_loop_")
    warned = []

    class W(logging.Handler):
        def emit(self, r):
            if "life value failed" in r.getMessage():
                warned.append(r.getMessage())
    lg = logging.getLogger("developmental_ai.core.developmental_loop")
    h = W()
    lg.addHandler(h)
    try:
        state = {"n": 0}

        def fake(*a, **k):
            idx = state["n"]
            state["n"] += 1
            return DevelopmentalEnvWrapper(H.build_env(idx), normalize_obs=False), None
        dl.make_env = fake
        cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "default.yaml")))
        cfg["seed"] = 0
        cfg["world_model"].update({"stochastic_size": 8, "stochastic_classes": 8, "deterministic_size": 64, "encoder_hidden": 64, "decoder_hidden": 64, "batch_size": 4,
                                   "sequence_length": 8, "train_iters": 1, "buffer_capacity": 4000, "proprio": True})
        cfg["sensors"] = {"enabled": ["proprio", "screen_fx"]}
        cfg["parallel_envs"] = {"enabled": True, "num_envs": 2}
        cfg["lifelong"] = {"enabled": True, "forever": False, "segment_len": 40, "wm_train_every": 10 ** 9, "goal_horizon": 10 ** 9, "state_decay": 1.0,
                           "reset_on_death_only": True, "stop_file": os.path.join(tmp, "STOP")}
        cfg["policy"].update({"n_steps": 40, "minibatch_size": 8, "n_epochs": 1})
        cfg.setdefault("skill_bank", {})["storage_dir"] = os.path.join(tmp, "sb")
        cfg.setdefault("loop", {})["verbose"] = 0
        cfg["loop"]["log_dir"] = os.path.join(tmp, "logs")
        cfg.setdefault("llm", {})["enabled"] = False
        cfg["life_value"] = {"enabled": True, "pain_weight": 0.5, "fear_weight": 0.1, "warmup": 64, "batch": 32, "train_every": 2, "fear_every": 2,
                             "fear_horizon": 4, "fear_samples": 2, "report_every": 30}
        ai = dl.DevelopmentalAI(config=cfg)
        for _ in range(4):
            ai._collect_segment()
        lv = ai._lv
        assert lv is not False and lv is not None, f"the helper idled: {warned}"
        assert not warned, warned
        assert lv.calls >= 100 and lv.n == 2 and lv.trained > 0 and lv.warm, (lv.calls, lv.trained)
        s = lv.summary()
        assert lv.tel is not None and s["deaths"] >= 0
        assert os.path.exists(os.path.join(tmp, "sb", "life_value.pt")), "saved at its report"
        assert getattr(ai, "_lv_sum0", 0.0) != 0.0, "pain or fear reached stream 0's reward"
        probes = int(lv.calls // lv.fear_every)
        ok(f"I: the real loop ran {lv.calls} decisions on 2 streams: trained on {lv.trained} transitions, ~{probes} fear probes with the live actor, paid, saved")
    finally:
        lg.removeHandler(h)
        logging.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    for t in (test_a_universal, test_b_learned_cue, test_c_pain_is_a_plain_difference, test_d_shift, test_e_fear, test_f_labels, test_g_loop, test_h_state,
              test_i_real_loop):
        t()
    print(f"[_life_value_smoke] ALL PASS ({len(PASS)})")
