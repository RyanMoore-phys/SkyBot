"""tools/devworld/collapse_where.py (GOV-039 8.31): the look inside a lesson changes nothing, its numbers are the true ones, and `gain` tells a push that fades from one that explodes."""
import os
import sys
import tempfile

import numpy as np
import torch

sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "..", "tools", "devworld")]
import collapse_where as W
from developmental_ai.world_model.wm2 import WM2Core, WM2WorldModel

torch.set_num_threads(2)


def brain(**k):
    torch.manual_seed(3), np.random.seed(3)
    return WM2WorldModel(obs_dim=3 * 64 * 64, action_dim=2, image_size=64, num_slots=3, deterministic_size=16, hidden_dim=16, gap_token=True, **k)


def study(watch, clip=100.0, n=4, keep=(0, 0), into=None):
    wm, rng = brain(grad_clip=clip), np.random.default_rng(0)
    rows, now, undo = W.stand_in(keep, into) if watch else ([], {}, lambda: None)
    truth = []
    try:
        for _ in range(n):
            wm.train_step(torch.as_tensor(rng.random((2, 12, 3 * 64 * 64)), dtype=torch.float32), torch.as_tensor(rng.random((2, 12, 2)), dtype=torch.float32), torch.zeros(2, 12), torch.ones(2, 12))
            truth.append(wm.last_step_stats["grad_norm"])
    finally:
        undo()
    return torch.cat([p.detach().flatten() for p in wm.parameters()]), np.random.rand(), rows, truth


before = WM2WorldModel.train_step, WM2Core.attend
plain, luck, _, truth = study(False)
seen, luck2, rows, truth2 = study(True)
assert torch.equal(plain, seen) and luck == luck2 and truth == truth2 and (WM2WorldModel.train_step, WM2Core.attend) == before, "the look inside changed the study"
print("A nothing is changed, to the last bit: PASS")
for clip in (100.0, 1e-3):                                        # the parts together are the whole push, also where the limit has shortened it
    for gn, parts, back, look in study(True, clip)[2]:
        assert abs(np.sqrt(np.square(parts).sum()) - gn) < 1e-3 * gn, (clip, gn, parts)
        assert back.shape == (2, 12, 2) and np.isfinite(back[0]).all() and np.isfinite(back[1]).all() and (back > 0).all() and len(look) == len(W.LOOK) and np.isfinite(look).all()
for clip in (100.0, 1e-3):                                        # with wm2.part_limit the parts are told as they pushed, not as they were held: here every part IS held
    wm = brain(grad_clip=clip, part_limit=5.0)
    rows, _, undo = W.stand_in()
    x = torch.rand(2, 12, 3 * 64 * 64), torch.rand(2, 12, 2), torch.zeros(2, 12), torch.ones(2, 12)
    try:
        wm.train_step(*x)
        wm.optimizer.state[wm.rssm.init]["part_pushes"] = (wm.last_part_push / 1000).clamp(min=1e-9).expand(wm.PART_WINDOW, -1).clone()
        wm.train_step(*x)
    finally:
        undo()
    gn, parts = rows[-1][:2]
    assert min(v for v, p in zip(wm.parts_held().values(), parts) if p > 0) == 1 and abs(np.sqrt(np.square(parts).sum()) - gn) < 1e-3 * gn, (gn, parts, wm.parts_held())
wm = brain()
assert {W.part_of(n) for n, _ in wm.named_parameters()} == set(W.NAMES), "a part nobody belongs to"
try:
    W.part_of("rssm.unheard_of")
    raise SystemExit("an unknown weight passed")
except ValueError:
    pass
print("B the parts add up to the whole push, with the limit and without: PASS")
with tempfile.TemporaryDirectory() as td:                         # a kept lesson is the lesson: taught again, it pushes as hard
    _, _, _, truth = study(True, keep=(2, 3), into=td)
    assert os.listdir(td) == ["lesson_2.pt"]
    got = torch.load(os.path.join(td, "lesson_2.pt"), weights_only=False)
    wm = WM2WorldModel(**got["init"])
    wm.load_state_dict(got["wm"]), np.random.set_state(got["luck"])
    wm.train_step(*got["lesson"], **got["more"])
    assert wm.last_step_stats["grad_norm"] == truth[2] != truth[1]
print("C a kept lesson can be taught again exactly: PASS")
rng = np.random.default_rng(1)
x, a, gap = torch.as_tensor(rng.random((2, 12, 3 * 64 * 64)), dtype=torch.float32), torch.zeros(2, 12, 2), torch.zeros(2, 12)
attend, step = WM2Core.attend, WM2Core.step
try:                                                              # known answers: sorting multiplies by s, prediction by p
    for s, p in ((1.5, 1.0), (1.0, 2.0), (.5, 1.2)):
        WM2Core.attend, WM2Core.step = (lambda c, f, z, s=s: (z * s, None)), (lambda c, z, a=None, gap=None, h=None, p=p: z * p)
        got = W.gain(brain().eval(), x, a, gap)
        assert np.allclose(got, [[s * p, s, p]] * 2, rtol=1e-4), (s, p, got)
        assert np.allclose(W.stretch(brain().eval(), x, a, gap), s, rtol=1e-4), "one moment's sorting"
finally:
    WM2Core.attend, WM2Core.step = attend, step
real = W.gain(brain().eval(), x, a, gap)
assert np.isfinite(real).all() and np.allclose(real[:, 0], real[:, 1] * real[:, 2], rtol=1e-4)
print("D gain gives back the growth that was put in, share by share: PASS")
wm = brain().eval()                                              # beside the whole table of slopes of one moment: the largest singular value is the answer
f = wm.rssm.features(wm._frames(x[:, 0])[0])[:1]
z = wm.rssm.init.detach()[None] + .1
J = torch.autograd.functional.jacobian(lambda s: wm.rssm.attend(f, s)[0], z).view(z.numel(), -1)
real_attend, frames = WM2Core.attend, []
WM2Core.step = lambda c, s, a=None, gap=None, h=None: z.expand(len(s), -1, -1)
try:
    got = W.stretch(wm, x[:1, :1].expand(1, 3, -1), a[:1, :3], gap[:1, :3], rounds=60)
finally:
    WM2Core.step = step
assert np.allclose(got, float(torch.linalg.matrix_norm(J, 2)), rtol=1e-2), (got, float(torch.linalg.matrix_norm(J, 2)))
print("E stretch is the largest singular value of one moment's sorting: PASS")
with tempfile.TemporaryDirectory() as td:
    _, _, _, truth = study(True, keep=(2, 3), into=td)
    path = os.path.join(td, "lesson_2.pt")
    got, kept = W.cuts(path), torch.load(path, weights_only=False)
    assert abs(got["as it is"] - truth[2]) < 1e-3 * truth[2] and WM2Core.attend is attend
    calm = WM2WorldModel(**{**kept["init"], "calm_sort": True})
    calm.load_state_dict(kept["wm"]), np.random.set_state(kept["luck"])
    calm.train_step(*kept["lesson"], **kept["more"])
    assert abs(got["query"] - calm.last_step_stats["grad_norm"]) < 1e-3 * got["query"], "`query` is not wm2.calm_sort"
    late = WM2WorldModel(**{**kept["init"], "last_round": True})
    late.load_state_dict(kept["wm"]), np.random.set_state(kept["luck"])
    late.train_step(*kept["lesson"], **kept["more"])
    assert abs(got["first_round"] - late.last_step_stats["grad_norm"]) < 1e-3 * got["first_round"], "`first_round` is not wm2.last_round"
print("F the cuts are the switches they are named after, on the very lesson: PASS")
print("[collapse_where_smoke] ALL PASS")
