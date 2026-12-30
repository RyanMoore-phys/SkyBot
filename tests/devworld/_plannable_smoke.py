"""Contracts of tools/devworld/plannable.py (GOV-038 3.6, P-G; arXiv 2610.03137).
A the check reads 0 for an imagination that ignores the action (however much it drifts) and well over 0.05 for one that obeys it;
B the share of the picture that moves is counted right; C every arm starts from the same weights and the switch reaches WM2;
D a tiny training run reports every number."""
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import types

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools" / "devworld"), str(ROOT)]
import plannable as L  # noqa: E402


def quick():
    lift = torch.randn(2, 64)
    fake = lambda f: types.SimpleNamespace(rssm=types.SimpleNamespace(step=f))
    sl = torch.randn(50, 5, 64)
    deaf = L.action_sensitivity(fake(lambda s, a: s + 0.7), sl)
    obeys = L.action_sensitivity(fake(lambda s, a: s + (a @ lift)[:, None]), sl)
    mixed = L.action_sensitivity(fake(lambda s, a: s + 5.0 + 0.1 * (a @ lift)[:, None]), sl)
    assert deaf < 1e-6 and obeys > 0.9 and mixed < L.LEAST, (deaf, obeys, mixed)
    print(f"[A] ignores the action {deaf:.4f}; obeys it {obeys:.2f}; drifts with a whisper of it {mixed:.4f} (least {L.LEAST})")

    F = np.zeros((1, 3, 10, 10, 3), np.uint8)
    F[0, 1, :1, :5] = 200                                     # 5 of 100 pixels change, then nothing does
    F[0, 2] = F[0, 1]
    F[0, 2, 5, 5] = 5                                         # too faint to count
    assert abs(L.moving_share(F) - 0.025) < 1e-9
    print("[B] the moving share counts visible changes only")

    from developmental_ai.world_model.wm2 import WM2WorldModel
    ms = {}
    for arm, kw in L.ARMS.items():
        torch.manual_seed(1)
        ms[arm] = WM2WorldModel(obs_dim=3 * 64 * 64, action_dim=2, image_size=64, proprio_dim=6, **kw)
    base = ms["off"].state_dict()
    assert all(torch.equal(v, m.state_dict()[k]) for m in ms.values() for k, v in base.items())
    assert [m.inverse_weight for m in ms.values()] == [0.0, 1.0, 1.0] and ms["shuffled"].inverse_shuffle
    print("[C] every arm starts from the same weights; only the lesson differs")


def life():
    with tempfile.TemporaryDirectory() as d:
        o = os.path.join(d, "x")
        p = subprocess.run([sys.executable, str(ROOT / "tools/devworld/plannable.py"), "train", "--seed", "1", "--out", o, "--episodes",
                            "2", "--updates", "2", "--reader-steps", "3", "--eval", "2", "--test-episodes", "4", "--candidates", "8"],
                           cwd=ROOT, env={**os.environ, "PYTHONPATH": "."}, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-2000:]
        s = json.load(open(os.path.join(o, "summary.json")))["arms"]
    assert set(s) == set(L.ARMS) and s["off"]["inverse"] == 0.0 < s["on"]["inverse"]
    for r in s.values():
        assert np.isfinite([r["sensitivity"], r["reach"]["felt"]["final"], r["reach"]["picture"]["final"], r["lamps"]["lawful"], *r["posture_error_rad"]]).all()
    print("[D] a tiny training run reports every number")


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    if part in ("all", "quick"):
        quick()
    if part in ("all", "life"):
        life()
    print("[plannable_smoke] " + ("ALL PASS" if part == "all" else f"{part} PASS"))
