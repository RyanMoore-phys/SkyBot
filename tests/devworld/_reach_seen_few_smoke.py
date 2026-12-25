"""What GOV-038 3.9.9 teaches its touch readers from is what the brain lived.

  A  the slots replayed from a stored life are the ones WM2 gets living it moment by moment: each picture with the movement that LED to it.
     FALSIFIER: with each picture beside the movement chosen THEN, they are not.
  B  a touch belongs to its own moment; the first moments of a ball are left out; every ball of every stream is there once.
  C  `half`: half of every batch are touches. FALSIFIER: the plain draw gives about their share of the life.
  D  plain teaching is reach_seen_probe's own, weight for weight.
Run: PYTHONPATH=. python tests/devworld/_reach_seen_few_smoke.py
"""
import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools", "devworld")]
import reach_seen_few as F  # noqa: E402
import reach_seen_probe as P  # noqa: E402


def main() -> int:
    from developmental_ai.policy.body_planner import SlotReader
    from developmental_ai.world_model.wm2 import WM2WorldModel
    torch.manual_seed(0)
    torch.set_num_threads(4)
    wm = WM2WorldModel(obs_dim=3 * 64 * 64, action_dim=2, image_size=64, proprio_dim=4).eval()
    with torch.no_grad():                                         # a newborn's prediction starts at zero: no movement would matter
        [q.add_(0.05 * torch.randn_like(q)) for q in wm.rssm.parameters()]
    rng, balls, T = np.random.default_rng(0), 2, F.MOMENTS
    with tempfile.TemporaryDirectory() as life:
        lived = []
        for s in range(2):
            d = os.path.join(life, "out", "brain", "logs", "checkpoints", "replay_buffer", f"stream_{s}")
            os.makedirs(d)
            n = balls * T
            a = dict(observations=rng.integers(0, 256, (n, 3 * 64 * 64), np.uint8), actions=rng.uniform(-1, 1, (n, 2)).astype(np.float32),
                     dones=(np.arange(n) % T == T - 1).astype(np.float32), proprio=rng.random((n, 9)).astype(np.float32))
            [np.save(os.path.join(d, k + ".npy"), v) for k, v in a.items()]
            lived.append(a)
        z, t, feel = F.own_life(wm, life, "cpu", 6)

    def step_by_step(a, e, shift):
        st, rows, r = wm.rssm.initial_state(1, "cpu"), [], slice(e * T, (e + 1) * T)
        x, act, body = (torch.as_tensor(a[k][r]).float() for k in ("observations", "actions", "proprio"))
        with torch.no_grad():
            for i in range(T):
                led = act[i - shift][None] if i >= shift else torch.zeros(1, 2)
                st, _ = wm.rssm.observe_step(st, led, wm.embed(x[i][None] / 255.0, body[i][None]))
                rows.append(wm.rssm.slots_of(st)[0])
        return torch.stack(rows)[P.WARM:]
    gap = [max(float((z[2 * s + e] - step_by_step(lived[s], e, k)).abs().max()) for s in range(2) for e in range(balls)) for k in (1, 0)]
    assert gap[0] < 1e-3 and gap[1] > 20 * max(gap[0], 1e-6), gap
    print(f"  A ok: replayed = lived (largest difference {gap[0]:.1e}); with the wrong movement {gap[1]:.1e}")

    assert z.shape[:2] == (4, T - P.WARM) == t.shape
    for s in range(2):
        want = lived[s]["proprio"].reshape(balls, T, 9)[:, P.WARM:]
        assert np.array_equal(t[2 * s:2 * s + 2].numpy(), want[..., 6] > 0.5) and np.array_equal(feel[2 * s:2 * s + 2].numpy(), want[..., :4])
    print("  B ok: touches and feeling sit at their own moments")

    Y, g = (torch.arange(2000) % 25 == 0).float(), torch.Generator().manual_seed(0)
    half, plain = (np.mean([float(Y[F.draw(Y, h, g)].mean()) for _ in range(200)]) for h in (True, False))
    assert half == 0.5 and 0.03 < plain < 0.05, (half, plain)
    print(f"  C ok: touches in a batch: half {half}, plain {plain:.3f} (life 0.04)")

    X, Y = torch.randn(6, 40, 5, wm.rssm.D), torch.rand(6, 40) > 0.9
    one = F.teach_touch(wm.rssm.D, X, Y, "cpu", steps=20)
    two = P.teach(lambda: SlotReader(wm.rssm.D, 1), X, Y, "cpu", touch=True, steps=20)
    assert all(torch.equal(p, q) for p, q in zip(one.state_dict().values(), two.state_dict().values()))
    other = F.teach_touch(wm.rssm.D, X, Y, "cpu", half=True, steps=20)
    assert not all(torch.equal(p, q) for p, q in zip(one.state_dict().values(), other.state_dict().values()))
    print("  D ok: plain teaching is the probe's, `half` is not")
    print("[reach_seen_few] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
