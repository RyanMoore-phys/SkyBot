#!/usr/bin/env python3
"""Contracts for the curiosity training overlap (GOV-023 CP-8a, curiosity/train_overlap.py), CPU, the real LearningProgressCuriosity.

The owner's condition (2026-11-05): moving curiosity training off the acting path must not change the reward or lose drive. The
overlap runs the gradient step on a background thread and makes the next read of the weights wait, so the claim is EXACT: the
same rewards, the same prediction errors and the same final weights as the inline order (reward t, train t, reward t+1, ...).

  A  SAME SEQUENCE: 60 steps of correlated frames for 4 streams, inline vs overlapped, from the same initial weights: every step's
     learning-progress reward and raw prediction error are bit-identical, and so are the final parameters and Adam state.
  B  FALSIFIER: the same overlap with its barrier removed (the reward computed while the previous step may still be training, or
     before it) gives a DIFFERENT error sequence, so A can fail: the barrier is what keeps the reward unchanged.
  C  A FAILING STEP IS NOT SWALLOWED: a train_step that raises re-raises at the next read of the module, as it would have inline.
  D  THE MODULE STAYS ITSELF: isinstance holds, state_dict after a submit returns the weights AFTER that step, and the worker's
     own calls inside train_step (forward, parameters) do not wait on themselves (no deadlock: the suite would hang).
  With `--device cuda` (the GPU stage on `main`) A, B and D run on the GPU, where the training step runs on its own CUDA stream:
  the same rewards then also prove the stream hand-off (wait_stream / record_stream) is right.
  E  LOOP WIRING (source): the key read is `curiosity.train_overlap`, default false in configs/universal.yaml; the overlap is
     built after the module is constructed and never rebuilt; the shared helper `_curiosity_train` routes to it only on the
     unbatched path (train_every 1), so the three stepping bodies share one change.

    PYTHONPATH=. python tests/curiosity/_train_overlap_smoke.py [--device cuda]
"""
import faulthandler
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
faulthandler.dump_traceback_later(600, exit=True)      # a deadlock fails the suite instead of hanging it

import torch  # noqa: E402

from developmental_ai.curiosity.learning_progress import LearningProgressCuriosity  # noqa: E402
from developmental_ai.curiosity.train_overlap import TrainOverlap  # noqa: E402

FAILS = []
N, STEPS, D = 4, 60, 3 * 32 * 32
DEV = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cpu"
if DEV.startswith("cuda"):
    # deterministic kernels, so two inline runs are bit-identical and A can only fail through the overlap (cuDNN and cuBLAS
    # otherwise may choose non-deterministic algorithms, which would fail A for a reason that has nothing to do with it)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def make():
    torch.manual_seed(0)
    return LearningProgressCuriosity(obs_dim=D, action_dim=6, feature_dim=64, hidden_dim=64, pixel_obs=True, image_size=32,
                                     discrete_actions=True).to(DEV)


def data():
    g = torch.Generator().manual_seed(1)
    base = torch.rand(N, D, generator=g)
    frames, acts = [base], []
    for t in range(STEPS):
        frames.append((frames[-1] + 0.02 * torch.randn(N, D, generator=g)).clamp(0, 1))
        acts.append(torch.nn.functional.one_hot(torch.randint(6, (N,), generator=g), 6).float())
    return [f.to(DEV) for f in frames], [a.to(DEV) for a in acts]


def run(m, ov=None):
    frames, acts = data()
    rew, err = [], []
    for t in range(STEPS):
        o, a, n = frames[t], acts[t], frames[t + 1]
        r = m.compute_intrinsic_reward(o, a, n, stream_ids=list(range(N)))
        rew.append(r.clone())
        err.append(float(m.last_pred_error))
        if ov is None:
            m.train_step(o, a, n)
        else:
            ov.submit(o, a, n)
    if ov is not None:
        ov.wait()
    return torch.stack(rew), err


def main() -> int:
    m0 = make()
    r0, e0 = run(m0)
    m1 = make()
    ov = TrainOverlap(m1, DEV)
    r1, e1 = run(m1, ov)
    p_same = all(torch.equal(a, b) for a, b in zip(m0.state_dict().values(), m1.state_dict().values()))
    o_same = all(torch.equal(s0["exp_avg"], s1["exp_avg"]) for s0, s1 in
                 zip(m0.optimizer.state_dict()["state"].values(), m1.optimizer.state_dict()["state"].values()))
    print(f"  device {DEV}")
    check("A", torch.equal(r0, r1) and e0 == e1 and p_same and o_same,
          f"{STEPS} steps: rewards equal {torch.equal(r0, r1)} (nonzero {int((r0 != 0).sum())}), errors equal {e0 == e1}, "
          f"weights {p_same}, Adam {o_same}; overlap {ov.stats()}")

    m2 = make()
    ov2 = TrainOverlap(m2, DEV)
    ov2.barrier = False
    _r2, e2 = run(m2, ov2)
    check("B", e2 != e0, f"barrier removed: {sum(1 for a, b in zip(e0, e2) if a != b)} of {STEPS} errors differ")

    m3 = make()
    ov3 = TrainOverlap(m3, DEV)
    ov3._train = lambda *a: (_ for _ in ()).throw(RuntimeError("deliberate"))
    frames, acts = data()
    ov3.submit(frames[0], acts[0], frames[1])
    raised = False
    try:
        m3.compute_intrinsic_reward(frames[1], acts[1], frames[2], stream_ids=list(range(N)))
    except RuntimeError as e:
        raised = "deliberate" in str(e)
    check("C", raised, "a failing training step re-raised at the next reward")

    m4 = make()
    ov4 = TrainOverlap(m4, DEV)
    before = {k: v.clone() for k, v in m4.state_dict().items()}
    ov4.submit(frames[0], acts[0], frames[1])
    after = m4.state_dict()
    m5 = make()
    m5.train_step(frames[0], acts[0], frames[1])
    check("D", isinstance(m4, LearningProgressCuriosity) and any(not torch.equal(before[k], after[k]) for k in before)
          and all(torch.equal(after[k], v) for k, v in m5.state_dict().items()),
          "isinstance kept; state_dict after submit = weights after that step = inline")

    src = open(os.path.join(ROOT, "developmental_ai/core/developmental_loop.py")).read()
    cfg = open(os.path.join(ROOT, "configs/universal.yaml")).read()
    built = src.find("self._cur_overlap = TrainOverlap(self.curiosity")
    made = max(src.find("self.curiosity = LearningProgressCuriosity("), src.find("self.curiosity = IntrinsicCuriosityModule("))
    helper = src[src.find("    def _curiosity_train("):]
    helper = helper[:helper.find("\n    def ", 10)]
    unbatched = helper[helper.find("if _k <= 1:"):helper.find("# detach: holding")]
    check("E", '.get("train_overlap", False)' in src and re.search(r"^  train_overlap: false", cfg, re.M) is not None
          and 0 < made < built and src.count("TrainOverlap(") == 1 and "_ov.submit(" in unbatched and "_ov" not in helper[helper.find("# detach: holding"):],
          "key read and default off; built once after the module; routed only on the unbatched path of the shared helper")
    for o in (ov, ov2, ov3, ov4):
        try:
            o.close()
        except Exception:
            pass
    if FAILS:
        print(f"[train_overlap_smoke] FAILED: {', '.join(FAILS)}")
        return 1
    print("[train_overlap_smoke] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
