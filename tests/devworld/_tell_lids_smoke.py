"""Contracts of "missing from what it imagines, or too few moments that could teach it?" (GOV-038 3.28.2; tell_lids.py).

  A  what is said of a row is true of that very row of use_memory.rows: its ball, how far ahead, what was felt then, and a telling moment starts with the lids down, no lid met, and ends at one of the
     two places. FALSIFIER: the same one start later.
  B  rare telling moments: with half of each lesson made of them (`telling`), and by its own surprises, a touch sense learns what only the memory holds. FALSIFIERS: the memory emptied, and a few plain lessons.
  C  the readers find the ball's side where it is and nowhere else, and the hand's side in the slots. FALSIFIER: a side lost only in the telling moments is noticed.
  D  every answer has its case, and a passed exam goes before all of them; a known glass ball voids; two brains decide nothing; practice is refused.
"""
import json
import os
import subprocess
import sys
import tempfile
import types

import numpy as np
import torch

sys.path[:0] = [".", "tools", "tools/devworld", "tests/devworld"]
import tell_lids as L  # noqa: E402
import use_memory as U  # noqa: E402
from _use_memory_smoke import Core  # noqa: E402
from developmental_ai.policy.body_planner import rank_score  # noqa: E402

K, D, HH = 2, 4, 8


def main() -> int:
    rng, n, T = np.random.default_rng(0), 120, 30
    act = rng.normal(size=(n, T, 2)).astype(np.float32)
    act[:, 0] = 0
    down = np.arange(T)[None] >= rng.integers(8, 14, n)[:, None]
    met = rng.random((n, T)) < 0.06
    body = np.zeros((n, T, 8), np.float32)
    body[..., 6] = met & (rng.random((n, T)) < 0.5)
    c = {"x": np.zeros((n, T, 3), np.uint8), "body": body, "act": act, "down": down, "met": met}
    z, y = U.rows(types.SimpleNamespace(rssm=Core(), embed=lambda x, b: b), c, 6, "cpu", batch=17)["ahead"]
    m = L.meta(c, 6, batch=17)
    walked = np.cumsum(act[..., 0], 1)
    when = z[:, 0, 0].numpy().astype(int) - 1                                      # the moment meant, as the core itself counted it
    assert len(m["u"]) == len(z) and np.array_equal(m["felt"], y.numpy() > 0.5) and np.allclose(walked[m["ball"], when], z[:, 0, 1].numpy(), atol=2e-2)
    start = when - m["u"]
    clean = lambda t0: np.array([down[b, t] and not met[b, :t + 1].any() and met[b, w] for b, t, w in zip(m["ball"], t0, when)])
    assert np.array_equal(m["telling"], clean(start)) and not np.array_equal(m["telling"], clean(start + 1)) and m["telling"].sum() > 20
    assert set(m["u"]) == set(range(U.FIRST, U.AHEAD + 1)) and (m["covered"] | ~m["telling"]).all()
    i = L.one_a_ball(m, m["telling"])
    assert len(i) == len(np.unique(m["ball"][m["telling"]])) == len(np.unique(m["ball"][i])) and m["telling"][i].all()
    print(f"[A] {len(z)} rows, {int(m['telling'].sum())} of them telling, each what is said of it: PASS")

    def moments(n, share=0.03):
        side, hand, tell = rng.integers(0, 2, n) * 2.0 - 1, rng.integers(0, 2, n) * 2.0 - 1, rng.random(n) < share
        z = torch.as_tensor(rng.normal(0, .3, (n, K + HH // D, D)), dtype=torch.float32)
        z[:, 0, 1], z[:, 1, 0], z[:, K, 2] = torch.as_tensor(hand), torch.as_tensor(tell * 2.0 - 1), torch.as_tensor(side)
        return z, torch.as_tensor(tell & (side == hand)).float(), tell, side, hand
    (z, y, tell, side, hand), (zf, yf, tf, sf, hf) = moments(20000), moments(6000)
    empty = lambda v: torch.cat([v[:, :K], torch.zeros_like(v[:, K:])], 1)
    rank = lambda draw, steps, x=z, xf=zf: rank_score(L.says(L.teach(lambda: U.Reader(K, D, HH, True), x, y, "cpu", steps, draw, tell), xf[torch.as_tensor(tf)], "cpu"), yf.numpy()[tf] > 0.5)
    got = {"telling": rank("telling", 250), "surprised": rank("surprised", 250), "emptied": rank("telling", 250, empty(z), empty(zf)), "few plain": rank("plain", 30)}
    assert min(got["telling"], got["surprised"]) > 0.9 and max(got["emptied"], got["few plain"]) < 0.65, got
    print(f"[B] telling moments told apart: {({k: round(v, 2) for k, v in got.items()})}: PASS")

    def part(z, tell, side, hand):
        n = len(z)
        return z, {"ball": np.arange(n), "u": np.full(n, U.AHEAD), "covered": np.ones(n, bool), "telling": tell, "felt": tell & (side == hand)}, side
    gone = zf.clone()
    gone[torch.as_tensor(tf), K, 2] = 0                                              # lost only as the hand arrives
    h, lost = (L.holds({"teach": part(z, tell, side, hand), "fresh": part(x, tf, sf, hf)}, "cpu", K) for x in (zf, gone))
    assert lost["ball_in_scene"] < 0.7, lost
    assert h["ball_in_scene"] > 0.9 and h["ball_in_slots"] < 0.6 and h["hand_in_slots"] > 0.8 and h["hand_in_scene"] < 0.75 and h["ball_rows"] == [L.MOST, int(tf.sum())], h
    print(f"[C] {h}: PASS")

    exam = lambda right, seen=0.95: {c: {"cases": 200, "chosen": 0.9, "right": r} for c, r in (("hidden", right), ("unseen", 0.5), ("open", seen), ("hidden_later", right), ("unseen_later", 0.5))}
    def brain(good=(), ranks=(), ball=1.0, hand=1.0, glass=0.5, at=0.9, heart=0.6, seen=0.95):
        return {"dry": True, "tree": "t", "moments": {}, "few": {}, "holds": {"ball_in_scene": ball, "ball_in_slots": 0.5, "hand_in_slots": hand, "hand_in_scene": 0.5},
                "rank": {d: [at if d in (*good, *ranks) else 0.5, glass, heart] for d in L.DRAWS}, "exam": {d: exam(0.9 if d in good else 0.5, seen) for d in (*good, *ranks)}}
    for want, r in (("lost in the look ahead", brain(ball=0.6)), ("the hand is lost in the look ahead", brain(hand=0.6)), ("more balls", brain(L.DRAWS)), ("more lessons", brain(("long", "surprised", "telling"))),
                    ("its own surprises", brain(("surprised", "telling"))), ("its own surprises", brain(("surprised",), ball=0.84)), ("too rarely asked", brain(("telling",))),
                    ("told, and not used by the planner", brain(ranks=("telling",))), ("taught too badly to find a ball in sight", brain(ranks=("telling",), seen=0.7)), ("told too weakly", brain(ranks=("telling",), at=0.7)),
                    ("learned by heart: too few different balls", brain(heart=0.97)), ("learned by heart: too few different balls", brain(ranks=("telling",), at=0.7, heart=0.97)),
                    ("there, and not learned", brain()), ("void: a glass ball is known", brain(("long",), glass=0.7))):
        assert L.answer(r) == want, (want, L.answer(r))
    assert L.verdict({s: brain(("telling",)) for s in "567"})["answer"] == "too rarely asked" and L.verdict({s: brain() for s in "56"})["answer"] == "no common answer"
    assert L.verdict({"5": brain(), "6": brain(("long",)), "7": brain(ball=0.5)})["answer"] == "no common answer"
    with tempfile.TemporaryDirectory() as tmp:
        for s in "567":
            json.dump(brain(), open(os.path.join(tmp, f"s{s}.json"), "w"))
        run = lambda *more: subprocess.run([sys.executable, "tools/devworld/tell_lids.py", "score", tmp, *more], capture_output=True).returncode
        assert run() != 0 and run("--dry") == 0
    print("[D] every answer has its case, a known glass ball voids, two brains decide nothing, practice is refused: PASS")
    print("[tell_lids] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
