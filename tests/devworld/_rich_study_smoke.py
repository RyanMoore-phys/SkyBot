"""Contracts of "the lawful lamp: too little study, or stuck?" (GOV-038 3.24; rich_study.py).

  A  the exam on made-up brains. FALSIFIERS: one that draws what it sees and foresees the lawful colour, one that only sees, one that always draws dark lamps: each gets its own number.
  B  every answer has its case; an exam that gives the noisy lamp away, or a study cut short, is void; two of three agree or there is no answer.
  C  the moments a life kept come back as they were lived: pictures, movements and which lamp burns, broken episodes left out. FALSIFIER: the easier room's rule gives other zones.
     "No say" and "too few moments" are told apart.
"""
import sys

import numpy as np
import torch

sys.path[:0] = [".", "tools", "tools/devworld"]
import play_goals as G  # noqa: E402
import rich_study as S  # noqa: E402
from tools.devworld.reach_body import world_of  # noqa: E402


def main() -> int:
    kw = world_of("rich", 5)
    side = kw.pop("lawful_side")
    test, mask = G.babble(24, 1, side, **kw), G.lamp_mask(side)
    true = {}
    for e in range(24):
        for t in range(test["F"].shape[1]):
            true[e, t] = torch.as_tensor(test["F"][e, t]).permute(2, 0, 1).float().reshape(3, 32, 2, 32, 2).mean((2, 4)) / 255
    dark = torch.full((3, 32, 32), 0.25)

    class Made:
        """Its slots are only (ball, moment): it "draws" by looking the moment up, `kind` says what it may know."""
        def __init__(self, kind):
            self.kind, self.rssm = kind, self

        def step(self, s, a):
            return s + torch.tensor([0, 1, 1])

        def decode(self, s):
            out = []
            for e, t, steps in s.long().tolist():
                known = self.kind == "knows" and (steps == 0 or test["zone"][e, t] == "lawful") or self.kind == "sees" and steps == 0
                out.append(true[e, t] if known else dark)
            return torch.stack(out)

        def _frames(self, x):
            return None, torch.nn.functional.avg_pool2d(x.view(-1, 3, 64, 64).float(), 2)
    was = G.B.slots_of_babble
    G.B.slots_of_babble = lambda wm, F, A, dev: torch.stack(torch.meshgrid(torch.arange(F.shape[0]), torch.arange(F.shape[1]), torch.zeros(1).long(), indexing="ij"), -1)[:, :, 0]
    try:
        got = {k: {s: G.knows_lamps(Made(k), test, mask, "cpu", ahead=s) for s in (0, 4)} for k in ("knows", "sees", "blind")}
    finally:
        G.B.slots_of_babble = was
    assert min(got["knows"][0].values()) > 0.99 and got["knows"][4]["lawful"] > 0.99 and got["knows"][4]["noisy"] < 0
    assert min(got["sees"][0].values()) > 0.99 and max(got["sees"][4].values()) < 0 and max(got["blind"][0].values()) < 0, got
    print(f"[A] knows / sees / blind: drawn now {[round(got[k][0]['lawful'], 2) for k in got]}, foreseen {[round(got[k][4]['lawful'], 2) for k in got]}: PASS")

    row = lambda n, now, ahead, noisy=0.0: {"lesson": n, "now": {"lawful": now, "noisy": now}, "ahead": {"lawful": ahead, "noisy": noisy}}
    say = lambda *r: S.verdict([row(20000, 0.1, -0.5), *r])
    assert say(row(40000, 0.9, 0.7)) == "too little study" and say(row(40000, 0.9, 0.2)) == "sees it, does not foresee it" and say(row(40000, 0.2, -0.3)) == "does not see it"
    assert say(row(40000, 0.9, 0.7, noisy=0.5)) == say(row(30000, 0.9, 0.7)) == "void" and S.verdict([row(20000, 0.9, 0.6), row(40000, 0.9, 0.7)]) == "knew it already"
    assert S.common(dict(zip("567", ["void", "does not see it", "does not see it"]))) == "does not see it" and S.common(dict(zip("567", ["void", "void", "void"]))) == S.common(dict(zip("56", ["a", "b"]))) == "no common answer"
    print("[B] every answer has its case; the void cases are void; two of three or no answer: PASS")
    T, F = test["A"].shape[1], test["F"]
    flat = lambda e: {"observations": F[e, :T].transpose(0, 3, 1, 2).reshape(T, -1), "actions": test["A"][e], "proprio": test["P"][e, :T], "dones": np.r_[np.zeros(T - 1), 1.0]}
    join = lambda xs: {k: np.concatenate([x[k] for x in xs]) for k in xs[0]}
    streams = [join([{k: v[-7:] for k, v in flat(3).items()}, flat(0), flat(1)]), join([flat(2), {k: v[:9] for k, v in flat(4).items()}])]      # an episode whose start is lost, one not finished
    back = S.lived(streams, mask)
    assert back["F"].shape[0] == 3 and np.array_equal(back["F"], F[:3, :T]) and np.array_equal(back["A"], test["A"][:3]) and (back["zone"] == test["zone"][:3, :T]).all()
    assert (S.burning(F, mask) == test["zone"]).all() and set(np.unique(test["zone"])) == {"lawful", "noisy", "between"}      # 1,224 pictures: the lamps say what the room says
    assert (np.array(G.zone_of_feel(test["P"][:3, :T].reshape(-1, 6), side)) != test["zone"][:3, :T].ravel()).mean() > 0.2
    asked = lambda own, new: S.why({"lived": {"now": {"lawful": own}}, "fresh": {"now": {"lawful": new}}})
    assert [asked(0.4, 0.1), asked(0.9, 0.4), asked(0.7, 0.4), asked(0.9, 0.6)] == ["no say", "too few moments", "between", "between"]
    print("[C] 3 whole episodes come back as they were lived, two broken ones are left out; each answer has its case: PASS")
    stay = lambda ahead, now=0.0, noisy=0.0, met=900: {"now": {"lawful": now}, "ahead": {"lawful": ahead, "noisy": noisy}, "chances": {"lawful": met}}
    assert [S.learned([stay(-0.5), x]) for x in (stay(0.6), stay(0.2, 0.7), stay(0.2, 0.3))] == ["learned", "sees it, does not foresee it", "not learned"]
    assert S.learned([stay(0.6), stay(0.7)]) == S.learned([stay(-0.5), stay(0.6, noisy=0.4)]) == "void"
    assert S.learned([stay(-0.5), stay(0.2, 0.3, met=899)]) == "still too few moments" and S.learned([stay(-0.5, met=10), stay(0.6, met=10)]) == "learned"
    assert S.learned([stay(-0.5), stay(float("nan"))]) == S.learned([stay(-0.5), stay(0.6)], fell="collapsed") == "void"
    calm = lambda push=None: {"push": np.full(3000, 4.0) if push is None else push, **{k: np.ones(3000) for k in ("total", "reconstruction", "kl", "horizon")}}
    hard = np.r_[np.full(1000, 4.0), np.full(2000, 90.0)]
    assert S.broke([calm()] * 4) is None and S.broke([calm(hard), calm(hard[::-1]), calm(), calm()]) is None
    assert S.broke([calm(), calm(), calm(hard), calm()]).startswith("collapsed in 6_play") and "no number" in S.broke([calm(), {**calm(), "kl": np.full(3000, np.nan)}, calm(), calm()])
    some = lambda p, n: {"lawful": p, "n": n}
    assert S.steers(some(0.15, 300), some(0.08, 4000)) and not S.steers(some(0.09, 300), some(0.08, 4000)) and not S.steers(some(0.04, 300), some(0.08, 4000))
    print("[D] a longer stay: every answer has its case; a brain that knew it before, or a lamp nobody can foresee that is foreseen, or a brain that collapsed, is void; too few moments is its own answer: PASS")
    print("[rich_study] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
