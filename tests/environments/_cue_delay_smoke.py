"""GOV-036 L5b, the longer-delay maze (owner 2026-12-15: "Okay follow you recommended 1-5 in order", step 3).

`wait` forced no-op steps at the corridor's foot before the forced walk: the cue (frame 1) is then gone for wait + 4 frames
before the choice, against 4 in the original. wait=0 must be the original maze, byte for byte.

  A  wait=0 equals the original: every frame, reward and the step the choice happens, red and blue
  B  wait=10: the agent stays at the start for 10 steps whatever it chooses, walks up 5, chooses at step 15 (trial 16)
  C  wait=10, hidden: every frame from step 2 to the junction is pixel-identical red vs blue (only memory can carry the
     cue); FALSIFIER: the forced_visible-w10 maze shows the cue on those frames
  D  forced_walk.allowed_slots: no-op slot 1 during the waits, up slot 2 for 5 steps, left/right after; wait=0 unchanged
  E  forced_check.read_run(wait=10) accepts a complete 16-step-trial audit; FALSIFIER: the same run read as wait=0 is
     refused, and an audit recorded with another wait is refused
  F  the reference's MazeSeq("hidden_w10") decides only at step 15 and ends each trial in 16 frames; "hidden" at step 5
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/reftest"))
from cue_tmaze_env import CueTMazeEnv  # noqa: E402
from forced_check import read_run  # noqa: E402
from forced_walk import allowed_slots  # noqa: E402


def play(env, cue, actions):
    env.reset(seed=0)
    env.cue = cue
    env._last = env._draw()
    frames, out = [env._last.copy()], []
    for a in actions:
        o, r, te, tr, _ = env.step(a)
        frames.append(o.copy())
        out.append((r, te, tr, env.agent))
        if te or tr:
            break
    return frames, out


def main():
    for cue in ("red", "blue"):
        f0, o0 = play(CueTMazeEnv("forced"), cue, [0] * 5 + [3])
        f1, o1 = play(CueTMazeEnv("forced", wait=0), cue, [0] * 5 + [3])
        assert len(f0) == len(f1) == 7 and all((a == b).all() for a, b in zip(f0, f1)) and o0 == o1
    print("[A] wait=0 is the original maze: PASS")

    env = CueTMazeEnv("forced", wait=10)
    frames, out = play(env, "red", [4] * 15 + [3])
    assert [s[3] for s in out[:10]] == [(5, 6)] * 10, out[:10]
    assert out[14][3] == (5, 1) and len(out) == 16 and out[-1][:2] == (1.0, True), out[-3:]
    print("[B] 10 waits, 5 forced steps, choice at step 15 (trial 16): PASS")

    fr, _ = play(CueTMazeEnv("forced", wait=10), "red", [0] * 15 + [3])
    fb, _ = play(CueTMazeEnv("forced", wait=10), "blue", [0] * 15 + [3])
    assert not (fr[1] == fb[1]).all(), "the cue must show on frame 1"
    assert all((fr[t] == fb[t]).all() for t in range(2, 16)), "a hidden frame differs by cue"
    vr, _ = play(CueTMazeEnv("forced_visible", wait=10), "red", [0] * 15 + [3])
    vb, _ = play(CueTMazeEnv("forced_visible", wait=10), "blue", [0] * 15 + [3])
    assert not (vr[8] == vb[8]).all()
    print("[C] hidden frames 2..15 identical by cue; visible control differs: PASS")

    assert [allowed_slots(t, 10) for t in (0, 9, 10, 14, 15)] == [(1,), (1,), (2,), (2,), (4, 5)]
    assert [allowed_slots(t) for t in (0, 4, 5)] == [(2,), (2,), (4, 5)]
    print("[D] controller slots with and without waits: PASS")

    L, seg = 16, 160
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "tour").mkdir()
        (d / "tour/result.json").write_text(json.dumps({
            "pass": True, "seed": 1, "streams": 2, "order": ["ref_cue"], "seg": seg, "segs": 1,
            "legs": [{"steps": 2 * seg}]}))
        counts = {f"{e}/{c}/{t}/{allowed_slots(t, 10)[0]}": 5 for e in (0, 1) for c in ("red", "blue") for t in range(L)}
        rows = [{"stream": e, "len": L, "steps": k, "return": 1} for k in range(L, seg + 1, L) for e in (0, 1)]
        (d / "forced_returns.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        (d / "forced_actions.json").write_text(json.dumps({"counts": counts, "variant": "forced", "wait": 10}))
        assert read_run(d, seg, 1, wait=10)[0]["last"] == 1
        for w in (0, 5):
            try:
                read_run(d, seg, 1, wait=w)
                raise AssertionError(f"a wait-10 run was accepted as wait {w}")
            except ValueError:
                pass
        (d / "forced_actions.json").write_text(json.dumps({"counts": counts, "variant": "forced", "wait": 9}))
        try:
            read_run(d, seg, 1, wait=10)
            raise AssertionError("an audit recorded with another wait was accepted")
        except ValueError:
            pass
    print("[E] reader: wait-10 audit accepted; wrong wait refused: PASS")

    from ppo_ref import MazeSeq
    m = MazeSeq("hidden_w10", seed=1)
    m.reset()
    dec, n = [], 0
    while True:
        dec.append(m.decides)
        _, r, te, tr = m.step(0)
        n += 1
        if te or tr:
            break
    assert n == 16 and dec.index(True) == 15 and sum(dec) == 1, (n, dec)
    m0 = MazeSeq("hidden", seed=1)
    m0.reset()
    dec0 = []
    for _ in range(6):
        dec0.append(m0.decides)
        _, _, te, tr = m0.step(0)
        if te or tr:
            break
    assert dec0.index(True) == 5
    print("[F] reference decides only at the junction (15 with waits, 5 without): PASS")
    print("[cue-delay] ALL PASS")


if __name__ == "__main__":
    main()
