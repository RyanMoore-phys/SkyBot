"""LB-1's live check (GOV-039 5, 8.1): the WORLD writes down what it showed, what was done and the true posture; SkyBot's diary, written by
its own loop, must say the same, moment by moment. The world's record is a file, so it survives a kill as the diary must.

    LB1_LOG=FILE python tools/devworld/diary_live.py tour --order reach_imagine --seed 1 --out DIR     (the harness; its settings by PORT_*)
    python tools/devworld/diary_live.py check DIARY_ROOT FILE [--killed] [--sessions N]
        --killed: the last page may be missing, 64 moments a stream; --sessions: how often this brain woke (1)
    python tools/devworld/diary_live.py pace ON/returns.jsonl OFF/returns.jsonl [...]     median seconds an episode, diary on against off
"""
import hashlib
import json
import os
import runpy
import sys

import numpy as np

sys.path[:0] = [".", "tools"]
PAGE = 64
LAST = 1                             # moves shown after the last moment kept: a life's last picture is not lived (measured in ten streams of jobs 1005 and 1018: exactly 1)


def tap(path):
    from tools.devworld.reach_body import ReachBody
    reset, advance, out = ReachBody._engine_reset, ReachBody._engine_advance, open(path, "a")

    def say(w, a):
        x = np.transpose(np.asarray(w._frame), (2, 0, 1)).reshape(-1)
        out.write(json.dumps([w.stream_index, hashlib.sha1(x.tobytes()).hexdigest(), a, w.world.data.qpos[:2].tolist()]) + "\n")
        out.flush()

    def r(self, seed):
        reset(self, seed)
        say(self, None)

    def s(self, slot):
        got = advance(self, slot)
        say(self, self._a.tolist())
        return got
    ReachBody._engine_reset, ReachBody._engine_advance = r, s


def check(root, path, killed=False, sessions=1) -> bool:
    from developmental_ai.world_model.diary import Diary
    brains = os.listdir(root)
    if len(brains) != 1:
        print(f"LB1 FAIL: {len(brains)} brains in {root}: one life has one diary")
        return False
    d, good = Diary(root, brains[0], 2, write=False), True
    world = {}
    with open(path) as f:
        for line in f:
            if line.endswith("\n"):
                e, *rest = json.loads(line)
                world.setdefault(e, []).append(rest)
    spans = d.spans()
    print(f"LB1 brain {brains[0]}: sessions {sorted({s for s, _ in spans})}")
    if not world:
        print("LB1 FAIL: the world's own record is empty: nothing was compared")
        return False
    for e, log in sorted(world.items()):
        at, held = -1, len({s for s, x in spans if x == e})
        if held != sessions:                                      # an empty diary has nothing to compare, so it must not pass (job 1005)
            print(f"LB1 FAIL stream {e}: {held} session(s) in the diary, {sessions} lived")
            good = False
        for s in sorted({s for s, x in spans if x == e}):
            run = spans[(s, e)]
            c, moved, shown_only, feel, first = d.clip(s, e, 0, run[0][1]), 0, 0, [], []
            end = len(c["t"])
            before = at
            for t in range(end):
                h, j = hashlib.sha1(c["observations"][t].tobytes()).hexdigest(), at + 1
                while j < len(log) and log[j][0] != h:
                    j += 1
                if j == len(log):
                    print(f"LB1 FAIL session {s} stream {e} moment {t}: a picture the world did not show, or not in this order")
                    return False
                shown_only, at = shown_only + j - at - 1, j
                if t == 0 and before >= 0:                        # a waking after the first: what was shown between the last page and this one
                    lost = sum(a is not None for _, a, _ in log[before + 1:j])
                    if lost > LAST:
                        print(f"LB1 FAIL stream {e}: {lost} moments shown between two wakings are in no page")
                        good = False
                nxt = log[at + 1][1] if at + 1 < len(log) else None
                moved += nxt is None or np.allclose(nxt, c["actions"][t], atol=1e-6)
                q = np.array(log[at][2])
                feel.append(bool(c["felt"][t]) and np.allclose(c["feel"][t][:4], np.concatenate([np.cos(q), np.sin(q)]), atol=1e-4))
                first.append(log[at][1] is None)
            feel, first = np.array(feel), np.array(first)
            ok = len(run) == 1 and moved == end and feel.all()
            good &= ok
            print(f"LB1 session {s} stream {e}: {end} moments in {len(run)} stretch(es), pictures exact and in order; movements right {moved}; body right "
                  f"{feel.sum()} (wrong at a life's first moment {(~feel & first).sum()}, elsewhere {(~feel & ~first).sum()}); shown but not lived {shown_only} "
                  f"(the harness's own visits and last frames); {'PASS' if ok else 'FAIL'}", flush=True)
        late = sum(a is not None for _, a, _ in log[at + 1:])
        if not killed and late > LAST:
            print(f"LB1 FAIL stream {e}: the life went on for {late} moments after the last one kept")
            good = False
        if killed:                                                # a life's last picture is not lived: one an episode is no loss
            good &= late <= PAGE + 2
            print(f"LB1 stream {e}: {late} moments shown after the last one kept; at most one page of {PAGE}: {'PASS' if late <= PAGE + 2 else 'FAIL'}")
    print("LB1 " + ("PASS" if good else "FAIL"))
    return good


def pace(paths) -> bool:
    def sec(p):
        with open(p) as f:
            t = [r["t"] for r in map(json.loads, f) if r["stream"] == 0]
        return float(np.median(np.diff(t[2:])))
    rel = [sec(a) / sec(b) - 1 for a, b in zip(paths[::2], paths[1::2])]
    ok = float(np.median(rel)) <= 0.05
    print(f"LB1 pace, diary on against off: {', '.join(f'{100 * r:+.1f} %' for r in rel)}; median {100 * np.median(rel):+.1f} % (at most +5 %): "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "check":
        n = int(sys.argv[sys.argv.index("--sessions") + 1]) if "--sessions" in sys.argv else 1
        sys.exit(0 if check(sys.argv[2], sys.argv[3], "--killed" in sys.argv, n) else 1)
    if sys.argv[1] == "pace":
        sys.exit(0 if pace(sys.argv[2:]) else 1)
    if os.environ.get("LB1_LOG"):
        tap(os.environ["LB1_LOG"])
    sys.argv = ["tools/brain_portability.py"] + sys.argv[1:]
    runpy.run_path("tools/brain_portability.py", run_name="__main__")
