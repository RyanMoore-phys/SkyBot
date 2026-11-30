"""Contracts for GOV-030 AF-05b: the simplest worlds go through the SAME composition as every game (no trainer is started here;
the real trainer runs on `main`, CLAUDE.md section 0: no trainer in a local pre-flight).

  A  THE SWITCH: with PORT_GAMES_DIR=configs/games/minimal the portability harness lists the nine minimal worlds; unset, the six
     gym games (the default is unchanged).
  B  ONE LEARNING PROCESS (P1, CLAUDE.md section 1): every minimal world composes a config whose learning keys equal a gym
     game's exactly; only the game-interface keys differ.
  C  FALSIFIER: a world config that smuggles a learning key (a different curiosity weight) is caught by the same comparison.

Run:
    PYTHONPATH=. python tests/environments/_minimal_worlds_trainer_smoke.py
"""
import copy
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FAILS = []


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


PROBE = r'''
import json, os, sys
sys.path.insert(0, os.path.join(os.environ["ROOT"], "tools")); sys.path.insert(0, os.environ["ROOT"])
import brain_portability as B
out = {"games": B.GAMES}
if os.environ.get("FLAT"):
    out["flat"] = {g: {"|".join(k): repr(v) for k, v in B._flat(B.compose(g)).items()} for g in B.GAMES}
print(json.dumps(out))
'''


def probe(games_dir=None, flat=False):
    import json
    env = dict(os.environ, ROOT=ROOT, PYTHONPATH=ROOT)
    env.pop("PORT_GAMES_DIR", None)
    if games_dir:
        env["PORT_GAMES_DIR"] = games_dir
    if flat:
        env["FLAT"] = "1"
    r = subprocess.run([sys.executable, "-c", PROBE], env=env, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def main() -> int:
    print("[minimal-trainer] GOV-030 AF-05b")
    mini = probe("configs/games/minimal", flat=True)
    gym = probe(flat=True)
    check("A", len(mini["games"]) == 9 and "dot" in mini["games"] and gym["games"][0] == "cartpole" and len(gym["games"]) == 6,
          f"minimal {mini['games']}; default {gym['games']}")
    import brain_portability as B  # noqa: F401  (for GAME_KEYS only)
    game_keys = {"|".join(k) for k in B.GAME_KEYS}

    def learning(flat):
        return {k: v for k, v in flat.items() if not any(k == g or k.startswith(g + "|") for g in game_keys)}
    ref = learning(gym["flat"]["cartpole"])
    diff = {w: sorted(set(learning(f).items()) ^ set(ref.items()))[:4] for w, f in mini["flat"].items()
            if learning(f) != ref}
    check("B", not diff and len(ref) > 100, f"{len(ref)} learning keys identical to CartPole's in all nine worlds (differing: {diff})")
    bad = copy.deepcopy(mini["flat"]["dot"])
    k = next(k for k in bad if k.startswith("curiosity|"))
    bad[k] = repr("smuggled")
    check("C", learning(bad) != ref, f"a changed learning key ({k}) is caught")
    print(f"[minimal-trainer] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    sys.exit(main())
