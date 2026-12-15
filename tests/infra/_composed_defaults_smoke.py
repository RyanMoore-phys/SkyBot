"""The owner's defaults must hold in the COMPOSED config, the one every launch and lab run uses (GOV-036 section 5).

Incident (2026-12-15): `policy.memory: lstm` was set in configs/minecraft_skybot.yaml, but compose_run_config merges
configs/universal.yaml OVER it and that file still said `memory: none`. Every local test passed; the lab's default check
(job 684, posctl seed 1) ran WITHOUT memory (all 128 PPO records `memory None`) and reproduced the memory-off -54.63
instead of the predicted +77.82. This suite reads what a run actually gets.

  A  for every gym game: policy.arch hybrid (owner 2026-12-10), policy.memory lstm (owner 2026-12-15), minibatch_size
     256 and n_epochs 4 (owner 2026-12-07), min_rows_per_update >= minibatch_size, parallel_envs.step_timeout_grace_s
     > 0 (owner 2026-12-15)
  B  FALSIFIER: the same composition with universal.yaml's memory line set back to `none` yields none (the incident),
     so A would have caught it
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools import compose_run_config as C  # noqa: E402

GAMES = ROOT / "configs/games/gym"
BASE, UNI = ROOT / "configs/minecraft_skybot.yaml", ROOT / "configs/universal.yaml"


def compose(game, uni=UNI):
    return C.compose([game], str(BASE), str(uni), str(GAMES))


def main() -> int:
    games = sorted(f[:-5] for f in os.listdir(GAMES) if f.endswith(".yaml"))
    assert games
    for g in games:
        cfg = compose(g)
        p = cfg["policy"]
        assert p.get("arch") == "hybrid", (g, p.get("arch"))
        assert p.get("memory") == "lstm", (g, p.get("memory"))
        assert int(p["minibatch_size"]) == 256 and int(p["n_epochs"]) == 4, (g, p["minibatch_size"], p["n_epochs"])
        assert int(p["min_rows_per_update"]) >= int(p["minibatch_size"]), g
        assert float(cfg["parallel_envs"]["step_timeout_grace_s"]) > 0, g
    print(f"[A] {len(games)} composed gym configs carry every owner default: PASS")

    text = UNI.read_text()
    assert text.count("\n  memory: lstm\n") == 1
    with tempfile.TemporaryDirectory() as tmp:
        old = Path(tmp) / "universal.yaml"
        old.write_text(text.replace("\n  memory: lstm\n", "\n  memory: none\n"))
        assert compose(games[0], old)["policy"]["memory"] == "none"
    print("[B] falsifier: universal.yaml saying none overrides the base (the 2026-12-15 incident): PASS")
    print("[composed-defaults] ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
