"""The owner's defaults must hold in the COMPOSED config, the one every launch and lab run uses (GOV-036 section 5).

Incident (2026-12-15): `policy.memory: lstm` was set in configs/minecraft_skybot.yaml, but compose_run_config merges
configs/universal.yaml OVER it and that file still said `memory: none`. Every local test passed; the lab's default check
(job 684, posctl seed 1) ran WITHOUT memory (all 128 PPO records `memory None`) and reproduced the memory-off -54.63
instead of the predicted +77.82. This suite reads what a run actually gets.

  A  for every gym game: policy.arch hybrid (owner 2026-12-10), policy.memory lstm (owner 2026-12-15), minibatch_size
     256 and n_epochs 4 (owner 2026-12-07), min_rows_per_update >= minibatch_size, parallel_envs.step_timeout_grace_s
     > 0 (owner 2026-12-15), world_model.kind wm2 (GOV-037 P2 step 4, 2026-12-18), world_model.wm2.lean on (owner
     2026-12-25), the cure for the collapse on (owner 2027-01-01; it also reaches the brain that is built), loop.whole_save auto (owner 2026-12-30), in the gym games and in SkyBot's body, and still on beside a job's own wm2 settings
     The six switches the owner took off on 2026-12-29 (ASS-047 8.1) are off in every gym game and every world of the body.
  B  FALSIFIER: the same composition with universal.yaml's memory line set back to `none` yields none (the incident),
     so A would have caught it; likewise universal.yaml's `kind: wm2` set back to rssm_v1 yields rssm_v1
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
CURE = {"calm_sort": True, "part_limit": 5.0, "trusted_parts": True}      # owner 2027-01-01 (GOV-039 8.39)
EYE = {"open_eye": True}                                                 # owner 2027-01-02 (GOV-038 3.25)
BASE, UNI = ROOT / "configs/minecraft_skybot.yaml", ROOT / "configs/universal.yaml"


def compose(game, uni=UNI):
    return C.compose([game], str(BASE), str(uni), str(GAMES))


def six_still_on(cfg):
    """The names of the owner's six (2026-12-29) that a composed config still switches on."""
    cur, inf = cfg["curiosity"], cfg["infra"]
    on = {"imagination": cfg["imagination_curiosity"]["enabled"],
          "second novelty and empowerment": cur["novelty_weight"] or inf["empowerment_weight"],
          "old game rewards": cur["reach_weight"] or cur["pitch_level_weight"] or cur["gui_dwell_weight"] or inf["approach"]["weight"]
          or inf["anticipation"]["enabled"] or inf["consequence"]["possession_weight"],
          "dream actor": cfg["dream_training"]["enabled"],
          "repeat views": inf.get("farm_detector", True),            # absent = on, in infra/stack.py
          "skill copies": cfg["skills_as_options"]["enabled"]}
    return sorted(k for k, v in on.items() if v)


def main() -> int:
    games = sorted(f[:-5] for f in os.listdir(GAMES) if f.endswith(".yaml"))
    assert games
    for g in games:
        cfg = compose(g)
        assert six_still_on(cfg) == [] and cfg["infra"]["farm_key"] == "view", (g, six_still_on(cfg))
        p = cfg["policy"]
        assert p.get("arch") == "hybrid", (g, p.get("arch"))
        assert p.get("memory") == "lstm", (g, p.get("memory"))
        assert int(p["minibatch_size"]) == 256 and int(p["n_epochs"]) == 4, (g, p["minibatch_size"], p["n_epochs"])
        assert int(p["min_rows_per_update"]) >= int(p["minibatch_size"]), g
        assert float(cfg["parallel_envs"]["step_timeout_grace_s"]) > 0, g
        assert cfg["world_model"].get("kind") == "wm2", (g, cfg["world_model"].get("kind"))
        assert cfg["world_model"]["wm2"] == {"lean": True, **CURE, **EYE}, (g, cfg["world_model"].get("wm2"))
        assert cfg["loop"]["whole_save"]["enabled"] == "auto", (g, cfg["loop"].get("whole_save"))      # owner 2026-12-30
        from developmental_ai.world_model.wm2 import wm2_config_overrides
        wm2_config_overrides(cfg)                      # what the loop applies before any component is built
        assert cfg["dream_training"]["distill_measure_only"] is True, g     # owner 2026-12-21 (ASS-013 51.3)
    body = ROOT / "configs/games/body"
    for g in sorted(f[:-5] for f in os.listdir(body) if f.endswith(".yaml")):
        cfg = C.compose([g], str(BASE), str(UNI), str(body))
        assert six_still_on(cfg) == [], (g, six_still_on(cfg))
        wm = cfg["world_model"]
        assert wm.get("kind") == "wm2" and wm["wm2"] == {"lean": True, **CURE, **EYE}, (g, wm.get("kind"), wm.get("wm2"))
        assert cfg["loop"]["whole_save"]["enabled"] == "auto", (g, cfg["loop"].get("whole_save"))
        job = C.deep_merge(wm, {"batch_size": 4, "wm2": {"record": True, "scene_token": False}})["wm2"]     # reach_seen.sbatch's overlay
        assert job == {**wm["wm2"], "record": True, "scene_token": False} and job["lean"] is True and {**CURE, **EYE}.items() <= job.items(), (g, job)
    from developmental_ai.world_model.wm2 import build_from_config
    wm_cfg = compose(games[0])["world_model"]
    off = C.deep_merge(wm_cfg, {"wm2": {"calm_sort": False, "part_limit": 0.0, "trusted_parts": False}})      # posctl.sbatch SAFE=0
    shut = C.deep_merge(wm_cfg, {"wm2": {"open_eye": False}})      # posctl.sbatch OPEN=0, and a twin without the opened eye
    for c, eye in ((wm_cfg, True), (shut, False)):
        assert build_from_config(c, 3 * 64 * 64, 2, 64, 0, "cpu").rssm.open_eye is eye
    for c, want in ((wm_cfg, CURE), (off, {"calm_sort": False, "part_limit": 0.0})):
        wm = build_from_config(c, 3 * 64 * 64, 2, 64, 0, "cpu")
        assert want.items() <= wm.init_kwargs.items() and wm.rssm.calm_sort is want["calm_sort"] and wm.trusted_parts is want.get("trusted_parts", False), wm.init_kwargs
    print(f"[A] {len(games)} composed gym configs carry every owner default; the body's worlds carry the memory saver too: PASS")

    text = UNI.read_text()
    assert text.count("\n  memory: lstm\n") == 1
    with tempfile.TemporaryDirectory() as tmp:
        old = Path(tmp) / "universal.yaml"
        old.write_text(text.replace("\n  memory: lstm\n", "\n  memory: none\n"))
        assert compose(games[0], old)["policy"]["memory"] == "none"
        assert text.count("\n  kind: wm2 ") == 1
        old.write_text(text.replace("\n  kind: wm2 ", "\n  kind: rssm_v1 "))
        assert compose(games[0], old)["world_model"]["kind"] == "rssm_v1"
        line = "\n  wm2: {lean: true, calm_sort: true, part_limit: 5.0, trusted_parts: true, open_eye: true}\n"
        assert text.count(line) == 1
        old.write_text(text.replace(line, "\n"))
        assert "wm2" not in compose(games[0], old)["world_model"]
        import yaml
        u = yaml.safe_load(text)                       # the six as they stood until 2026-12-29: without universal.yaml's lines all are on
        for k in ("imagination_curiosity", "skills_as_options"):
            del u[k]
        del u["dream_training"]["enabled"]
        for k in ("novelty_weight", "reach_weight", "pitch_level_weight", "gui_dwell_weight"):
            del u["curiosity"][k]
        for k in ("farm_detector", "empowerment_weight", "approach", "anticipation", "consequence"):
            del u["infra"][k]
        old.write_text(yaml.safe_dump(u))
        assert len(six_still_on(compose(games[0], old))) == 6
    print("[B] falsifier: universal.yaml saying none overrides the base (the 2026-12-15 incident): PASS")
    print("[composed-defaults] ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
