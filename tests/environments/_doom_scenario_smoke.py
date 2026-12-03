"""Contracts for the simpler Doom worlds (GOV-028; owner, 2026-11-09: "Choose a smaller env to Doom but similar from which SkyBot
can learn. Perhaps something with buttons, surviving, fighting, but just less going on").

Three ViZDoom training scenarios become games of the universal brain: doom_center (defend_the_center: fighting), doom_health
(health_gathering: survival) and doom_corridor (deadly_corridor: fighting while moving to a goal). Each is the scenario's PWAD on
top of Freedoom 2 through ONE new adapter key, `game.scenario`; the scenario's own .cfg (its reward, buttons, timeout, skill) is
never read, so reward stays 0 and the body, buttons and clock are Doom's.

    PYTHONPATH=. python tests/environments/_doom_scenario_smoke.py

A. The three configs equal configs/games/doom.yaml in everything the brain meets (engine, controller, real-time clock, frame,
   audio, the primary block); they differ only in name, scenario, map, stream count and the requires list; streams sum to 8.
B. They compose into one source-phase run: 8 streams, every stream's game config carries its scenario, one environment name.
C. The adapter: a bare scenario name resolves in the ViZDoom package; an unknown one is REFUSED at start (never silently the
   IWAD's own map); the engine is told the scenario only when one is set (plain Doom calls nothing new).
D. The real engine (skipped with a note if vizdoom is absent): each scenario plays, pays 0, ends episodes, and its first frames
   differ from Freedoom MAP01's (the PWAD's map really loaded).
E. The A/B's overlays: the MEM arm differs from the control ONLY by MEM-1 and MEM-1b; both carry the replay fix (margin 256 + tail
   guard) and the portable brain, with the resume list = configs/universal.yaml's + curiosity_full + dream_actor_full.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

FAILS = []
GAMES = {"doom_center": "defend_the_center", "doom_health": "health_gathering", "doom_corridor": "deadly_corridor"}
SAME = ("env_name", "backend", "rom", "render", "realtime", "tic_hz", "action_repeat", "move_units_per_tic", "audio", "controller",
        "checkpoint", "stuck", "log_every")


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def game(name):
    return yaml.safe_load(open(os.path.join(ROOT, "configs", "games", f"{name}.yaml")))


def main():
    doom = game("doom")
    print("[doom-scenario] A: the same body, buttons and clock as Doom")
    total = 0
    for name, scen in GAMES.items():
        g = game(name)
        gg, dg = g["game"], doom["game"]
        diff = [k for k in SAME if gg.get(k) != dg.get(k)]
        extra = sorted(set(gg) - set(dg) - {"scenario", "requires"})
        check(not diff and not extra and g.get("primary") == doom.get("primary"),
              f"A {name}: equal to doom.yaml in {len(SAME)} keys and the primary block (differs in {diff}, extra {extra})")
        check(gg["name"] == name and gg["scenario"] == scen and gg["maps"] == ["MAP01"] and "install" not in gg,
              f"A {name}: scenario {gg['scenario']}, map {gg['maps']}, no install block of its own")
        total += int(gg["streams"])
    check(total == 8, f"A streams sum to the brain's 8 ({total})")

    print("[doom-scenario] B: they compose into one source-phase run")
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "run.yaml")
        p = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "compose_run_config.py"), "--games", ",".join(GAMES),
                            "--out", out], cwd=ROOT, capture_output=True, text=True)
        ok = p.returncode == 0 and os.path.exists(out)
        check(ok, f"B composed (rc {p.returncode}) {p.stdout.strip()[-120:]} {p.stderr.strip()[-200:]}")
        if ok:
            c = yaml.safe_load(open(out))
            st = c["parallel_envs"]["streams"]
            scen = sorted({s["game_cfg"].get("scenario") for s in st})
            check(len(st) == 8 and scen == sorted(GAMES.values()) and c["environment"]["name"] == "ViZDoom-Freedoom",
                  f"B 8 streams over {scen}, environment {c['environment']['name']}")
            check(sorted(c["universal"]["games"]) == sorted(GAMES), f"B universal.games = {c['universal']['games']}")

    print("[doom-scenario] C/D: the adapter and the real engine")
    try:
        import vizdoom as vzd
    except ImportError:
        print("  note  vizdoom not installed here: C and D skipped (they run on the host)")
        vzd = None
    if vzd is not None:
        from developmental_ai.environments.vizdoom_env import ViZDoomEnvAdapter as E
        p = E._scenario_path(vzd, "defend_the_center")
        check(p and p.endswith("defend_the_center.wad") and os.path.isfile(p), f"C a bare name resolves: {p}")
        try:
            E._scenario_path(vzd, "no_such_scenario")
            check(False, "C an unknown scenario was accepted")
        except FileNotFoundError:
            check(True, "C an unknown scenario is refused at start")
        calls = []

        class Rec(vzd.DoomGame):
            def set_doom_scenario_path(self, path):
                calls.append(path)
                return super().set_doom_scenario_path(path)

        base = dict(doom["game"], maps=["MAP01"], realtime=False)
        rom = os.path.join(ROOT, base["rom"])
        if not os.path.isfile(rom):
            print(f"  note  {base['rom']} absent here: D skipped (bash scripts/fetch_roms.sh)")
            return finish()
        cwd = os.getcwd()
        os.chdir(ROOT)
        try:
            frames = {}
            for name, scen in [("doom", None)] + list(GAMES.items()):
                g = dict(base) if scen is None else dict(base, scenario=scen)
                n0 = len(calls)
                env = E(g, image_size=64, seed=1, _game_factory=Rec)
                check((len(calls) - n0) == (0 if scen is None else 1), f"C {name}: the engine told the scenario "
                      f"{'never' if scen is None else 'once'} ({len(calls) - n0})")
                obs, _ = env.reset()
                rng = np.random.default_rng(0)
                rewards, ends, first = [], 0, None
                for i in range(240):
                    obs, r, term, trunc, _ = env.step(int(rng.integers(0, len(base["controller"]))))
                    rewards.append(float(r))
                    if i == 5:
                        first = np.asarray(obs, np.float32).copy()
                    if term or trunc:
                        ends += 1
                        env.reset()
                env.close()
                frames[name] = first
                if scen is not None:
                    check(all(x == 0.0 for x in rewards) and ends >= 1,
                          f"D {name}: 240 steps, reward always 0, {ends} episode end(s)")
            for name in GAMES:
                d = float(np.abs(frames[name] - frames["doom"]).mean())
                check(d > 0.02, f"D {name}'s frames differ from Freedoom MAP01's (mean |diff| {d:.3f})")
        finally:
            os.chdir(cwd)

    print("[doom-scenario] E: the A/B's overlays")
    ov = os.path.join(ROOT, "experiments", "xfer_20261109", "overlays")
    b = yaml.safe_load(open(os.path.join(ov, "xfer_base.yaml")))
    m = yaml.safe_load(open(os.path.join(ov, "xfer_mem.yaml")))
    wm = dict(m["world_model"])
    nds, xep = wm.pop("new_data_share", None), wm.pop("cross_episode_windows", None)
    check(wm == b["world_model"] and m["loop"] == b["loop"] and set(m) == set(b),
          "E the MEM arm differs from the control only in world_model.new_data_share and cross_episode_windows")
    check(nds == {"enabled": True, "fraction": 0.5, "window_rows": 8192} and xep is True, f"E MEM-1 {nds}, MEM-1b {xep}")
    check(b["world_model"] == {"replay_seam_margin": 256, "replay_tail_guard": True}, f"E the replay fix in both: {b['world_model']}")
    uni = yaml.safe_load(open(os.path.join(ROOT, "configs", "universal.yaml")))["loop"]["resume_components"]
    check(b["loop"]["portable_brain"] is True and b["loop"]["resume_components"] == list(uni) + ["curiosity_full", "dream_actor_full"],
          "E the portable brain, resume list = universal.yaml's + curiosity_full + dream_actor_full")
    return finish()


def finish():
    if FAILS:
        print(f"[doom-scenario] {len(FAILS)} FAILED")
        sys.exit(1)
    print("[doom-scenario] ALL PASS")


if __name__ == "__main__":
    main()
