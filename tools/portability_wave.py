"""Runs one wave of brain-portability and lifelong-memory jobs in parallel (ASS-029, ASS-030; queued on `main` by
tools/portability_program.py). Each job is `tools/brain_portability.py ...` with its own --out; one line per finished job goes to
OUT/progress.txt, and the wave exits non-zero if any job failed to produce a result.json.

    python tools/portability_wave.py WAVE --out DIR [--par N] [--only PREFIX,...] [--dry]

Waves:
  replicate   ASS-029 on `main`: P1/P2 shapes; P3 all 36 ordered pairs (portable) and a ring of 12 (default); P4/P5 tours and
              growth tours, seeds 1-5, both arms, with the forgetting matrix and the corrected G-1 check; P6 transfer, every
              held-out game, seeds 1-3, portable arm.
  forget      ASS-030: the forgetting tour (six games, bright and dark alternating) in eight arms x three seeds: the RAM ring
              small enough to overflow (as on `main`), the full ring (the VM's condition), and the lifelong memory with each
              retention, informative retention, the latent archive, and a budget that holds everything.
  plasticity  GOV-024 D4 (`pk_*`): the four-game order that showed the FrozenLake plateau (cartpole, acrobot, mountaincar,
              frozenlake) and its reverse, x the remedy `off`, `l2_init` (1e-4) and `shrink_perturb` (every 50 world-model
              steps: a leg trains about 120, so the default 1000 would never fire and the arm would measure nothing), x seeds
              1-3, portable arm, with the forgetting matrix; plus `memory` (every frame kept, lm_all's store, no remedy), the
              control for the replay confound. 24 jobs; arms are `<arm>_<fwd|rev>`.
  replaymix   GOV-025 step 1 (owner, 2026-11-07): weights (toured | fresh) x the old games' replay (kept | removed), plus an A/A
              twin, on a held-out game after touring cartpole, acrobot, mountaincar. FrozenLake and CliffWalking held out at the
              tour's leg length, and FrozenLake again with a 3 x longer held-out leg (PORT_HELD_SEGS = 3 x PORT_SEGS); seeds 1-5;
              portable arm. 15 jobs; variants are `<held>_<std|long>`.
Jobs run CPU-only (CUDA_VISIBLE_DEVICES=""), two threads each; --par defaults to 4 (about 1.6 GB per job).

MEMORY (2026-11-06, after the owner asked where the OOM kills came from). A job's memory GROWS through a tour (live on
`main`: 1.6, 2.4, 2.7 GB at 4, 21, 27 minutes); the two kernel OOM kills of the `_v2` waves (2026-11-05 14:44 and 15:58)
were tour jobs at 3.7 and 3.8 GB with four running on a 15 GB host. So:
  - every progress line records the job's PEAK resident memory (`maxrss=<MB>MB`, from the kernel's own accounting via
    os.wait4), placed before the seconds so the board's parser (a line ending `<S>s`) is unchanged;
  - a job STARTS only when /proc/meminfo's MemAvailable is at least PORT_JOB_MB (default 4000) or no other job of the wave
    is running (the escape: a wave can always make progress, one job at a time, so this cannot latch). It is admission
    control, not a time limit: nothing running is ever stopped, and a job that waited says so (`waited=<S>s`).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAMES = ["cartpole", "acrobot", "mountaincar", "frozenlake", "cliffwalking", "taxi"]
TOUR = "cartpole,cliffwalking,frozenlake,acrobot,taxi,mountaincar"     # bright and dark pictures alternate
# Revision 7d (2026-11-05, ASS-029 Result 5): with the lifelong body a 256-iteration leg trained NOTHING (one background block
# queued at the composed cadence of 250, never published before the measurement). Now the world model trains on the acting
# thread every 32 loop iterations: about 7 blocks of 16 steps per leg, the same in every game and arm.
BASE = {"PORT_SEG": "128", "PORT_SEGS": "2", "PORT_TRAIN_ITERS": "16", "PORT_WM_EVERY": "32", "PORT_ASYNC_WM": "0"}
PORTABLE = {"PORT_PORTABLE": "1"}
DEFAULT = {"PORT_PORTABLE": "0"}
RING = "1000"                    # rows per stream: about two legs, so earlier games leave the ring during a tour
SMALL_GB = 0.0004                # the store holds about 40 % of a tour's chunks, so retention decides what stays
LM_BASE = {"chunk_len": 64, "min_len": 33, "min_chunks": 4, "long_fraction": 0.25, "min_free_gb": 5.0}
PK_ORDER = "cartpole,acrobot,mountaincar,frozenlake"
PK_ARMS = {
    "off": {},
    "l2_init": {"PORT_PK": {"mode": "l2_init", "weight": 1e-4}},
    "shrink_perturb": {"PORT_PK": {"mode": "shrink_perturb", "every": 50, "alpha": 0.99, "sigma": 0.01}},
    # The replay confound (results-auditor reading of forget_v4, 2026-11-07): with every frame kept (lm_*), FrozenLake in third
    # position reached 0.009-0.026; without (ring, ring_full) it stalled at 0.040-0.072. So a stall may be the replay's content,
    # not lost plasticity: this arm keeps every frame and applies no remedy. Its lifelong-memory settings are lm_all's.
    "memory": {"PORT_LM": None},
}
FORGET_ARMS = {
    "ring": {},
    "ring_full": {"PORT_RING": "0"},
    "lm_fifo": {"PORT_LM": dict(LM_BASE, max_gb=SMALL_GB, retention="fifo")},
    "lm_reservoir": {"PORT_LM": dict(LM_BASE, max_gb=SMALL_GB, retention="reservoir")},
    "lm_spaced": {"PORT_LM": dict(LM_BASE, max_gb=SMALL_GB, retention="spaced", spaced_unit=4)},
    "lm_informative": {"PORT_LM": dict(LM_BASE, max_gb=SMALL_GB, retention="reservoir", informative={"enabled": True, "candidates": 4})},
    "lm_latent": {"PORT_LM": dict(LM_BASE, max_gb=SMALL_GB, retention="reservoir",
                                  latent_archive={"enabled": True, "every": 4, "batch": 8, "probes": 4, "probe_every_blocks": 1})},
    "lm_all": {"PORT_LM": dict(LM_BASE, max_gb=1.0, retention="reservoir")},
}


PK_ARMS["memory"] = {"PORT_LM": dict(LM_BASE, max_gb=1.0, retention="reservoir")}
# GOV-031 (2026-11-16): fixes 1, 2, 3, 5 one at a time and together (with MEM-1 and MEM-1b), against the control and an A/A twin
LIFELONG_ORDER = TOUR + ",cartpole,cliffwalking"
_ALL = {"recon_balance": True, "look_strata": True, "slow_teacher": {"enabled": True, "decay": 0.999, "weight": 1.0},
        "context_infer": {"enabled": True, "dim": 16, "rate": 0.2},
        "new_data_share": {"enabled": True, "fraction": 0.5, "window_rows": 256}, "cross_episode_windows": True}
LIFELONG_ARMS = {
    "control": None, "control_aa": None,
    "fix1_balance": {"recon_balance": True},
    "fix2_look": {"look_strata": True},
    "fix3_teacher": {"slow_teacher": _ALL["slow_teacher"]},
    "fix5_context": {"context_infer": _ALL["context_infer"]},
    "all": _ALL,
}
# GOV-032 FL-3b (2026-11-17): event rehearsal on the GOV-031 tour; the appraisal and its event records on in every arm
REHEARSE_ARMS = {"control": None, "control_aa": None, "rehearse": {"enabled": True, "fraction": 0.25, "keep": 1024}}
EMOTION_ARMS = {"measured": {}, "measured_aa": {}, "pain_fear": {"pain_weight": 0.5, "fear_weight": 0.1}}


AA_SEED_OFFSET = 1000
AA_OFFSET_WAVES = ("lifelong", "emotion", "fast", "consol", "rehearse", "carry", "rumin", "fastfix", "tagrpo")
# RES-015 IMP-49 (ASS-027 Amendment 5): the actor's advantage from the critic (ppo) or from segment groups (tagrpo), and the
# falsifier with the segment advantages shuffled (a diagnostic arm, ADR-011 clause 3); pain and fear paid in every arm
TAGRPO_ARMS = {"ppo": None, "ppo_aa": None, "tagrpo": {"source": "segment_group"}, "tagrpo_null": {"source": "segment_group"}}
# GOV-032 FT-1/FT-2 (ASS-036 Amendment 5): the fast learner's fixes against FL-1's rule, and the falsifier of FL-1's one pass
FASTFIX_ARMS = {"slow": None, "slow_aa": None, "fast": {}, "fast_trust": {"trust": "situation"}, "fast_key": {"key": "frame"},
                "fast_both": {"trust": "situation", "key": "frame"}, "fast_random": {"act": "random"}}
# GOV-030 AF-20 (ASS-034 Amendment 14): failure dreams; every arm has the appraisal, its event records and the WP-36 quantile
# dream gate (Phase 6 needs 0.8: dreams that can reach the policy), so the arms differ only in where dreams start
RUMIN_FD = {"enabled": True, "fraction": 0.5, "lead": 8, "candidates": 4, "context": 16}


def jobs(wave, seeds=None):
    """`seeds` (GOV-027 block A, 2026-11-09): the seeds of the replaymix, newshare and xep waves; default 1-5 (unchanged)."""
    out = []
    held_seeds = list(seeds) if seeds else list(range(1, 6))
    if wave == "replicate":
        out.append(("shapes", ["shapes"], {}))
        for a, b in itertools.product(GAMES, GAMES):
            out.append((f"portable/shift_{a}_{b}", ["shift", "--a", a, "--b", b, "--seed", "1"], PORTABLE))
        for i, a in enumerate(GAMES):
            for b in (a, GAMES[(i + 1) % len(GAMES)]):
                out.append((f"default/shift_{a}_{b}", ["shift", "--a", a, "--b", b, "--seed", "1"], DEFAULT))
        order = ",".join(GAMES)
        for arm, env in (("portable", PORTABLE), ("default", DEFAULT)):
            for s in range(1, 6):
                out.append((f"{arm}/tour_s{s}", ["tour", "--order", order, "--seed", str(s), "--matrix"], env))
                out.append((f"{arm}/tourgrow_s{s}", ["tour", "--order", order, "--seed", str(s), "--grow-at", "3", "--matrix"], env))
        for h in GAMES:
            for s in range(1, 4):
                out.append((f"portable/transfer_{h}_s{s}", ["transfer", "--held", h, "--seed", str(s)], PORTABLE))
    elif wave == "forget":
        for arm, env in FORGET_ARMS.items():
            for s in range(1, 4):
                e = dict(PORTABLE, PORT_RING=RING)
                e.update({k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in env.items()})
                out.append((f"{arm}/tour_s{s}", ["tour", "--order", TOUR, "--seed", str(s), "--matrix"], e))
    elif wave == "replaymix":
        tour = "cartpole,acrobot,mountaincar"
        long_segs = str(3 * int(BASE["PORT_SEGS"]))
        for held, tag, extra in (("frozenlake", "std", {}), ("cliffwalking", "std", {}), ("frozenlake", "long", {"PORT_HELD_SEGS": long_segs})):
            for s in held_seeds:
                out.append((f"{held}_{tag}/rm_s{s}", ["replaymix", "--order", tour, "--held", held, "--seed", str(s)], dict(PORTABLE, **extra)))
    elif wave == "replaymix_relong":
        # GOV-025 rev 15 (2026-11-07): the 3 long FrozenLake seeds that mem_20261107_replaymix_wave lost to a host restart
        # (FileExistsError on re-run; now cleaned at job start). Same command, sizing and seeds; read together with the first
        # wave by replaymix_report.py, which takes several wave directories.
        long_segs = str(3 * int(BASE["PORT_SEGS"]))
        for s in (1, 2, 3):
            out.append((f"frozenlake_long/rm_s{s}", ["replaymix", "--order", "cartpole,acrobot,mountaincar", "--held", "frozenlake",
                                                     "--seed", str(s)], dict(PORTABLE, PORT_HELD_SEGS=long_segs)))
    elif wave == "newshare":
        # GOV-025 step 2, MEM-1 (rev 15): the step-1 tour and held-out leg, old replay KEPT, with and without the new-data
        # share (tools/brain_portability.py NEWSHARE_ARMS), FrozenLake and CliffWalking, seeds 1-5.
        for held in ("cliffwalking", "frozenlake"):
            for s in held_seeds:
                out.append((f"{held}_std/ns_s{s}", ["newshare", "--order", "cartpole,acrobot,mountaincar", "--held", held,
                                                    "--seed", str(s)], dict(PORTABLE)))
    elif wave == "xep":
        # GOV-025 step 3, MEM-1b (owner decision M5, 2026-11-08): the same tour and held-out leg, old replay KEPT, with and
        # without windows across episode ends (tools/brain_portability.py XEP_ARMS), FrozenLake and CliffWalking, seeds 1-5.
        for held in ("frozenlake", "cliffwalking"):
            for s in held_seeds:
                out.append((f"{held}_std/xe_s{s}", ["xep", "--order", "cartpole,acrobot,mountaincar", "--held", held,
                                                    "--seed", str(s)], dict(PORTABLE)))
    elif wave == "plasticity":
        orders = {"fwd": PK_ORDER, "rev": ",".join(reversed(PK_ORDER.split(",")))}
        for arm, env in PK_ARMS.items():
            for tag, order in orders.items():
                for s in range(1, 4):
                    e = dict(PORTABLE)
                    e.update({k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in env.items()})
                    out.append((f"{arm}_{tag}/tour_s{s}", ["tour", "--order", order, "--seed", str(s), "--matrix"], e))
    elif wave == "lifelong":
        # GOV-031 (owner 2026-11-16: "build fixes 1-6 and queue them"): the gym tour, then the first two games AGAIN (revisits:
        # fix 4's savings), the whole replay kept, the forgetting matrix; one arm per fix, all fixes together, the control and
        # its A/A twin; seeds 1-5 (or --seeds).
        for arm, ov in LIFELONG_ARMS.items():
            for s in held_seeds:
                e = dict(PORTABLE, PORT_OVERLAY=json.dumps({"world_model": ov}) if ov else "")
                out.append((f"{arm}/tour_s{s}", ["tour", "--order", LIFELONG_ORDER, "--seed", str(s), "--matrix"], e))
    elif wave == "emotion":
        # GOV-031 fix 6: SkyBot's own predicted-life signal as reward (pain and fear, IMP-44/45) against the same signal measured
        # only, in the small hazard world where it can matter; behaviour read from the appraisal dump's truth (deaths, lives);
        # seeds 1-10 (or --seeds). Short warmup: a 24-segment leg is 12,288 decisions, the default 25,000 would never pay.
        for arm, lv in EMOTION_ARMS.items():
            for s in (list(seeds) if seeds else list(range(1, 11))):
                ov = {"affect": {"appraisal": True, "dump": "__JOBDIR__/appraisal.jsonl", "report_every": 1024},
                      "life_value": dict(lv, enabled=True, warmup=1024)}
                out.append((f"{arm}/hazard_s{s}", ["tour", "--order", "hazard", "--seed", str(s)],
                            dict(PORTABLE, PORT_GAMES_DIR="configs/games/minimal", PORT_SEG="256", PORT_SEGS="24", PORT_TRAIN_ITERS=BASE["PORT_TRAIN_ITERS"],
                                 PORT_OVERLAY=json.dumps(ov))))
    elif wave == "fast":
        # GOV-032 / ASS-036: the fast learner against the same brain without it, in the truth worlds hazard, gift, static and
        # hazard again (its memory persists across legs, in the job folder); the appraisal and the life value are on in every arm
        for arm in ("slow", "slow_aa", "fast"):
            for s in (list(seeds) if seeds else list(range(1, 11))):
                ov = {"affect": {"appraisal": True, "dump": "__JOBDIR__/appraisal.jsonl", "report_every": 1024},
                      "life_value": {"enabled": True}}
                if arm == "fast":
                    ov["fast_learner"] = {"enabled": True, "path": "__JOBDIR__/fast_memory.npz"}
                out.append((f"{arm}/tour_s{s}", ["tour", "--order", "hazard,gift,static,hazard", "--seed", str(s)],
                            dict(PORTABLE, PORT_GAMES_DIR="configs/games/minimal", PORT_SEG="256", PORT_SEGS="8", PORT_TRAIN_ITERS=BASE["PORT_TRAIN_ITERS"],
                                 PORT_OVERLAY=json.dumps(ov))))
    elif wave == "consol":
        # GOV-032 FL-3a / ASS-036 Amendment 1, the hot stove: two hazard legs with the fast learner acting (distill 0 in `fast` and
        # its A/A twin, 1.0 in `distill`), then a third hazard leg with the fast learner OFF, so the slow policy acts alone and keeps
        # only what was consolidated into it
        for arm in ("fast", "fast_aa", "distill"):
            for s in (list(seeds) if seeds else list(range(1, 11))):
                ov = {"affect": {"appraisal": True, "dump": "__JOBDIR__/appraisal.jsonl", "report_every": 1024},
                      "life_value": {"enabled": True},
                      "fast_learner": {"enabled": True, "path": "__JOBDIR__/fast_memory.npz", "distill": 1.0 if arm == "distill" else 0.0}}
                out.append((f"{arm}/tour_s{s}", ["tour", "--order", "hazard,hazard,hazard", "--seed", str(s)],
                            dict(PORTABLE, PORT_GAMES_DIR="configs/games/minimal", PORT_SEG="256", PORT_SEGS="8", PORT_TRAIN_ITERS=BASE["PORT_TRAIN_ITERS"],
                                 PORT_OVERLAY=json.dumps(ov), PORT_LEG_OVERLAYS=json.dumps([None, None, {"fast_learner": {"enabled": False}}]))))
    elif wave == "rehearse":
        # GOV-032 FL-3b / ASS-036 Amendment 2: the gym tour and its revisits (as GOV-031's lifelong wave), the forgetting matrix,
        # the appraisal and its event records on in every arm; the treated arm rehearses the windows those records anchor
        for arm, er in REHEARSE_ARMS.items():
            for s in (list(seeds) if seeds else list(range(1, 11))):
                ov = {"affect": {"appraisal": True, "events": True, "dump": "__JOBDIR__/appraisal.jsonl", "report_every": 1024}}
                if er:
                    ov["world_model"] = {"event_rehearsal": er}
                out.append((f"{arm}/tour_s{s}", ["tour", "--order", LIFELONG_ORDER, "--seed", str(s), "--matrix"],
                            dict(PORTABLE, PORT_OVERLAY=json.dumps(ov))))
    elif wave == "anticip":
        # GOV-030 AF-16 / ASS-034 Amendment 12: channel R measured in the truth worlds where deaths recur (hazard, chaser), with
        # the appraisal, its event records and the life value on; one long leg per world and seed (no arms: a measurement)
        for world in ("hazard", "chaser"):
            for s in (list(seeds) if seeds else list(range(1, 4))):
                ov = {"affect": {"appraisal": True, "events": True, "anticipation": {"enabled": True},
                                 "dump": "__JOBDIR__/appraisal.jsonl", "report_every": 1024}, "life_value": {"enabled": True}}
                out.append((f"{world}/tour_s{s}", ["tour", "--order", world, "--seed", str(s)],
                            dict(PORTABLE, PORT_GAMES_DIR="configs/games/minimal", PORT_SEG="256", PORT_SEGS="24",
                                 PORT_TRAIN_ITERS=BASE["PORT_TRAIN_ITERS"], PORT_OVERLAY=json.dumps(ov))))
    elif wave == "carry":
        # GOV-030 AF-17 / ASS-034 Amendment 13: working memory across death against today's reset, in hazard (deaths recur),
        # with the appraisal and its action column on in every arm; the A/A twin runs at seed + AA_SEED_OFFSET
        for arm in ("control", "control_aa", "carry"):
            for s in (list(seeds) if seeds else list(range(1, 6))):
                ov = {"affect": {"appraisal": True, "log_actions": True, "dump": "__JOBDIR__/appraisal.jsonl", "report_every": 1024}}
                if arm == "carry":
                    ov["world_model"] = {"carry_across_death": True}
                out.append((f"{arm}/hazard_s{s}", ["tour", "--order", "hazard", "--seed", str(s)],
                            dict(PORTABLE, PORT_GAMES_DIR="configs/games/minimal", PORT_SEG="256", PORT_SEGS="24",
                                 PORT_TRAIN_ITERS=BASE["PORT_TRAIN_ITERS"], PORT_OVERLAY=json.dumps(ov))))
    elif wave == "rumin":
        for arm in ("control", "control_aa", "rumin"):
            for s in (list(seeds) if seeds else list(range(1, 6))):
                ov = {"affect": {"appraisal": True, "events": True, "dump": "__JOBDIR__/appraisal.jsonl", "report_every": 1024},
                      "dream_training": {"trust_mode": "quantile"}}
                if arm == "rumin":
                    ov["dream_training"]["failure_dreams"] = dict(RUMIN_FD)
                out.append((f"{arm}/hazard_s{s}", ["tour", "--order", "hazard", "--seed", str(s)],
                            dict(PORTABLE, PORT_GAMES_DIR="configs/games/minimal", PORT_SEG="256", PORT_SEGS="24",
                                 PORT_TRAIN_ITERS=BASE["PORT_TRAIN_ITERS"], PORT_OVERLAY=json.dumps(ov))))
    elif wave == "fastfix":
        # GOV-032 FT-1/FT-2 (ASS-036 Amendment 5): FL-1's tour and sizing exactly; the arms differ only in the fast learner's switches
        for arm, fx in FASTFIX_ARMS.items():
            for s in (list(seeds) if seeds else list(range(11, 21))):
                ov = {"affect": {"appraisal": True, "dump": "__JOBDIR__/appraisal.jsonl", "report_every": 1024},
                      "life_value": {"enabled": True}}
                if fx is not None:
                    ov["fast_learner"] = dict({"enabled": True, "path": "__JOBDIR__/fast_memory.npz"}, **fx)
                out.append((f"{arm}/tour_s{s}", ["tour", "--order", "hazard,gift,static,hazard", "--seed", str(s)],
                            dict(PORTABLE, PORT_GAMES_DIR="configs/games/minimal", PORT_SEG="256", PORT_SEGS="8", PORT_TRAIN_ITERS=BASE["PORT_TRAIN_ITERS"],
                                 PORT_OVERLAY=json.dumps(ov))))
    elif wave == "tagrpo":
        # RES-015 IMP-49: GOV-031 fix 6's hazard leg and sizing exactly (pain and fear PAID: the reward PPO was shown to climb
        # there); the arms differ only in the actor's advantage; fresh seeds 21-30 (a CPU tour replays a seed exactly)
        for arm, adv in TAGRPO_ARMS.items():
            for s in (list(seeds) if seeds else list(range(21, 31))):
                ov = {"affect": {"appraisal": True, "dump": "__JOBDIR__/appraisal.jsonl", "report_every": 1024},
                      "life_value": dict(EMOTION_ARMS["pain_fear"], enabled=True, warmup=1024)}
                if adv is not None:
                    ov["policy"] = {"advantage": dict(adv)}
                if arm == "tagrpo_null":
                    ov["diagnostic"] = {"enabled": True, "label": "tagrpo_null", "shuffle_advantages": True,
                                       "shuffle_scope": "all"}
                out.append((f"{arm}/hazard_s{s}", ["tour", "--order", "hazard", "--seed", str(s)],
                            dict(PORTABLE, PORT_GAMES_DIR="configs/games/minimal", PORT_SEG="256", PORT_SEGS="24",
                                 PORT_TRAIN_ITERS=BASE["PORT_TRAIN_ITERS"], PORT_OVERLAY=json.dumps(ov))))
    else:
        raise SystemExit(f"unknown wave {wave!r}")
    if wave in AA_OFFSET_WAVES:
        # revision 35 (ASS-013 section 38): a CPU tour is deterministic, so a twin with its control's seed is an exact copy
        # (A/A SD 0, no verdict possible); the twin keeps its job name (paired by seed) and runs at seed + AA_SEED_OFFSET
        for name, args, _env in out:
            if name.split("/", 1)[0].endswith("_aa") and "--seed" in args:
                k = args.index("--seed") + 1
                args[k] = str(int(args[k]) + AA_SEED_OFFSET)
    # the longest jobs first, so the wave's tail is short
    out.sort(key=lambda j: {"transfer": 0, "replaymix": 0, "newshare": 0, "xep": 0, "tour": 1}.get(j[1][0], 2) - (1 if "PORT_HELD_SEGS" in j[2] else 0))
    return out


JOB_MB = int(os.environ.get("PORT_JOB_MB", "4000"))
_LOCK = threading.Lock()
_RUNNING = [0]


def mem_available_mb(path="/proc/meminfo"):
    """MemAvailable in MB, or None where there is no /proc/meminfo (the Mac): admission then never waits."""
    try:
        with open(path) as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    return int(ln.split()[1]) // 1024
    except OSError:
        return None
    return None


def admit(need_mb=None, poll=15.0, avail=mem_available_mb, sleep=time.sleep):
    """Block until a job may start: enough memory available, or no other job running (the escape). Returns seconds waited."""
    need = JOB_MB if need_mb is None else need_mb
    waited = 0.0
    while True:
        with _LOCK:
            a = avail()
            if _RUNNING[0] == 0 or a is None or a >= need:
                _RUNNING[0] += 1
                return waited
        sleep(poll)
        waited += poll


def release():
    with _LOCK:
        _RUNNING[0] = max(0, _RUNNING[0] - 1)


def run_child(cmd, **kw):
    """Run `cmd`, return (exit code, peak RSS in MB or None) from the kernel's accounting of that child."""
    p = subprocess.Popen(cmd, **kw)
    try:
        _, status, ru = os.wait4(p.pid, 0)
    except ChildProcessError:
        return p.wait(), None
    p.returncode = os.waitstatus_to_exitcode(status)
    peak = ru.ru_maxrss / 1024.0 if sys.platform.startswith("linux") else ru.ru_maxrss / 1024.0 / 1024.0   # KB on Linux, bytes on macOS
    return p.returncode, int(round(peak))


def run(job, out_dir, py):
    name, args, extra = job
    d = os.path.join(out_dir, name)
    os.makedirs(os.path.dirname(d), exist_ok=True)
    extra = {k: (v.replace("__JOBDIR__", os.path.abspath(d)) if isinstance(v, str) else v) for k, v in extra.items()}   # per-job dump paths
    env = dict(os.environ, PYTHONPATH=ROOT, PORT_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", SDL_VIDEODRIVER="dummy",
               SDL_AUDIODRIVER="dummy", CUDA_VISIBLE_DEVICES="", **dict(BASE, **extra))
    # RESUME AFTER A HOST RESTART (GOV-025 rev 15, 2026-11-07). The campaign re-enters a wave stage after a restart and the
    # wave used to re-run EVERY job. A job whose result.json is FINAL (its `seconds` field is written only by the last write)
    # and passed is kept and logged as `skip`; anything else is re-run from scratch (the job cleans its own directories).
    try:
        prev = json.load(open(os.path.join(d, "result.json")))
    except (OSError, ValueError):
        prev = None
    if isinstance(prev, dict) and prev.get("pass") is True and "seconds" in prev and prev.get("cmd") == args[0]:
        with open(os.path.join(out_dir, "progress.txt"), "a") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {name} rc=0 result=yes skip (final result kept)\n")
        return True
    if os.path.isfile(os.path.join(d, "appraisal.jsonl")):      # GOV-031: the dump appends; a re-run job starts it afresh
        os.remove(os.path.join(d, "appraisal.jsonl"))
    waited = admit()
    t0 = time.time()
    try:
        with open(d + ".stdout", "w") as f:
            rc, peak = run_child([py, os.path.join(ROOT, "tools/brain_portability.py")] + args + ["--out", d], cwd=ROOT, env=env,
                                 stdout=f, stderr=subprocess.STDOUT)
    finally:
        release()
    has = os.path.isfile(os.path.join(d, "result.json"))
    extra_txt = (f" maxrss={peak}MB" if peak is not None else "") + (f" waited={waited:.0f}s" if waited else "")
    with open(os.path.join(out_dir, "progress.txt"), "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {name} rc={rc} result={'yes' if has else 'NO'}{extra_txt} "
                f"{time.time() - t0:.0f}s\n")
    return has


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("wave", choices=("replicate", "forget", "plasticity", "replaymix", "replaymix_relong", "newshare", "xep",
                                     "lifelong", "emotion", "fast", "consol", "rehearse", "anticip", "carry", "rumin",
                                     "fastfix", "tagrpo"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--par", type=int, default=4)
    ap.add_argument("--only", default="")
    ap.add_argument("--seeds", default="", help="replaymix/newshare/xep seeds, e.g. 6-15 or 7 (default 1-5)")
    ap.add_argument("--dry", action="store_true", help="list the jobs and exit")
    a = ap.parse_args(argv)
    seeds = None
    if a.seeds:
        lo, _, hi = a.seeds.partition("-")
        seeds = range(int(lo), int(hi or lo) + 1)
    js = jobs(a.wave, seeds)
    if a.only:
        js = [j for j in js if any(j[0].startswith(p) for p in a.only.split(","))]
    if a.dry:
        for j in js:
            print(j[0], " ".join(j[1]), json.dumps(j[2]))
        print(len(js), "jobs")
        return 0
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "progress.txt"), "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} START {a.wave}: {len(js)} jobs, {a.par} at a time\n")
    with ThreadPoolExecutor(max(1, a.par)) as ex:
        got = list(ex.map(lambda j: run(j, a.out, sys.executable), js))
    with open(os.path.join(a.out, "progress.txt"), "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} DONE results={sum(got)} missing={len(got) - sum(got)}\n")
    return 0 if all(got) else 1


if __name__ == "__main__":
    sys.exit(main())
