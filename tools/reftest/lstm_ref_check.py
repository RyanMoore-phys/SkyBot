#!/usr/bin/env python3
"""ASS-043 section 9: can the standard recurrent PPO (tools/reftest/ppo_ref.py `--memory lstm`) learn the HIDDEN forced
maze? (owner 2026-12-10: "yes, go ahead with the LSTM reference after 3.15"). A reference on SkyBot's memory rung (GOV-034).

    python3 tools/reftest/lstm_ref_check.py RUNS_ROOT

Runs (tools/reftest/ppo_lstm.sbatch), each 196,608 frames = 32,768 trials of 6 frames:
  ppo_lstm_hid_s{1,2,3}   LSTM, cue hidden (frame 1 only)        the question
  ppo_lstm_vis_s1         LSTM, cue on every frame                positive control: the learner works on this env
  ppo_stack_hid_s1        no memory (4 stacked frames), hidden    negative control: nothing leaks the cue to the choice
COMPLETE: summary.json has the run's memory, steps >= 196,608 and >= 1,000 trials, for all five.
REGISTERED READING (written before any run):
  VALID only if the visible control's last tenth is above +0.5 AND the no-memory control's last tenth is within +-0.2.
  LEARNS: the hidden LSTM's last tenth is above +0.5 in at least 2 of 3 seeds. Then the hidden maze is learnable by the
    standard method, and SkyBot's 0 of 3 there (ASS-043 7.2, 8.1) is a suspected defect (GOV-034 rule).
  DOES NOT LEARN (0-1 of 3, valid): the rung is beyond the standard method at this budget; SkyBot's 0 of 3 is then not
    evidence of a defect, and the next step (budget or rung) is the owner's call.
DESCRIPTIVE: the first 512-trial block above +0.9 per run; the mean over trials 4,915-5,460 (SkyBot's last tenth of its
5,460 hidden trials, ASS-043 8.1) for the matched-budget comparison.
Exit 0 when complete, 1 otherwise.
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ppo_ref_check import episodes, maze_read  # noqa: E402

FRAMES = 196608
BAR, NULL = 0.5, 0.2
MATCHED = (4915, 5460)
RUNS = {"hid1": ("ppo_lstm_hid_s1", "lstm"), "hid2": ("ppo_lstm_hid_s2", "lstm"), "hid3": ("ppo_lstm_hid_s3", "lstm"),
        "vis": ("ppo_lstm_vis_s1", "lstm"), "none": ("ppo_stack_hid_s1", "stack")}


def read(d: Path, memory: str) -> dict:
    s = json.loads((d / "summary.json").read_text())
    if s.get("memory") != memory:
        raise ValueError(f"memory {s.get('memory')!r}, expected {memory!r}")
    if int(s.get("steps", 0)) < FRAMES:
        raise ValueError(f"incomplete: {s.get('steps')} frames")
    out = maze_read(d, need_steps=False)
    ret = [r for _, r in episodes(d)]
    out["matched"] = round(st.mean(ret[MATCHED[0]:MATCHED[1]]), 3) if len(ret) >= MATCHED[1] else None
    out["trials"] = len(ret)
    return out


def score(root: Path) -> dict:
    res, missing = {}, []
    for k, (name, mem) in RUNS.items():
        try:
            res[k] = read(root / name, mem)
        except (OSError, ValueError, KeyError) as e:
            missing.append(f"{name}: {e}")
    out = {"complete": not missing, "missing": missing, "runs": res}
    if missing:
        return out
    valid = res["vis"]["last"] > BAR and abs(res["none"]["last"]) <= NULL
    n = sum(res[f"hid{s}"]["last"] > BAR for s in (1, 2, 3))
    out.update(valid=valid, hidden_learned=n,
               verdict=("INVALID (controls)" if not valid else "LEARNS" if n >= 2 else "DOES NOT LEARN"))
    return out


def main(argv=None) -> int:
    """RUNS_ROOT [--prefix P --frames N]: GOV-036 L5b reads the longer-delay runs (ppo_lstm.sbatch WAIT=10, PFX=ppow10,
    STEPS=524288: the same 32,768 trials of 16 frames) with the same registered rule; no options = L0 exactly."""
    import argparse
    global FRAMES, RUNS
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--prefix", default="ppo")
    ap.add_argument("--frames", type=int, default=FRAMES)
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    FRAMES = a.frames
    RUNS = {k: (name.replace("ppo_", f"{a.prefix}_", 1), mem) for k, (name, mem) in RUNS.items()}
    out = score(Path(a.root))
    print(json.dumps(out, indent=1))
    return 0 if out["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
