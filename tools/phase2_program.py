"""GOV-030 Phase 2, step 1 (AF-05b) host run (owner, 2026-11-15: "Please proceed with phase 2, or whatever the next steps might
be"). Revision 27; ASS-013 section 38; predictions in ASS-034 Amendment 3, written before this ran.

The appraisal channels live in the acting loop, so before any is built the WHOLE brain (world model, policy, curiosity) must
play the simplest worlds through the real trainer. Spliced into tools/campaign.py right after `p1_20261111b_report`:

    p2_20261115_tests   the minimal-world suites (the worlds, and their composition through the one learning process), CPU
    p2_20261115_tour    one brain toured up the ladder by the REAL trainer (tools/brain_portability.py tour, PORT_GAMES_DIR =
                        configs/games/minimal, the portable brain, synchronous world-model training every 32 steps), with the
                        forgetting matrix; seed 1

No task has a time limit (owner, 2026-11-04): est_hours are planning estimates.
"""
import os
import shlex
from pathlib import Path
from typing import Any, Dict, List

PREFIX = "p2_20261115"
SNAPSHOT = PREFIX + "_code"
AFTER_STAGE = "p1_20261111b_report"
ORDER = "dot,walls,push,hazard,door,chaser,gift"
SUITES = ["tests/environments/_minimal_worlds_smoke.py", "tests/environments/_minimal_worlds_trainer_smoke.py"]
PORT_ENV = {"PORT_GAMES_DIR": "configs/games/minimal", "PORT_PORTABLE": "1", "PORT_WM_EVERY": "32", "PORT_ASYNC_WM": "0"}


# Step 3 (AF-07; owner, 2026-11-15: "yes, prepare step 3 and queue it behind the tour"): the appraisal channels MEASURED in the
# truth worlds by the real trainer, then scored against the truth (tools/appraisal_validate.py; ASS-034 Amendment 4).
PREFIX_B = "p2_20261115b"
SNAPSHOT_B = "p2_20261115_code_v2"
TRUTH_ORDER = "hazard,chaser,door,gift,stuck,static"
SUITES_B = ["tests/affect/_appraisal_smoke.py", "tests/affect/_appraisal_validate_smoke.py",
            "tests/environments/_minimal_worlds_smoke.py", "tests/environments/_minimal_worlds_trainer_smoke.py"]


def stages(c) -> List[Dict[str, Any]]:
    return _stages_a(c) + _stages_b(c) + _stages_c(c) + _stages_e(c) + _stages_p3a(c) + _stages_p3b(c) + _stages_p3d(c) + _stages_p3e(c) + _stages_lf(c) + _stages_fl(c) + _stages_lf2(c) + _stages_ft(c) + _stages_fl3(c) + _stages_fl3b(c) + _stages_af16(c) + _stages_af17(c) + _stages_af20(c)


PREFIX_P3A = "p3_20261116"
SNAPSHOT_P3A = "p3_20261116_code_v2"   # v1 shipped the JSON defect (revision 28b)
P3A_ORDER = "hazard,chaser,door,gift"
SUITES_P3A = ["tests/affect/_appraisal_smoke.py", "tests/affect/_appraisal_events_smoke.py", "tests/affect/_event_records_smoke.py"]


def _stages_p3a(c) -> List[Dict[str, Any]]:
    """GOV-030 Phase 3 step 3.1 (AF-10): event records written live, scored against the truth and the offline rule (ASS-034
    Amendment 8). Measurement only."""
    import json
    code = str(Path(c.root) / SNAPSHOT_P3A)
    sdir = lambda s: str(Path(c.stages) / s)  # noqa: E731
    py = shlex.quote(c.py)
    rdir = sdir(PREFIX_P3A + "_records")
    overlay = {"affect": {"appraisal": True, "dump": os.path.join(rdir, "appraisal.jsonl"), "report_every": 1024,
                          "events": True, "event_tags": True, "events_dump": os.path.join(rdir, "events.jsonl")},
               "life_value": {"enabled": True, "pain_weight": 0.0, "fear_weight": 0.0}}
    t = (f"T={shlex.quote(sdir(PREFIX_P3A + '_tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
         f"cd \"$T\"; mkdir -p \"$T/tmp\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES='' TMPDIR=\"$T/tmp\"")
    sh = "; ".join(f"echo === {x}; nice -n 19 {py} {x} 2>&1 | tail -40; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for x in SUITES_P3A)
    cpu = {"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""}
    return [
        dict(id=PREFIX_P3A + "_tests", title="GOV-030 Phase 3 step 1: the appraisal, event and event-record suites, CPU, in a copy",
             kind="cmd", cwd=code, cmd=["bash", "-c", f"{t}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"], env=cpu,
             requires=[PREFIX_E + "_report"], on_fail="continue", est_hours=.05, blocked=None),
        dict(id=PREFIX_P3A + "_records", title="GOV-030 Phase 3 step 1 (AF-10): the real trainer in hazard, chaser, door and gift with "
             "event records written live (context, cause, effect, feeling; no frames); measurement only; seed 4 (ASS-034 Amendment 8)",
             kind="cmd", cwd=code,
             cmd=[c.py, os.path.join(code, "tools", "brain_portability.py"), "tour", "--order", P3A_ORDER, "--seed", "4", "--out", rdir],
             env=dict({"PYTHONPATH": code, "EVAL_CODE": code, "EVAL_VENV": c.venv, "PORT_OVERLAY": json.dumps(overlay), "PORT_SEGS": "12"},
                      **PORT_ENV),
             requires=[PREFIX_P3A + "_tests"], on_fail="continue", est_hours=6.0, blocked=None),
        dict(id=PREFIX_P3A + "_score", title="GOV-030 Phase 3 step 1: the live records against the truth and the offline rule; "
             "ASS-034 Amendment 8 scored as written", kind="cmd", cwd=code,
             cmd=[c.py, os.path.join(code, "tools", "appraisal_events.py"), "records", "--dump", os.path.join(rdir, "appraisal.jsonl"),
                  "--records", os.path.join(rdir, "events.jsonl"), "--out", sdir(PREFIX_P3A + "_score")],
             env=cpu, requires=[PREFIX_P3A + "_records"], on_fail="continue", est_hours=.1, blocked=None),
    ]


PREFIX_E = "p2_20261116e"
SNAPSHOT_E = "p2_20261116e_code"
SUITES_E = ["tests/affect/_appraisal_smoke.py", "tests/affect/_appraisal_validate_smoke.py", "tests/affect/_appraisal_events_smoke.py"]


def _stages_e(c) -> List[Dict[str, Any]]:
    """ASS-034 Amendment 7: P-AF07-3 with more gift and door events, then AF-08 (segmentation), AF-09 (helplessness), Gate G2."""
    import json
    code = str(Path(c.root) / SNAPSHOT_E)
    sdir = lambda s: str(Path(c.stages) / s)  # noqa: E731
    py = shlex.quote(c.py)
    truth = os.path.join(sdir(PREFIX_B + "_truth"), "appraisal.jsonl")
    dumps = {k: os.path.join(sdir(PREFIX_E + "_" + k), "appraisal.jsonl") for k in ("gift", "door")}
    t = (f"T={shlex.quote(sdir(PREFIX_E + '_tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
         f"cd \"$T\"; mkdir -p \"$T/tmp\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES='' TMPDIR=\"$T/tmp\"")
    sh = "; ".join(f"echo === {x}; nice -n 19 {py} {x} 2>&1 | tail -40; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for x in SUITES_E)
    cpu = {"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""}
    # Revision 28b: the scorers run from the corrected tool in the Phase 3 snapshot (the 27e copy wrote numpy booleans into its JSON
    # report and would crash on a full dump; found by the revision 28 pre-flight, ASS-013 section 38). These stages had not started.
    ev = os.path.join(str(Path(c.root) / SNAPSHOT_P3A), "tools", "appraisal_events.py")

    def tour(world, segs, est):
        overlay = {"affect": {"appraisal": True, "dump": dumps[world], "report_every": 1024},
                   "life_value": {"enabled": True, "pain_weight": 0.0, "fear_weight": 0.0}}
        return dict(id=f"{PREFIX_E}_{world}", title=f"GOV-030 Phase 2 (AF-07, P-AF07-3): the real trainer in the {world} world, "
                    f"{segs} segments, appraisal measured and dumped; life value at weight 0; seed 3 (ASS-034 Amendment 7)", kind="cmd",
                    cwd=code, cmd=[c.py, os.path.join(code, "tools", "brain_portability.py"), "tour", "--order", world, "--seed", "3",
                                   "--out", sdir(f"{PREFIX_E}_{world}")],
                    env=dict({"PYTHONPATH": code, "EVAL_CODE": code, "EVAL_VENV": c.venv, "PORT_OVERLAY": json.dumps(overlay),
                              "PORT_SEGS": str(segs)}, **PORT_ENV),
                    on_fail="continue", est_hours=est, blocked=None)

    vdir = sdir(PREFIX_E + "_validate")
    both = os.path.join(vdir, "gift_door.jsonl")
    pooled = os.path.join(vdir, "pooled_with_seed2.jsonl")
    vtool = os.path.join(code, "tools", "appraisal_validate.py")
    vcmd = (f"set -e; mkdir -p {shlex.quote(vdir)}; cat {shlex.quote(dumps['gift'])} {shlex.quote(dumps['door'])} > {shlex.quote(both)}; "
            f"{py} {vtool} --dump {shlex.quote(both)} --out {shlex.quote(vdir)}; "
            # secondary, never the verdict (Amendment 7): seed 3's gift and door rows with seed 2's, streams kept apart by an offset
            f"{py} -c \"import json,sys; o=open(sys.argv[3],'w'); [o.write(json.dumps(dict(r, s=int(r['s'])+off))+chr(10)) "
            f"for p,off in ((sys.argv[1],0),(sys.argv[2],1000)) for r in map(json.loads, open(p)) if r.get('g') in ('gift','door')]\" "
            f"{shlex.quote(both)} {shlex.quote(truth)} {shlex.quote(pooled)}; "
            f"{py} {vtool} --dump {shlex.quote(pooled)} --out {shlex.quote(vdir)}/pooled_secondary")
    g = tour("gift", 36, 4.5)
    g["requires"] = [PREFIX_E + "_tests"]
    d = tour("door", 12, 1.5)
    d["requires"] = [PREFIX_E + "_gift"]
    return [
        dict(id=PREFIX_E + "_tests", title="GOV-030 Phase 2: the appraisal, validation and event suites (Amendments 6, 7), CPU, in a copy",
             kind="cmd", cwd=code, cmd=["bash", "-c", f"{t}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"], env=cpu,
             requires=[PREFIX_C + "_validate"], on_fail="continue", est_hours=.05, blocked=None),
        g, d,
        dict(id=PREFIX_E + "_validate", title="GOV-030 Phase 2: P-AF07-3 on the seed-3 gift and door dumps (Amendment 4 as written, "
             "Amendment 6 instrument); pooled with seed 2 as a secondary reading", kind="cmd", cwd=code, cmd=["bash", "-c", vcmd],
             env=cpu, requires=[PREFIX_E + "_door"], on_fail="continue", est_hours=.1, blocked=None),
        dict(id=PREFIX_E + "_segment", title="GOV-030 Phase 2 (AF-08): event boundaries from surprise against the truth, with a "
             "circular-shift chance band (ASS-034 Amendment 7)", kind="cmd", cwd=code,
             cmd=[c.py, ev, "segment", "--dump", truth, "--dump", dumps["gift"], "--dump", dumps["door"], "--out", sdir(PREFIX_E + "_segment")],
             env=cpu, requires=[PREFIX_E + "_validate"], on_fail="continue", est_hours=.1, blocked=None),
        dict(id=PREFIX_E + "_helpless", title="GOV-030 Phase 2 (AF-09): the helplessness detector against the stuck world's frozen "
             "controls, and its false alarms elsewhere (ASS-034 Amendment 7)", kind="cmd", cwd=code,
             cmd=[c.py, ev, "helpless", "--dump", truth, "--out", sdir(PREFIX_E + "_helpless")],
             env=cpu, requires=[PREFIX_E + "_segment"], on_fail="continue", est_hours=.1, blocked=None),
        dict(id=PREFIX_E + "_report", title="GOV-030 Phase 2: Gate G2, ASS-034 Amendment 7 scored as written", kind="cmd", cwd=code,
             cmd=[c.py, ev, "gate2", "--validate", os.path.join(vdir, "validate.json"),
                  "--segment", os.path.join(sdir(PREFIX_E + "_segment"), "segment.json"),
                  "--helpless", os.path.join(sdir(PREFIX_E + "_helpless"), "helpless.json"), "--out", sdir(PREFIX_E + "_report")],
             env=cpu, requires=[PREFIX_E + "_helpless"], on_fail="continue", est_hours=.02, blocked=None),
    ]


PREFIX_C = "p2_20261116c"
SNAPSHOT_C = "p2_20261116_code"
LIFEFIX_ORDER = "hazard,chaser"
SUITES_C = ["tests/affect/_appraisal_smoke.py", "tests/affect/_appraisal_validate_smoke.py"]


def _stages_c(c) -> List[Dict[str, Any]]:
    """ASS-034 Amendment 5: the consequence channel C re-measured after its death-boundary fix, in the two worlds that have deaths."""
    import json
    code = str(Path(c.root) / SNAPSHOT_C)
    sdir = lambda s: str(Path(c.stages) / s)  # noqa: E731
    py = shlex.quote(c.py)
    dump = os.path.join(sdir(PREFIX_C + "_lifefix"), "appraisal.jsonl")
    overlay = {"affect": {"appraisal": True, "dump": dump, "report_every": 1024},
               "life_value": {"enabled": True, "pain_weight": 0.0, "fear_weight": 0.0}}
    t = (f"T={shlex.quote(sdir(PREFIX_C + '_tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
         f"cd \"$T\"; mkdir -p \"$T/tmp\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES='' TMPDIR=\"$T/tmp\"")
    sh = "; ".join(f"echo === {x}; nice -n 19 {py} {x} 2>&1 | tail -40; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for x in SUITES_C)
    return [
        dict(id=PREFIX_C + "_tests", title="GOV-030 Phase 2 step 3b: the appraisal suites with the death-boundary fix, CPU, in a copy",
             kind="cmd", cwd=code, cmd=["bash", "-c", f"{t}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"],
             env={"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""}, requires=[PREFIX_B + "_validate"], on_fail="continue",
             est_hours=.05, blocked=None),
        dict(id=PREFIX_C + "_lifefix", title="GOV-030 Phase 2 step 3b (AF-07): the truth run repeated in hazard and chaser with the "
             "consequence channel fixed at deaths (ASS-034 Amendment 5); life value at weight 0; seed 2", kind="cmd", cwd=code,
             cmd=[c.py, os.path.join(code, "tools", "brain_portability.py"), "tour", "--order", LIFEFIX_ORDER, "--seed", "2",
                  "--out", sdir(PREFIX_C + "_lifefix")],
             env=dict({"PYTHONPATH": code, "EVAL_CODE": code, "EVAL_VENV": c.venv, "PORT_OVERLAY": json.dumps(overlay), "PORT_SEGS": "12"},
                      **PORT_ENV),
             requires=[PREFIX_C + "_tests"], on_fail="continue", est_hours=3.0, blocked=None),
        dict(id=PREFIX_C + "_validate", title="GOV-030 Phase 2 step 3b: the channels' AUROC against the truth after the fix; "
             "ASS-034 Amendment 5 scored as written", kind="cmd", cwd=code,
             cmd=[c.py, os.path.join(code, "tools", "appraisal_validate.py"), "--dump", dump, "--out", sdir(PREFIX_C + "_validate")],
             env={"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""}, requires=[PREFIX_C + "_lifefix"], on_fail="continue", est_hours=.05,
             blocked=None),
    ]


def _stages_b(c) -> List[Dict[str, Any]]:
    import json
    code = str(Path(c.root) / SNAPSHOT_B)
    sdir = lambda s: str(Path(c.stages) / s)  # noqa: E731
    py = shlex.quote(c.py)
    dump = os.path.join(sdir(PREFIX_B + "_truth"), "appraisal.jsonl")
    overlay = {"affect": {"appraisal": True, "dump": dump, "report_every": 1024},
               "life_value": {"enabled": True, "pain_weight": 0.0, "fear_weight": 0.0}}
    t = (f"T={shlex.quote(sdir(PREFIX_B + '_tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
         f"cd \"$T\"; mkdir -p \"$T/tmp\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES='' TMPDIR=\"$T/tmp\"")
    sh = "; ".join(f"echo === {x}; nice -n 19 {py} {x} 2>&1 | tail -40; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for x in SUITES_B)
    return [
        dict(id=PREFIX_B + "_tests", title="GOV-030 Phase 2 step 3: the appraisal, validation and minimal-world suites, CPU, in a copy",
             kind="cmd", cwd=code, cmd=["bash", "-c", f"{t}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"],
             env={"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""}, requires=[PREFIX + "_tour"], on_fail="continue", est_hours=.05,
             blocked=None),
        dict(id=PREFIX_B + "_truth", title="GOV-030 Phase 2 step 3 (AF-07): the real trainer in the truth worlds (hazard, chaser, door, "
             "gift, stuck, static) with the appraisal MEASURED and dumped every step; life value at weight 0; seed 2", kind="cmd", cwd=code,
             cmd=[c.py, os.path.join(code, "tools", "brain_portability.py"), "tour", "--order", TRUTH_ORDER, "--seed", "2",
                  "--out", sdir(PREFIX_B + "_truth")],
             # 12 segments a leg, not 6: the pre-flight read 1 death in 512 hazard steps, too few events to score (ASS-034 Amendment 4)
             env=dict({"PYTHONPATH": code, "EVAL_CODE": code, "EVAL_VENV": c.venv, "PORT_OVERLAY": json.dumps(overlay), "PORT_SEGS": "12"},
                      **PORT_ENV),
             requires=[PREFIX_B + "_tests"], on_fail="continue", est_hours=9.0, blocked=None),
        dict(id=PREFIX_B + "_validate", title="GOV-030 Phase 2 step 3: each channel's AUROC against the truth, with a shuffled control; "
             "ASS-034 Amendment 4 scored as written", kind="cmd", cwd=code,
             cmd=[c.py, os.path.join(code, "tools", "appraisal_validate.py"), "--dump", dump, "--out", sdir(PREFIX_B + "_validate")],
             env={"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""}, requires=[PREFIX_B + "_truth"], on_fail="continue", est_hours=.05,
             blocked=None),
    ]


def _stages_a(c) -> List[Dict[str, Any]]:
    root = Path(c.root)
    code = str(root / SNAPSHOT)
    sdir = lambda s: str(Path(c.stages) / s)  # noqa: E731
    py = shlex.quote(c.py)
    out: List[Dict[str, Any]] = []
    t = (f"T={shlex.quote(sdir(PREFIX + '_tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
         f"cd \"$T\"; mkdir -p \"$T/tmp\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES='' TMPDIR=\"$T/tmp\"")
    sh = "; ".join(f"echo === {x}; nice -n 19 {py} {x} 2>&1 | tail -40; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for x in SUITES)
    out.append(dict(id=PREFIX + "_tests", title="GOV-030 Phase 2 step 1: the minimal-world suites, CPU, in a copy", kind="cmd", cwd=code,
                    cmd=["bash", "-c", f"{t}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"],
                    env={"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""}, requires=[], on_fail="continue", est_hours=.05, blocked=None))
    out.append(dict(id=PREFIX + "_tour", title="GOV-030 Phase 2 step 1 (AF-05b): one brain up the ladder of simplest worlds through the "
                    "REAL trainer, with the forgetting matrix; seed 1", kind="cmd", cwd=code,
                    cmd=[c.py, os.path.join(code, "tools", "brain_portability.py"), "tour", "--order", ORDER, "--matrix", "--seed", "1",
                         "--out", sdir(PREFIX + "_tour")],
                    env=dict({"PYTHONPATH": code, "EVAL_CODE": code, "EVAL_VENV": c.venv}, **PORT_ENV), requires=[PREFIX + "_tests"],
                    on_fail="continue", est_hours=2.0, blocked=None))
    return out


PREFIX_P3B = "p3_20261116b"
SNAPSHOT_P3B = "p3_20261116b_code"


def _stages_p3b(c) -> List[Dict[str, Any]]:
    """GOV-030 Phase 3 step 3.2 (AF-11): consolidation run OFFLINE over the event records of p3_20261116_records, scored against
    the truth (ASS-034 Amendment 9). Measurement only; no new trainer run."""
    code = str(Path(c.root) / SNAPSHOT_P3B)
    sdir = lambda s: str(Path(c.stages) / s)  # noqa: E731
    py = shlex.quote(c.py)
    rdir = sdir(PREFIX_P3A + "_records")
    cpu = {"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""}
    t = (f"T={shlex.quote(sdir(PREFIX_P3B + '_tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
         f"cd \"$T\"; mkdir -p \"$T/tmp\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES='' TMPDIR=\"$T/tmp\"; rc=0; "
         f"nice -n 19 {py} tests/affect/_consolidation_smoke.py 2>&1 | tail -20; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1; cd /; rm -rf \"$T\"; exit $rc")
    return [
        dict(id=PREFIX_P3B + "_tests", title="GOV-030 Phase 3 step 2: the consolidation suite, CPU, in a copy", kind="cmd", cwd=code,
             cmd=["bash", "-c", t], env=cpu, requires=[PREFIX_P3A + "_score"], on_fail="continue", est_hours=.02, blocked=None),
        dict(id=PREFIX_P3B + "_consolidate", title="GOV-030 Phase 3 step 2 (AF-11): consolidation of the live event records (keep what "
             "is confirmed, fold randomness into kinds, demote what is contradicted, fade the unmet), scored against the truth; "
             "ASS-034 Amendment 9", kind="cmd", cwd=code,
             cmd=[c.py, os.path.join(code, "tools", "consolidate_records.py"), "--dump", os.path.join(rdir, "appraisal.jsonl"),
                  "--records", os.path.join(rdir, "events.jsonl"), "--out", sdir(PREFIX_P3B + "_consolidate")],
             env=cpu, requires=[PREFIX_P3B + "_tests"], on_fail="continue", est_hours=.2, blocked=None),
    ]


PREFIX_P3D = "p3_20261116d"
SNAPSHOT_P3D = "p3_20261116d_code"


def _stages_p3d(c) -> List[Dict[str, Any]]:
    """GOV-030 Phase 3 step 3.3 (AF-12): recall by situation, run OFFLINE over the event records of p3_20261116_records and scored
    against the truth (ASS-034 Amendment 10). Measurement only; no new trainer run."""
    code = str(Path(c.root) / SNAPSHOT_P3D)
    sdir = lambda s: str(Path(c.stages) / s)  # noqa: E731
    py = shlex.quote(c.py)
    rdir = sdir(PREFIX_P3A + "_records")
    cpu = {"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""}
    t = (f"T={shlex.quote(sdir(PREFIX_P3D + '_tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
         f"cd \"$T\"; mkdir -p \"$T/tmp\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES='' TMPDIR=\"$T/tmp\"; rc=0; "
         f"nice -n 19 {py} tests/affect/_recall_smoke.py 2>&1 | tail -20; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1; cd /; rm -rf \"$T\"; exit $rc")
    return [
        dict(id=PREFIX_P3D + "_tests", title="GOV-030 Phase 3 step 3: the recall suite, CPU, in a copy", kind="cmd", cwd=code,
             cmd=["bash", "-c", t], env=cpu, requires=[PREFIX_P3B + "_consolidate"], on_fail="continue", est_hours=.02, blocked=None),
        dict(id=PREFIX_P3D + "_recall", title="GOV-030 Phase 3 step 3 (AF-12): does recall by situation return a memory of the same "
             "kind of event, against chance and against the most recent memory; ASS-034 Amendment 10", kind="cmd", cwd=code,
             cmd=[c.py, os.path.join(code, "tools", "recall_records.py"), "--dump", os.path.join(rdir, "appraisal.jsonl"),
                  "--records", os.path.join(rdir, "events.jsonl"), "--out", sdir(PREFIX_P3D + "_recall")],
             env=cpu, requires=[PREFIX_P3D + "_tests"], on_fail="continue", est_hours=.2, blocked=None),
    ]


PREFIX_LF = "lf_20261117"
SNAPSHOT_LF = "lf_20261117_code_v6"   # revision 33c: the emotion wave at 16 iterations;   # revision 33: the pain-paid key (ASS-013 section 38); v4, revision 32: the wave builder's seeds lines (ASS-013 section 38)   # v1: older power_plan.py; v2: the sampler crash and fix 2 bypassed by PER (revision 29c)
SUITES_LF = ["tests/world_model/_lifelong_fixes_smoke.py", "tests/environments/_lifelong_fixes_report_smoke.py",
             "tests/_replay_sampling_smoke.py", "tests/world_model/_new_data_share_smoke.py",
             "tests/world_model/_cross_episode_smoke.py", "tests/infra/_config_keys_smoke.py", "tests/affect/_appraisal_smoke.py",
             "tests/campaign/_power_plan_smoke.py"]
LF_PAR = 3            # three CPU jobs at a time on the 16 GB host (ASS-029 Result 5)


def _stages_lf(c) -> List[Dict[str, Any]]:
    """GOV-031 (owner 2026-11-16: "build fixes 1-6 and queue them"; ASS-035): the lifelong fixes on the gym tour with revisits,
    and SkyBot's own predicted-life signal as reward in the small hazard world, each against its control and an A/A twin."""
    import json
    code = str(Path(c.root) / SNAPSHOT_LF)
    sdir = lambda s: str(Path(c.stages) / s)  # noqa: E731
    py = shlex.quote(c.py)
    cpu = {"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""}
    t = (f"T={shlex.quote(sdir(PREFIX_LF + '_tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
         f"cd \"$T\"; mkdir -p \"$T/tmp\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES='' TMPDIR=\"$T/tmp\"")
    sh = "; ".join(f"echo === {x}; nice -n 19 {py} {x} 2>&1 | tail -30; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for x in SUITES_LF)
    d = sdir(PREFIX_LF + "_dryrun2")       # revision 33: `_dryrun` read a key LifeValue.summary() never returns (ASS-013 s. 38)
    allov = {"world_model": {"recon_balance": True, "look_strata": True, "slow_teacher": {"enabled": True, "decay": 0.999, "weight": 1.0},
                             "context_infer": {"enabled": True, "dim": 16, "rate": 0.2},
                             "new_data_share": {"enabled": True, "fraction": 0.5, "window_rows": 256}, "cross_episode_windows": True}}
    emo = {"affect": {"appraisal": True, "dump": os.path.join(d, "emotion", "appraisal.jsonl"), "report_every": 1024},
           "life_value": {"enabled": True, "pain_weight": 0.5, "fear_weight": 0.1, "warmup": 1024}}
    bp = os.path.join(code, "tools", "brain_portability.py")
    base = "PORT_PORTABLE=1 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=2 OMP_NUM_THREADS=2 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy"
    check = ("import json,sys; sys.path.insert(0,sys.argv[3]); import lifelong_fixes_report as R; "
             "a=json.load(open(sys.argv[1])); e=json.load(open(sys.argv[2])); "
             "ok_all=R._effect('all',a) and R.lifelong_measures(a) is not None; "
             "paid=any(R.pain_was_paid(x.get('life_value')) for x in e['legs'] if 'game' in x); "
             "print('all-fixes effects', ok_all, '| pain paid', paid); sys.exit(0 if (ok_all and paid) else 1)")
    dcmd = (f"set -e; mkdir -p {shlex.quote(d)}; cd {shlex.quote(code)}; "
            f"env {base} PORT_SEG=128 PORT_SEGS=2 PORT_TRAIN_ITERS=16 PORT_OVERLAY={shlex.quote(json.dumps(allov))} nice -n 19 {py} {bp} tour "
            f"--order cartpole,frozenlake,cartpole --seed 1 --matrix --out {shlex.quote(os.path.join(d, 'lifelong'))} > {shlex.quote(os.path.join(d, 'lifelong.log'))} 2>&1; "
            f"env {base} PORT_GAMES_DIR=configs/games/minimal PORT_SEG=256 PORT_SEGS=4 PORT_OVERLAY={shlex.quote(json.dumps(emo))} nice -n 19 {py} {bp} "
            f"tour --order hazard --seed 1 --out {shlex.quote(os.path.join(d, 'emotion'))} > {shlex.quote(os.path.join(d, 'emotion.log'))} 2>&1; "
            f"{py} -c {shlex.quote(check)} {shlex.quote(os.path.join(d, 'lifelong', 'result.json'))} "
            f"{shlex.quote(os.path.join(d, 'emotion', 'result.json'))} {shlex.quote(os.path.join(code, 'tools'))} | tee {shlex.quote(os.path.join(d, 'check.txt'))}; "
            f"exit ${{PIPESTATUS[0]}}")
    wave = os.path.join(code, "tools", "portability_wave.py")
    rep = os.path.join(code, "tools", "lifelong_fixes_report.py")
    return [
        dict(id=PREFIX_LF + "_tests", title="GOV-031: the lifelong-fix, report, replay and config suites, CPU, in a copy", kind="cmd",
             cwd=code, cmd=["bash", "-c", f"{t}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"], env=cpu,
             requires=[PREFIX_P3D + "_recall"], on_fail="continue", est_hours=.05, blocked=None),
        dict(id=PREFIX_LF + "_dryrun", title="GOV-031: a short real run of all four fixes together and of pain/fear as reward; "
             "holds the waves unless every fix's own counter moved and pain was paid", kind="cmd", cwd=code,
             cmd=["bash", "-c", dcmd], env=cpu, requires=[PREFIX_LF + "_tests"], on_fail="continue", est_hours=.5,
             blocked="superseded by lf_20261117_dryrun2: its check read `pain_paid`, a key LifeValue.summary() never returns "
                     "(failed 2026-11-17 12:18 UTC with pain paid; ASS-013 section 38)"),
        dict(id=PREFIX_LF + "_tests2", title="GOV-031: the same suites on the corrected snapshot (the pain-paid key), CPU, in a copy",
             kind="cmd", cwd=code, cmd=["bash", "-c", f"{t.replace(PREFIX_LF + '_tests', PREFIX_LF + '_tests2')}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"],
             env=cpu, requires=[PREFIX_LF + "_tests"], on_fail="continue", est_hours=.05, blocked=None),
        dict(id=PREFIX_LF + "_dryrun2", title="GOV-031: the dry run again with the corrected check (pain paid read from pain_sum, "
             "what LifeValue.summary() returns); holds the waves unless every fix's own counter moved and pain was paid",
             kind="cmd", cwd=code, cmd=["bash", "-c", dcmd], env=cpu, requires=[PREFIX_LF + "_tests2"], on_fail="continue",
             est_hours=3.8, blocked=None),
        dict(id=PREFIX_LF + "_lifelong_wave", title="GOV-031 fixes 1-5: the gym tour then its first two games again, one arm per fix, "
             "all together, control and A/A twin, seeds 1-5 (ASS-035)", kind="cmd", cwd=code,
             cmd=[c.py, wave, "lifelong", "--out", os.path.join(sdir(PREFIX_LF + "_lifelong_wave"), "wave"), "--par", str(LF_PAR)],
             env=cpu, requires=[PREFIX_LF + "_dryrun2"], on_fail="continue", est_hours=4.0, blocked=None),
        dict(id=PREFIX_LF + "_emotion_wave", title="GOV-031 fix 6: SkyBot's own predicted-life signal as reward (pain, fear) against "
             "the same signal measured only, in the hazard world, seeds 1-10, with an A/A twin (ASS-035)", kind="cmd", cwd=code,
             cmd=[c.py, wave, "emotion", "--out", os.path.join(sdir(PREFIX_LF + "_emotion_wave"), "wave"), "--par", str(LF_PAR)],
             env=cpu, requires=[PREFIX_LF + "_lifelong_wave"], on_fail="continue", est_hours=15.0, blocked=None),
        dict(id=PREFIX_LF + "_report", title="GOV-031: both waves scored under the claim rule (ASS-035, as written)", kind="cmd", cwd=code,
             cmd=["bash", "-c", f"{py} {rep} lifelong --wave {shlex.quote(os.path.join(sdir(PREFIX_LF + '_lifelong_wave'), 'wave'))} "
                  f"--out {shlex.quote(sdir(PREFIX_LF + '_report'))}; {py} {rep} emotion --wave "
                  f"{shlex.quote(os.path.join(sdir(PREFIX_LF + '_emotion_wave'), 'wave'))} --out {shlex.quote(sdir(PREFIX_LF + '_report'))}"],
             env=cpu, requires=[PREFIX_LF + "_emotion_wave"], on_fail="continue", est_hours=.05, blocked=None),
    ]


PREFIX_FL = "fl_20261117"
SNAPSHOT_FL = "fl_20261117_code_v4"   # revision 33c: the fast wave at 16 iterations;   # revision 32: the wave builder's seeds lines (ASS-013 section 38)
SUITES_FL = ["tests/memory/_fast_learner_smoke.py", "tests/environments/_fast_learner_report_smoke.py",
             "tests/curiosity/_novelty_drive_smoke.py", "tests/affect/_appraisal_smoke.py", "tests/infra/_config_keys_smoke.py"]


def _stages_fl(c) -> List[Dict[str, Any]]:
    """GOV-032 / ADR-014 (owner 2026-11-17: "This fast learner should act directly"; ASS-036): the fast learner's suites, a dry run
    that holds the wave unless it earned trust and acted in the real trainer, the truth-world wave and its report."""
    import json
    code = str(Path(c.root) / SNAPSHOT_FL)
    sdir = lambda s: str(Path(c.stages) / s)  # noqa: E731
    py = shlex.quote(c.py)
    cpu = {"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""}
    t = (f"T={shlex.quote(sdir(PREFIX_FL + '_tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
         f"cd \"$T\"; mkdir -p \"$T/tmp\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES='' TMPDIR=\"$T/tmp\"")
    sh = "; ".join(f"echo === {x}; nice -n 19 {py} {x} 2>&1 | tail -30; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for x in SUITES_FL)
    d = sdir(PREFIX_FL + "_dryrun")
    ov = {"affect": {"appraisal": True, "dump": os.path.join(d, "appraisal.jsonl"), "report_every": 256},
          "life_value": {"enabled": True}, "fast_learner": {"enabled": True, "path": os.path.join(d, "fast_memory.npz")}}
    bp = os.path.join(code, "tools", "brain_portability.py")
    base = "PORT_PORTABLE=1 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=2 OMP_NUM_THREADS=2 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy"
    check = ("import json,sys; r=json.load(open(sys.argv[1])); legs=[x for x in r['legs'] if 'game' in x]; "
             "f=[x.get('fast_learner') or {} for x in legs]; acted=sum(x.get('acted',0) for x in f); dw=sum(x.get('death_writes',0) for x in f); "
             "print('fast learner acted', acted, 'death writes', dw, 'memories', f[-1].get('memories') if f else None); "
             "sys.exit(0 if (acted > 0 and dw > 0 and all(x.get('trained') for x in legs)) else 1)")
    dcmd = (f"set -e; mkdir -p {shlex.quote(d)}; cd {shlex.quote(code)}; "
            f"env {base} PORT_GAMES_DIR=configs/games/minimal PORT_SEG=128 PORT_SEGS=4 PORT_TRAIN_ITERS=16 PORT_OVERLAY={shlex.quote(json.dumps(ov))} "
            f"nice -n 19 {py} {bp} tour --order hazard,hazard --seed 1 --out {shlex.quote(os.path.join(d, 'run'))} > {shlex.quote(os.path.join(d, 'run.log'))} 2>&1; "
            f"{py} -c {shlex.quote(check)} {shlex.quote(os.path.join(d, 'run', 'result.json'))} | tee {shlex.quote(os.path.join(d, 'check.txt'))}; "
            f"exit ${{PIPESTATUS[0]}}")
    wave = os.path.join(code, "tools", "portability_wave.py")
    return [
        dict(id=PREFIX_FL + "_tests", title="GOV-032: the fast-learner, report, explore-channel, appraisal and config suites, CPU, in a copy",
             kind="cmd", cwd=code, cmd=["bash", "-c", f"{t}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"], env=cpu,
             requires=[PREFIX_LF + "_report"], on_fail="continue", est_hours=.05, blocked=None),
        dict(id=PREFIX_FL + "_dryrun", title="GOV-032: two short real hazard legs with the fast learner on; holds the wave unless it "
             "earned trust and acted, wrote deaths at once and every leg trained", kind="cmd", cwd=code,
             cmd=["bash", "-c", dcmd], env=cpu, requires=[PREFIX_FL + "_tests"], on_fail="continue", est_hours=.5, blocked=None),
        dict(id=PREFIX_FL + "_wave", title="GOV-032 FL-1: the fast learner acting directly against the same brain without it, in "
             "hazard, gift, static and hazard again, seeds 1-10, with an A/A twin (ASS-036)", kind="cmd", cwd=code,
             cmd=[c.py, wave, "fast", "--out", os.path.join(sdir(PREFIX_FL + "_wave"), "wave"), "--par", "3"],
             env=cpu, requires=[PREFIX_FL + "_dryrun"], on_fail="continue", est_hours=20.0, blocked=None),
        dict(id=PREFIX_FL + "_report", title="GOV-032: the fast learner's wave scored as written (ASS-036 P-FL-1 to P-FL-6)",
             kind="cmd", cwd=code, cmd=[c.py, os.path.join(code, "tools", "fast_learner_report.py"), "--wave",
                                        os.path.join(sdir(PREFIX_FL + "_wave"), "wave"), "--out", sdir(PREFIX_FL + "_report")],
             env=cpu, requires=[PREFIX_FL + "_wave"], on_fail="continue", est_hours=.05, blocked=None),
    ]


PREFIX_P3E = "p3_20261117"
SNAPSHOT_P3E = "p3_20261117_code_v2"   # v1: the carry check asked the first leg for a record (ASS-034 Amendment 11)
SUITES_P3E = ["tests/memory/_event_persistence_smoke.py", "tests/affect/_event_records_smoke.py", "tests/affect/_appraisal_smoke.py",
              "tests/infra/_config_keys_smoke.py"]


def _stages_p3e(c) -> List[Dict[str, Any]]:
    """GOV-030 Phase 3 step 3.4 (AF-13; owner 2026-11-17: "start building the next phase and queue it"; ASS-034 Amendment 11): the
    event store saved with the brain and carried across games and back, checked lossless in the real trainer."""
    import json
    code = str(Path(c.root) / SNAPSHOT_P3E)
    sdir = lambda s: str(Path(c.stages) / s)  # noqa: E731
    py = shlex.quote(c.py)
    cpu = {"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""}
    t = (f"T={shlex.quote(sdir(PREFIX_P3E + '_tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
         f"cd \"$T\"; mkdir -p \"$T/tmp\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES='' TMPDIR=\"$T/tmp\"")
    sh = "; ".join(f"echo === {x}; nice -n 19 {py} {x} 2>&1 | tail -30; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for x in SUITES_P3E)
    d = sdir(PREFIX_P3E + "_carry")
    store = os.path.join(d, "event_store.json")
    ov = {"affect": {"appraisal": True, "events": True, "events_store": store, "report_every": 256}, "life_value": {"enabled": True}}
    bp = os.path.join(code, "tools", "brain_portability.py")
    base = "PORT_PORTABLE=1 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=2 OMP_NUM_THREADS=2 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy"
    ccmd = (f"set -e; mkdir -p {shlex.quote(d)}; cd {shlex.quote(code)}; "
            f"env {base} PORT_GAMES_DIR=configs/games/minimal PORT_SEG=128 PORT_SEGS=4 PORT_TRAIN_ITERS=4 PORT_OVERLAY={shlex.quote(json.dumps(ov))} "
            f"nice -n 19 {py} {bp} tour --order hazard,door,hazard --seed 1 --out {shlex.quote(os.path.join(d, 'run'))} "
            f"> {shlex.quote(os.path.join(d, 'run.log'))} 2>&1; "
            f"{py} {shlex.quote(os.path.join(code, 'tools', 'event_carry_check.py'))} --result {shlex.quote(os.path.join(d, 'run', 'result.json'))} "
            f"--store {shlex.quote(store)} --out {shlex.quote(d)}")
    return [
        dict(id=PREFIX_P3E + "_tests", title="GOV-030 Phase 3 step 4: the event-persistence, event-record, appraisal and config suites, CPU, in a copy",
             kind="cmd", cwd=code, cmd=["bash", "-c", f"{t}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"], env=cpu,
             requires=[PREFIX_P3D + "_recall"], on_fail="continue", est_hours=.02, blocked=None),
        dict(id=PREFIX_P3E + "_carry", title="GOV-030 Phase 3 step 4 (AF-13): the real trainer in hazard, door and hazard again with the "
             "event store carried between legs; lossless carry and a clean refusal at another latent width (ASS-034 Amendment 11)",
             kind="cmd", cwd=code, cmd=["bash", "-c", ccmd], env=cpu, requires=[PREFIX_P3E + "_tests"], on_fail="continue",
             est_hours=.25, blocked=None),
    ]


PREFIX_FL3 = "fl3_20261117"
SNAPSHOT_FL3 = "fl3_20261117_code_v3"   # revision 33c: the consol wave at 16 iterations;   # v1: a suite path of the grouped layout the snapshot does not have
SUITES_FL3 = ["tests/memory/_fast_consolidation_smoke.py", "tests/environments/_fast_consolidation_report_smoke.py",
              "tests/memory/_fast_learner_smoke.py", "tests/_ppo_fixes_smoke.py", "tests/infra/_config_keys_smoke.py"]   # flat path in the snapshot


def _stages_fl3(c) -> List[Dict[str, Any]]:
    """GOV-032 FL-3a (owner 2026-11-17: "start building the next phase and queue it"; ASS-036 Amendment 1): consolidation, fast
    into slow. Suites, a dry run that holds the wave unless the imitation term ran and the third leg restored the whole policy with
    the fast learner off, the hot-stove wave and its report."""
    import json
    code = str(Path(c.root) / SNAPSHOT_FL3)
    sdir = lambda s: str(Path(c.stages) / s)  # noqa: E731
    py = shlex.quote(c.py)
    cpu = {"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""}
    t = (f"T={shlex.quote(sdir(PREFIX_FL3 + '_tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
         f"cd \"$T\"; mkdir -p \"$T/tmp\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES='' TMPDIR=\"$T/tmp\"")
    sh = "; ".join(f"echo === {x}; nice -n 19 {py} {x} 2>&1 | tail -30; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for x in SUITES_FL3)
    d = sdir(PREFIX_FL3 + "_dryrun")
    ov = {"affect": {"appraisal": True, "dump": os.path.join(d, "appraisal.jsonl"), "report_every": 256},
          "life_value": {"enabled": True},
          "fast_learner": {"enabled": True, "path": os.path.join(d, "fast_memory.npz"), "distill": 1.0}}
    legov = [None, None, {"fast_learner": {"enabled": False}}]
    bp = os.path.join(code, "tools", "brain_portability.py")
    base = "PORT_PORTABLE=1 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=2 OMP_NUM_THREADS=2 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy"
    check = ("import json,sys; r=json.load(open(sys.argv[1])); L=[x for x in r['legs'] if 'game' in x]; "
             "f=(L[1].get('fast_learner') or {}) if len(L) > 1 else {}; "
             "ok=len(L)==3 and all(x.get('trained') for x in L) and bool(L[2].get('fast_off')) and 'policy_full' in (L[2].get('resumed') or []) "
             "and f.get('distill_updates',0)>0 and f.get('distill_rows',0)>0; "
             "print('legs', len(L), 'trained', [x.get('trained') for x in L], 'third leg fast off', L[2].get('fast_off') if len(L)>2 else None, "
             "'resumed', L[2].get('resumed') if len(L)>2 else None, 'distill', {k: f.get(k) for k in ('distill_updates','distill_rows','distill_agree_sum')}); "
             "sys.exit(0 if ok else 1)")
    dcmd = (f"set -e; mkdir -p {shlex.quote(d)}; cd {shlex.quote(code)}; "
            f"env {base} PORT_GAMES_DIR=configs/games/minimal PORT_SEG=128 PORT_SEGS=4 PORT_TRAIN_ITERS=16 PORT_OVERLAY={shlex.quote(json.dumps(ov))} "
            f"PORT_LEG_OVERLAYS={shlex.quote(json.dumps(legov))} "
            f"nice -n 19 {py} {bp} tour --order hazard,hazard,hazard --seed 1 --out {shlex.quote(os.path.join(d, 'run'))} > {shlex.quote(os.path.join(d, 'run.log'))} 2>&1; "
            f"{py} -c {shlex.quote(check)} {shlex.quote(os.path.join(d, 'run', 'result.json'))} | tee {shlex.quote(os.path.join(d, 'check.txt'))}; "
            f"exit ${{PIPESTATUS[0]}}")
    wave = os.path.join(code, "tools", "portability_wave.py")
    return [
        dict(id=PREFIX_FL3 + "_tests", title="GOV-032 FL-3a: the consolidation, report, fast-learner, PPO and config suites, CPU, in a copy",
             kind="cmd", cwd=code, cmd=["bash", "-c", f"{t}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"], env=cpu,
             requires=[PREFIX_FL + "_report"], on_fail="continue", est_hours=.05, blocked=None),
        dict(id=PREFIX_FL3 + "_dryrun", title="GOV-032 FL-3a: three short real hazard legs; holds the wave unless the imitation term "
             "ran and the third leg restored the whole policy with the fast learner off", kind="cmd", cwd=code,
             cmd=["bash", "-c", dcmd], env=cpu, requires=[PREFIX_FL3 + "_tests"], on_fail="continue", est_hours=.5, blocked=None),
        dict(id=PREFIX_FL3 + "_wave", title="GOV-032 FL-3a, the hot stove: does the slow policy keep what the fast learner taught it "
             "once the fast learner is off; distill against fast and an A/A twin, seeds 1-10 (ASS-036 Amendment 1)", kind="cmd", cwd=code,
             cmd=[c.py, wave, "consol", "--out", os.path.join(sdir(PREFIX_FL3 + "_wave"), "wave"), "--par", "3"],
             env=cpu, requires=[PREFIX_FL3 + "_dryrun"], on_fail="continue", est_hours=15.0, blocked=None),
        dict(id=PREFIX_FL3 + "_report", title="GOV-032 FL-3a: the hot-stove wave scored as written (ASS-036 P-FL3-1 to P-FL3-3)",
             kind="cmd", cwd=code, cmd=[c.py, os.path.join(code, "tools", "fast_consolidation_report.py"), "--wave",
                                        os.path.join(sdir(PREFIX_FL3 + "_wave"), "wave"), "--out", sdir(PREFIX_FL3 + "_report")],
             env=cpu, requires=[PREFIX_FL3 + "_wave"], on_fail="continue", est_hours=.05, blocked=None),
    ]


PREFIX_FL3B = "fl3b_20261117"
SNAPSHOT_FL3B = "fl3b_20261117_code_v3"   # revision 33c: the dry run at its wave's shape;   # revision 33b: + the GOV-031 pain-paid fix (ASS-013 section 38)
SUITES_FL3B = ["tests/world_model/_event_rehearsal_smoke.py", "tests/environments/_rehearsal_report_smoke.py",
               "tests/environments/_lifelong_fixes_report_smoke.py", "tests/_replay_sampling_smoke.py",
               "tests/world_model/_new_data_share_smoke.py", "tests/affect/_event_records_smoke.py", "tests/infra/_config_keys_smoke.py"]


def _stages_fl3b(c) -> List[Dict[str, Any]]:
    """GOV-032 FL-3b (owner 2026-11-17: "start building the next phase and queue it"; ASS-036 Amendment 2): event rehearsal, the
    world-model half of consolidation. Suites, a dry run that holds the wave unless event records were written, anchored windows
    were DRAWN and the anchors came back in a later leg, the gym-tour wave and its report."""
    import json
    code = str(Path(c.root) / SNAPSHOT_FL3B)
    sdir = lambda s: str(Path(c.stages) / s)  # noqa: E731
    py = shlex.quote(c.py)
    cpu = {"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""}
    t = (f"T={shlex.quote(sdir(PREFIX_FL3B + '_tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
         f"cd \"$T\"; mkdir -p \"$T/tmp\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES='' TMPDIR=\"$T/tmp\"")
    sh = "; ".join(f"echo === {x}; nice -n 19 {py} {x} 2>&1 | tail -30; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for x in SUITES_FL3B)
    d = sdir(PREFIX_FL3B + "_dryrun")
    ov = {"affect": {"appraisal": True, "events": True, "dump": os.path.join(d, "appraisal.jsonl"), "report_every": 256},
          "world_model": {"event_rehearsal": {"enabled": True, "fraction": 0.25, "keep": 1024}}}
    bp = os.path.join(code, "tools", "brain_portability.py")
    base = "PORT_PORTABLE=1 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=2 OMP_NUM_THREADS=2 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy"
    check = ("import json,sys; r=json.load(open(sys.argv[1])); L=[x for x in r['legs'] if 'game' in x]; "
             "E=[x.get('event_rehearsal') or {} for x in L]; V=[x.get('events') or {} for x in L]; "
             "ok=len(L)==3 and all(x.get('trained') for x in L) and sum(v.get('added',0) for v in V)>0 "
             "and sum(e.get('drawn',0) for e in E)>0 and sum(e.get('restored',0) for e in E[1:])>0; "
             "print('legs', len(L), 'trained', [x.get('trained') for x in L], 'events added', [v.get('added') for v in V], "
             "'rehearsal', [{k: e.get(k) for k in ('noted','drawn','asked','restored','live')} for e in E]); "
             "sys.exit(0 if ok else 1)")
    dcmd = (f"set -e; mkdir -p {shlex.quote(d)}; cd {shlex.quote(code)}; "
            f"env {base} PORT_SEG=128 PORT_SEGS=2 PORT_TRAIN_ITERS=16 PORT_OVERLAY={shlex.quote(json.dumps(ov))} "
            f"nice -n 19 {py} {bp} tour --order cartpole,acrobot,cartpole --seed 1 --matrix --out {shlex.quote(os.path.join(d, 'run'))} "
            f"> {shlex.quote(os.path.join(d, 'run.log'))} 2>&1; "
            f"{py} -c {shlex.quote(check)} {shlex.quote(os.path.join(d, 'run', 'result.json'))} | tee {shlex.quote(os.path.join(d, 'check.txt'))}; "
            f"exit ${{PIPESTATUS[0]}}")
    wave = os.path.join(code, "tools", "portability_wave.py")
    return [
        dict(id=PREFIX_FL3B + "_tests", title="GOV-032 FL-3b: the event-rehearsal, report, replay, share, event-record and config suites, CPU, in a copy",
             kind="cmd", cwd=code, cmd=["bash", "-c", f"{t}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"], env=cpu,
             requires=[PREFIX_FL3 + "_report"], on_fail="continue", est_hours=.05, blocked=None),
        dict(id=PREFIX_FL3B + "_dryrun", title="GOV-032 FL-3b: a short real gym tour; holds the wave unless event records were written, "
             "anchored windows were drawn and the anchors came back in a later leg", kind="cmd", cwd=code,
             cmd=["bash", "-c", dcmd], env=cpu, requires=[PREFIX_FL3B + "_tests"], on_fail="continue", est_hours=.3, blocked=None),
        dict(id=PREFIX_FL3B + "_wave", title="GOV-032 FL-3b: event rehearsal on the GOV-031 gym tour and its revisits, against the "
             "control and an A/A twin, seeds 1-10 (ASS-036 Amendment 2)", kind="cmd", cwd=code,
             cmd=[c.py, wave, "rehearse", "--out", os.path.join(sdir(PREFIX_FL3B + "_wave"), "wave"), "--par", "3"],
             env=cpu, requires=[PREFIX_FL3B + "_dryrun"], on_fail="continue", est_hours=FL3B_WAVE_H, blocked=None),
        dict(id=PREFIX_FL3B + "_report", title="GOV-032 FL-3b: the rehearsal wave scored as written (ASS-036 P-FL3b-1 to P-FL3b-3)",
             kind="cmd", cwd=code, cmd=[c.py, os.path.join(code, "tools", "rehearsal_report.py"), "--wave",
                                        os.path.join(sdir(PREFIX_FL3B + "_wave"), "wave"), "--out", sdir(PREFIX_FL3B + "_report")],
             env=cpu, requires=[PREFIX_FL3B + "_wave"], on_fail="continue", est_hours=.05, blocked=None),
    ]


FL3B_WAVE_H = 6.0


PREFIX_AF16 = "af16_20261118"
SNAPSHOT_AF16 = "af16_20261118_code"
SUITES_AF16 = ["tests/affect/_anticipation_smoke.py", "tests/affect/_appraisal_smoke.py", "tests/affect/_appraisal_events_smoke.py",
               "tests/affect/_appraisal_validate_smoke.py", "tests/affect/_event_records_smoke.py", "tests/affect/_recall_smoke.py",
               "tests/infra/_config_keys_smoke.py"]


def _stages_af16(c) -> List[Dict[str, Any]]:
    """GOV-030 AF-16 (owner 2026-11-18: "start building the next phase and queue it"; ASS-034 Amendment 12): channel R, anticipation
    from recalled event records. Suites, a dry run at the wave's training rate that holds the wave unless the dump carries R and R
    is not 0 on some steps, the measurement wave (hazard and chaser, seeds 1-3) and its report."""
    import json
    code = str(Path(c.root) / SNAPSHOT_AF16)
    sdir = lambda s: str(Path(c.stages) / s)  # noqa: E731
    py = shlex.quote(c.py)
    cpu = {"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""}
    t = (f"T={shlex.quote(sdir(PREFIX_AF16 + '_tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
         f"cd \"$T\"; mkdir -p \"$T/tmp\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES='' TMPDIR=\"$T/tmp\"")
    sh = "; ".join(f"echo === {x}; nice -n 19 {py} {x} 2>&1 | tail -30; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for x in SUITES_AF16)
    d = sdir(PREFIX_AF16 + "_dryrun")
    ov = {"affect": {"appraisal": True, "events": True, "anticipation": {"enabled": True}, "dump": os.path.join(d, "appraisal.jsonl"),
                     "report_every": 256}, "life_value": {"enabled": True}}
    bp = os.path.join(code, "tools", "brain_portability.py")
    base = "PORT_PORTABLE=1 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=2 OMP_NUM_THREADS=2 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy"
    check = ("import json,sys; r=json.load(open(sys.argv[1])); L=[x for x in r['legs'] if 'game' in x]; "
             "rows=[json.loads(l) for l in open(sys.argv[2])]; R=[x['R'] for x in rows if 'R' in x]; nz=sum(1 for x in R if x); "
             "ok=bool(L) and all(x.get('trained') for x in L) and len(R)>0 and nz>0; "
             "print('legs trained', [x.get('trained') for x in L], 'rows', len(rows), 'with R', len(R), 'R not 0', nz, "
             "'deaths', sum(x.get('ev')=='died' for x in rows)); sys.exit(0 if ok else 1)")
    dcmd = (f"set -e; mkdir -p {shlex.quote(d)}; cd {shlex.quote(code)}; "
            f"env {base} PORT_GAMES_DIR=configs/games/minimal PORT_SEG=256 PORT_SEGS=4 PORT_TRAIN_ITERS=16 PORT_OVERLAY={shlex.quote(json.dumps(ov))} "
            f"nice -n 19 {py} {bp} tour --order hazard --seed 1 --out {shlex.quote(os.path.join(d, 'run'))} > {shlex.quote(os.path.join(d, 'run.log'))} 2>&1; "
            f"{py} -c {shlex.quote(check)} {shlex.quote(os.path.join(d, 'run', 'result.json'))} {shlex.quote(os.path.join(d, 'appraisal.jsonl'))} "
            f"| tee {shlex.quote(os.path.join(d, 'check.txt'))}; exit ${{PIPESTATUS[0]}}")
    wave = os.path.join(code, "tools", "portability_wave.py")
    return [
        dict(id=PREFIX_AF16 + "_tests", title="GOV-030 AF-16: the anticipation, appraisal, event-record, recall and config suites, CPU, in a copy",
             kind="cmd", cwd=code, cmd=["bash", "-c", f"{t}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"], env=cpu,
             requires=[PREFIX_FL3B + "_report"], on_fail="continue", est_hours=.05, blocked=None),
        dict(id=PREFIX_AF16 + "_dryrun", title="GOV-030 AF-16: a short real hazard leg at the wave's training rate; holds the wave unless "
             "the dump carries channel R and R is not 0 on some steps", kind="cmd", cwd=code,
             cmd=["bash", "-c", dcmd], env=cpu, requires=[PREFIX_AF16 + "_tests"], on_fail="continue", est_hours=AF16_DRY_H, blocked=None),
        dict(id=PREFIX_AF16 + "_wave", title="GOV-030 AF-16: channel R measured in hazard and chaser, seeds 1-3, one 24 x 256 leg each "
             "(ASS-034 Amendment 12)", kind="cmd", cwd=code,
             cmd=[c.py, wave, "anticip", "--out", os.path.join(sdir(PREFIX_AF16 + "_wave"), "wave"), "--par", "3"],
             env=cpu, requires=[PREFIX_AF16 + "_dryrun"], on_fail="continue", est_hours=AF16_WAVE_H, blocked=None),
        dict(id=PREFIX_AF16 + "_report", title="GOV-030 AF-16: does R fall before deaths beyond its null (ASS-034 P-AF16-1 to 3, as written)",
             kind="cmd", cwd=code, cmd=[c.py, os.path.join(code, "tools", "anticipation_report.py"), "--wave",
                                        os.path.join(sdir(PREFIX_AF16 + "_wave"), "wave"), "--out", sdir(PREFIX_AF16 + "_report")],
             env=cpu, requires=[PREFIX_AF16 + "_wave"], on_fail="continue", est_hours=.05, blocked=None),
    ]


AF16_DRY_H = 0.5
AF16_WAVE_H = 4.0


PREFIX_AF17 = "af17_20261118"
SNAPSHOT_AF17 = "af17_20261118_code"
SUITES_AF17 = ["tests/world_model/_carry_across_death_smoke.py", "tests/environments/_carry_report_smoke.py",
               "tests/world_model/_cross_episode_smoke.py", "tests/affect/_anticipation_smoke.py", "tests/affect/_appraisal_smoke.py",
               "tests/environments/_lifelong_fixes_report_smoke.py", "tests/infra/_config_keys_smoke.py"]


def _stages_af17(c) -> List[Dict[str, Any]]:
    """GOV-030 AF-17 (owner 2026-11-18: "start building the next phase and queue it"; ASS-034 Amendment 13): working memory across
    death. Suites, a dry run at the wave's training rate that holds the wave unless a death was lived through in acting, a training
    window crossed a death and the dump carries actions, the A/B wave (control, its A/A twin, carry; hazard; seeds 1-5) and its
    report (B-1 dependence as a claim, deaths and world-model error scored for harm: Gate G5)."""
    import json
    code = str(Path(c.root) / SNAPSHOT_AF17)
    sdir = lambda s: str(Path(c.stages) / s)  # noqa: E731
    py = shlex.quote(c.py)
    cpu = {"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""}
    t = (f"T={shlex.quote(sdir(PREFIX_AF17 + '_tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
         f"cd \"$T\"; mkdir -p \"$T/tmp\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES='' TMPDIR=\"$T/tmp\"")
    sh = "; ".join(f"echo === {x}; nice -n 19 {py} {x} 2>&1 | tail -30; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for x in SUITES_AF17)
    d = sdir(PREFIX_AF17 + "_dryrun")
    ov = {"affect": {"appraisal": True, "log_actions": True, "dump": os.path.join(d, "appraisal.jsonl"), "report_every": 256},
          "world_model": {"carry_across_death": True}}
    bp = os.path.join(code, "tools", "brain_portability.py")
    base = "PORT_PORTABLE=1 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=2 OMP_NUM_THREADS=2 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy"
    check = ("import json,sys; r=json.load(open(sys.argv[1])); L=[x for x in r['legs'] if 'game' in x]; "
             "c=[x.get('carry') or {} for x in L]; kept=sum((x.get('act') or {}).get('deaths_kept',0) for x in c); "
             "cross=sum((x.get('train') or {}).get('crossing',0) for x in c); reob=sum((x.get('act') or {}).get('reobserved',0) for x in c); "
             "rows=[json.loads(l) for l in open(sys.argv[2])]; acts=sum(1 for x in rows if 'a' in x); "
             "ok=bool(L) and all(x.get('trained') for x in L) and kept>0 and reob>0 and cross>0 and acts>0; "
             "print('legs trained', [x.get('trained') for x in L], 'deaths lived through', kept, 're-observed at the respawn', reob, 'windows across a death', cross, "
             "'rows with an action', acts, 'of', len(rows)); sys.exit(0 if ok else 1)")
    dcmd = (f"set -e; mkdir -p {shlex.quote(d)}; cd {shlex.quote(code)}; "
            f"env {base} PORT_GAMES_DIR=configs/games/minimal PORT_SEG=256 PORT_SEGS=4 PORT_TRAIN_ITERS=16 PORT_OVERLAY={shlex.quote(json.dumps(ov))} "
            f"nice -n 19 {py} {bp} tour --order hazard --seed 1 --out {shlex.quote(os.path.join(d, 'run'))} > {shlex.quote(os.path.join(d, 'run.log'))} 2>&1; "
            f"{py} -c {shlex.quote(check)} {shlex.quote(os.path.join(d, 'run', 'result.json'))} {shlex.quote(os.path.join(d, 'appraisal.jsonl'))} "
            f"| tee {shlex.quote(os.path.join(d, 'check.txt'))}; exit ${{PIPESTATUS[0]}}")
    wave = os.path.join(code, "tools", "portability_wave.py")
    return [
        dict(id=PREFIX_AF17 + "_tests", title="GOV-030 AF-17: the carry, carry-report, cross-episode, appraisal and config suites, CPU, in a copy",
             kind="cmd", cwd=code, cmd=["bash", "-c", f"{t}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"], env=cpu,
             requires=[PREFIX_AF16 + "_report"], on_fail="continue", est_hours=.05, blocked=None),
        dict(id=PREFIX_AF17 + "_dryrun", title="GOV-030 AF-17: a short real hazard leg with the state carried across deaths; holds the "
             "wave unless a death was lived through and re-observed at the respawn, a training window crossed a death and the dump carries actions", kind="cmd",
             cwd=code, cmd=["bash", "-c", dcmd], env=cpu, requires=[PREFIX_AF17 + "_tests"], on_fail="continue", est_hours=AF17_DRY_H,
             blocked=None),
        dict(id=PREFIX_AF17 + "_wave", title="GOV-030 AF-17: working memory across death against today's reset, with an A/A twin, "
             "hazard, seeds 1-5 (ASS-034 Amendment 13)", kind="cmd", cwd=code,
             cmd=[c.py, wave, "carry", "--out", os.path.join(sdir(PREFIX_AF17 + "_wave"), "wave"), "--par", "3"],
             env=cpu, requires=[PREFIX_AF17 + "_dryrun"], on_fail="continue", est_hours=AF17_WAVE_H, blocked=None),
        dict(id=PREFIX_AF17 + "_report", title="GOV-030 AF-17: does a new life depend on how the last ended, without harm (ASS-034 "
             "P-AF17-1 to 4, as written)", kind="cmd", cwd=code,
             cmd=[c.py, os.path.join(code, "tools", "carry_report.py"), "--wave", os.path.join(sdir(PREFIX_AF17 + "_wave"), "wave"),
                  "--out", sdir(PREFIX_AF17 + "_report")],
             env=cpu, requires=[PREFIX_AF17 + "_wave"], on_fail="continue", est_hours=.05, blocked=None),
    ]


AF17_DRY_H = 0.3
AF17_WAVE_H = 7.0


PREFIX_AF20 = "af20_20261118"
SNAPSHOT_AF20 = "af20_20261118_code"
SUITES_AF20 = ["tests/world_model/_failure_dreams_smoke.py", "tests/environments/_rumination_report_smoke.py",
               "tests/world_model/_event_rehearsal_smoke.py", "tests/environments/_carry_report_smoke.py",
               "tests/world_model/_carry_across_death_smoke.py", "tests/infra/_config_keys_smoke.py"]
AF20_DRY_H = 0.4  # 6 segments: dreams begin at the third
AF20_WAVE_H = 7.5


def _stages_af20(c) -> List[Dict[str, Any]]:
    """GOV-030 AF-20 (owner 2026-11-18: "start building the next phase and queue it"; ASS-034 Amendment 14): dreams from
    important failures. Suites, a dry run at the wave's training rate that holds the wave unless dreams trained, failure starts
    were drawn and the dream distillation opened, the A/B wave (control, its A/A twin, rumin; hazard; seeds 1-5) and its
    report (P-AF20-1 to 4: Gate G6)."""
    import json
    code = str(Path(c.root) / SNAPSHOT_AF20)
    sdir = lambda s: str(Path(c.stages) / s)  # noqa: E731
    py = shlex.quote(c.py)
    cpu = {"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""}
    t = (f"T={shlex.quote(sdir(PREFIX_AF20 + '_tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
         f"cd \"$T\"; mkdir -p \"$T/tmp\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES='' TMPDIR=\"$T/tmp\"")
    sh = "; ".join(f"echo === {x}; nice -n 19 {py} {x} 2>&1 | tail -30; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for x in SUITES_AF20)
    d = sdir(PREFIX_AF20 + "_dryrun")
    ov = {"affect": {"appraisal": True, "events": True, "dump": os.path.join(d, "appraisal.jsonl"), "report_every": 256},
          "dream_training": {"trust_mode": "quantile",
                             "failure_dreams": {"enabled": True, "fraction": 0.5, "lead": 8, "candidates": 4, "context": 16}}}
    bp = os.path.join(code, "tools", "brain_portability.py")
    base = "PORT_PORTABLE=1 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=2 OMP_NUM_THREADS=2 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy"
    check = ("import json,sys; r=json.load(open(sys.argv[1])); L=[x for x in r['legs'] if 'game' in x]; "
             "D=[x.get('dreams') or {} for x in L]; b=sum(int(x.get('batches',0) or 0) for x in D); "
             "f=[x.get('failure') or {} for x in D]; drawn=sum(int(x.get('drawn',0) or 0) for x in f); "
             "asked=sum(int(x.get('asked',0) or 0) for x in f); g=[x.get('gate') for x in D if x.get('gate') is not None]; "
             "ok=bool(L) and all(x.get('trained') for x in L) and b>0 and drawn>0 and any(v>0 for v in g); "
             "print('legs trained', [x.get('trained') for x in L], 'dream batches', b, 'failure starts asked', asked, 'drawn', drawn, "
             "'no pool', sum(int(x.get('no_pool',0) or 0) for x in f), 'distill gate', g); sys.exit(0 if ok else 1)")
    dcmd = (f"set -e; mkdir -p {shlex.quote(d)}; cd {shlex.quote(code)}; "
            f"env {base} PORT_GAMES_DIR=configs/games/minimal PORT_SEG=256 PORT_SEGS=6 PORT_TRAIN_ITERS=16 PORT_OVERLAY={shlex.quote(json.dumps(ov))} "
            f"nice -n 19 {py} {bp} tour --order hazard --seed 1 --out {shlex.quote(os.path.join(d, 'run'))} > {shlex.quote(os.path.join(d, 'run.log'))} 2>&1 || true; "
            f"{py} -c {shlex.quote(check)} {shlex.quote(os.path.join(d, 'run', 'result.json'))} "
            f"| tee {shlex.quote(os.path.join(d, 'check.txt'))}; exit ${{PIPESTATUS[0]}}")
    wave = os.path.join(code, "tools", "portability_wave.py")
    return [
        dict(id=PREFIX_AF20 + "_tests", title="GOV-030 AF-20: the failure-dream, rumination-report, event-rehearsal, carry and config suites, CPU, in a copy",
             kind="cmd", cwd=code, cmd=["bash", "-c", f"{t}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"], env=cpu,
             requires=[PREFIX_AF17 + "_report"], on_fail="continue", est_hours=.05, blocked=None),
        dict(id=PREFIX_AF20 + "_dryrun", title="GOV-030 AF-20: a short real hazard leg with failure dreams; holds the wave unless dreams "
             "trained, failure starts were drawn and the dream distillation opened", kind="cmd",
             cwd=code, cmd=["bash", "-c", dcmd], env=cpu, requires=[PREFIX_AF20 + "_tests"], on_fail="continue", est_hours=AF20_DRY_H,
             blocked=None),
        dict(id=PREFIX_AF20 + "_wave", title="GOV-030 AF-20: dreams from recorded failures against ordinary dream starts, with an A/A twin, "
             "hazard, seeds 1-5 (ASS-034 Amendment 14)", kind="cmd", cwd=code,
             cmd=[c.py, wave, "rumin", "--out", os.path.join(sdir(PREFIX_AF20 + "_wave"), "wave"), "--par", "3"],
             env=cpu, requires=[PREFIX_AF20 + "_dryrun"], on_fail="continue", est_hours=AF20_WAVE_H, blocked=None),
        dict(id=PREFIX_AF20 + "_report", title="GOV-030 AF-20: does the death rate fall faster with rumination (ASS-034 P-AF20-1 to 4, "
             "as written)", kind="cmd", cwd=code,
             cmd=[c.py, os.path.join(code, "tools", "rumination_report.py"), "--wave", os.path.join(sdir(PREFIX_AF20 + "_wave"), "wave"),
                  "--out", sdir(PREFIX_AF20 + "_report")],
             env=cpu, requires=[PREFIX_AF20 + "_wave"], on_fail="continue", est_hours=.05, blocked=None),
    ]


PREFIX_LF2 = "lf_20261119"
SNAPSHOT_LF2 = "lf_20261119_code"
SUITES_LF2 = ["tests/environments/_lifelong_fixes_report_smoke.py", "tests/curiosity/_life_value_smoke.py",
              "tests/infra/_config_keys_smoke.py"]
LF2_DRY_H = 0.6
LF2_WAVE_H = 16.0


def _stages_lf2(c) -> List[Dict[str, Any]]:
    """GOV-031 fix 6 run again (owner 2026-11-19: "yes, build the fix and queue the re-run"; ASS-035 Result 1, Amendment 2): the
    first emotion wave scored every pain seed invalid because the end-of-leg read of LifeValue.summary() saw a window a report
    had just emptied. LifeValue now keeps leg totals no report resets, and the check reads them. A dry run long enough for a
    report to fire mid-leg (9 x 256 decisions; the report fires every 2,048) holds the wave unless pain was paid over the leg AND
    a report came before the read; then the same wave and its report, after FL-1's report."""
    import json
    code = str(Path(c.root) / SNAPSHOT_LF2)
    sdir = lambda s: str(Path(c.stages) / s)  # noqa: E731
    py = shlex.quote(c.py)
    cpu = {"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""}
    t = (f"T={shlex.quote(sdir(PREFIX_LF2 + '_tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
         f"cd \"$T\"; mkdir -p \"$T/tmp\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES='' TMPDIR=\"$T/tmp\"")
    sh = "; ".join(f"echo === {x}; nice -n 19 {py} {x} 2>&1 | tail -30; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for x in SUITES_LF2)
    d = sdir(PREFIX_LF2 + "_dryrun")
    emo = {"affect": {"appraisal": True, "dump": os.path.join(d, "emotion", "appraisal.jsonl"), "report_every": 1024},
           "life_value": {"enabled": True, "pain_weight": 0.5, "fear_weight": 0.1, "warmup": 1024}}
    bp = os.path.join(code, "tools", "brain_portability.py")
    base = "PORT_PORTABLE=1 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=2 OMP_NUM_THREADS=2 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy"
    check = ("import json,sys; sys.path.insert(0,sys.argv[2]); import lifelong_fixes_report as R; "
             "e=json.load(open(sys.argv[1])); L=[x.get('life_value') or {} for x in e['legs'] if 'game' in x]; "
             "paid=any(R.pain_was_paid(x) for x in L); rep=max([float(x.get('summaries_before',0) or 0) for x in L] or [0]); "
             "tr=all(x.get('trained') for x in e['legs'] if 'game' in x); "
             "print('legs trained', tr, '| pain paid over the leg', paid, '| pain_total', [x.get('pain_total') for x in L], "
             "'| reports before the read', rep, '| window pain_sum', [x.get('pain_sum') for x in L]); "
             "sys.exit(0 if (paid and rep >= 1 and tr) else 1)")
    dcmd = (f"set -e; mkdir -p {shlex.quote(d)}; cd {shlex.quote(code)}; "
            f"env {base} PORT_GAMES_DIR=configs/games/minimal PORT_SEG=256 PORT_SEGS=9 PORT_TRAIN_ITERS=16 PORT_OVERLAY={shlex.quote(json.dumps(emo))} "
            f"nice -n 19 {py} {bp} tour --order hazard --seed 1 --out {shlex.quote(os.path.join(d, 'emotion'))} > {shlex.quote(os.path.join(d, 'emotion.log'))} 2>&1 || true; "
            f"{py} -c {shlex.quote(check)} {shlex.quote(os.path.join(d, 'emotion', 'result.json'))} {shlex.quote(os.path.join(code, 'tools'))} "
            f"| tee {shlex.quote(os.path.join(d, 'check.txt'))}; exit ${{PIPESTATUS[0]}}")
    wave = os.path.join(code, "tools", "portability_wave.py")
    rep = os.path.join(code, "tools", "lifelong_fixes_report.py")
    return [
        dict(id=PREFIX_LF2 + "_tests", title="GOV-031 fix 6 re-run: the report (contract F: pain paid over the whole leg), life-value and "
             "config suites, CPU, in a copy", kind="cmd", cwd=code, cmd=["bash", "-c", f"{t}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"],
             env=cpu, requires=[PREFIX_FL + "_report"], on_fail="continue", est_hours=.05, blocked=None),
        dict(id=PREFIX_LF2 + "_dryrun", title="GOV-031 fix 6 re-run: one hazard leg with pain and fear paid, long enough for a report to "
             "fire mid-leg; holds the wave unless pain was paid over the leg and a report came before the read", kind="cmd", cwd=code,
             cmd=["bash", "-c", dcmd], env=cpu, requires=[PREFIX_LF2 + "_tests"], on_fail="continue", est_hours=LF2_DRY_H, blocked=None),
        dict(id=PREFIX_LF2 + "_emotion_wave", title="GOV-031 fix 6 re-run: SkyBot's own predicted-life signal as reward (pain, fear) "
             "against the same signal measured only, hazard, FRESH seeds 11-20, with an A/A twin (ASS-035 Amendment 2)", kind="cmd", cwd=code,
             cmd=[c.py, wave, "emotion", "--out", os.path.join(sdir(PREFIX_LF2 + "_emotion_wave"), "wave"), "--par", str(LF_PAR),
                  "--seeds", "11-20"],   # fresh seeds: 1-10 would replay the first run bit for bit (ASS-035 Amendment 2)
             env=cpu, requires=[PREFIX_LF2 + "_dryrun"], on_fail="continue", est_hours=LF2_WAVE_H, blocked=None),
        dict(id=PREFIX_LF2 + "_report", title="GOV-031 fix 6 re-run: pain and fear as reward scored under the claim rule (ASS-035, as "
             "written)", kind="cmd", cwd=code,
             cmd=["bash", "-c", f"{py} {rep} emotion --wave {shlex.quote(os.path.join(sdir(PREFIX_LF2 + '_emotion_wave'), 'wave'))} "
                  f"--out {shlex.quote(sdir(PREFIX_LF2 + '_report'))}"],
             env=cpu, requires=[PREFIX_LF2 + "_emotion_wave"], on_fail="continue", est_hours=.05, blocked=None),
    ]


PREFIX_FT = "ft_20261120"
SNAPSHOT_FT = "ft_20261120_code_v2"   # v1: its wave passed --seeds, which the parent wave builder lacks (ASS-013 section 38)
SUITES_FT = ["tests/memory/_fast_fixes_smoke.py", "tests/environments/_fast_fix_report_smoke.py",
             "tests/environments/_fast_learner_report_smoke.py", "tests/infra/_config_keys_smoke.py"]
# run, not gating: FL-1's suite has a wall-clock budget (H, 50 ms on the Mac) that fails on the loaded host for the parent's code
# too (110 ms on 2026-11-20 beside a wave); its other contracts are read from the log
INFO_FT = ["tests/memory/_fast_learner_smoke.py"]
FT_DRY_H = 1.0
FT_WAVE_H = 46.0


def _stages_ft(c) -> List[Dict[str, Any]]:
    """GOV-032 FT-1/FT-2 (owner 2026-11-20: "build the trust and key fixes and queue them"; ASS-036 Result 1, Amendment 5): FL-1
    found the fast learner trusted in a world with nothing to learn and blind to its old memories on a later leg. Fix 1 (trust
    against the situation's own average, beyond its noise), fix 2 (frame keys re-keyed with the current encoder), both, and the
    falsifier of FL-1's one pass (its override with random actions), against FL-1's rule and the slow brain, FL-1's tour exactly,
    fresh seeds 11-20. A dry run at the leg's exact shape (8 x 256 decisions; two legs, so a load and its re-key happen) holds the
    wave unless both fixes act: re-keys in both legs, a drift reading, a trust margin, and the death split."""
    import json
    code = str(Path(c.root) / SNAPSHOT_FT)
    sdir = lambda s: str(Path(c.stages) / s)  # noqa: E731
    py = shlex.quote(c.py)
    cpu = {"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""}
    t = (f"T={shlex.quote(sdir(PREFIX_FT + '_tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
         f"cd \"$T\"; mkdir -p \"$T/tmp\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES='' TMPDIR=\"$T/tmp\"")
    sh = "; ".join(f"echo === {x}; nice -n 19 {py} {x} 2>&1 | tail -30; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for x in SUITES_FT)
    sh += "; " + "; ".join(f"echo '=== (information only)' {x}; nice -n 19 {py} {x} 2>&1 | tail -12" for x in INFO_FT)
    d = sdir(PREFIX_FT + "_dryrun")
    ov = {"affect": {"appraisal": True, "dump": os.path.join(d, "both", "appraisal.jsonl"), "report_every": 1024},
          "life_value": {"enabled": True},
          "fast_learner": {"enabled": True, "path": os.path.join(d, "both", "fast_memory.npz"), "trust": "situation", "key": "frame"}}
    bp = os.path.join(code, "tools", "brain_portability.py")
    base = "PORT_PORTABLE=1 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=2 OMP_NUM_THREADS=2 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy"
    check = ("import json,sys; e=json.load(open(sys.argv[1])); L=[x for x in e['legs'] if 'game' in x]; "
             "F=[x.get('fast_learner') or {} for x in L]; tr=len(L)==2 and all(x.get('trained') for x in L); "
             "rk=[f.get('rekeys',0) for f in F]; cos=[f.get('rekey_cos') for f in F]; tm=[f.get('trust_margin') for f in F]; "
             "sp=all(('deaths_acted' in f and 'deaths_slow' in f) for f in F); "
             "ok=tr and all(r>=1 for r in rk) and all(c is not None and -1.0<=c<1.0 for c in cos) and all(m is not None for m in tm) and sp; "
             "print('legs trained', tr, '| re-keys per leg', rk, '| old/new key cosine', cos, '| trust margin', tm, "
             "'| acted', [f.get('acted') for f in F], 'of', [f.get('decisions') for f in F], '| death split', sp, '| ok', ok); "
             "sys.exit(0 if ok else 1)")
    dcmd = (f"set -e; mkdir -p {shlex.quote(d)}; cd {shlex.quote(code)}; "
            f"env {base} PORT_GAMES_DIR=configs/games/minimal PORT_SEG=256 PORT_SEGS=8 PORT_TRAIN_ITERS=16 PORT_OVERLAY={shlex.quote(json.dumps(ov))} "
            f"nice -n 19 {py} {bp} tour --order hazard,static --seed 1 --out {shlex.quote(os.path.join(d, 'both', 'run'))} > {shlex.quote(os.path.join(d, 'both.log'))} 2>&1 || true; "
            f"{py} -c {shlex.quote(check)} {shlex.quote(os.path.join(d, 'both', 'run', 'result.json'))} "
            f"| tee {shlex.quote(os.path.join(d, 'check.txt'))}; exit ${{PIPESTATUS[0]}}")
    wave = os.path.join(code, "tools", "portability_wave.py")
    rep = os.path.join(code, "tools", "fast_fix_report.py")
    return [
        dict(id=PREFIX_FT + "_tests", title="GOV-032 FT-1/FT-2: the fast learner's fixes (trust against the situation, frame keys re-keyed, "
             "the random-action falsifier), its report, FL-1's suites and the config keys, CPU, in a copy", kind="cmd", cwd=code,
             cmd=["bash", "-c", f"{t}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"],
             env=cpu, requires=[PREFIX_LF2 + "_report"], on_fail="continue", est_hours=.05, blocked=None),
        dict(id=PREFIX_FT + "_dryrun", title="GOV-032 FT-1/FT-2: hazard then static with both fixes at the wave's leg shape; holds the wave "
             "unless both legs re-key, a key drift and a trust margin are read, and deaths are split by who chose", kind="cmd", cwd=code,
             cmd=["bash", "-c", dcmd], env=cpu, requires=[PREFIX_FT + "_tests"], on_fail="continue", est_hours=FT_DRY_H, blocked=None),
        dict(id=PREFIX_FT + "_wave", title="GOV-032 FT-1/FT-2: FL-1's rule, the trust fix, the key fix, both, and the random-action "
             "falsifier against the slow brain and its A/A twin; hazard, gift, static, hazard; fresh seeds 11-20 (ASS-036 Amendment 5)",
             kind="cmd", cwd=code,
             cmd=[c.py, wave, "fastfix", "--out", os.path.join(sdir(PREFIX_FT + "_wave"), "wave"), "--par", str(LF_PAR)],   # fastfix defaults to seeds 11-20
             env=cpu, requires=[PREFIX_FT + "_dryrun"], on_fail="continue", est_hours=FT_WAVE_H, blocked=None),
        dict(id=PREFIX_FT + "_report", title="GOV-032 FT-1/FT-2: the fixes scored as written (ASS-036 Amendment 5, P-FL-1r to P-FT-6)",
             kind="cmd", cwd=code,
             cmd=["bash", "-c", f"{py} {rep} --wave {shlex.quote(os.path.join(sdir(PREFIX_FT + '_wave'), 'wave'))} "
                  f"--out {shlex.quote(sdir(PREFIX_FT + '_report'))}"],
             env=cpu, requires=[PREFIX_FT + "_wave"], on_fail="continue", est_hours=.05, blocked=None),
    ]
