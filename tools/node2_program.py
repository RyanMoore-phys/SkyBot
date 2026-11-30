#!/usr/bin/env python3
"""The CPU node's week of tests beside the continuous run (GOV-027 section 4; owner, 2026-11-09: "Build all four node2 blocks
and queue them"). Writes the plan tools/node_queue.py runs on node2, and pools wave results for the reports.

    python tools/node2_program.py plan --home ~/skybot_cpu --rev n2_20261109 [--out QUEUE_DIR/plan.json]
    python tools/node2_program.py pool --main DIR --node DIR --out DIR     # symlinks: seeds 1-5 from main + seeds 6-15 here

Layout on the node (HOME = ~/skybot_cpu): venv/ (the CPU venv), code/<rev>_{tools,newshare,xep}/ (immutable trees: the tools
tree is `main`'s snapshot cont_20261109_code plus this program's new files; the newshare and xep trees are `main`'s
mem_20261107b_code and mem_20261108_code, the trees that ran seeds 1-5, plus only the `--seeds` hunk of
tools/portability_wave.py), frames/raw_{source,target}/ (one live arm's saved replay, copied once), snapshots/day_NN/ (pushed
daily by the continuous run), results/, queue/.

Order (node_queue offers the watch before every job, so a day's snapshot is scored within one job of arriving):
  frames_source, frames_target  fixed Doom frame sets for block C (tools/frame_set.py; training maps / held-out maps)
  watch                         blocks C and D for days 1 to 7 (tools/snapshot_watch.py)
  B_lp_sweep                    block B (tools/lp_gate_sweep.py), about 5 h
  A_*                           block A: MEM-1 (newshare) and MEM-1b (xep) harness jobs at seeds 6 to 15, one job per item,
                                interleaved by seed so a partial week still gives whole seeds (40 items, about 2.4 h each here)
  A_report                      both waves' reports on seeds 6 to 15 alone (the replication) and pooled with `main`'s 1 to 5
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

SEEDS = range(6, 16)
NEWSHARE_HELD = ("cliffwalking", "frozenlake")
XEP_HELD = ("frozenlake", "cliffwalking")


def plan(home, rev):
    py = os.path.join(home, "venv", "bin", "python")
    tools, ns, xe = (os.path.join(home, "code", f"{rev}_{k}") for k in ("tools", "newshare", "xep"))
    res, fr = os.path.join(home, "results"), os.path.join(home, "frames")
    cpu = {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}     # node2: 2 cores (i5-2415M)
    items = []

    def add(i, title, cmd, cwd, kind="job", requires=(), est=0.1, env=None):
        items.append({"id": i, "title": title, "kind": kind, "cmd": cmd, "cwd": cwd, "requires": list(requires), "est_hours": est,
                      "env": dict(cpu, PYTHONPATH=cwd, **(env or {}))})

    # the held-out copy is the replay saved at the end of a 30-minute held-out phase: its newest ~9,000 rows of a stream are
    # held-out maps and its oldest may be the training maps it resumed from, so its windows come from the newest 6,000 rows only
    for k, newest in (("source", 0), ("target", 6000)):
        # a watch: it waits (rc 3) while the replay copy is not there, so a copy that arrives later is still used
        add(f"frames_{k}", f"block C: the fixed Doom frame set ({'training' if k == 'source' else 'held-out'} maps)",
            [py, os.path.join(tools, "tools/frame_set.py"), os.path.join(fr, f"raw_{k}"), "--out", os.path.join(fr, f"doom_{k}.npz"),
             "--per-stream", "16", "--T", "32", "--newest", str(newest), "--wait"], tools, kind="watch", est=0.05)
    add("watch", "blocks C and D: every daily snapshot of the continuous run, days 1 to 7",
        [py, os.path.join(tools, "tools/snapshot_watch.py"), "--snapshots", os.path.join(home, "snapshots"),
         "--out", os.path.join(res, "snapshots"), "--frames", f"source={os.path.join(fr, 'doom_source.npz')}",
         "--frames", f"target={os.path.join(fr, 'doom_target.npz')}", "--until-day", "7", "--games", "cartpole,frozenlake",
         "--seeds", "1", "--segs", "2", "--py", py], tools, kind="watch", est=31.0,
        env={"PORT_THREADS": "2"})
    add("B_lp_sweep", "block B: candidate learning-progress gate tests against nulls and learning curves (offline)",
        [py, os.path.join(tools, "tools/lp_gate_sweep.py"), "--out", os.path.join(res, "B_lp_sweep"), "--n", "20000", "--par", "2"],
        tools, est=5.0)
    a_ids = []
    for s in SEEDS:
        for wave, tree, helds in (("newshare", ns, NEWSHARE_HELD), ("xep", xe, XEP_HELD)):
            for held in helds:
                i = f"A_{wave}_{held}_s{s}"
                a_ids.append(i)
                add(i, f"block A: {wave} ({'MEM-1' if wave == 'newshare' else 'MEM-1b'}) on {held}, seed {s}",
                    [py, os.path.join(tree, "tools/portability_wave.py"), wave, "--out", os.path.join(res, f"A_{wave}_wave"),
                     "--par", "1", "--seeds", str(s), "--only", f"{held}_std"], tree, est=2.4)
    rep = []
    for wave, tree, tool in (("newshare", ns, "newshare_report.py"), ("xep", xe, "xep_report.py")):
        node = os.path.join(res, f"A_{wave}_wave")
        pooled = os.path.join(res, f"A_{wave}_pooled")
        rep += [f"{py} {os.path.join(tools, 'tools/node2_program.py')} pool --main {os.path.join(res, 'main_waves', wave)} "
                f"--node {node} --out {pooled}",
                f"{py} {os.path.join(tree, 'tools', tool)} {node} --out {os.path.join(res, f'A_{wave}_report_s6_15')}",
                f"{py} {os.path.join(tree, 'tools', tool)} {pooled} --out {os.path.join(res, f'A_{wave}_report_pooled')}"]
    add("A_report", "block A: reports on seeds 6-15 (replication) and pooled with main's seeds 1-5",
        ["bash", "-c", "rc=0; " + "; ".join(f"{c} || rc=1" for c in rep) + "; exit $rc"], tools, requires=a_ids, est=0.05)
    return {"program": "GOV-027 section 4 (node2)", "rev": rev, "home": home, "items": items}


def pool(main_dir, node_dir, out):
    """A directory of symlinks <held>_std/<job> -> each wave's job directory: `main`'s seeds and this node's, for one report.
    A seed present in both is refused (the two must not overlap)."""
    os.makedirs(out, exist_ok=True)
    seen = {}
    for src in (main_dir, node_dir):
        for res in glob.glob(os.path.join(src, "*", "*", "result.json")):
            job = os.path.dirname(res)
            rel = os.path.relpath(job, src)
            if rel in seen:
                raise SystemExit(f"pool: {rel} is in both {seen[rel]} and {src}")
            seen[rel] = src
            dst = os.path.join(out, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.islink(dst):
                os.unlink(dst)
            os.symlink(os.path.abspath(job), dst)
    print(f"pool: {len(seen)} jobs -> {out}")
    return len(seen)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--home", required=True)
    p.add_argument("--rev", required=True)
    p.add_argument("--out")
    q = sub.add_parser("pool")
    q.add_argument("--main", required=True)
    q.add_argument("--node", required=True)
    q.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "pool":
        pool(a.main, a.node, a.out)
        return 0
    d = plan(os.path.expanduser(a.home), a.rev)
    txt = json.dumps(d, indent=1)
    if a.out:
        with open(a.out + ".tmp", "w") as f:
            f.write(txt)
        os.replace(a.out + ".tmp", a.out)
        print(f"{a.out}: {len(d['items'])} items, about {sum(i['est_hours'] for i in d['items']):.0f} h")
    else:
        print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
