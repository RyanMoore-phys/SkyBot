#!/usr/bin/env python3
"""Lint a campaign revision's SHIP folder against its PARENT snapshot before it is staged (owner, 2026-11-09: "Is there any
skills we can add to the repo to reduce the output of bad changes?"; ASS-013 section 32, skill `change-preflight`).

Every check here is a defect that reached `main` or nearly did on 2026-11-08 (ASS-013 sections 26 to 31):

  empty        a hook refused a write and an EMPTY staging script was shipped and run          (revision 20)
  junk         __pycache__ / ._* / .DS_Store files in the ship folder                          (ASS-013 section 25)
  syntax       a shipped .py file does not parse
  dupkey       a shipped YAML has a duplicate key (a hunk that ran 136 lines too far)          (revision 18)
  foreign      an ADDED line matches a marker of another program's unstaged work               (revision 17: crash)
  budget       a file adds more lines than declared for it                                     (revision 18)
  wmkwargs     the loop passes a keyword to WorldModel( that the shipped rssm.py does not take (revision 17: crash)

    python3 tools/stage_lint.py --parent PARENT_DIR --ship SHIP_DIR [--foreign REGEX ...] [--budget PATH=N ...]

PARENT_DIR is a copy of the parent snapshot's files (at least those the ship folder replaces, plus rssm.py if the loop ships).
Prints every changed file with its removed / added line counts (read them), and exits 1 on any error. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import ast
import difflib
import os
import re
import sys

JUNK = re.compile(r"(^|/)(__pycache__|\._[^/]*|\.DS_Store)(/|$)")
DEFAULT_FOREIGN = [r"object_dynamics", r"GOV-026", r"OC-1\b"]


def walk(root):
    for d, dirs, files in os.walk(root):
        for f in files + [x for x in dirs if JUNK.search(x)]:
            yield os.path.relpath(os.path.join(d, f), root)


def dup_keys(text):
    """Duplicate keys in any YAML mapping, by indentation (no PyYAML needed): a key repeated at the same indent inside the
    same parent block. Comments and list items are skipped."""
    errors, stack = [], [(-1, set())]
    for n, line in enumerate(text.splitlines(), 1):
        s = line.split("#", 1)[0].rstrip()
        if not s.strip() or s.lstrip().startswith("- "):
            continue
        m = re.match(r"^(\s*)([A-Za-z0-9_.\-\"']+)\s*:(\s|$)", s)
        if not m:
            continue
        ind, key = len(m.group(1)), m.group(2).strip("'\"")
        while stack and stack[-1][0] >= ind:
            stack.pop()
        if not stack:
            stack = [(-1, set())]
        keys = stack[-1][1]
        if key in keys:
            errors.append(f"line {n}: duplicate key '{key}'")
        keys.add(key)
        stack.append((ind, set()))
    return errors


def wm_signature(rssm_text):
    for node in ast.walk(ast.parse(rssm_text)):
        if isinstance(node, ast.ClassDef) and node.name == "WorldModel":
            for f in node.body:
                if isinstance(f, ast.FunctionDef) and f.name == "__init__":
                    a = f.args
                    return {x.arg for x in a.args + a.kwonlyargs}, a.kwarg is not None
    return None, False


def wm_calls(loop_text):
    out = []
    for node in ast.walk(ast.parse(loop_text)):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "WorldModel":
            out += [k.arg for k in node.keywords if k.arg]
    return out


def lint(parent, ship, foreign=(), budgets=None, allow=()):
    errors, report = [], []
    budgets = budgets or {}
    pat = [re.compile(p) for p in foreign]
    files = sorted(walk(ship))
    if not files:
        errors.append("ship folder is empty")
    for rel in files:
        path = os.path.join(ship, rel)
        if JUNK.search(rel):
            errors.append(f"junk: {rel}")
            continue
        if os.path.getsize(path) == 0:
            errors.append(f"empty: {rel}")
            continue
        try:
            new = open(path, encoding="utf-8").read()
        except UnicodeDecodeError:
            report.append(f"{rel}: binary, not diffed")
            continue
        old_path = os.path.join(parent, rel)
        old = open(old_path, encoding="utf-8").read() if os.path.exists(old_path) else ""
        diff = list(difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0))
        removed = [ln[1:] for ln in diff if ln.startswith("-") and not ln.startswith("---")]
        added = [ln[1:] for ln in diff if ln.startswith("+") and not ln.startswith("+++")]
        report.append(f"{rel}: {'NEW ' if not old else ''}-{len(removed)} +{len(added)}")
        if rel.endswith(".py"):
            try:
                ast.parse(new)
            except SyntaxError as e:
                errors.append(f"syntax: {rel}: {e}")
        if rel.endswith((".yaml", ".yml")):
            errors += [f"dupkey: {rel}: {e}" for e in dup_keys(new)]
        for ln in (added if rel not in allow else []):      # --allow: a file that names the markers on purpose (the lint itself)
            for p in pat:
                if p.search(ln):
                    errors.append(f"foreign: {rel}: added line matches /{p.pattern}/: {ln.strip()[:100]}")
        if rel in budgets and len(added) > budgets[rel]:
            errors.append(f"budget: {rel}: {len(added)} lines added, budget {budgets[rel]}")
    loop_rel = "developmental_ai/core/developmental_loop.py"
    rssm_rel = "developmental_ai/world_model/rssm.py"
    if loop_rel in files:
        rssm_path = next((p for p in (os.path.join(ship, rssm_rel), os.path.join(parent, rssm_rel)) if os.path.exists(p)), None)
        if rssm_path is None:
            errors.append("wmkwargs: the loop ships but no rssm.py was found in the ship folder or the parent copy")
        else:
            names, var_kw = wm_signature(open(rssm_path, encoding="utf-8").read())
            if names is None:
                errors.append("wmkwargs: no WorldModel.__init__ in rssm.py")
            elif not var_kw:
                bad = sorted(set(wm_calls(open(os.path.join(ship, loop_rel), encoding="utf-8").read())) - names)
                if bad:
                    errors.append(f"wmkwargs: the loop passes {bad} to WorldModel(, which rssm.py does not accept")
    return errors, report


def read_ids(path):
    """Stage ids from a JSON list, a JSON object with a "stages" list or dict, or plain text (one id per line, # comments)."""
    txt = open(path, encoding="utf-8").read()
    try:
        j = json.loads(txt)
    except ValueError:
        return [ln.split("#")[0].strip() for ln in txt.splitlines() if ln.split("#")[0].strip()]
    if isinstance(j, dict):
        j = j.get("stages", j)
    return [x["id"] if isinstance(x, dict) else x for x in j] if isinstance(j, list) else list(j)


def dropped_stages(active, new, superseded=()):
    """GOV-029 PR-2 (ASS-033 A-12): ids of the ACTIVE driver missing from the new one and not named superseded. Revision 14
    dropped every obj_20261107_* stage this way (the driver was copied from the wrong parent)."""
    keep = set(new) | set(superseded)
    return [i for i in active if i not in keep]


def main_stages(argv):
    ap = argparse.ArgumentParser(prog="stage_lint.py stages", description="refuse a driver that drops a stage of the active one")
    ap.add_argument("--active", required=True, help="the active driver's stage ids (JSON or one per line)")
    ap.add_argument("--new", required=True, help="the new driver's stage ids")
    ap.add_argument("--superseded", action="append", default=[], help="an id the new driver deliberately drops (name each one)")
    a = ap.parse_args(argv)
    gone = dropped_stages(read_ids(a.active), read_ids(a.new), a.superseded)
    for g in gone:
        print("ERROR dropped: " + g)
    print("STAGE IDS " + ("FAIL" if gone else "PASS") + f" ({len(gone)} dropped)")
    return 1 if gone else 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["stages"]:
        return main_stages(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--parent", required=True)
    ap.add_argument("--ship", required=True)
    ap.add_argument("--foreign", action="append", default=None,
                    help=f"regex of another program's unstaged work (repeatable; default {DEFAULT_FOREIGN})")
    ap.add_argument("--budget", action="append", default=[], help="PATH=N: at most N added lines in that file")
    ap.add_argument("--allow", action="append", default=[], help="PATH exempt from the foreign check only (name each one)")
    a = ap.parse_args(argv)
    budgets = {}
    for b in a.budget:
        k, _, v = b.rpartition("=")
        budgets[k] = int(v)
    errors, report = lint(a.parent, a.ship, DEFAULT_FOREIGN if a.foreign is None else a.foreign, budgets, set(a.allow))
    for r in report:
        print("  " + r)
    for e in errors:
        print("ERROR " + e)
    print("STAGE LINT " + ("FAIL" if errors else "PASS") + f" ({len(report)} files, {len(errors)} errors)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
