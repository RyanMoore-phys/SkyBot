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

Added 2026-11-30 (ASS-039 R-3, owner: "Go ahead with R-1 to R-6"), lessons that recurred after being written down:

  quota        an added int(... * fraction) quota: it rounds to 0 at the live shape of one window per stream
               (MEM-1 live, the terminal pool, the reward stratum: three times)          suppress: `# lint: quota-ok`
  pruned       a shipped tool reads a .log/results file and never handles the pruned .gz copy (four checks)
                                                                                         suppress: `# lint: plain-log-ok`
  keys         a shipped check (tools|scripts/*check*|*dryrun*) reads a key no producer in the tree writes
               (revision 33b: `pain_paid`, 11 stages held ~14 h)                          suppress: `# lint: key-ok`
  nochange     a NEW tools/*report*.py with no unchanged-measure guard (tools/measure_guard.py; ASS-029 Result 5)
  aa           (subcommand) an A/A twin sharing a seed with its control (revision 35: five waves, A/A SD 0)
               python3 tools/stage_lint.py aa --arms ARMS.json      ARMS.json = {"arm": [seeds], "arm_aa": [seeds]}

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
QUOTA_WORD = re.compile(r"frac|share|ratio|prob|pct|percent|portion")
# `(?<!math)(?<!np)(?<!torch)`: a logarithm (`math.log(`) is not a log file (false positive on tools/reftest/mix_check.py,
# 2026-11-30, ASS-040 pre-flight).
LOG_READ = re.compile(r"""((?<!math)(?<!np)(?<!torch)\.log\b|stage\.log|progress\.txt|results/|/results\b)""")
# `(?!\s*=[^=])`: `out["k"] = ...` WRITES a key, it does not read one (false positive on tools/reftest/mix_check.py, which
# writes its own report keys; 2026-11-30, the second R-3 defect that day). `x["k"] == v` is still a read.
KEY_READ = re.compile(r"""\.get\(\s*["']([A-Za-z_][A-Za-z0-9_]*)["']|\[\s*["']([A-Za-z_][A-Za-z0-9_]*)["']\s*\](?!\s*=[^=])""")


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


def quota_lines(added):
    """Added lines that build an integer count from a fraction: int(x * share), math.floor(n * frac), ...
    A quota of one window per stream is int(1 * 0.5) = 0 live (GOV-025 section 19)."""
    out = []
    for ln in added:
        if "lint: quota-ok" in ln:
            continue
        code = ln.split("#", 1)[0]
        for m in re.finditer(r"\b(?:int|math\.floor|floor)\(", code):
            depth, j = 1, m.end()
            while j < len(code) and depth:
                depth += {"(": 1, ")": -1}.get(code[j], 0)
                j += 1
            inner = code[m.end():j - 1]
            if "*" in inner and QUOTA_WORD.search(inner):
                out.append(ln.strip()[:100])
    return out


def producer_text(roots, skip):
    """All non-test source under developmental_ai/, tools/, scripts/ of the given roots (ship first), excluding `skip`."""
    seen, chunks = set(), []
    for root in roots:
        for rel in walk(root):
            if rel in seen or rel in skip or not rel.endswith((".py", ".sh", ".yaml")):
                continue
            if not rel.startswith(("developmental_ai/", "tools/", "scripts/")) or "/tests/" in rel or JUNK.search(rel):
                continue
            seen.add(rel)
            try:
                chunks.append(open(os.path.join(root, rel), encoding="utf-8").read())
            except (UnicodeDecodeError, OSError):
                pass
    return "\n".join(chunks)


def aa_seed_overlap(arm_seeds):
    """{arm: [seeds]} -> errors for every A/A twin (`X_aa`, `X-aa`, `aa_X`) that shares a seed with its control X.
    A CPU tour is deterministic, so such a twin is an exact copy and the A/A floor is 0 (ASS-013 section 38, revision 35)."""
    errs = []
    for arm, seeds in arm_seeds.items():
        m = re.match(r"^(?:aa[_-](.+)|(.+?)[_-]aa)$", arm)
        if not m:
            continue
        ctl = m.group(1) or m.group(2)
        if ctl not in arm_seeds:
            errs.append(f"aa: twin {arm} has no control arm {ctl!r} in the file")
            continue
        both = sorted(set(map(int, seeds)) & set(map(int, arm_seeds[ctl])))
        if both:
            errs.append(f"aa: twin {arm} shares seeds {both} with its control {ctl} (an exact copy: A/A SD 0)")
    return errs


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
        in_tests = rel.startswith("tests/") or "/tests/" in rel
        if rel.endswith(".py") and not in_tests:
            errors += [f"quota: {rel}: integer quota from a fraction (0 at one window per stream): {q}" for q in quota_lines(added)]
        tool = rel.endswith(".py") and rel.startswith(("tools/", "scripts/")) and not in_tests
        if tool and any(LOG_READ.search(ln.split("#", 1)[0]) for ln in added) \
                and not re.search(r"gzip|\.gz\b|\.pruned|lint: plain-log-ok", new):
            errors.append(f"pruned: {rel}: reads a log/results file but never handles the pruned .gz copy")
        base = os.path.basename(rel)
        if tool and ("check" in base or "dryrun" in base):
            keys = {a or b for ln in added if "lint: key-ok" not in ln for a, b in KEY_READ.findall(ln.split("#", 1)[0])}
            if keys:
                if not os.path.isdir(os.path.join(parent, "developmental_ai")):
                    report.append(f"{rel}: keys not checked (the parent copy has no developmental_ai/; pass a full parent)")
                else:
                    prod = producer_text([ship, parent], {rel})
                    for k in sorted(keys):
                        if not re.search(r"\b" + re.escape(k) + r"\b", prod):
                            errors.append(f"keys: {rel}: reads '{k}', which no producer in the tree writes")
        if tool and rel.startswith("tools/") and "report" in base and not old \
                and not re.search(r"measure_guard|unchanged_legs|assert_moved", new):
            errors.append(f"nochange: {rel}: a new report with no unchanged-measure guard (tools/measure_guard.py)")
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


def main_aa(argv):
    ap = argparse.ArgumentParser(prog="stage_lint.py aa", description="refuse an A/A twin that shares a seed with its control")
    ap.add_argument("--arms", required=True, help='JSON {"arm": [seeds], "arm_aa": [seeds]}')
    a = ap.parse_args(argv)
    errs = aa_seed_overlap(json.load(open(a.arms, encoding="utf-8")))
    for e in errs:
        print("ERROR " + e)
    print("AA SEEDS " + ("FAIL" if errs else "PASS") + f" ({len(errs)} errors)")
    return 1 if errs else 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["stages"]:
        return main_stages(argv[1:])
    if argv[:1] == ["aa"]:
        return main_aa(argv[1:])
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
