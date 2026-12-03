"""The launchers' "is the agent alive?" test matches the entry point, under either name (GOV-016 section 11k).

Born 2026-10-28. The 2026-10-25 rename gave `tools/eval_run.sh` the pattern `"([r]un_minecraft|scripts/[r]un)[.]py ..."` for `grep -q`. That is a BASIC
regular expression: the parentheses and `|` are literal, so it matched nothing and every launch of a renamed tree ended "agent never came up" after 120 s
while the agent ran fine (`pc_boot_check` and `pc_boot_check2`, a healthy WP-20 arm reported as dead). No test ran the line. This runs the real line,
extracted from the real file, in bash with a fake `ps`.

Contracts:
    A. THE REAL LINE MATCHES BOTH NAMES: `alive()` from tools/eval_run.sh succeeds for a process listing that shows `scripts/run.py --config
       runlogs/run_config.yaml` and for one that shows `run_minecraft.py --config runlogs/run_config.yaml`.
    B. IT DOES NOT MATCH WHAT IS NOT THE AGENT: an empty listing, an unrelated process, and the entry point without `--config runlogs/run_config.yaml`.
    C. THE SAME HOLDS FOR EVERY OTHER SCRIPT LINE THAT USES THIS PATTERN (tools/policy_learning_arms.sh).
    D. NO BASIC-REGEX ALTERNATION ANYWHERE: no `grep` in tools/*.sh or scripts/**/*.sh has a quoted pattern with `(` ... `|` unless it is `-E`, `-P` or `egrep`.
    E. FALSIFIER: the scan of D flags the old line, and the old line fails contract A (the suite can fail).

Run: PYTHONPATH=. python tests/campaign/_launcher_alive_smoke.py
"""
import glob
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NAME = "launcher-alive"
N = [0]

OLD = '''alive() { ps -eo args | grep -q "([r]un_minecraft|scripts/[r]un)[.]py --config runlogs/run_config.yaml"; }'''
NEW_AGENT = "python scripts/run.py --config runlogs/run_config.yaml --seed 1"
OLD_AGENT = "python run_minecraft.py --config runlogs/run_config.yaml"


def check(cond, msg):
    N[0] += 1
    if not cond:
        print(f"  {N[0]}. FAIL  {msg}")
        raise SystemExit(f"[{NAME}] FAIL: {msg}")
    print(f"  {N[0]}. ok    {msg}")


def alive_ok(line, listing):
    """Run the line in bash with a fake `ps` and return True when `alive` succeeds."""
    script = 'ps() { printf "%s\\n" "$PSOUT"; }\n' + line + "\nalive\n"
    r = subprocess.run(["bash", "-c", script], env={**os.environ, "PSOUT": listing}, capture_output=True, text=True)
    return r.returncode == 0


def real_line(path, key="alive()"):
    for ln in open(os.path.join(ROOT, path)):
        if ln.strip().startswith(key):
            return ln.strip()
    return None


def bre_alternations(text):
    """Lines that call grep without -E/-P (or egrep) with a double-quoted pattern holding '(' and '|' (a basic regex: both are literal)."""
    bad = []
    for i, ln in enumerate(text.splitlines(), 1):
        for m in re.finditer(r'\bgrep\b((?:\s+-[A-Za-z]+)*)\s+"([^"]*)"', ln):
            flags, pat = m.group(1), m.group(2)
            if re.search(r"\(.*\|", pat) and not re.search(r"-[A-Za-z]*[EP]", flags):
                bad.append((i, ln.strip()[:120]))
    return bad


def main():
    line = real_line("tools/eval_run.sh")
    check(line is not None and "grep" in line, "the alive() line was found in tools/eval_run.sh")
    check(alive_ok(line, "root 1 0 bash\nryan 99 1 " + NEW_AGENT) and alive_ok(line, "ryan 98 1 " + OLD_AGENT),
          "A. the real line matches scripts/run.py and run_minecraft.py")
    check(not alive_ok(line, "") and not alive_ok(line, "ryan 7 1 python train.py --config other.yaml")
          and not alive_ok(line, "ryan 8 1 python scripts/run.py --help"),
          "B. it does not match an empty listing, an unrelated process or the entry point without the run config")
    for path in ("tools/policy_learning_arms.sh",):
        txt = open(os.path.join(ROOT, path)).read()
        m = re.search(r'ps -eo args \| (grep[^|]*"[^"]*run_config\.yaml")', txt)
        check(m is not None, "C. %s still has the agent test" % path)
        probe = 'alive() { ps -eo args | %s; }' % m.group(1)
        check(alive_ok(probe, NEW_AGENT) and alive_ok(probe, OLD_AGENT) and not alive_ok(probe, ""),
              "C. the agent test in %s matches both names and nothing else" % path)
    flagged = []
    for f in sorted(glob.glob(os.path.join(ROOT, "tools", "*.sh")) + glob.glob(os.path.join(ROOT, "scripts", "**", "*.sh"), recursive=True)):
        flagged += [(os.path.relpath(f, ROOT), i, t) for i, t in bre_alternations(open(f).read())]
    check(not flagged, "D. no grep in tools/*.sh or scripts/**/*.sh uses '(' and '|' in a basic regex (%s)" % (flagged[:2] or "none"))
    check(bre_alternations(OLD) != [] and not alive_ok(OLD, NEW_AGENT) and not alive_ok(OLD, OLD_AGENT),
          "E. falsifier: the scan flags the old line and the old line fails to see a running agent")
    print(f"[{NAME}] ALL PASS")


if __name__ == "__main__":
    main()
