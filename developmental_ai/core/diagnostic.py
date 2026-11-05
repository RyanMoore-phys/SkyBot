"""WP-33 (GOV-021, ADR-011 clause 3): the guard around diagnostic arms. A diagnostic arm may read evaluator state as reward, or play a uniform
policy, only to learn whether the machinery can learn at all. ADR-002 otherwise forbids this, so the exception must be unable to reach a kept
brain. Three rules, each a contract of tests/ops/_diagnostic_arm_guard_smoke.py:

  1. `diagnostic_reward` or `random_policy` anywhere in the config requires `diagnostic.enabled`, and that requires a `label`.
  2. A diagnostic run refuses the live brain's root.
  3. A diagnostic run marks its checkpoint directory; a non-diagnostic run refuses to start from a marked directory, so a brain that was
     paid from the engine can never be resumed into the program.

Escape (CLAUDE.md 4.1): the guard only ever refuses at launch, loudly, naming the fix; it holds no state beyond the marker file, and a diagnostic
root is thrown away with its stage.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Iterable, Optional

MARKER = "DIAGNOSTIC_BRAIN"
LIVE_ROOTS = ("/workspace/devai",)


class DiagnosticGuardError(RuntimeError):
    pass


def _has_key(node: Any, key: str) -> bool:
    if isinstance(node, dict):
        return (key in node and bool(node[key])) or any(_has_key(v, key) for v in node.values())
    if isinstance(node, (list, tuple)):
        return any(_has_key(v, key) for v in node)
    return False


def is_diagnostic(cfg: Optional[Dict]) -> bool:
    return bool(((cfg or {}).get("diagnostic") or {}).get("enabled"))


def check(cfg: Optional[Dict], checkpoint_dir: Optional[str], cwd: Optional[str] = None,
          live_roots: Iterable[str] = LIVE_ROOTS) -> bool:
    """Called once at launch. Returns True for a diagnostic run (after marking its directory), False otherwise; raises to refuse."""
    cfg = cfg or {}
    diag = cfg.get("diagnostic") or {}
    enabled = bool(diag.get("enabled"))
    # IMP-03, 07, 08, 09 (RES-015): the other diagnostic behaviours, under the same guard.
    uses = (_has_key(cfg, "diagnostic_reward") or bool(diag.get("random_policy")) or bool(diag.get("action_weights"))
            or bool(diag.get("shuffle_advantages")) or bool(diag.get("warmup_updates")))
    marked = bool(checkpoint_dir) and os.path.exists(os.path.join(str(checkpoint_dir), MARKER))
    if uses and not enabled:
        raise DiagnosticGuardError("evaluator reward or a diagnostic policy is configured without diagnostic.enabled (ADR-011 clause 3)")
    if not enabled:
        if marked:
            raise DiagnosticGuardError(f"{checkpoint_dir} holds a diagnostic brain, which may never enter the program (ADR-011 clause 3); "
                                       "use a fresh root")
        return False
    if not str(diag.get("label") or "").strip():
        raise DiagnosticGuardError("diagnostic.enabled needs diagnostic.label naming the arm")
    here = os.path.realpath(cwd or os.getcwd())
    for root in live_roots:
        if here == os.path.realpath(root) or here.startswith(os.path.realpath(root) + os.sep):
            raise DiagnosticGuardError(f"a diagnostic arm refuses the live brain root {root}; run it from an isolated evaluation root")
    if checkpoint_dir:
        os.makedirs(str(checkpoint_dir), exist_ok=True)
        with open(os.path.join(str(checkpoint_dir), MARKER), "w", encoding="utf-8") as f:
            f.write(str(diag.get("label")) + "\n")
    return True
