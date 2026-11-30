#!/usr/bin/env python3
"""Refuse to read a measure that did not move (ASS-039 R-3; owner, 2026-11-30: "Go ahead with R-1 to R-6").

The defect it encodes: the portability waves of revision 7c trained nothing, every leg's held-out error was exactly unchanged,
and the report read them as results (ASS-029 Result 5). "A measurement that does not move at all is a broken instrument, not a
result" (CLAUDE.md section 0). Every NEW report tool must call `unchanged_legs` (or `assert_moved`) on what it reads;
`tools/stage_lint.py` refuses a new `tools/*report*.py` that does not (rule `nochange`).

    from measure_guard import unchanged_legs, assert_moved
    bad = unchanged_legs(legs, "fresh_before", "fresh_after")   # -> ids of legs whose measure did not change at all
    assert_moved("fresh", before, after)                        # raises MeasureDidNotMove

Standard library only.
"""
from __future__ import annotations

import math


class MeasureDidNotMove(RuntimeError):
    pass


def _same(a, b, tol):
    if a is None or b is None:
        return True                      # a missing reading is no reading: treat as not moved
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return a == b
    if math.isnan(a) or math.isnan(b):
        return True
    return abs(a - b) <= tol


def unchanged_legs(legs, before_key, after_key, tol=0.0, id_key="id"):
    """`legs`: iterable of dicts (or a dict id -> dict). Returns the ids whose `after` equals `before` within `tol`
    (default exactly), or whose reading is missing or NaN."""
    items = legs.items() if isinstance(legs, dict) else ((d.get(id_key, i), d) for i, d in enumerate(legs))
    return [i for i, d in items if _same(d.get(before_key), d.get(after_key), tol)]


def assert_moved(name, before, after, tol=0.0):
    if _same(before, after, tol):
        raise MeasureDidNotMove(f"{name}: {before!r} -> {after!r} did not change (tol {tol}); a broken instrument, not a result")
    return True
