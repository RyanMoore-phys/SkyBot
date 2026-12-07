#!/usr/bin/env python3
"""Filter for everything the `reftest` workflow prints from the cluster (OPS-012 section 11). Actions logs on this PUBLIC
repo are public and `.env` values are not masked (CLAUDE.md section 4), so every remote line passes through here.

Replaced with `[redacted]`:
  - IPv4 addresses, except 0.x.y.z (version strings such as 0.4.5.1) and 127.x (loopback);
  - e-mail addresses;
  - home folders (/home/<user>, /Users/<user>) and tailnet names (*.ts.net);
  - every literal value given in SCRUB_VALUES (one per line; the workflow passes the runner's host settings).

    some_command 2>&1 | python3 tools/reftest/log_scrub.py
"""
from __future__ import annotations

import os
import re
import sys

PATTERNS = [
    re.compile(r"(?<![\d.])(?!0\.|127\.)\d{1,3}(?:\.\d{1,3}){3}(?![\d.])"),
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    re.compile(r"/(?:home|Users)/[^/\s'\"]+"),
    re.compile(r"\b[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.ts\.net\b"),
]
MASK = "[redacted]"


def scrub(line: str, values=()) -> str:
    for v in sorted((v for v in values if len(v) >= 3), key=len, reverse=True):
        line = line.replace(v, MASK)
    for p in PATTERNS:
        line = p.sub(MASK, line)
    return line


def main() -> int:
    values = [v.strip() for v in os.environ.get("SCRUB_VALUES", "").splitlines() if v.strip()]
    for line in sys.stdin:
        sys.stdout.write(scrub(line, values))
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
