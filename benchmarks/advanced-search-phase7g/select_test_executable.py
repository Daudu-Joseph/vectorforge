#!/usr/bin/env python3
"""Pick the library test harness executable from Cargo JSON lines."""

from __future__ import annotations

import json
import sys


def main() -> int:
    wanted = sys.argv[1]
    chosen = None
    for line in sys.stdin:
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if message.get("reason") != "compiler-artifact":
            continue
        executable = message.get("executable")
        if not executable:
            continue
        target = message.get("target") or {}
        if target.get("name") != wanted:
            continue
        profile = message.get("profile") or {}
        if not profile.get("test"):
            continue
        if "lib" not in target.get("kind", []):
            continue
        chosen = executable
    if not chosen:
        print("missing library test executable", file=sys.stderr)
        return 1
    print(chosen)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
