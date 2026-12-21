#!/usr/bin/env python3
"""Run a command and record peak RSS of its Linux process tree."""

from __future__ import annotations

import os
import subprocess
import sys
import time


def snapshot() -> dict[int, tuple[int, int]]:
    procs: dict[int, tuple[int, int]] = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        try:
            with open(f"/proc/{pid}/stat", encoding="ascii") as fh:
                stat = fh.read()
            rparen = stat.rfind(")")
            rest = stat[rparen + 2 :].split()
            ppid = int(rest[1])
            rss = 0
            with open(f"/proc/{pid}/status", encoding="ascii") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        rss = int(line.split()[1])
                        break
            procs[pid] = (ppid, rss)
        except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError, IndexError):
            continue
    return procs


def tree_rss_kb(root: int, procs: dict[int, tuple[int, int]]) -> int:
    children: dict[int, list[int]] = {}
    for pid, (ppid, _rss) in procs.items():
        children.setdefault(ppid, []).append(pid)
    total = 0
    stack = [root]
    seen: set[int] = set()
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        if pid in procs:
            total += procs[pid][1]
        stack.extend(children.get(pid, []))
    return total


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: run_with_memory.py LABEL COMMAND...", file=sys.stderr)
        return 2
    label = sys.argv[1]
    cmd = sys.argv[2:]
    proc = subprocess.Popen(cmd)
    peak = 0
    while True:
        peak = max(peak, tree_rss_kb(proc.pid, snapshot()))
        rc = proc.poll()
        if rc is not None:
            peak = max(peak, tree_rss_kb(proc.pid, snapshot()))
            print(f"memory job={label} peak_rss_kb={peak} exit={rc}")
            return rc
        time.sleep(0.25)


if __name__ == "__main__":
    sys.exit(main())
