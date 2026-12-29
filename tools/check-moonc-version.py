#!/usr/bin/env python3
"""Enforce minimum MoonBit compiler floor (moonc >= 1.0.0-rc1)."""

from __future__ import annotations

import re
import subprocess
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_moonc_version(text: str) -> tuple[int, int, int, int, int] | None:
    """Parse moonc version into sortable tuple (major, minor, patch, is_stable, rc_num)."""
    m = re.search(r"moonc\s+v?(\d+)\.(\d+)\.(\d+)(?:-rc(\d+))?", text)
    if not m:
        return None
    major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if m.group(4) is None:
        return (major, minor, patch, 1, 0)
    return (major, minor, patch, 0, int(m.group(4)))


def main() -> int:
    cp = subprocess.run(
        ["moon", "version", "--all"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if cp.returncode != 0:
        print(f"ERROR: `moon version --all` failed: {cp.stderr}", file=sys.stderr)
        return 2
    out = cp.stdout.strip()
    parsed = parse_moonc_version(out)
    if parsed is None:
        print(f"ERROR: Could not parse moonc version from:\n{out}", file=sys.stderr)
        return 2
    floor = (1, 0, 0, 0, 1)  # 1.0.0-rc1
    if parsed < floor:
        print(f"FAIL: moonc version {parsed} is below floor 1.0.0-rc1.\n{out}", file=sys.stderr)
        return 1
    first_moonc = next((ln for ln in out.splitlines() if "moonc" in ln), out)
    print(f"[PASS] Compiler floor satisfied (>= 1.0.0-rc1): {first_moonc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
