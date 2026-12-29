#!/usr/bin/env python3
"""Compile and run standalone `examples/public_consumer` against `lanmeishuguo/gp` across js, wasm-gc, and native."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CONSUMER_DIR = Path(__file__).resolve().parent.parent / "examples" / "public_consumer"


def main() -> int:
    for target in ("js", "wasm-gc", "native"):
        cp_check = subprocess.run(
            ["moon", "check", "--target", target, "--deny-warn"],
            cwd=str(CONSUMER_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if cp_check.returncode != 0:
            print(f"[FAIL] public_consumer check ({target}):\n{cp_check.stdout}\n{cp_check.stderr}", file=sys.stderr)
            return 1

        cp_run = subprocess.run(
            ["moon", "run", "--target", target, "--release", "."],
            cwd=str(CONSUMER_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if cp_run.returncode != 0 or "PUBLIC_CONSUMER_OK" not in cp_run.stdout:
            print(f"[FAIL] public_consumer run ({target}):\n{cp_run.stdout}\n{cp_run.stderr}", file=sys.stderr)
            return 1
        line = next(ln for ln in cp_run.stdout.splitlines() if "PUBLIC_CONSUMER_OK" in ln)
        print(f"[PASS] public_consumer ({target}): {line}")

    print("[PASS] Standalone public consumer verified across js, wasm-gc, and native.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
