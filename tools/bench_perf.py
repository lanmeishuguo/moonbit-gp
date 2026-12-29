#!/usr/bin/env python3
"""5-run median Release benchmark across js, wasm-gc, and native targets for `cmd/audit_suite`."""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO = Path(__file__).resolve().parent.parent


def find_artifact(target: str) -> Path:
    if target == "js":
        cands = [
            REPO / "_build" / "js" / "release" / "build" / "cmd" / "audit_suite" / "audit_suite.js",
            REPO / "target" / "js" / "release" / "build" / "cmd" / "audit_suite" / "audit_suite.js",
        ]
    elif target == "wasm-gc":
        cands = [
            REPO / "_build" / "wasm-gc" / "release" / "build" / "cmd" / "audit_suite" / "audit_suite.wasm",
            REPO / "target" / "wasm-gc" / "release" / "build" / "cmd" / "audit_suite" / "audit_suite.wasm",
        ]
    else:
        cands = [
            REPO / "_build" / "native" / "release" / "build" / "cmd" / "audit_suite" / "audit_suite.exe",
            REPO / "_build" / "native" / "release" / "build" / "cmd" / "audit_suite" / "audit_suite",
            REPO / "target" / "native" / "release" / "build" / "cmd" / "audit_suite" / "audit_suite.exe",
            REPO / "target" / "native" / "release" / "build" / "cmd" / "audit_suite" / "audit_suite",
        ]
    for p in cands:
        if p.is_file():
            return p
    raise FileNotFoundError(f"Release artifact for {target} not found; build with `moon build --target {target} --release` first.")


def command_for(target: str, artifact: Path) -> list[str]:
    if target == "js":
        return ["node", str(artifact)]
    if target == "wasm-gc":
        return ["moonrun", str(artifact)]
    return [str(artifact)]


def main() -> int:
    runs = 5
    results: dict[str, dict[str, object]] = {}
    for target in ("js", "wasm-gc", "native"):
        art = find_artifact(target)
        cmd = command_for(target, art)
        times_ms: list[float] = []
        # Warm-up 1 run
        warm = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if warm.returncode != 0:
            print(f"[FAIL] Warm-up failed on {target}: {warm.stderr}", file=sys.stderr)
            return 1
        data = json.loads(warm.stdout)
        if not data.get("all_passed"):
            print(f"[FAIL] audit_suite reported all_passed=false on {target}", file=sys.stderr)
            return 1
        for _ in range(runs):
            t0 = time.perf_counter()
            cp = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
            elapsed = (time.perf_counter() - t0) * 1000.0
            if cp.returncode != 0:
                print(f"[FAIL] Benchmark run failed on {target}: {cp.stderr}", file=sys.stderr)
                return 1
            times_ms.append(elapsed)
        med = statistics.median(times_ms)
        results[target] = {
            "runs": runs,
            "median_ms": round(med, 2),
            "min_ms": round(min(times_ms), 2),
            "max_ms": round(max(times_ms), 2),
            "artifact_bytes": art.stat().st_size,
        }
        print(
            f"[BENCH] {target:7s} | median={med:7.2f} ms (min={min(times_ms):.2f}, max={max(times_ms):.2f}) | size={art.stat().st_size:,} B"
        )

    if "--json" in sys.argv:
        print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
