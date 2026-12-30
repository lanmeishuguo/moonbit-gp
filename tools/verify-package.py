#!/usr/bin/env python3
"""Verify a MoonBit `moon package` zip archive for compliance, OSI license, and cleanliness."""

from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

APACHE2_SHA256_LF = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"

REQUIRED_FILES = [
    "LICENSE",
    "NOTICE",
    "SOURCES.md",
    "VALIDATION.md",
    "PROPOSAL.md",
    "README.md",
    "README.mbt.md",
    "tools/bench_perf.py",
    "moon.mod",
    "pkg.generated.mbti",
]

FORBIDDEN_PREFIXES = (
    ".git/",
    "_build/",
    "target/",
    "verification/",
    "node_modules/",
    ".mooncakes/",
    "__pycache__/",
    "examples/public_consumer/",
)


def verify_zip(zip_path: Path) -> list[str]:
    errors: list[str] = []
    if not zip_path.is_file():
        return [f"Archive does not exist: {zip_path}"]
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            names_raw = zf.namelist()
            norm_map: dict[str, str] = {}
            for raw in names_raw:
                norm = raw.replace("\\", "/")
                if norm.startswith("/") or ".." in norm.split("/"):
                    errors.append(f"Unsafe non-canonical archive path: {raw}")
                    continue
                for pref in FORBIDDEN_PREFIXES:
                    if norm == pref.rstrip("/") or norm.startswith(pref):
                        errors.append(f"Forbidden artifact leaked into package: {norm}")
                norm_map[norm] = raw

            for req in REQUIRED_FILES:
                if req not in norm_map:
                    errors.append(f"Missing required artifact in package: {req}")

            if "LICENSE" in norm_map:
                raw_lic = zf.read(norm_map["LICENSE"])
                lf_lic = raw_lic.replace(b"\r\n", b"\n")
                sha = hashlib.sha256(lf_lic).hexdigest()
                if sha != APACHE2_SHA256_LF:
                    errors.append(
                        f"LICENSE SHA-256 mismatch: expected {APACHE2_SHA256_LF}, got {sha}"
                    )
                if b"\r\n" in raw_lic:
                    errors.append("LICENSE inside package uses CRLF instead of LF")

            if "NOTICE" in norm_map:
                notice_txt = zf.read(norm_map["NOTICE"]).decode("utf-8", errors="replace")
                if "Copyright 2026 lanmeishuguo" not in notice_txt:
                    errors.append("NOTICE missing publisher copyright 'Copyright 2026 lanmeishuguo'")
                if "Redistributions of source code" not in notice_txt or "AS IS" not in notice_txt:
                    errors.append("NOTICE missing verbatim upstream BSD-3-Clause terms/disclaimer")

            if "moon.mod" in norm_map:
                mod_txt = zf.read(norm_map["moon.mod"]).decode("utf-8", errors="replace")
                if 'name = "lanmeishuguo/gp"' not in mod_txt:
                    errors.append("moon.mod missing expected name = \"lanmeishuguo/gp\"")
                if 'license = "Apache-2.0"' not in mod_txt:
                    errors.append("moon.mod missing expected license = \"Apache-2.0\"")
    except zipfile.BadZipFile as exc:
        errors.append(f"Corrupt ZIP archive: {exc}")
    return errors


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python tools/verify-package.py <package.zip>", file=sys.stderr)
        return 2
    zp = Path(sys.argv[1])
    errs = verify_zip(zp)
    if errs:
        for e in errs:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    print(f"[PASS] Package verified cleanly ({zp.name}, 10 required files + verbatim OSI Apache-2.0 + 0 leaks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
