#!/usr/bin/env python3
"""Run `moon package --list`, verify the real archive, and prove 9/9 adversarial ZIP mutants are rejected."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO = Path(__file__).resolve().parent.parent


def load_verifier():
    spec = importlib.util.spec_from_file_location("verify_package", REPO / "tools" / "verify-package.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def build_mutant(src_zip: Path, dst_zip: Path, drop: set[str] | None = None,
                 replace: dict[str, bytes] | None = None,
                 add: dict[str, bytes] | None = None) -> None:
    drop = drop or set()
    replace = replace or {}
    add = add or {}
    with zipfile.ZipFile(src_zip, "r") as zin, zipfile.ZipFile(dst_zip, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            norm = item.filename.replace("\\", "/")
            if norm in drop:
                continue
            data = replace[norm] if norm in replace else zin.read(item.filename)
            zout.writestr(item.filename, data)
        for k, v in add.items():
            zout.writestr(k, v)


def main() -> int:
    cp = subprocess.run(
        ["moon", "package", "--list"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if cp.returncode != 0:
        print(f"ERROR: `moon package --list` failed:\n{cp.stdout}\n{cp.stderr}", file=sys.stderr)
        return 1

    zips = sorted((REPO / "_build" / "publish").glob("*.zip"))
    if not zips:
        zips = sorted((REPO / "target" / "publish").glob("*.zip"))
    if not zips:
        print("ERROR: No .zip archive produced by `moon package --list`.", file=sys.stderr)
        return 1
    pkg_zip = zips[-1]
    vp = load_verifier()
    real_errs = vp.verify_zip(pkg_zip)
    if real_errs:
        print(f"[FAIL] Real package {pkg_zip.name} failed verification:", file=sys.stderr)
        for e in real_errs:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print(f"[PASS] Real package verified: {pkg_zip.name}")

    with zipfile.ZipFile(pkg_zip, "r") as zin:
        lic_name = next(n for n in zin.namelist() if n.replace("\\", "/") == "LICENSE")
        orig_lic = zin.read(lic_name)
    tampered_lic = orig_lic[:-2] + b"X\n"

    mutants = [
        ("1_missing_LICENSE", {"drop": {"LICENSE"}}),
        ("2_tampered_LICENSE_byte", {"replace": {"LICENSE": tampered_lic}}),
        ("3_missing_NOTICE", {"drop": {"NOTICE"}}),
        ("4_missing_SOURCES_md", {"drop": {"SOURCES.md"}}),
        ("5_missing_VALIDATION_md", {"drop": {"VALIDATION.md"}}),
        ("6_missing_PROPOSAL_md", {"drop": {"PROPOSAL.md"}}),
        ("7_missing_bench_perf_py", {"drop": {"tools/bench_perf.py"}}),
        ("8_leaked_git_config", {"add": {".git/config": b"[core]\n"}}),
        ("9_leaked_verification_oracle", {"add": {"verification/verify_oracle.py": b"# leak\n"}}),
    ]

    rejected = 0
    with tempfile.TemporaryDirectory() as td:
        for label, cfg in mutants:
            mpath = Path(td) / f"{label}.zip"
            build_mutant(pkg_zip, mpath, **cfg)
            errs = vp.verify_zip(mpath)
            if not errs:
                print(f"[FAIL] Mutant {label} was NOT rejected!", file=sys.stderr)
                return 1
            rejected += 1
            print(f"  [PASS] Mutant rejected ({label}): {errs[0]}")

    print(f"[PASS] Package gate complete: real archive valid + {rejected}/{len(mutants)} adversarial mutants rejected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
