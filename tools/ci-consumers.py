#!/usr/bin/env python3
"""34 CLI subprocess contract tests for `tools/gp.cjs`."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO = Path(__file__).resolve().parent.parent
CLI = REPO / "tools" / "gp.cjs"
EX = REPO / "examples"


def run_cli(args: list[str], cwd: Path | None = None, stdin_bytes: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["node", str(CLI), *args],
        cwd=str(cwd or REPO),
        input=stdin_bytes,
        capture_output=True,
    )


def main() -> int:
    passed = 0
    total = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed, total
        total += 1
        if not cond:
            print(f"[FAIL] {total:02d}. {name}: {detail}", file=sys.stderr)
            raise SystemExit(1)
        passed += 1
        print(f"[PASS] {total:02d}. {name}")

    # 1-2: --version and --help
    r = run_cli(["--version"])
    check("version_flag", r.returncode == 0 and b"moonbit-gp 0.2.2" in r.stdout, r.stderr.decode("utf-8", "replace"))
    r = run_cli(["--help"])
    check("help_flag", r.returncode == 0 and b"render-html" in r.stdout)

    # 3-4: missing command / unknown command -> exit 2
    r = run_cli([])
    check("no_args_exit_2", r.returncode == 2)
    r = run_cli(["nonexistent-cmd", str(EX / "forrester_1d.csv")])
    check("unknown_cmd_exit_2", r.returncode == 2)

    # 5: fit CSV
    r = run_cli(["fit", str(EX / "forrester_1d.csv")])
    j = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("fit_forrester_csv", r.returncode == 0 and j.get("schema_version") == "1.0.0" and j.get("command") == "fit")

    # 6: fit JSON ARD fixture
    r = run_cli(["fit", str(EX / "sensor_calibration_ard.json")])
    j = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("fit_ard_json", r.returncode == 0 and j.get("source_format") == "json" and j["model"]["n_features"] == 3)

    # 7: fit periodic composite series
    r = run_cli(["fit", str(EX / "mauna_loa_periodic.csv"), "--restarts", "1"])
    j = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("fit_mauna_loa_periodic", r.returncode == 0 and "Periodic" in j["model"]["kernel"])

    # 8: predict with --cov
    r = run_cli(["predict", str(EX / "forrester_1d.csv"), "--cov", "--no-opt"])
    j = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("predict_with_covariance", r.returncode == 0 and len(j.get("mean", [])) == 3 and len(j.get("covariance", [])) == 9)

    # 9: lml exact gradient vector
    r = run_cli(["lml", str(EX / "forrester_1d.csv")])
    j = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("lml_exact_grad", r.returncode == 0 and len(j.get("lml_grad", [])) == 3)

    # 10: loocv closed-form shortcut
    r = run_cli(["loocv", str(EX / "forrester_1d.csv"), "--no-opt"])
    j = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("loocv_closed_form", r.returncode == 0 and j.get("loo_rmse", -1) > 0 and len(j.get("loo_mean", [])) == 8)

    # 11: suggest single query (LogEI)
    r = run_cli(["suggest", str(EX / "branin_2d.csv"), "--acq", "log_ei(0.01)"])
    j = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("suggest_single_branin", r.returncode == 0 and j.get("batch_size") == 1 and len(j["suggestions"][0]["x"]) == 2)

    # 12: suggest batch q-EI Kriging Believer (batch=3 on Hartmann 3D)
    r = run_cli(["suggest", str(EX / "hartmann_3d_bo.json"), "--batch", "3", "--acq", "ei(0.01)"])
    j = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("suggest_batch_qei_hartmann3d", r.returncode == 0 and j.get("batch_size") == 3 and len(j["suggestions"]) == 3)

    # 13: suggest Thompson sampling
    r = run_cli(["suggest", str(EX / "forrester_1d.csv"), "--acq", "thompson", "--no-opt"])
    j = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("suggest_thompson", r.returncode == 0 and j.get("acquisition") == "thompson")

    # 14: bo-bench Forrester certified exit 0
    r = run_cli(["bo-bench", "--benchmark", "forrester", "--n-init", "5", "--n-iter", "8", "--acq", "log_ei(0.01)"])
    j = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("bo_bench_forrester", r.returncode == 0 and j.get("certified") is True and j.get("best_y", 0) < -5.0)

    # 15: bo-bench unknown benchmark exit 2
    r = run_cli(["bo-bench", "--benchmark", "unknown_bench"])
    check("bo_bench_unknown_exit_2", r.returncode == 2)

    # 16: audit pass exit 0
    r = run_cli(["audit", str(EX / "forrester_1d.csv")])
    j = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("audit_certified_exit_0", r.returncode == 0 and j.get("certified") is True)

    # 17: audit P0-5 tamper-detection exit 3
    r = run_cli(["audit", str(EX / "forrester_1d.csv"), "--no-opt", "--tamper-lml"])
    j = json.loads(r.stdout.decode("utf-8")) if r.stdout else {}
    check("audit_tampered_exit_3", r.returncode == 3 and j.get("certified") is False)

    # 18: diff physical unit-scaling invariance (m/v vs mm/mv) exit 0
    r = run_cli(["diff", str(EX / "forrester_1d.csv"), str(EX / "forrester_1d_mm_mv.csv"), "--no-opt", "--tol", "1e-12"])
    j = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("diff_unit_invariance_exit_0", r.returncode == 0 and j.get("passed") is True and j.get("lml_diff", 1) < 1e-12)

    # 19: diff UTF-8 vs UTF-16 LE BOM invariance exit 0
    r = run_cli(["diff", str(EX / "forrester_1d.csv"), str(EX / "forrester_1d_utf16le.csv"), "--no-opt", "--tol", "1e-15"])
    j = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("diff_utf16le_invariance_exit_0", r.returncode == 0 and j.get("lml_diff") == 0)

    # 20: diff mismatch exceeds tol -> exit 3
    with tempfile.TemporaryDirectory() as td:
        mod_csv = Path(td) / "perturbed.csv"
        txt = (EX / "forrester_1d.csv").read_text(encoding="utf-8").replace("15.829731945972125", "19.5")
        mod_csv.write_text(txt, encoding="utf-8")
        r = run_cli(["diff", str(EX / "forrester_1d.csv"), str(mod_csv), "--no-opt", "--tol", "1e-6"])
        j = json.loads(r.stdout.decode("utf-8")) if r.stdout else {}
        check("diff_mismatch_exit_3", r.returncode == 3 and j.get("passed") is False)

        # 21: --stdin UTF-8 BOM
        raw_u8 = (EX / "forrester_1d.csv").read_bytes()
        r = run_cli(["fit", "--stdin", "--no-opt"], stdin_bytes=b"\xef\xbb\xbf" + raw_u8)
        j = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
        check("stdin_utf8_bom", r.returncode == 0 and j.get("encoding") == "utf-8-bom")

        # 22: --stdin UTF-16 BE BOM
        s_txt = (EX / "forrester_1d.csv").read_text(encoding="utf-8")
        raw_u16be = b"\xfe\xff" + s_txt.encode("utf-16-be")
        r = run_cli(["fit", "--stdin", "--no-opt"], stdin_bytes=raw_u16be)
        j = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
        check("stdin_utf16_be_bom", r.returncode == 0 and j.get("encoding") == "utf-16-be")

        # 23-25: Fail-closed invalid encodings on --stdin (invalid UTF-8, NUL byte, odd UTF-16)
        r = run_cli(["fit", "--stdin"], stdin_bytes=b"\xc0\xaf\n")
        check("stdin_overlong_utf8_exit_2", r.returncode == 2)
        r = run_cli(["fit", "--stdin"], stdin_bytes=b"x,y\n0.0,1.0\x00\n")
        check("stdin_nul_byte_exit_2", r.returncode == 2)
        r = run_cli(["fit", "--stdin"], stdin_bytes=b"\xff\xfeA\x00B")
        check("stdin_odd_utf16_exit_2", r.returncode == 2)

        # 26: Fail-closed unsupported semantic directive '# UNIT: furlong' -> exit 2
        r = run_cli(["fit", "--stdin"], stdin_bytes=b"# UNIT: furlong\nx,y\n0,1\n1,2\n")
        check("unsupported_directive_exit_2", r.returncode == 2)

        # 27: 16 MiB MAX_INPUT_BYTES cap enforced fail-closed -> exit 2
        big_file = Path(td) / "too_big.csv"
        with open(big_file, "wb") as fh:
            fh.seek(16 * 1024 * 1024)
            fh.write(b"x")
        r = run_cli(["fit", str(big_file)])
        check("max_input_bytes_cap_exit_2", r.returncode == 2 and b"MAX_INPUT_BYTES" in r.stderr)

        # 28-29: --out + --exclusive atomic creation & collision fail-closed exit 2
        out_json = Path(td) / "fit_out.json"
        r = run_cli(["fit", str(EX / "forrester_1d.csv"), "--no-opt", "--out", str(out_json), "--exclusive"])
        check("out_exclusive_create_ok", r.returncode == 0 and out_json.is_file() and json.loads(out_json.read_text("utf-8"))["command"] == "fit")
        r = run_cli(["fit", str(EX / "forrester_1d.csv"), "--no-opt", "--out", str(out_json), "--exclusive"])
        check("out_exclusive_collision_exit_2", r.returncode == 2 and b"overwrite" in r.stderr.lower())

        # 30: --exclusive without --out -> exit 2
        r = run_cli(["fit", str(EX / "forrester_1d.csv"), "--exclusive"])
        check("exclusive_without_out_exit_2", r.returncode == 2)

        # 31: render-svg output to file + header check
        svg_path = Path(td) / "diag.svg"
        r = run_cli(["render-svg", str(EX / "forrester_1d.csv"), "--no-opt", "--out", str(svg_path)])
        svg_txt = svg_path.read_text("utf-8") if svg_path.is_file() else ""
        check("render_svg_valid", r.returncode == 0 and "<svg xmlns=" in svg_txt and "</svg>" in svg_txt)

        # 32: render-html output to file + CERTIFIED badge check
        html_path = Path(td) / "report.html"
        r = run_cli(["render-html", str(EX / "branin_2d.csv"), "--no-opt", "--out", str(html_path)])
        html_txt = html_path.read_text("utf-8") if html_path.is_file() else ""
        check("render_html_valid", r.returncode == 0 and "<!DOCTYPE html>" in html_txt and "CERTIFIED" in html_txt)

        # 33: Non-ASCII + space path handling + cross-CWD invocation
        sub = Path(td) / "测试 dir with spaces"
        sub.mkdir()
        copied = sub / "样本 1.csv"
        shutil.copyfile(EX / "forrester_1d.csv", copied)
        r = run_cli(["audit", str(copied), "--no-opt"], cwd=sub)
        j = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
        check("non_ascii_space_path_cross_cwd", r.returncode == 0 and j.get("certified") is True)

        # 34: Kernel override flag + --alpha override
        r = run_cli(["lml", str(EX / "forrester_1d.csv"), "--kernel", "Constant(2.0)*RBF(0.5)+White(0.01)", "--alpha", "1e-6"])
        j = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
        check("kernel_and_alpha_override", r.returncode == 0 and "RBF(0.5)" in j.get("kernel", ""))

        # 35: P0-5 fail-closed JSON unknown semantic field rejection -> exit 2
        bad_json = json.dumps({"x": [[0.0], [1.0]], "y": [1.0, 2.0], "x_units": "mm"}).encode("utf-8")
        r = run_cli(["fit", "--stdin"], stdin_bytes=bad_json)
        check("json_unknown_field_rejected_exit_2", r.returncode == 2 and b"Unsupported JSON field" in r.stderr)

        # 36: ExpKernel polynomial kernel syntax '^' and '**'
        poly_json = json.dumps({
            "x": [[-1.0], [0.0], [1.0], [2.0]],
            "y": [2.0, 1.0, 2.0, 5.0],
            "kernel": "Constant(1.2) * DotProduct(1.1) ^ 2 + White(0.05)",
        }).encode("utf-8")
        r = run_cli(["audit", "--stdin", "--no-opt"], stdin_bytes=poly_json)
        j = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
        check("exp_kernel_polynomial_audit", r.returncode == 0 and j.get("certified") is True)

        # 37: Heteroscedastic JSON array alpha + certified audit
        het_json = json.dumps({
            "x": [[0.0], [0.3], [0.7], [1.0]],
            "y": [1.0, 1.4, 0.3, 0.9],
            "alpha": [0.01, 0.04, 0.02, 0.09],
            "kernel": "Constant(1.5) * Matern52(0.4)",
        }).encode("utf-8")
        r = run_cli(["audit", "--stdin", "--no-opt"], stdin_bytes=het_json)
        j = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
        check("heteroscedastic_json_alpha_audit", r.returncode == 0 and j.get("certified") is True and j["model"].get("heteroscedastic") is True)

        # 38: Real public-domain NOAA Mauna Loa CO2 fixture fit, predict, and certified audit
        r = run_cli(["audit", str(EX / "noaa_mauna_loa_co2.csv"), "--no-opt"])
        j = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
        check("noaa_mauna_loa_real_co2_audit", r.returncode == 0 and j.get("certified") is True and j["model"].get("n_train") == 60)

        # 39: Real NOAA Mauna Loa 2026 held-out evaluation (`eval` subcommand) -> 100% 95% CI coverage & RMSE < 1.0 ppm
        r = run_cli(["eval", str(EX / "noaa_mauna_loa_co2.csv")])
        j = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
        check(
            "eval_noaa_2026_heldout_coverage",
            r.returncode == 0 and j.get("n_test") == 6 and j.get("coverage95") == 1.0 and j.get("rmse", 99.0) < 1.0,
            str(j),
        )

        # 40: `eval` fails closed (exit 2) when dataset omits # TEST_Y / y_test
        r = run_cli(["eval", str(EX / "forrester_1d.csv"), "--no-opt"])
        check("eval_missing_test_y_exit_2", r.returncode == 2)

    print(f"[PASS] All {passed}/{total} CLI subprocess contract tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
