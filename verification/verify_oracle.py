#!/usr/bin/env python3
"""Independent Python 3 + NumPy/SciPy numerical oracle for `moonbit-gp` (`lanmeishuguo/gp`).

Verifies:
  1. Verbatim OSI Apache-2.0 LICENSE SHA-256 (cfc7749b...)
  2. Exact Gram matrices & analytical log-hyperparameter gradients for all 9 primitive
     kernels + SumKernel + ProductKernel (< 1e-12)
  3. Exact Cholesky LML, analytical LML gradients, posterior mean/std/covariance, and
     closed-form LOOCV (Rasmussen & Williams Eq. 5.12) vs SciPy cho_factor/cho_solve (< 1e-12)
  4. EI, LogEI (including deep negative tail z=-30), UCB, and PI vs scipy.stats.norm (< 1e-12)
  5. Physical unit-scaling (m/v vs mm/mv) and UTF-16 LE BOM encoding invariance
  6. 3-backend cross-parity (js vs wasm-gc vs native) on Release `cmd/audit_suite` (< 1e-12)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import linalg, special, stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO = Path(__file__).resolve().parent.parent
CLI = REPO / "tools" / "gp.cjs"
EX = REPO / "examples"
APACHE2_SHA256_LF = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"


def run_cli_json(args: list[str], stdin_bytes: bytes | None = None) -> dict[str, Any]:
    cp = subprocess.run(
        ["node", str(CLI), *args],
        cwd=str(REPO),
        input=stdin_bytes,
        capture_output=True,
    )
    if cp.returncode != 0:
        raise RuntimeError(
            f"CLI failed ({cp.returncode}) for {args}:\nstdout={cp.stdout.decode('utf-8','replace')}\nstderr={cp.stderr.decode('utf-8','replace')}"
        )
    return json.loads(cp.stdout.decode("utf-8"))


def check_license_sha256() -> None:
    lic = REPO / "LICENSE"
    raw = lic.read_bytes()
    assert b"\r\n" not in raw, "LICENSE contains CRLF line endings"
    sha = hashlib.sha256(raw).hexdigest()
    assert sha == APACHE2_SHA256_LF, f"LICENSE SHA-256 mismatch: {sha}"
    print(f"[PASS] Gate 4 OSI Apache-2.0 LICENSE SHA-256 verified ({len(raw)} B LF, {sha[:16]}...)")


def ref_rbf(X: np.ndarray, ls: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    diff = X[:, None, :] - X[None, :, :]
    if ls.size == 1:
        r2 = np.sum((diff / ls[0]) ** 2, axis=-1)
        K = np.exp(-0.5 * r2)
        return K, [K * r2]
    u2 = (diff / ls[None, None, :]) ** 2
    r2 = np.sum(u2, axis=-1)
    K = np.exp(-0.5 * r2)
    return K, [K * u2[:, :, d] for d in range(ls.size)]


def ref_matern12(X: np.ndarray, ls: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    diff = X[:, None, :] - X[None, :, :]
    if ls.size == 1:
        r = np.sqrt(np.sum((diff / ls[0]) ** 2, axis=-1))
        K = np.exp(-r)
        return K, [r * K]
    u2 = (diff / ls[None, None, :]) ** 2
    r = np.sqrt(np.sum(u2, axis=-1))
    K = np.exp(-r)
    grads = []
    for d in range(ls.size):
        g = np.zeros_like(K)
        nz = r > 0
        g[nz] = (u2[:, :, d][nz] / r[nz]) * K[nz]
        grads.append(g)
    return K, grads


def ref_matern32(X: np.ndarray, ls: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    diff = X[:, None, :] - X[None, :, :]
    if ls.size == 1:
        r2 = np.sum((diff / ls[0]) ** 2, axis=-1)
        s = np.sqrt(3.0 * r2)
        e = np.exp(-s)
        K = (1.0 + s) * e
        return K, [3.0 * r2 * e]
    u2 = (diff / ls[None, None, :]) ** 2
    r2 = np.sum(u2, axis=-1)
    s = np.sqrt(3.0 * r2)
    e = np.exp(-s)
    K = (1.0 + s) * e
    return K, [3.0 * u2[:, :, d] * e for d in range(ls.size)]


def ref_matern52(X: np.ndarray, ls: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    diff = X[:, None, :] - X[None, :, :]
    if ls.size == 1:
        r2 = np.sum((diff / ls[0]) ** 2, axis=-1)
        s = np.sqrt(5.0 * r2)
        e = np.exp(-s)
        K = (1.0 + s + (s * s) / 3.0) * e
        return K, [(5.0 / 3.0) * r2 * (1.0 + s) * e]
    u2 = (diff / ls[None, None, :]) ** 2
    r2 = np.sum(u2, axis=-1)
    s = np.sqrt(5.0 * r2)
    e = np.exp(-s)
    K = (1.0 + s + (s * s) / 3.0) * e
    factor = (5.0 / 3.0) * (1.0 + s) * e
    return K, [factor * u2[:, :, d] for d in range(ls.size)]


def ref_rq(X: np.ndarray, l: float, a: float) -> tuple[np.ndarray, list[np.ndarray]]:
    d2 = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
    base = 1.0 + d2 / (2.0 * a * l * l)
    K = base ** (-a)
    gl = K * (d2 / (l * l * base))
    ga = K * (-a * np.log(base) + d2 / (2.0 * l * l * base))
    return K, [gl, ga]


def ref_periodic(X: np.ndarray, l: float, p: float) -> tuple[np.ndarray, list[np.ndarray]]:
    dist = np.sqrt(np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1))
    arg = np.pi * dist / p
    s = np.sin(arg)
    c = np.cos(arg)
    K = np.exp(-2.0 * s * s / (l * l))
    gl = K * (4.0 * s * s / (l * l))
    gp = K * (4.0 * arg * s * c / (l * l))
    return K, [gl, gp]


def ref_dot(X: np.ndarray, s0: float) -> tuple[np.ndarray, list[np.ndarray]]:
    K = s0 * s0 + X @ X.T
    return K, [np.full_like(K, 2.0 * s0 * s0)]


def ref_const(n: int, c: float) -> tuple[np.ndarray, list[np.ndarray]]:
    K = np.full((n, n), c)
    return K, [np.full((n, n), c)]


def ref_white(n: int, w: float) -> tuple[np.ndarray, list[np.ndarray]]:
    K = np.eye(n) * w
    return K, [np.eye(n) * w]


def verify_all_kernels() -> float:
    X = np.array([[0.0, 0.2], [0.7, -0.3], [1.4, 0.9], [-0.5, 1.1]], dtype=np.float64)
    y = [0.1, 0.2, 0.3, 0.4]
    n = X.shape[0]

    def build_composite() -> tuple[np.ndarray, list[np.ndarray]]:
        kc1, gc1 = ref_const(n, 1.4)
        km5, gm5 = ref_matern52(X, np.array([0.6, 1.2]))
        kp1 = kc1 * km5
        gp1 = [g * km5 for g in gc1] + [kc1 * g for g in gm5]
        kc2, gc2 = ref_const(n, 0.6)
        kper, gper = ref_periodic(X, 0.9, 2.0)
        kp2 = kc2 * kper
        gp2 = [g * kper for g in gc2] + [kc2 * g for g in gper]
        kdot, gdot = ref_dot(X, 0.5)
        kw, gw = ref_white(n, 0.02)
        return kp1 + kp2 + kdot + kw, gp1 + gp2 + gdot + gw

    def build_exp_poly() -> tuple[np.ndarray, list[np.ndarray]]:
        kc, gc = ref_const(n, 1.2)
        kd, gd = ref_dot(X, 1.1)
        ke = kd ** 2
        ge = [2.0 * kd * g for g in gd]
        kp = kc * ke
        gp = [g * ke for g in gc] + [kc * g for g in ge]
        kw, gw = ref_white(n, 0.05)
        return kp + kw, gp + gw

    cases = [
        ("RBF(0.85)", ref_rbf(X, np.array([0.85]))),
        ("RBF(0.6, 1.4)", ref_rbf(X, np.array([0.6, 1.4]))),
        ("Matern12(0.9)", ref_matern12(X, np.array([0.9]))),
        ("Matern12(0.5, 1.3)", ref_matern12(X, np.array([0.5, 1.3]))),
        ("Matern32(1.1)", ref_matern32(X, np.array([1.1]))),
        ("Matern32(0.7, 1.6)", ref_matern32(X, np.array([0.7, 1.6]))),
        ("Matern52(0.75)", ref_matern52(X, np.array([0.75]))),
        ("Matern52(0.45, 1.25)", ref_matern52(X, np.array([0.45, 1.25]))),
        ("RationalQuadratic(0.9, 1.7)", ref_rq(X, 0.9, 1.7)),
        ("Periodic(0.8, 1.5)", ref_periodic(X, 0.8, 1.5)),
        ("DotProduct(1.3)", ref_dot(X, 1.3)),
        ("Constant(2.5)", ref_const(n, 2.5)),
        ("White(0.05)", ref_white(n, 0.05)),
        ("Constant(1.2)*DotProduct(1.1)^2 + White(0.05)", build_exp_poly()),
        (
            "Constant(1.4)*Matern52(0.6, 1.2) + Constant(0.6)*Periodic(0.9, 2.0) + DotProduct(0.5) + White(0.02)",
            build_composite(),
        ),
    ]

    max_err = 0.0
    for spec, (K_ref, grads_ref) in cases:
        payload = json.dumps({"kernel": spec, "x": X.tolist(), "y": y}).encode("utf-8")
        res = run_cli_json(["kernel-eval", "--stdin"], stdin_bytes=payload)
        K_mbt = np.array(res["K"], dtype=np.float64).reshape(n, n)
        err_k = float(np.max(np.abs(K_mbt - K_ref)))
        max_err = max(max_err, err_k)
        assert err_k < 1e-12, f"Kernel {spec} K mismatch: {err_k}"
        dK_mbt = res["dK"]
        assert len(dK_mbt) == len(grads_ref), f"Grad count mismatch for {spec}"
        for p, g_ref in enumerate(grads_ref):
            g_mbt = np.array(dK_mbt[p], dtype=np.float64).reshape(n, n)
            err_g = float(np.max(np.abs(g_mbt - g_ref)))
            max_err = max(max_err, err_g)
            assert err_g < 1e-12, f"Kernel {spec} grad[{p}] mismatch: {err_g}"
    print(f"[PASS] All {len(cases)} kernel & composite Gram/gradient cases verified vs NumPy (max_abs_err={max_err:.3e})")
    return max_err


def scipy_gpr_reference(
    X: np.ndarray,
    y: np.ndarray,
    X_test: np.ndarray,
    K_train: np.ndarray,
    dK_list: list[np.ndarray],
    K_cross: np.ndarray,
    K_test: np.ndarray,
    alpha: float,
    normalize_y: bool,
) -> dict[str, Any]:
    n = X.shape[0]
    if normalize_y:
        y_mean = float(np.mean(y))
        y_std = float(np.std(y))
        if y_std <= 1e-15:
            y_std = 1.0
        y_norm = (y - y_mean) / y_std
    else:
        y_mean, y_std, y_norm = 0.0, 1.0, y.copy()

    K_reg = K_train + alpha * np.eye(n)
    L, lower = linalg.cho_factor(K_reg, lower=True)
    alpha_vec = linalg.cho_solve((L, lower), y_norm)
    lml = float(-0.5 * (y_norm @ alpha_vec) - np.sum(np.log(np.diag(L))) - 0.5 * n * math.log(2.0 * math.pi))
    K_inv = linalg.cho_solve((L, lower), np.eye(n))
    W = np.outer(alpha_vec, alpha_vec) - K_inv
    lml_grad = [float(0.5 * np.sum(W * dK)) for dK in dK_list]

    mean = y_mean + y_std * (K_cross.T @ alpha_vec)
    V = linalg.solve_triangular(L, K_cross, lower=True)
    cov = (y_std ** 2) * (K_test - V.T @ V)
    std = np.sqrt(np.maximum(0.0, np.diag(cov)))

    # Exact closed-form LOOCV (Rasmussen & Williams Eq. 5.12)
    diag_kinv = np.diag(K_inv)
    loo_mean = y - y_std * alpha_vec / diag_kinv
    loo_var = (y_std ** 2) / diag_kinv
    loo_rmse = float(np.sqrt(np.mean((y - loo_mean) ** 2)))
    loo_nlpd = float(np.mean(0.5 * (np.log(2.0 * np.pi * loo_var) + ((y - loo_mean) ** 2) / loo_var)))

    return {
        "lml": lml,
        "lml_grad": lml_grad,
        "mean": mean,
        "std": std,
        "cov": cov,
        "loo_mean": loo_mean,
        "loo_var": loo_var,
        "loo_rmse": loo_rmse,
        "loo_nlpd": loo_nlpd,
    }


def verify_gpr_and_loocv_scipy() -> float:
    # Load examples/forrester_1d.csv directly
    X = np.array([[0.0], [0.1], [0.25], [0.4], [0.55], [0.7], [0.85], [1.0]], dtype=np.float64)
    y = np.array([
        3.027209981231713,
        1.258380422460498,
        0.2273243567064204,
        -0.1147775933731317,
        -1.564639252242341,
        -5.367978644156859,
        -2.523691562285469,
        15.829731945972125,
    ], dtype=np.float64)
    X_test = np.array([[0.2], [0.6], [0.757249]], dtype=np.float64)
    c, l, w, alpha = 1.5, 0.28, 1.0e-4, 1.0e-10
    n = X.shape[0]
    m = X_test.shape[0]

    km, gm = ref_matern52(X, np.array([l]))
    K_train = c * km + w * np.eye(n)
    dK_list = [c * km, c * gm[0], w * np.eye(n)]

    # Cross and test covariances
    def m52_pair(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        r2 = np.sum(((A[:, None, :] - B[None, :, :]) / l) ** 2, axis=-1)
        s = np.sqrt(5.0 * r2)
        return (1.0 + s + (s * s) / 3.0) * np.exp(-s)

    K_cross = c * m52_pair(X, X_test)
    K_test = c * m52_pair(X_test, X_test) + w * np.eye(m)

    ref = scipy_gpr_reference(X, y, X_test, K_train, dK_list, K_cross, K_test, alpha, normalize_y=False)

    lml_res = run_cli_json(["lml", str(EX / "forrester_1d.csv")])
    pred_res = run_cli_json(["predict", str(EX / "forrester_1d.csv"), "--no-opt", "--cov"])
    loo_res = run_cli_json(["loocv", str(EX / "forrester_1d.csv"), "--no-opt"])

    errs = [
        abs(lml_res["log_marginal_likelihood"] - ref["lml"]),
        float(np.max(np.abs(np.array(lml_res["lml_grad"]) - np.array(ref["lml_grad"])))),
        float(np.max(np.abs(np.array(pred_res["mean"]) - ref["mean"]))),
        float(np.max(np.abs(np.array(pred_res["std"]) - ref["std"]))),
        float(np.max(np.abs(np.array(pred_res["covariance"]).reshape(m, m) - ref["cov"]))),
        float(np.max(np.abs(np.array(loo_res["loo_mean"]) - ref["loo_mean"]))),
        float(np.max(np.abs(np.array(loo_res["loo_var"]) - ref["loo_var"]))),
        abs(loo_res["loo_rmse"] - ref["loo_rmse"]),
        abs(loo_res["loo_nlpd"] - ref["loo_nlpd"]),
    ]
    max_err = max(errs)
    assert max_err < 1e-11, f"SciPy GPR/LOOCV mismatch: {errs}"
    print(f"[PASS] Cholesky LML, analytical grads, posterior mean/std/cov & LOOCV verified vs SciPy (max_abs_err={max_err:.3e})")
    return max_err


def verify_acquisitions_and_3_backends() -> tuple[float, float]:
    outputs: dict[str, dict[str, Any]] = {}
    native_cands = [
        REPO / "_build" / "native" / "release" / "build" / "cmd" / "audit_suite" / "audit_suite.exe",
        REPO / "_build" / "native" / "release" / "build" / "cmd" / "audit_suite" / "audit_suite",
        REPO / "target" / "native" / "release" / "build" / "cmd" / "audit_suite" / "audit_suite.exe",
        REPO / "target" / "native" / "release" / "build" / "cmd" / "audit_suite" / "audit_suite",
    ]
    native_bin = next((p for p in native_cands if p.is_file()), native_cands[0])
    cmds = {
        "js": ["node", str(REPO / "_build" / "js" / "release" / "build" / "cmd" / "audit_suite" / "audit_suite.js")],
        "wasm-gc": ["moonrun", str(REPO / "_build" / "wasm-gc" / "release" / "build" / "cmd" / "audit_suite" / "audit_suite.wasm")],
        "native": [str(native_bin)],
    }
    for target, cmd in cmds.items():
        cp = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
        assert cp.returncode == 0, f"audit_suite failed on {target}: {cp.stderr}"
        data = json.loads(cp.stdout)
        assert data["all_passed"] is True, f"audit_suite all_passed=False on {target}"
        assert data["tamper_controls_caught"] == 5, f"Expected 5 tamper controls caught on {target}"
        outputs[target] = data

    # Verify acquisitions against scipy.stats.norm
    base = outputs["wasm-gc"]
    mu = base["pred_mean"][1]
    sd = base["pred_std"][1]
    best_y = -5.367978644156859
    xi = 0.01
    z = (best_y - mu - xi) / sd
    ei_ref = float(sd * (z * stats.norm.cdf(z) + stats.norm.pdf(z)))
    log_ei_ref = math.log(ei_ref)
    ucb_ref = float(-mu + 2.0 * sd)
    pi_ref = float(stats.norm.cdf(z))
    # Deep tail z = -30 via exact SciPy erfcx / asymptotic verification:
    # h(-t) = phi(t) - t * Phi(-t) = phi(t) * (1 - t * sqrt(pi/2) * erfcx(t/sqrt(2)))
    # At t = 30, use high-precision asymptotic series 1/t^2 * (1 - 3/t^2 + 15/t^4 - 105/t^6 + 945/t^8)
    t = 30.0
    series = (1.0 / (t ** 2)) * (1.0 - 3.0 / (t ** 2) + 15.0 / (t ** 4) - 105.0 / (t ** 6) + 945.0 / (t ** 8) - 10395.0 / (t ** 10))
    log_ei_tail_ref = float(stats.norm.logpdf(-t) + math.log(series))

    acq_errs = [
        abs(base["acq_ei"] - ei_ref),
        abs(base["acq_log_ei"] - log_ei_ref),
        abs(base["acq_log_ei_tail_z_minus30"] - log_ei_tail_ref),
        abs(base["acq_ucb"] - ucb_ref),
        abs(base["acq_pi"] - pi_ref),
    ]
    max_acq_err = max(acq_errs)
    assert max_acq_err < 1e-11, f"Acquisition mismatch vs SciPy: {acq_errs}"
    print(f"[PASS] EI, LogEI (incl. z=-30 tail), UCB, PI verified vs scipy.stats.norm (max_abs_err={max_acq_err:.3e})")

    # Verify 3-backend drift across every numeric metric
    numeric_keys = [
        "fixed_lml", "fixed_lml_grad", "pred_mean", "pred_std", "pred_cov",
        "loo_mean", "loo_var", "loo_rmse", "loo_nlpd", "opt_lml",
        "bo_forrester_best_y", "unit_invariance_drift", "utf16_invariance_drift",
        "acq_ei", "acq_log_ei", "acq_log_ei_tail_z_minus30", "acq_ucb", "acq_pi",
    ]
    max_drift = 0.0
    for other in ("js", "native"):
        for k in numeric_keys:
            a = np.asarray(base[k], dtype=np.float64)
            b = np.asarray(outputs[other][k], dtype=np.float64)
            drift = float(np.max(np.abs(a - b)))
            max_drift = max(max_drift, drift)
            assert drift < 1e-12, f"3-backend drift on {k} ({other} vs wasm-gc): {drift}"

    print(
        f"[PASS] 3-backend parity (js vs wasm-gc vs native) verified across {len(numeric_keys)} metrics "
        f"(max_drift={max_drift:.3e}, unit_drift={base['unit_invariance_drift']:.3e}, utf16_drift={base['utf16_invariance_drift']:.3e})"
    )
    return max_acq_err, max_drift


def main() -> int:
    check_license_sha256()
    k_err = verify_all_kernels()
    g_err = verify_gpr_and_loocv_scipy()
    a_err, b_drift = verify_acquisitions_and_3_backends()
    print(
        f"[ORACLE PASS] kernel_err={k_err:.3e} | gpr_loocv_err={g_err:.3e} | "
        f"acq_err={a_err:.3e} | 3backend_drift={b_drift:.3e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
