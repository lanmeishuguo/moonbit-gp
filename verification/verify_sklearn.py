#!/usr/bin/env python3
"""Independent upstream cross-verifier against `scikit-learn` GaussianProcessRegressor.

Runs offline in CI (`pip install numpy scipy scikit-learn`) and never leaks into the
published MoonBit package.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    ConstantKernel,
    DotProduct,
    ExpSineSquared,
    Matern,
    RBF,
    RationalQuadratic,
    WhiteKernel,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO = Path(__file__).resolve().parent.parent
CLI = REPO / "tools" / "gp.cjs"


def run_cli_json(args: list[str], stdin_bytes: bytes) -> dict:
    cp = subprocess.run(
        ["node", str(CLI), *args],
        cwd=str(REPO),
        input=stdin_bytes,
        capture_output=True,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"CLI failed ({cp.returncode}): {cp.stderr.decode('utf-8', 'replace')}")
    return json.loads(cp.stdout.decode("utf-8"))


def main() -> int:
    X = np.array([[0.0, 0.2], [0.4, -0.3], [0.8, 0.5], [1.2, -0.1], [1.6, 0.9], [2.0, 0.3]], dtype=np.float64)
    y = np.array([1.2, 0.4, -0.8, -1.5, 0.6, 2.3], dtype=np.float64)
    X_test = np.array([[0.2, 0.0], [1.0, 0.2], [1.8, 0.6]], dtype=np.float64)
    alpha = 1e-8

    cases = [
        ("Constant(1.5) * RBF(0.8) + White(0.02)", ConstantKernel(1.5) * RBF(0.8) + WhiteKernel(0.02), False),
        ("Constant(1.2) * RBF(0.5, 1.3) + White(0.01)", ConstantKernel(1.2) * RBF([0.5, 1.3]) + WhiteKernel(0.01), True),
        ("Constant(1.0) * Matern12(0.9) + White(0.02)", ConstantKernel(1.0) * Matern(0.9, nu=0.5) + WhiteKernel(0.02), False),
        ("Constant(1.3) * Matern32(0.6, 1.1) + White(0.02)", ConstantKernel(1.3) * Matern([0.6, 1.1], nu=1.5) + WhiteKernel(0.02), True),
        ("Constant(1.8) * Matern52(0.7, 1.4) + White(0.01)", ConstantKernel(1.8) * Matern([0.7, 1.4], nu=2.5) + WhiteKernel(0.01), False),
        ("Constant(1.1) * RationalQuadratic(0.9, 1.6) + White(0.02)", ConstantKernel(1.1) * RationalQuadratic(0.9, 1.6) + WhiteKernel(0.02), False),
        ("Constant(0.9) * Periodic(0.8, 1.7) + White(0.02)", ConstantKernel(0.9) * ExpSineSquared(0.8, 1.7) + WhiteKernel(0.02), False),
        ("DotProduct(1.1) + White(0.05)", DotProduct(1.1) + WhiteKernel(0.05), False),
    ]

    max_lml_err = 0.0
    max_grad_err = 0.0
    max_pred_err = 0.0
    max_cov_err = 0.0

    for spec, sk_kernel, norm_y in cases:
        payload = json.dumps({
            "kernel": spec,
            "alpha": alpha,
            "normalize_y": norm_y,
            "x": X.tolist(),
            "y": y.tolist(),
            "x_test": X_test.tolist(),
        }).encode("utf-8")

        gpr = GaussianProcessRegressor(kernel=sk_kernel, alpha=alpha, optimizer=None, normalize_y=norm_y)
        gpr.fit(X, y)
        sk_lml, sk_grad = gpr.log_marginal_likelihood(gpr.kernel_.theta, eval_gradient=True)
        sk_mean, sk_cov = gpr.predict(X_test, return_cov=True)

        mbt_lml = run_cli_json(["lml", "--stdin"], payload)
        mbt_pred = run_cli_json(["predict", "--stdin", "--no-opt", "--cov"], payload)

        e_lml = abs(mbt_lml["log_marginal_likelihood"] - float(sk_lml))
        e_grad = float(np.max(np.abs(np.array(mbt_lml["lml_grad"]) - sk_grad)))
        e_mean = float(np.max(np.abs(np.array(mbt_pred["mean"]) - sk_mean)))
        e_cov = float(np.max(np.abs(np.array(mbt_pred["covariance"]).reshape(3, 3) - sk_cov)))

        max_lml_err = max(max_lml_err, e_lml)
        max_grad_err = max(max_grad_err, e_grad)
        max_pred_err = max(max_pred_err, e_mean)
        max_cov_err = max(max_cov_err, e_cov)

        assert e_lml < 1e-11, f"{spec} LML drift vs sklearn: {e_lml}"
        assert e_grad < 1e-11, f"{spec} LML grad drift vs sklearn: {e_grad}"
        assert e_mean < 1e-11, f"{spec} pred mean drift vs sklearn: {e_mean}"
        assert e_cov < 1e-11, f"{spec} pred cov drift vs sklearn: {e_cov}"

    # Verify hyperparameter optimization quality on Forrester 1D vs sklearn L-BFGS-B
    forr_csv = (REPO / "examples" / "forrester_1d.csv").read_bytes()
    mbt_fit = run_cli_json(["fit", "--stdin"], forr_csv)
    X_f = np.array([[0.0], [0.1], [0.25], [0.4], [0.55], [0.7], [0.85], [1.0]], dtype=np.float64)
    y_f = np.array([
        3.027209981231713, 1.258380422460498, 0.2273243567064204, -0.1147775933731317,
        -1.564639252242341, -5.367978644156859, -2.523691562285469, 15.829731945972125,
    ])
    sk_opt = GaussianProcessRegressor(
        kernel=ConstantKernel(1.5, (1e-5, 1e5)) * Matern(0.28, (1e-5, 1e5), nu=2.5) + WhiteKernel(1e-4, (1e-8, 1e2)),
        alpha=1e-10,
        n_restarts_optimizer=3,
        random_state=42,
    ).fit(X_f, y_f)
    opt_lml_diff = abs(mbt_fit["model"]["log_marginal_likelihood"] - float(sk_opt.log_marginal_likelihood_value_))
    assert opt_lml_diff < 1e-2, f"Optimized LML diverged from sklearn: {opt_lml_diff}"

    print(
        f"[SKLEARN PASS] 8 kernel families verified vs scikit-learn | "
        f"lml_err={max_lml_err:.3e} grad_err={max_grad_err:.3e} "
        f"mean_err={max_pred_err:.3e} cov_err={max_cov_err:.3e} opt_lml_diff={opt_lml_diff:.3e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
