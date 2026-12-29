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
    Exponentiation,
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


def expand_sklearn_hyperparam_names(kernel) -> list[str]:
    names: list[str] = []
    for hp in kernel.hyperparameters:
        if hp.fixed:
            continue
        if hp.n_elements == 1:
            names.append(hp.name)
        else:
            for idx in range(hp.n_elements):
                names.append(f"{hp.name}_{idx}")
    return names


def canonical_mbt_param_name(name: str) -> str:
    parts = name.split(".")
    prefixes: list[str] = []
    idx = 0
    while idx < len(parts) and parts[idx] in ("k1", "k2", "exp"):
        prefixes.append("kernel" if parts[idx] == "exp" else parts[idx])
        idx += 1
    rem = parts[idx:]
    if len(rem) == 2 and rem[0] == "constant" and rem[1] == "value":
        leaf = "constant_value"
    elif len(rem) == 2:
        leaf = rem[1]
    else:
        leaf = "_".join(rem)
    return "__".join([*prefixes, leaf])


def align_sklearn_grad(kernel, sk_grad: np.ndarray, mbt_names: list[str]) -> np.ndarray:
    sk_names = expand_sklearn_hyperparam_names(kernel)
    assert len(sk_names) == len(sk_grad), f"sklearn name/grad length mismatch: {sk_names} vs {len(sk_grad)}"
    sk_map = dict(zip(sk_names, [float(v) for v in sk_grad]))
    canon_mbt = [canonical_mbt_param_name(n) for n in mbt_names]
    assert len(canon_mbt) == len(sk_names) and set(canon_mbt) == set(sk_map.keys()), (
        f"Hyperparameter name mismatch: mbt={canon_mbt} vs sklearn={sk_names}"
    )
    return np.array([sk_map[c] for c in canon_mbt], dtype=np.float64)


def main() -> int:
    X2 = np.array([[0.0, 0.2], [0.4, -0.3], [0.8, 0.5], [1.2, -0.1], [1.6, 0.9], [2.0, 0.3]], dtype=np.float64)
    X2_test = np.array([[0.2, 0.0], [1.0, 0.2], [1.8, 0.6]], dtype=np.float64)
    # ExpSineSquared (Periodic) is strictly positive-definite on 1D inputs (S^1 embedding)
    X1 = np.array([[0.0], [0.3], [0.7], [1.1], [1.5], [1.9]], dtype=np.float64)
    X1_test = np.array([[0.15], [0.95], [1.75]], dtype=np.float64)
    y = np.array([1.2, 0.4, -0.8, -1.5, 0.6, 2.3], dtype=np.float64)
    alpha = 1e-8

    het_alpha = [0.005, 0.04, 0.01, 0.08, 0.02, 0.03]
    cases = [
        ("Constant(1.5) * RBF(0.8) + White(0.02)", ConstantKernel(1.5) * RBF(0.8) + WhiteKernel(0.02), False, X2, X2_test, alpha),
        ("Constant(1.2) * RBF(0.5, 1.3) + White(0.01)", ConstantKernel(1.2) * RBF([0.5, 1.3]) + WhiteKernel(0.01), True, X2, X2_test, alpha),
        ("Constant(1.0) * Matern12(0.9) + White(0.02)", ConstantKernel(1.0) * Matern(0.9, nu=0.5) + WhiteKernel(0.02), False, X2, X2_test, alpha),
        ("Constant(1.3) * Matern32(0.6, 1.1) + White(0.02)", ConstantKernel(1.3) * Matern([0.6, 1.1], nu=1.5) + WhiteKernel(0.02), True, X2, X2_test, alpha),
        ("Constant(1.8) * Matern52(0.7, 1.4) + White(0.01)", ConstantKernel(1.8) * Matern([0.7, 1.4], nu=2.5) + WhiteKernel(0.01), False, X2, X2_test, alpha),
        ("Constant(1.1) * RationalQuadratic(0.9, 1.6) + White(0.02)", ConstantKernel(1.1) * RationalQuadratic(0.9, 1.6) + WhiteKernel(0.02), False, X2, X2_test, alpha),
        ("Constant(0.9) * Periodic(0.8, 1.7) + White(0.02)", ConstantKernel(0.9) * ExpSineSquared(0.8, 1.7) + WhiteKernel(0.02), False, X1, X1_test, alpha),
        ("DotProduct(1.1) + White(0.05)", DotProduct(1.1) + WhiteKernel(0.05), False, X2, X2_test, alpha),
        ("Constant(1.2) * DotProduct(1.1) ^ 2 + White(0.05)", ConstantKernel(1.2) * Exponentiation(DotProduct(1.1), 2) + WhiteKernel(0.05), False, X2, X2_test, alpha),
        ("Constant(1.5) * Matern52(0.7, 1.2)", ConstantKernel(1.5) * Matern([0.7, 1.2], nu=2.5), False, X2, X2_test, het_alpha),
    ]

    max_lml_err = 0.0
    max_grad_err = 0.0
    max_pred_err = 0.0
    max_cov_err = 0.0

    for spec, sk_kernel, norm_y, X_case, X_test_case, case_alpha in cases:
        payload = json.dumps({
            "kernel": spec,
            "alpha": case_alpha,
            "normalize_y": norm_y,
            "x": X_case.tolist(),
            "y": y.tolist(),
            "x_test": X_test_case.tolist(),
        }).encode("utf-8")

        sk_alpha = np.array(case_alpha, dtype=np.float64) if isinstance(case_alpha, list) else case_alpha
        gpr = GaussianProcessRegressor(kernel=sk_kernel, alpha=sk_alpha, optimizer=None, normalize_y=norm_y)
        gpr.fit(X_case, y)
        sk_lml, sk_grad = gpr.log_marginal_likelihood(gpr.kernel_.theta, eval_gradient=True)
        sk_mean, sk_cov = gpr.predict(X_test_case, return_cov=True)

        mbt_lml = run_cli_json(["lml", "--stdin"], payload)
        mbt_pred = run_cli_json(["predict", "--stdin", "--no-opt", "--cov"], payload)

        sk_grad_aligned = align_sklearn_grad(gpr.kernel_, sk_grad, mbt_lml["param_names"])

        e_lml = abs(mbt_lml["log_marginal_likelihood"] - float(sk_lml))
        e_grad = float(np.max(np.abs(np.array(mbt_lml["lml_grad"]) - sk_grad_aligned)))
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

    # Verify hyperparameter optimization quality & exact LML evaluation parity on Forrester 1D vs sklearn L-BFGS-B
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
    mbt_opt_lml = float(mbt_fit["model"]["log_marginal_likelihood"])
    sk_opt_lml = float(sk_opt.log_marginal_likelihood_value_)
    assert mbt_opt_lml >= sk_opt_lml - 1e-2, (
        f"moonbit-gp optimized LML ({mbt_opt_lml}) worse than sklearn ({sk_opt_lml})"
    )
    sk_lml_at_mbt = float(sk_opt.log_marginal_likelihood(np.array(mbt_fit["model"]["log_theta"], dtype=np.float64)))
    opt_eval_err = abs(mbt_opt_lml - sk_lml_at_mbt)
    assert opt_eval_err < 1e-11, f"LML evaluation mismatch at moonbit-gp optimum vs sklearn: {opt_eval_err}"

    # Verify real public-domain NOAA Mauna Loa CO2 (2016-2025 -> 2026 forecast) against sklearn
    noaa_bytes = (REPO / "examples" / "noaa_mauna_loa_co2.csv").read_bytes()
    noaa_txt = noaa_bytes.decode("utf-8")
    noaa_x, noaa_y, noaa_x_test, noaa_y_test, noaa_alpha_ps = [], [], [], [], []
    for ln in noaa_txt.splitlines():
        s = ln.strip()
        if s.startswith("# TEST:"):
            noaa_x_test.append([float(s.split(":", 1)[1].strip())])
        elif s.startswith("# TEST_Y:"):
            noaa_y_test = [float(v.strip()) for v in s.split(":", 1)[1].split(",")]
        elif s.startswith("# ALPHA_PER_SAMPLE:"):
            noaa_alpha_ps = [float(v.strip()) for v in s.split(":", 1)[1].split(",")]
        elif s and not s.startswith("#") and not s.startswith("years_since_2016"):
            a, b = s.split(",")
            noaa_x.append([float(a)])
            noaa_y.append(float(b))
    X_noaa = np.array(noaa_x, dtype=np.float64)
    y_noaa = np.array(noaa_y, dtype=np.float64)
    X_noaa_te = np.array(noaa_x_test, dtype=np.float64)
    y_noaa_te = np.array(noaa_y_test, dtype=np.float64)
    noaa_alpha = 1e-8 + np.array(noaa_alpha_ps, dtype=np.float64)
    sk_noaa_k = (
        ConstantKernel(100.0) * RBF(10.0)
        + ConstantKernel(5.0) * ExpSineSquared(1.0, 1.0)
        + ConstantKernel(1.0) * RationalQuadratic(2.0, 1.0)
        + WhiteKernel(0.05)
    )
    sk_noaa = GaussianProcessRegressor(kernel=sk_noaa_k, alpha=noaa_alpha, optimizer=None, normalize_y=True).fit(X_noaa, y_noaa)
    sk_noaa_lml, sk_noaa_grad = sk_noaa.log_marginal_likelihood(sk_noaa.kernel_.theta, eval_gradient=True)
    sk_noaa_mean, sk_noaa_cov = sk_noaa.predict(X_noaa_te, return_cov=True)
    sk_noaa_r2 = float(sk_noaa.score(X_noaa_te, y_noaa_te))
    mbt_noaa_lml = run_cli_json(["lml", "--stdin"], noaa_bytes)
    mbt_noaa_pred = run_cli_json(["predict", "--stdin", "--no-opt", "--cov"], noaa_bytes)
    mbt_noaa_eval_fixed = run_cli_json(["eval", "--stdin", "--no-opt"], noaa_bytes)
    mbt_noaa_eval_opt = run_cli_json(["eval", "--stdin"], noaa_bytes)
    noaa_lml_err = abs(mbt_noaa_lml["log_marginal_likelihood"] - float(sk_noaa_lml))
    noaa_grad_err = float(np.max(np.abs(np.array(mbt_noaa_lml["lml_grad"]) - align_sklearn_grad(sk_noaa.kernel_, sk_noaa_grad, mbt_noaa_lml["param_names"]))))
    noaa_mean_err = float(np.max(np.abs(np.array(mbt_noaa_pred["mean"]) - sk_noaa_mean)))
    noaa_cov_err = float(np.max(np.abs(np.array(mbt_noaa_pred["covariance"]).reshape(6, 6) - sk_noaa_cov)))
    noaa_r2_err = abs(mbt_noaa_eval_fixed["r2"] - sk_noaa_r2)
    assert noaa_lml_err < 1e-11 and noaa_grad_err < 1e-10 and noaa_mean_err < 1e-11 and noaa_cov_err < 1e-11 and noaa_r2_err < 1e-11, (
        f"NOAA Mauna Loa drift vs sklearn: lml={noaa_lml_err}, grad={noaa_grad_err}, mean={noaa_mean_err}, cov={noaa_cov_err}, r2={noaa_r2_err}"
    )
    assert mbt_noaa_eval_opt["coverage95"] == 1.0 and mbt_noaa_eval_opt["rmse"] < 1.0, (
        f"NOAA 2026 optimized forecast check failed: {mbt_noaa_eval_opt}"
    )

    print(
        f"[SKLEARN PASS] {len(cases)} kernel/heteroscedastic cases + NOAA Mauna Loa CO2 verified vs scikit-learn | "
        f"lml_err={max(max_lml_err, noaa_lml_err):.3e} grad_err={max(max_grad_err, noaa_grad_err):.3e} "
        f"mean_err={max(max_pred_err, noaa_mean_err):.3e} cov_err={max(max_cov_err, noaa_cov_err):.3e} "
        f"r2_err={noaa_r2_err:.3e} noaa2026_rmse={mbt_noaa_eval_opt['rmse']:.4f} cov95={mbt_noaa_eval_opt['coverage95']:.2f} "
        f"mbt_opt_lml={mbt_opt_lml:.6f} sk_opt_lml={sk_opt_lml:.6f} opt_eval_err={opt_eval_err:.3e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
