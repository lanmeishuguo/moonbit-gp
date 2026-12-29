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
    while idx < len(parts) and parts[idx] in ("k1", "k2"):
        prefixes.append(parts[idx])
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

    cases = [
        ("Constant(1.5) * RBF(0.8) + White(0.02)", ConstantKernel(1.5) * RBF(0.8) + WhiteKernel(0.02), False, X2, X2_test),
        ("Constant(1.2) * RBF(0.5, 1.3) + White(0.01)", ConstantKernel(1.2) * RBF([0.5, 1.3]) + WhiteKernel(0.01), True, X2, X2_test),
        ("Constant(1.0) * Matern12(0.9) + White(0.02)", ConstantKernel(1.0) * Matern(0.9, nu=0.5) + WhiteKernel(0.02), False, X2, X2_test),
        ("Constant(1.3) * Matern32(0.6, 1.1) + White(0.02)", ConstantKernel(1.3) * Matern([0.6, 1.1], nu=1.5) + WhiteKernel(0.02), True, X2, X2_test),
        ("Constant(1.8) * Matern52(0.7, 1.4) + White(0.01)", ConstantKernel(1.8) * Matern([0.7, 1.4], nu=2.5) + WhiteKernel(0.01), False, X2, X2_test),
        ("Constant(1.1) * RationalQuadratic(0.9, 1.6) + White(0.02)", ConstantKernel(1.1) * RationalQuadratic(0.9, 1.6) + WhiteKernel(0.02), False, X2, X2_test),
        ("Constant(0.9) * Periodic(0.8, 1.7) + White(0.02)", ConstantKernel(0.9) * ExpSineSquared(0.8, 1.7) + WhiteKernel(0.02), False, X1, X1_test),
        ("DotProduct(1.1) + White(0.05)", DotProduct(1.1) + WhiteKernel(0.05), False, X2, X2_test),
    ]

    max_lml_err = 0.0
    max_grad_err = 0.0
    max_pred_err = 0.0
    max_cov_err = 0.0

    for spec, sk_kernel, norm_y, X_case, X_test_case in cases:
        payload = json.dumps({
            "kernel": spec,
            "alpha": alpha,
            "normalize_y": norm_y,
            "x": X_case.tolist(),
            "y": y.tolist(),
            "x_test": X_test_case.tolist(),
        }).encode("utf-8")

        gpr = GaussianProcessRegressor(kernel=sk_kernel, alpha=alpha, optimizer=None, normalize_y=norm_y)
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

    print(
        f"[SKLEARN PASS] 8 kernel families verified vs scikit-learn | "
        f"lml_err={max_lml_err:.3e} grad_err={max_grad_err:.3e} "
        f"mean_err={max_pred_err:.3e} cov_err={max_cov_err:.3e} "
        f"mbt_opt_lml={mbt_opt_lml:.6f} sk_opt_lml={sk_opt_lml:.6f} opt_eval_err={opt_eval_err:.3e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
