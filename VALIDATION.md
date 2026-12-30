# Validation & Numerical Verification Report (`moonbit-gp` / `lanmeishuguo/gp@0.2.3`)

All measurements below were executed cleanly on `moonc v1.0.0-rc3+59b6157b9` (`moon 0.1.20261218`), Node.js `v24.18.0`, Python `3.13.9`, NumPy `2.5.1`, and SciPy `1.18.1` on Windows x64.

---

## 1. Toolchain, Static Safety & Test Suite Summary

| Gate | Command | Result |
|---|---|---|
| Compiler floor | `python tools/check-moonc-version.py` | **PASS** (`moonc v1.0.0-rc3+59b6157b9 >= 1.0.0-rc3`) |
| Formatting | `moon fmt --check` | **PASS** (0 diffs) |
| Frozen `.mbti` snapshot | `moon info --target wasm-gc` + `git diff -- '*.mbti'` | **PASS** (`// Generated file, DON'T EDIT IT`) |
| Multi-target type check | `moon check --target all --deny-warn` | **PASS** (0 warnings, 0 errors) |
| Unit + Doc tests (`js`, debug & `--release`) | `moon test --target js [--release] --deny-warn` | **PASS** (`92 / 92`, incl. 8 `README.mbt.md` `mbt check`) |
| Unit + Doc tests (`wasm-gc`, debug & `--release`) | `moon test --target wasm-gc [--release] --deny-warn` | **PASS** (`92 / 92`, incl. 8 `README.mbt.md` `mbt check`) |
| Unit + Doc tests (`native`, debug & `--release`) | `moon test --target native [--release] --deny-warn` | **PASS** (`92 / 92`, incl. 8 `README.mbt.md` `mbt check`) |
| Static safety scan | Non-test `*.mbt` grep for `.unwrap(`, `panic(`, `abort(`, `todo(`, `Err(_) => ()`, `_ => ()` | **PASS** (`0` violations) |
| Verbatim OSI `LICENSE` | `verify_osi_license.py --strict-lf` | **PASS** (`11,358 B`, LF, SHA-256 `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`) |
| Package & mutant gate | `python tools/ci-package.py` | **PASS** (real zip valid + **9 / 9** adversarial mutants rejected) |
| CLI contract tests | `python tools/ci-consumers.py` | **PASS** (**40 / 40** subprocess tests across all exit codes `0`/`2`/`3`) |
| Public consumer | `python tools/ci-public-consumer.py` | **PASS** (`js`, `wasm-gc`, `native` bit-for-bit identical) |

---

## 2. Independent NumPy / SciPy Oracle Verification (`verification/verify_oracle.py`)

`verification/verify_oracle.py` independently computes every mathematical equation in Python 3 + NumPy + SciPy without sharing any code with MoonBit, then compares outputs directly against the compiled `moonbit-gp` CLI and Release `cmd/audit_suite` binaries:

| Verification Domain | Test Coverage | Max Measured Abs Error | Tolerance | Status |
|---|---|---:|---:|---|
| Kernel Gram $K(X,X)$ & analytical $\partial K/\partial\log\theta_p$ | All 9 primitive kernels (iso + ARD) + `ExpKernel` polynomial (`DotProduct^2`) + 8-param composite (15 cases) | **`8.882e-16`** | `1.0e-12` | PASS |
| Cholesky LML, analytical $\nabla_{\log\theta}\text{LML}$, posterior $\mu_*/\sigma_*/\Sigma_*$, exact LOOCV | `examples/forrester_1d.csv` vs `scipy.linalg.cho_factor` / `cho_solve` | **`2.501e-12`** | `1.0e-11` | PASS |
| Bayesian Optimization acquisitions (`EI`, `LogEI`, `LogEI` deep tail $z=-30$, `UCB`, `PI`) | vs `scipy.stats.norm` & asymptotic tail expansion | **`2.842e-13`** | `1.0e-11` | PASS |
| Upstream `scikit-learn` cross-verifier (`verification/verify_sklearn.py`) | 10 kernel/heteroscedastic cases (`Exponentiation`, `alpha_per_sample`, `normalize_y=False/True`) + Forrester L-BFGS-B + real 60×60 NOAA Mauna Loa CO₂ (Ubuntu CI) | LML **`1.727e-12`**, grad **`1.580e-11`**, mean **`9.663e-13`**, cov **`4.768e-12`**, $R^2$ **`7.327e-15`**, opt eval **`0.000e+00`** | `1.0e-10` | PASS |

---

## 3. Three-Backend Cross-Parity (`js` vs `wasm-gc` vs `native`)

Executing Release builds of `cmd/audit_suite` across Node.js (`js`), `moonrun` (`wasm-gc`), and compiled native binary (`native`) across 18 numerical outputs (`fixed_lml`, `fixed_lml_grad`, `pred_mean`, `pred_std`, `pred_cov`, `loo_mean`, `loo_var`, `loo_rmse`, `loo_nlpd`, `opt_lml`, `bo_forrester_best_y`, `unit_invariance_drift`, `utf16_invariance_drift`, and all 5 acquisitions):

| Metric | `js` | `wasm-gc` | `native` | Max 3-Backend Drift |
|---|---:|---:|---:|---:|
| `fixed_lml` | `-355.61958863417516` | `-355.61958863417516` | `-355.61958863417516` | **`0.000e+00`** |
| `opt_lml` | `-23.03978329555315` | `-23.03978329555315` | `-23.03978329555315` | **`0.000e+00`** |
| `loo_rmse` | `6.577081592032234` | `6.577081592032234` | `6.577081592032234` | **`0.000e+00`** |
| `bo_forrester_best_y` | `-6.020740044484252` | `-6.020740044484252` | `-6.020740044484252` | **`0.000e+00`** |
| `acq_log_ei_tail_z_minus30` | `-457.72465376059796` | `-457.72465376059796` | `-457.72465376059796` | **`0.000e+00`** |
| Overall across all 18 metrics | PASS | PASS | PASS | **`0.000e+00`** |

---

## 4. Physical Unit-Scaling & Multi-Encoding Invariance

| Invariance Twin Pair | Command / Check | `lml_diff` | `max_pred_mean_diff` | `max_pred_std_diff` | Status |
|---|---|---:|---:|---:|---|
| `examples/forrester_1d.csv` (`m`, `v`) vs `examples/forrester_1d_mm_mv.csv` (`mm`, `mv`) | `tools/gp.cjs diff --no-opt --tol 1e-12` | **`2.842e-13`** | **`1.421e-14`** | **`1.115e-14`** | PASS |
| `examples/forrester_1d.csv` (UTF-8) vs `examples/forrester_1d_utf16le.csv` (UTF-16 LE BOM) | `tools/gp.cjs diff --no-opt --tol 1e-15` | **`0.000e+00`** | **`0.000e+00`** | **`0.000e+00`** | PASS |
| UTF-8 vs UTF-8 BOM vs UTF-16 LE BOM vs UTF-16 BE BOM (including 4-byte surrogate pairs) | `gp_test.mbt` + `tools/ci-consumers.py` | **`0.000e+00`** | **`0.000e+00`** | **`0.000e+00`** | PASS |

Fail-closed encoding, JSON & directive tests confirm immediate rejection (exit `2` / `Err(...)`) for: overlong UTF-8 (`0xC0 0xAF`), UTF-8 surrogate code points (`0xED 0xA0 0x80`), NUL bytes (`0x00`), odd-length UTF-16 streams, lone high/low UTF-16 surrogates, UTF-32 BOM, payloads exceeding `16 MiB`, unknown `# X_UNIT:` / `# Y_UNIT:` units, unrecognized uppercase CSV directives (`# UNIT:`, `# MODE:`), and unknown top-level JSON fields (`"x_units"`, `"mode"`). Heteroscedastic `# ALPHA_PER_SAMPLE:` variances automatically scale by $y_{\text{scale}}^2$ under physical unit conversions (`v` vs `mv`).

---

## 5. P0-5 Negative-Control Tamper-Detection Verification

All 7 negative controls prove `audit_gp` and `audit_bo` never suffer from self-consistent audit illusions:

| Control # | Injected Tamper | Failing Audit Check | `certified` | CLI Exit (`audit`) |
|---|---|---|---:|---:|
| 1 | `chol_l[0] += 1e-3` | `cholesky_reconstruction` | `false` | `3` |
| 2 | `alpha_vec[1] += 1e-3` | `linear_solve_residual` | `false` | `3` |
| 3 | `log_marginal_likelihood += 1e-3` (`--tamper-lml`) | `lml_independent_recompute` | `false` | `3` |
| 4 | `lml_grad[0] += 1e-2` | `grad_central_finite_diff` | `false` | `3` |
| 5 | `BoResult.best_y -= 0.5` or `best_x` out of bounds | `incumbent_and_regret_consistency` / `all_points_within_bounds` | `false` | `3` |
| 6 | Non-positive `chol_l` diagonal or `NaN` in `y_train` | `finite_and_valid_state` | `false` | `3` |
| 7 | Tampered heteroscedastic `alpha_per_sample[0]` | `cholesky_reconstruction` / `linear_solve_residual` | `false` | `3` |

### Real-World Public-Domain Scientific Validation (`examples/noaa_mauna_loa_co2.csv`, NOAA GML 17 U.S.C. § 105)

Fitted on 60 real bi-monthly NOAA Mauna Loa CO₂ observations (`2016.0417`–`2025.8750`) with authentic per-sample uncertainties (`unc²` via `# ALPHA_PER_SAMPLE:`) and evaluated out-of-sample on all 6 real `2026` bi-monthly observations:

- Learned seasonal periodicity: **`1.0012` years** (automatically recovered from `Constant*RBF + Constant*Periodic + Constant*RationalQuadratic + White`).
- Out-of-sample `2026` forecast: **6 / 6 (100%)** real NOAA readings fall inside the 95% credible band (`RMSE = 0.76 ppm`).
- `audit_gp` certification: **`certified = true`** (`chol_recon_error = 2.01e-16`, `train_solve_residual = 2.90e-17`, `loocv_identity_error = 2.08e-13`).

---

## 6. Bayesian Optimization Benchmarks (`n_init=6`, `n_iter=12`, `LogEI(0.01)`, `seed=42`)

| Benchmark | Domain | Global Optimum $f^*$ | Initial Best | Final Best (`18` evals) | Regret Reduction | `audit_bo` |
|---|---|---:|---:|---:|---:|---|
| `forrester` (1D) | $[0, 1]$ | `-6.020740` | `-5.993277` | **`-6.020687`** | `0.027410` | PASS |
| `branin` (2D) | $[-5, 10] \times [0, 15]$ | `0.397887` | `7.022612` | **`0.689612`** | `6.333001` | PASS |
| `himmelblau` (2D) | $[-5, 5]^2$ | `0.000000` | `48.217250` | **`3.691195`** | `44.526056` | PASS |
| `hartmann3d` (3D) | $[0, 1]^3$ | `-3.862782` | `-3.277999` | **`-3.849411`** | `0.571412` | PASS |

---

## 7. Release Performance Benchmark (`tools/bench_perf.py`, 5-run median)

Workload: `cmd/audit_suite` Release binary (executes SI/mm/UTF-16 byte parsing, fixed & multi-start L-BFGS-B GP fits, posterior covariance, closed-form LOOCV, closed-loop Forrester BO, 5 acquisitions, and 5 P0-5 tamper controls):

| Backend | Median (5 runs) | Min | Max | Artifact Size | Relative Speedup vs JS |
|---|---:|---:|---:|---:|---:|
| `js` (Node v24.18.0) | `118.28 ms` | `116.84 ms` | `123.52 ms` | `789,385 B` | `1.00×` |
| `wasm-gc` (`moonrun`) | **`58.29 ms`** | `57.03 ms` | `59.87 ms` | **`218,383 B`** | **`2.03×`** |
| `native` (native exe) | **`27.36 ms`** | `26.90 ms` | `27.47 ms` | `493,568 B` | **`4.32×`** |

---

## 8. Conformance Boundary: In-Spec Core vs Out-of-Spec Non-Goals

- **In-Spec Core Scope (Implemented & Verified)**: Dense exact Cholesky GPR ($O(N^3)$), all 9 composable kernels with exact analytical log-hyperparameter gradients, isotropic & ARD lengthscales, box-constrained Projected L-BFGS-B with multi-start restarts, target standardization (`normalize_y`), full posterior covariance & deterministic sampling, exact closed-form LOOCV (Eq. 5.12), Bayesian Optimization (`EI`, `LogEI`, `UCB`, `PI`, `Thompson`, batch `q-EI` Kriging Believer), strict UTF-8/UTF-16 byte decoding with SI unit invariance, independent audit certificates, and offline SVG/HTML5 rendering.
- **Out-of-Spec Non-Goals (Explicitly Deferred)**: Inducing-point sparse/variational GPs (SVGP/FITC/KISS-GP), non-Gaussian classification likelihoods (Laplace/EP/MCMC), deep neural kernels, multi-objective hypervolume acquisitions (qEHVI), and interactive GUI servers.
