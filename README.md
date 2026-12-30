# `moonbit-gp` (`lanmeishuguo/gp`)

[![Mooncakes](https://img.shields.io/badge/mooncakes.io-lanmeishuguo%2Fgp-orange.svg)](https://mooncakes.io/docs/lanmeishuguo/gp)
[![CI](https://github.com/lanmeishuguo/moonbit-gp/actions/workflows/ci.yml/badge.svg)](https://github.com/lanmeishuguo/moonbit-gp/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](./LICENSE)
[![MoonBit](https://img.shields.io/badge/moonc-%E2%89%A51.0.0--rc3-purple.svg)](./moon.mod)
[![Targets](https://img.shields.io/badge/targets-js%20%7C%20wasm--gc%20%7C%20native-success.svg)](./.github/workflows/ci.yml)

> **Install from `mooncakes.io`**: `moon add lanmeishuguo/gp@0.2.3` ([`https://mooncakes.io/docs/lanmeishuguo/gp`](https://mooncakes.io/docs/lanmeishuguo/gp)) — requires `moonc >= 1.0.0-rc3`.

Clean-room, zero-FFI pure MoonBit library and CLI for **Gaussian Process Regression (GPR)** and **Bayesian Optimization (BO)**, inspired by the mathematical specifications of [`scikit-learn`](https://github.com/scikit-learn/scikit-learn) (`sklearn.gaussian_process`, BSD-3-Clause) and Rasmussen & Williams (*Gaussian Processes for Machine Learning*, 2006).

Runs identically across **`js`**, **`wasm-gc`**, and **`native`** with **`0.000e+00`** cross-backend numerical drift, zero third-party runtime dependencies, strict fail-closed UTF-8/UTF-16 decoding, physical unit-scaling invariance, independent numerical audit certificates, and offline SVG/HTML5 diagnostics.

---

## Feature Matrix

| Domain | Implemented Features | Verified Status |
|---|---|---|
| **Kernel Algebra** | 9 primitives (`RBF`, `Matern12`/`32`/`52` iso & ARD, `RationalQuadratic`, `Periodic`, `DotProduct`, `Constant`, `White`) + `+`, `*`, `^` (`ExpKernel`) + exact analytical $\partial K/\partial\log\theta$ | NumPy 15-case max err `8.882e-16` |
| **GPR & Optimization** | Adaptive-jitter Cholesky, scalar `alpha` & heteroscedastic `alpha_per_sample`, exact LML + analytical gradient, multi-start Projected L-BFGS-B (`lo == hi` locking), full covariance, `gpr_sample_prior`/`posterior`, `gpr_update`, `gpr_evaluate`, exact closed-form LOOCV | SciPy max err `2.501e-12`; `scikit-learn` NOAA CO₂ $R^2$ err `7.327e-15` |
| **Bayesian Optimization** | `EI`, numerically stable `LogEI` (Ament 2023 Mills CF, finite at $z=-100$), `UCB`, `PI`, Thompson Sampling, parallel Batch `q-EI` (Kriging Believer), 4 benchmark suites | `scipy.stats.norm` max err `2.842e-13`; 4/4 benchmarks certified |
| **Fail-Closed I/O** | Pure-MoonBit UTF-8 / UTF-8 BOM / UTF-16 LE & BE BOM (`16 MiB` cap), SI physical unit scaling (incl. `y_scale^2` variance scaling), allowlisted CSV directives & JSON keys | Unit drift `2.842e-13`; UTF-16 drift `0.000e+00` |
| **Audit, CLI & Charts** | Independent `audit_gp` / `audit_bo` (7/7 P0-5 tamper controls caught), offline SVG/HTML5 diagnostic exports, 12-subcommand CLI (`tools/gp.cjs`), 4 multi-backend `cmd/*` binaries | 92 tests × 3 targets (debug + `--release`), 40 CLI tests, `0.000e+00` backend drift |

---

## Highlights & Engineering Guarantees

- **Composable Kernel Algebra with Exact Analytical Gradients (`kernel.mbt`)**:
  9 covariance kernels (`RBF`, `Matern12`, `Matern32`, `Matern52` — all supporting isotropic & ARD anisotropic lengthscales — plus `RationalQuadratic`, `Periodic`/`ExpSineSquared`, `DotProduct`, `ConstantKernel`, and `WhiteKernel`) combined freely with `SumKernel` (`+`), `ProductKernel` (`*`), and `ExpKernel` (`^` / `**`, mirroring `scikit-learn` `Exponentiation` for polynomial kernels). Exact log-hyperparameter gradients $\partial K / \partial \log \theta_p$ verified against NumPy across 15 cases to **`8.882e-16`**.
- **Numerically Stable Cholesky Inference, Heteroscedastic Noise, L-BFGS-B & Closed-Form LOOCV (`gpr.mbt`, `optimize.mbt`)**:
  Exact Cholesky decomposition with adaptive jitter diagnostics, scalar `alpha` AND heteroscedastic per-sample observation variance `alpha_per_sample`, exact Log Marginal Likelihood (LML) and analytical gradient $\nabla_{\log\theta}\log p(y\mid X,\theta)$, multi-start box-constrained **Projected L-BFGS-B** (including fixed-parameter `lo == hi` locking), full posterior covariance, prior & posterior deterministic sampling (`gpr_sample_prior`, `gpr_sample_posterior`), held-out calibration metrics (`gpr_evaluate`: RMSE/MAE/$R^2$/NLPD/95% CI coverage), online incremental conditioning (`gpr_update`), and exact $O(N^3)$ closed-form **Leave-One-Out Cross-Validation (LOOCV)** via Rasmussen & Williams Eq. 5.12 (verified against SciPy to **`2.501e-12`**).
- **Bayesian Optimization Engine (`bo.mbt`)**:
  Closed-form **`EI`**, numerically stable **`LogEI`** (Ament et al. 2023, evaluated via an exact cancellation-free Mills continued fraction that remains finite and monotonic even at $z = -100$), **`UCB`**, **`PI`**, deterministic **Thompson Sampling**, and parallel **Batch `q-EI` (Kriging Believer)**. Verified on Forrester 1D, Branin-Hoo 2D, Himmelblau 2D, and Hartmann 3D.
- **Fail-Closed Real-World I/O & Unit/Encoding Invariance (`encoding.mbt`, `parser.mbt`)**:
  Pure-MoonBit strict `Bytes` decoder supporting UTF-8, UTF-8 BOM, UTF-16 LE BOM, and UTF-16 BE BOM under a hard `16 MiB` (`MAX_INPUT_BYTES`) cap — failing closed on overlong UTF-8, lone surrogates, odd-length UTF-16, UTF-32 BOM, NUL bytes, unknown `# DIRECTIVE:` headers, and unknown top-level JSON fields. Physical `# X_UNIT:` / `# Y_UNIT:` / `# X_SCALE:` / `# Y_SCALE:` directives normalize into canonical SI coordinates — including scaling heteroscedastic `# ALPHA_PER_SAMPLE:` variances by $y_{\text{scale}}^2$ (`m/v` vs `mm/mv` drift **`2.842e-13`**; UTF-8 vs UTF-16 LE BOM drift **`0.000e+00`**).
- **Independent Audit Certificates & P0-5 Tamper Detection (`audit.mbt`)**:
  `audit_gp` and `audit_bo` independently verify Cholesky reconstruction $\|L L^T - (K+\alpha I)\|_F$, Higham/LAPACK linear-solve backward error, LML recomputation, analytical vs finite-difference gradients, naive leave-one-out vs closed-form LOOCV identity, and Jacobi minimum eigenvalues of posterior covariance $\Sigma_*$ — catching all 6 P0-5 numerical tamper controls fail-closed.
- **Zero Static Safety Violations**:
  Across all non-test `.mbt` files: `0` `.unwrap()`, `0` `panic()`, `0` `abort()`, `0` `todo()`, `0` `Err(_) => ()`, and `0` `_ => ()` wildcard ignores. Compiles with `--deny-warn` across all 3 backends on `moonc v1.0.0-rc3+59b6157b9`.

---

## Repository Architecture

```text
moonbit-gp/
├── moon.mod / moon.pkg / pkg.generated.mbti  # MoonBit 1.0 module manifest & frozen API
├── errors.mbt                                # Fail-closed GpError hierarchy
├── math_util.mbt                             # Cholesky, Jacobi eigensolver, erfc/erfcx, Mills LogEI, SplitMix64, Halton
├── encoding.mbt                              # Pure-MoonBit strict UTF-8 / UTF-16 LE/BE BOM decoder (16 MiB cap)
├── kernel.mbt                                # 9 kernels + Sum/Product/ExpKernel + exact analytical dK/d(log theta)
├── optimize.mbt                              # Box-constrained Projected L-BFGS-B with Armijo line search
├── gpr.mbt                                   # Cholesky GP fit, LML+grad, predict, prior/posterior sampling, eval, update, LOOCV
├── bo.mbt                                    # EI, LogEI, UCB, PI, Thompson, Kriging Believer q-EI, 4 BO benchmarks
├── parser.mbt                                # Strict CSV/JSON & kernel expression parser with SI unit normalization
├── audit.mbt                                 # Independent audit_gp / audit_bo certificates (P0-5 tamper-proof)
├── svg.mbt / report.mbt / gp.mbt             # Offline SVG/HTML5 diagnostic renderers & versioned JSON serializers
├── cmd/{main,audit_suite,render_svg,render_html}/  # 4 multi-backend Release executables
├── js/                                       # MoonBit CJS foreign_library (#export_name) for Node.js CLI
├── tools/
│   ├── gp.cjs                                # Production CLI (12 subcommands, --stdin, --out, --exclusive, exit 0/2/3)
│   ├── check-moonc-version.py                # Enforces moonc >= 1.0.0-rc3 floor
│   ├── verify-package.py / ci-package.py     # Package archive verification + 9/9 adversarial mutant gate
│   ├── ci-consumers.py                       # 40 CLI subprocess contract tests
│   ├── ci-public-consumer.py                 # Standalone consumer verification across js/wasm-gc/native
│   └── bench_perf.py                         # 5-run median Release benchmark across 3 backends
├── examples/                                 # 8 CSV/JSON/UTF-16 fixtures + standalone public_consumer/
└── verification/                             # Offline NumPy/SciPy (verify_oracle.py) & scikit-learn (verify_sklearn.py)
```

---

## Composable Kernel Algebra Reference

All kernels support recursive composition via `+` (`SumKernel`) and `*` (`ProductKernel`), log-space hyperparameter vectorization $\theta = \ln \text{params}$, and exact analytical gradients $\frac{\partial K(X,X)}{\partial \log \theta_p}$:

| Kernel | Formula $k(x, x')$ | Hyperparameters ($\theta = \ln p$) | ARD Support | Parser Syntax |
|---|---|---|---|---|
| `RBF` | $\exp(-\frac{1}{2} r^2)$ | $\ell$ or $(\ell_1,\dots,\ell_D)$ | Yes | `RBF(0.5)` / `RBF(0.5, 1.2)` |
| `Matern12` | $\exp(-r)$ | $\ell$ or $(\ell_1,\dots,\ell_D)$ | Yes | `Matern12(0.8)` |
| `Matern32` | $(1 + \sqrt{3} r)\exp(-\sqrt{3} r)$ | $\ell$ or $(\ell_1,\dots,\ell_D)$ | Yes | `Matern32(0.5, 1.0)` |
| `Matern52` | $(1 + \sqrt{5} r + \frac{5}{3} r^2)\exp(-\sqrt{5} r)$ | $\ell$ or $(\ell_1,\dots,\ell_D)$ | Yes | `Matern52(0.3)` |
| `RationalQuadratic` | $(1 + \frac{\|x-x'\|^2}{2\alpha \ell^2})^{-\alpha}$ | $(\ell, \alpha)$ | Isotropic | `RationalQuadratic(0.9, 1.5)` |
| `Periodic` | $\exp(-2\sin^2(\pi\|x-x'\|/p)/\ell^2)$ | $(\ell, p)$ | Isotropic | `Periodic(0.8, 1.0)` |
| `DotProduct` | $\sigma_0^2 + x \cdot x'$ | $\sigma_0$ | N/A | `DotProduct(1.0)` |
| `ConstantKernel` | $c$ | $c$ | Scalar | `Constant(1.5)` |
| `WhiteKernel` | $\sigma_w^2 \delta_{ij}$ (self-covariance diagonal only) | $\sigma_w^2$ | Scalar | `White(1e-4)` |
| `SumKernel` | $k_1(x,x') + k_2(x,x')$ | Concatenated | Recursive | `k1 + k2` |
| `ProductKernel` | $k_1(x,x') \cdot k_2(x,x')$ | Concatenated | Recursive | `k1 * k2` |
| `ExpKernel` | $(k(x,x'))^p$ ($p > 0$) | Inner params | Recursive | `k ^ 2` / `k ** 2` |

where $r = \sqrt{\sum_{d=1}^D ((x_d - x'_d)/\ell_d)^2}$.

---

## Quickstart & Local Integration

> **Published on `mooncakes.io`**: [`lanmeishuguo/gp@0.2.3`](https://mooncakes.io/docs/lanmeishuguo/gp) — install with `moon add lanmeishuguo/gp@0.2.3` (verified live across `js`, `wasm-gc`, and `native`, or consume locally via a MoonBit 1.0 `moon.work` workspace as in [examples/public_consumer/](./examples/public_consumer/)). Continuous verification runs on [GitHub Actions CI](https://github.com/lanmeishuguo/moonbit-gp/actions/workflows/ci.yml) (`ubuntu-latest` + `windows-latest`, `moonc >= 1.0.0-rc3`, debug & `--release`).

### 1. Build, Format Check & Run All 92 Tests (Debug + `--release`) Across 3 Backends

```bash
python tools/check-moonc-version.py
moon fmt --check
moon check --target all --deny-warn
moon test --target js --deny-warn
moon test --target wasm-gc --deny-warn
moon test --target native --deny-warn
moon test --target js --release --deny-warn
moon test --target wasm-gc --release --deny-warn
moon test --target native --release --deny-warn
moon build --target js --release --deny-warn
moon build --target wasm-gc --release --deny-warn
moon build --target native --release --deny-warn
```

### 2. Core MoonBit Library Usage

All eight core workflows are also executable `mbt check` doc-tests in [README.mbt.md](./README.mbt.md):

```moonbit
// 1. Build a composite ARD + noise kernel
let kernel = @gp.constant_kernel(1.5) * @gp.matern52(0.3) + @gp.white_kernel(1.0e-4)

// 2. Fit GPR with multi-start Projected L-BFGS-B LML optimization
let cfg : @gp.GprConfig = {
  ..@gp.default_gpr_config(kernel),
  alpha: 1.0e-10,
  n_restarts: 3,
}
let model = match @gp.gpr_fit(x_train, y_train, cfg) {
  Ok(m) => m
  Err(e) => ...
}

// 3. Predict posterior mean, std, 95% credible intervals & optional full covariance
let pred = @gp.gpr_predict(model, x_test, return_cov=true)

// 4. Exact closed-form Leave-One-Out Cross-Validation (no N refits)
let loo = @gp.gpr_loocv(model)

// 5. Parallel Batch q-EI Bayesian Optimization (Kriging Believer)
let bo_cfg = @gp.default_bo_config(
  [(0.0, 1.0)],
  direction=@gp.Minimize,
  acquisition=@gp.LogEI(0.01),
  kernel=model.kernel,
)
let batch = @gp.bo_suggest_batch(model, bo_cfg, 3)

// 6. Independent numerical audit certificate & offline SVG/HTML5 report
let cert = @gp.audit_gp(model)
let svg = @gp.render_gp_svg(model)
```

---

## CLI Reference (`tools/gp.cjs`)

After `moon build --target js --release`, `tools/gp.cjs` invokes the compiled MoonBit CommonJS foreign library (`_build/js/release/build/js/js.js`), handing raw file/stdin `Uint8Array` bytes directly to pure MoonBit (`parse_gp_bytes`):

| Subcommand | Description | Example |
|---|---|---|
| `fit` | Fit GP with Cholesky + Projected L-BFGS-B | `node tools/gp.cjs fit examples/forrester_1d.csv` |
| `predict` | Predict mean, std, 95% CI, optional `--cov` | `node tools/gp.cjs predict examples/forrester_1d.csv --cov` |
| `eval` | Evaluate held-out RMSE, MAE, $R^2$, NLPD, 95% CI coverage | `node tools/gp.cjs eval examples/noaa_mauna_loa_co2.csv` |
| `lml` | Exact LML & analytical log-hyperparameter gradients | `node tools/gp.cjs lml examples/forrester_1d.csv` |
| `loocv` | Exact closed-form LOOCV (RMSE, MAE, R², NLPD) | `node tools/gp.cjs loocv examples/forrester_1d.csv` |
| `suggest` | Next BO query or parallel `--batch N` Kriging Believer `q-EI` | `node tools/gp.cjs suggest examples/hartmann_3d_bo.json --batch 3` |
| `bo-bench` | Run built-in BO benchmark (`forrester`, `branin`, `himmelblau`, `hartmann3d`) | `node tools/gp.cjs bo-bench --benchmark hartmann3d --n-init 6 --n-iter 12` |
| `audit` | Independent numerical certificate (`0` certified, `3` failed) | `node tools/gp.cjs audit examples/forrester_1d.csv` |
| `diff` | Compare two datasets/models within `--tol` (`0` pass, `3` drift) | `node tools/gp.cjs diff examples/forrester_1d.csv examples/forrester_1d_mm_mv.csv --no-opt --tol 1e-12` |
| `render-svg` | Emit self-contained offline SVG posterior & acquisition chart | `node tools/gp.cjs render-svg examples/forrester_1d.csv --out diag.svg` |
| `render-html` | Emit self-contained offline HTML5 diagnostic dashboard | `node tools/gp.cjs render-html examples/branin_2d.csv --out report.html` |
| `kernel-eval` | Evaluate arbitrary kernel Gram matrix $K(X,X)$ & analytical gradients from JSON | `node tools/gp.cjs kernel-eval --stdin < payload.json` |

### Key CLI Safety Flags & Exit Codes

- `--stdin`: Read raw bytes from standard input (supports UTF-8, UTF-8 BOM, UTF-16 LE BOM, UTF-16 BE BOM; strictly capped at `16 MiB`).
- `--out <path>` + `--exclusive`: Atomic exclusive output creation (`O_CREAT | O_EXCL`); fails closed with exit code `2` if target already exists without clobbering.
- `--kernel <expr>`, `--alpha <num>`, `--normalize-y` / `--no-normalize-y`, `--no-opt`, `--restarts <n>`, `--acq <spec>`, `--batch <n>`, `--tol <num>`, `--seed <n>`, `--tamper-lml`.
- **Deterministic Exit Codes**:
  - `0` — Success / audit certified / diff within tolerance
  - `2` — Usage, IO, file-not-found, `> 16 MiB`, invalid encoding/UTF-8/UTF-16/NUL, parse error, or `--exclusive` collision
  - `3` — `audit` failed (`certified: false`) or `diff` drift exceeded `--tol`

---

## Verified Numerical Accuracy & Release Benchmarks

Full raw logs and error tables are documented in [VALIDATION.md](./VALIDATION.md). Summary measured on `moonc v1.0.0-rc3+59b6157b9` (Python 3.13.9, NumPy 2.5.1, SciPy 1.18.1):

### Independent Oracle & Cross-Backend Parity (`verification/verify_oracle.py`)

| Verification Check | Reference Engine | Measured Max Error | Status |
|---|---|---|---|
| 15 kernel & composite Gram + analytical $\partial K/\partial\log\theta$ (incl. `ExpKernel`) | Independent NumPy | **`8.882e-16`** | PASS |
| Cholesky LML, analytical $\nabla\text{LML}$, posterior $\mu/\sigma/\Sigma_*$, exact LOOCV | Independent SciPy (`cho_factor`/`cho_solve`) | **`2.501e-12`** | PASS |
| `EI`, `LogEI` (incl. deep tail $z=-30$), `UCB`, `PI` acquisitions | Independent `scipy.stats.norm` | **`2.842e-13`** | PASS |
| 3-backend cross-parity (`js` vs `wasm-gc` vs `native`, 18 metrics) | `cmd/audit_suite` Release | **`0.000e+00`** | PASS |
| Physical unit-scaling invariance (`m/v` vs `mm/mv`, incl. heteroscedastic `y_scale^2`) | `examples/forrester_1d*.csv` + unit tests | **`2.842e-13`** | PASS |
| Encoding invariance (UTF-8 vs UTF-16 LE BOM twin) | `examples/forrester_1d_utf16le.csv` | **`0.000e+00`** | PASS |
| P0-5 tamper-detection negative controls (Cholesky, $\alpha$, LML, grad, BO, NaN, `alpha_per_sample`) | `audit_gp` / `audit_bo` | **7 / 7 caught** | PASS |
| `scikit-learn` cross-verifier (10 kernel/heteroscedastic cases + real NOAA Mauna Loa CO₂) | `verification/verify_sklearn.py` (Ubuntu CI) | LML **`1.727e-12`**, grad **`1.580e-11`**, mean **`9.663e-13`**, cov **`4.768e-12`**, $R^2$ **`7.327e-15`** | PASS |

### Closed-Loop Bayesian Optimization (`bo-bench`, `n_init=6`, `n_iter=12`, `LogEI(0.01)`)

| Benchmark | Dim | Known Global Min $f^*$ | Initial Best | Final Best (`18` evals) | Regret Reduction | `audit_bo` |
|---|---:|---:|---:|---:|---:|---|
| Forrester 1D | 1 | `-6.020740` | `-5.993277` | **`-6.020687`** | `0.027410` | CERTIFIED |
| Branin-Hoo 2D | 2 | `0.397887` | `7.022612` | **`0.689612`** | `6.333001` | CERTIFIED |
| Himmelblau 2D | 2 | `0.000000` | `48.217250` | **`3.691195`** | `44.526056` | CERTIFIED |
| Hartmann 3D | 3 | `-3.862782` | `-3.277999` | **`-3.849411`** | `0.571412` | CERTIFIED |

### 5-Run Median Release Performance (`tools/bench_perf.py`, full `cmd/audit_suite` workload)

| Target | Median Time (5 runs) | Min / Max | Release Artifact Size |
|---|---:|---:|---:|
| `js` (Node v24.18.0) | `118.28 ms` | `116.84` / `123.52 ms` | `789,385 B` |
| `wasm-gc` (`moonrun`) | **`58.29 ms`** | `57.03` / `59.87 ms` | **`218,383 B`** |
| `native` (compiled binary) | **`27.36 ms`** | `26.90` / `27.47 ms` | `493,568 B` |

---

## Fixtures & Executable Commands

- **8 Fixtures in `examples/`**:
  1. `examples/noaa_mauna_loa_co2.csv` — **Real U.S. Federal Government Public-Domain (17 U.S.C. § 105)** NOAA Global Monitoring Laboratory Mauna Loa monthly CO₂ record (60 observations 2016–2025 with real measurement variance `unc²` via `# ALPHA_PER_SAMPLE:`, plus 6 held-out 2026 forecast points — 6/6 within 95% credible band).
  2. `examples/forrester_1d.csv` — 1D Forrester surrogate in SI (`m`, `v`).
  3. `examples/forrester_1d_mm_mv.csv` — Physical unit-scaling invariance twin (`mm`, `mv`).
  4. `examples/forrester_1d_utf16le.csv` — UTF-16 LE BOM byte-encoding invariance twin.
  5. `examples/mauna_loa_periodic.csv` — Synthetic CO₂-style trend + annual seasonality (`RBF + Periodic + White`).
  6. `examples/branin_2d.csv` — 2D Branin-Hoo BO fixture with ARD `Matern52` and box bounds.
  7. `examples/sensor_calibration_ard.json` — 3D anisotropic JSON fixture for ARD lengthscale discovery.
  8. `examples/hartmann_3d_bo.json` — 3D Hartmann JSON fixture for parallel batch `q-EI` BO.
- **4 Multi-Backend Executables**: `cmd/main`, `cmd/audit_suite`, `cmd/render_svg`, `cmd/render_html`.
- **Verification & Gate Scripts**:
  - `python tools/check-moonc-version.py`
  - `python tools/ci-package.py` (real package + 9/9 adversarial ZIP mutants rejected)
  - `python tools/ci-consumers.py` (40/40 CLI subprocess contract tests)
  - `python tools/ci-public-consumer.py` (standalone consumer across `js`, `wasm-gc`, `native`)
  - `python verification/verify_oracle.py` (15-kernel NumPy/SciPy + 3-backend drift + LICENSE SHA-256)
  - `python tools/bench_perf.py` (5-run median Release benchmark)

---

## Out-of-Spec Non-Goals

To keep core dense Cholesky GPR and Bayesian Optimization mathematically complete, deterministic, and zero-dependency across Wasm-GC, JS, and Native, the following separate extensions are explicitly out of scope for v0.2.3:

- Sparse / inducing-point variational GPs (SVGP / FITC / KISS-GP) and GPU-batched multi-task kernels for $N > 10^4$ datasets;
- Non-Gaussian classification likelihoods (Laplace / EP / MCMC) and deep kernel learning (neural feature extractors);
- Multi-objective Pareto front hypervolume acquisitions (qEHVI) and arbitrary nonlinear black-box inequality constraints;
- Interactive web server / desktop GUI editors (delivered instead as self-contained offline SVG/HTML5 exports).

---

## License & Provenance

- **License**: Verbatim OSI [Apache License 2.0](./LICENSE) (LF SHA-256 `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`).
- **Attributions**: See [NOTICE](./NOTICE) for upstream `scikit-learn` (BSD-3-Clause) design attribution and academic citations.
- **Fixture & Oracle Provenance**: See [SOURCES.md](./SOURCES.md) for the complete 3-tier legal classification ledger.
- **Project Proposal**: See [PROPOSAL.md](./PROPOSAL.md).
