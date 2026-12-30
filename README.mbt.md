# `lanmeishuguo/gp` (`moonbit-gp`)

[![Mooncakes](https://img.shields.io/badge/mooncakes.io-lanmeishuguo%2Fgp-orange.svg)](https://mooncakes.io/docs/lanmeishuguo/gp)
[![CI](https://github.com/lanmeishuguo/moonbit-gp/actions/workflows/ci.yml/badge.svg)](https://github.com/lanmeishuguo/moonbit-gp/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](./LICENSE)
[![MoonBit](https://img.shields.io/badge/moonc-%E2%89%A51.0.0--rc3-purple.svg)](./moon.mod)
[![Targets](https://img.shields.io/badge/targets-js%20%7C%20wasm--gc%20%7C%20native-success.svg)](./.github/workflows/ci.yml)

Clean-room, zero-FFI pure MoonBit library and CLI for **Gaussian Process Regression (GPR)** and **Bayesian Optimization (BO)**, inspired by [`scikit-learn`](https://github.com/scikit-learn/scikit-learn) (`sklearn.gaussian_process`, BSD-3-Clause) and Rasmussen & Williams (*GPML*, 2006).

- **Mooncakes Package**: https://mooncakes.io/docs/lanmeishuguo/gp (`lanmeishuguo/gp@0.2.3`)
- **GitHub Repository**: https://github.com/lanmeishuguo/moonbit-gp
- **Full Documentation**: [README.md](./README.md) | [VALIDATION.md](./VALIDATION.md) | [SOURCES.md](./SOURCES.md) | [PROPOSAL.md](./PROPOSAL.md)

## Installation

Requires `moonc >= 1.0.0-rc3`:

```bash
moon add lanmeishuguo/gp@0.2.3
```

## Feature Matrix

| Capability | Details | Verified Oracle / Drift |
|---|---|---|
| **Composable Kernels (`kernel.mbt`)** | 9 primitives (`RBF`, `Matern12`/`32`/`52` iso & ARD, `RationalQuadratic`, `Periodic`, `DotProduct`, `Constant`, `White`) + `+` / `*` / `^` (`ExpKernel`) with exact analytical $\partial K/\partial \log\theta$ | NumPy 15-case max err `8.882e-16` |
| **GPR Inference & L-BFGS-B (`gpr.mbt`, `optimize.mbt`)** | Adaptive-jitter Cholesky, scalar & heteroscedastic `alpha_per_sample`, multi-start box-constrained L-BFGS-B (`lo == hi` locking), full covariance, prior/posterior sampling, `gpr_update`, `gpr_evaluate`, exact closed-form LOOCV (Eq. 5.12) | SciPy max err `2.501e-12`; `scikit-learn` NOAA CO₂ $R^2$ err `7.327e-15` |
| **Bayesian Optimization (`bo.mbt`)** | `EI`, cancellation-free `LogEI` (Ament 2023 Mills CF, finite at $z=-100$), `UCB`, `PI`, Thompson Sampling, parallel Batch `q-EI` (Kriging Believer), 4 built-in benchmarks | `scipy.stats.norm` max err `2.842e-13` |
| **Fail-Closed I/O (`encoding.mbt`, `parser.mbt`)** | Pure-MoonBit strict UTF-8 / UTF-8 BOM / UTF-16 LE & BE BOM (`16 MiB` cap), SI physical unit scaling (incl. `y_scale^2` variance scaling), allowlisted CSV directives & JSON keys | Unit drift `2.842e-13`; UTF-16 drift `0.000e+00` |
| **Audit & Diagnostics (`audit.mbt`, `svg.mbt`, `report.mbt`)** | Independent `audit_gp` / `audit_bo` certificates (7/7 P0-5 tamper controls caught), offline SVG/HTML5 charts, 12-subcommand CLI (`tools/gp.cjs`) | 3-backend (`js`/`wasm-gc`/`native`) drift `0.000e+00` |

---

## Executable API Examples (`mbt check`)

All 8 examples below are compiled and executed on every `moon test` run across `js`, `wasm-gc`, and `native` (both debug and `--release`, `--deny-warn`).

### 1. Composable Kernel Algebra & Exact Analytical Gradients

```mbt check
///|
test "doc: composable kernel algebra" {
  let k = @gp.constant_kernel(1.5) * @gp.matern52(0.4) + @gp.white_kernel(0.01)
  assert_eq(@gp.kernel_num_params(k), 3)
  let x = [[0.0], [0.5], [1.0]]
  let (kmat, grads) = match @gp.kernel_matrix_and_grad(k, x) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  assert_eq(kmat.length(), 9)
  assert_eq(grads.length(), 3)
}
```

### 2. Gaussian Process Fit, LML Optimization & Posterior Prediction

```mbt check
///|
test "doc: gpr fit and posterior prediction" {
  let x = [[0.0], [0.25], [0.5], [0.75], [1.0]]
  let y = [3.0272, 0.2273, -0.9093, -5.9614, 15.8297]
  let cfg = @gp.default_gpr_config(@gp.constant_kernel(1.0) * @gp.matern52(0.3))
  let model = match @gp.gpr_fit(x, y, cfg) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let pred = match @gp.gpr_predict(model, [[0.6]], return_cov=false) {
    Ok(p) => p
    Err(e) => fail(e.message())
  }
  assert_true(pred.std[0] > 0.0)
  assert_true(pred.lower95[0] < pred.mean[0] && pred.mean[0] < pred.upper95[0])
}
```

### 3. Exact Closed-Form LOOCV Shortcut (Rasmussen & Williams Eq. 5.12)

```mbt check
///|
test "doc: exact closed-form loocv" {
  let x = [[0.0], [0.2], [0.4], [0.65], [0.85], [1.0]]
  let y = [0.5, 1.2, 0.3, -0.8, -0.2, 0.9]
  let cfg = @gp.default_gpr_config(
    @gp.constant_kernel(1.0) * @gp.matern52(0.35) + @gp.white_kernel(0.01),
  )
  let model = match @gp.gpr_fit(x, y, cfg) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let loo = match @gp.gpr_loocv(model) {
    Ok(l) => l
    Err(e) => fail(e.message())
  }
  assert_eq(loo.loo_mean.length(), 6)
  assert_true(loo.loo_rmse.is_finite() && loo.loo_nlpd.is_finite())
}
```

### 4. Bayesian Optimization (`LogEI` + Batch `q-EI` Kriging Believer)

```mbt check
///|
test "doc: bayesian optimization single and batch suggestion" {
  let x = [[0.1], [0.35], [0.6], [0.85]]
  let y = [1.8, -0.4, -3.9, 2.2]
  let model = match
    @gp.gpr_fit(
      x,
      y,
      @gp.default_gpr_config(@gp.constant_kernel(1.0) * @gp.matern52(0.3)),
    ) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let bo_cfg = @gp.default_bo_config(
    [(0.0, 1.0)],
    direction=@gp.Minimize,
    acquisition=@gp.LogEI(0.01),
    kernel=model.kernel,
  )
  let batch = match @gp.bo_suggest_batch(model, bo_cfg, 3) {
    Ok(b) => b
    Err(e) => fail(e.message())
  }
  assert_eq(batch.length(), 3)
  assert_true(batch[0].x[0] >= 0.0 && batch[0].x[0] <= 1.0)
}
```

### 5. Strict Unit-Scaled Dataset Parsing & Fail-Closed Audit Certificate

```mbt check
///|
test "doc: unit scaling and audit_gp certification" {
  let csv =
    #|# X_UNIT: mm
    #|# Y_UNIT: mv
    #|# KERNEL: Constant(1.0) * RBF(0.4) + White(1.0e-5)
    #|x,y
    #|0.0,1000.0
    #|500.0,200.0
    #|1000.0,1500.0
  let ds = match @gp.parse_gp_text(csv) {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let model = match @gp.fit_dataset(ds, optimize_hyperparams=false) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let cert = @gp.audit_gp(model)
  assert_true(cert.certified)
}
```

### 6. Offline SVG & HTML5 Diagnostic Rendering

```mbt check
///|
test "doc: offline svg and html rendering" {
  let x = [[0.0], [0.5], [1.0]]
  let y = [1.0, -0.5, 1.2]
  let model = match
    @gp.gpr_fit(x, y, @gp.default_gpr_config(@gp.matern52(0.4))) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let svg = match @gp.render_gp_svg(model) {
    Ok(s) => s
    Err(e) => fail(e.message())
  }
  assert_true(svg.contains("<svg"))
  assert_true(svg.contains("</svg>"))
}
```

### 7. Polynomial Exponentiation Kernel, Heteroscedastic Noise & Held-Out Evaluation

```mbt check
///|
test "doc: polynomial kernel, heteroscedastic alpha_per_sample, and gpr_evaluate" {
  let x = [[-1.0], [-0.5], [0.0], [0.5], [1.0]]
  let y = [2.0, 1.25, 1.0, 1.25, 2.0]
  let k = @gp.constant_kernel(1.0) * @gp.pow_kernel(@gp.dot_product(1.0), 2.0)
  let cfg : @gp.GprConfig = {
    ..@gp.default_gpr_config(k),
    alpha_per_sample: Some([0.001, 0.002, 0.001, 0.002, 0.001]),
    optimize_hyperparams: false,
  }
  let model = match @gp.gpr_fit(x, y, cfg) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let metrics = match
    @gp.gpr_evaluate(model, [[-0.25], [0.25]], [1.0625, 1.0625]) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  assert_true(metrics.rmse < 0.05)
  assert_true(@gp.audit_gp(model).certified)
}
```

### 8. Prior Sampling & Online Incremental Conditioning

```mbt check
///|
test "doc: prior sampling and online incremental gpr_update" {
  let k = @gp.constant_kernel(1.0) * @gp.matern52(0.4)
  let prior_draws = match @gp.gpr_sample_prior(k, [[0.0], [0.5], [1.0]], 2) {
    Ok(s) => s
    Err(e) => fail(e.message())
  }
  assert_eq(prior_draws.length(), 2)
  let base = match
    @gp.gpr_fit([[0.0], [0.5]], [1.0, 0.2], {
      ..@gp.default_gpr_config(k),
      optimize_hyperparams: false,
    }) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let updated = match @gp.gpr_update(base, [[1.0]], [0.9]) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  assert_eq(updated.x_train.length(), 3)
  assert_true(@gp.audit_gp(updated).certified)
}
```

---

## Reproducible CLI, Executables & Multi-Backend Verification

```bash
# 1. Verify compiler floor (>= 1.0.0-rc3), formatting, .mbti & all-target check
python tools/check-moonc-version.py
moon fmt --check
moon check --target all --deny-warn

# 2. Run all 92 tests (debug + --release) across js, wasm-gc, and native
moon test --target js --deny-warn && moon test --target js --release --deny-warn
moon test --target wasm-gc --deny-warn && moon test --target wasm-gc --release --deny-warn
moon test --target native --deny-warn && moon test --target native --release --deny-warn

# 3. Build release JS library and run CLI on real NOAA Mauna Loa CO2 & BO fixtures
moon build --target js --release --deny-warn
node tools/gp.cjs eval examples/noaa_mauna_loa_co2.csv
node tools/gp.cjs audit examples/forrester_1d.csv
node tools/gp.cjs suggest examples/hartmann_3d_bo.json --batch 3

# 4. Run standalone MoonBit executables & offline SVG/HTML5 generators
moon run --target wasm-gc --release cmd/main
moon run --target wasm-gc --release cmd/render_svg
moon run --target wasm-gc --release cmd/render_html
```
