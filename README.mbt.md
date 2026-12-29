# `lanmeishuguo/gp` (`moonbit-gp`) — Executable API Examples

This file contains executable MoonBit `mbt check` doc-tests verified on every `moon test` run across `js`, `wasm-gc`, and `native` with `--deny-warn`. For complete architecture, accuracy tables, CLI reference, and benchmarks, see [README.md](./README.md) and [VALIDATION.md](./VALIDATION.md).

## 1. Composable Kernel Algebra & Exact Analytical Gradients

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

## 2. Gaussian Process Fit, LML Optimization & Posterior Prediction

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

## 3. Exact Closed-Form LOOCV Shortcut (Rasmussen & Williams Eq. 5.12)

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

## 4. Bayesian Optimization (`LogEI` + Batch `q-EI` Kriging Believer)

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

## 5. Strict Unit-Scaled Dataset Parsing & Fail-Closed Audit Certificate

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

## 6. Offline SVG & HTML5 Diagnostic Rendering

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
