///|
/// Configuration for Gaussian Process Regression (`gpr_fit`).
pub(all) struct GprConfig {
  kernel : Kernel
  alpha : Double
  alpha_per_sample : Array[Double]?
  normalize_y : Bool
  optimize_hyperparams : Bool
  n_restarts : Int32
  max_iter : Int32
  seed : UInt64
  bounds : Array[(Double, Double)]?
}

///|
/// Construct a sensible default `GprConfig` matching `scikit-learn` defaults
/// (`alpha = 1e-10`, `alpha_per_sample = None`, `normalize_y = false`, `optimize_hyperparams = true`, `n_restarts = 3`).
pub fn default_gpr_config(kernel : Kernel) -> GprConfig {
  {
    kernel,
    alpha: 1.0e-10,
    alpha_per_sample: None,
    normalize_y: false,
    optimize_hyperparams: true,
    n_restarts: 3,
    max_iter: 100,
    seed: 42UL,
    bounds: None,
  }
}

///|
/// Fitted Gaussian Process Regression model with Cholesky factor and LML diagnostics.
pub(all) struct GprModel {
  kernel : Kernel
  x_train : Array[Array[Double]]
  y_train : Array[Double]
  y_mean : Double
  y_std : Double
  normalize_y : Bool
  alpha_noise : Double
  alpha_per_sample : Array[Double]?
  jitter_used : Double
  jitter_retries : Int32
  chol_l : Array[Double]
  alpha_vec : Array[Double]
  log_marginal_likelihood : Double
  lml_grad : Array[Double]
  n_restarts_run : Int32
  n_evals : Int32
}

///|
/// Held-out regression and probabilistic calibration metrics returned by `gpr_evaluate`.
pub(all) struct GprEvalMetrics {
  rmse : Double
  mae : Double
  r2 : Double
  nlpd : Double
  coverage95 : Double
  max_abs_error : Double
}

///|
/// Predictive posterior distribution returned by `gpr_predict`.
pub(all) struct GprPrediction {
  mean : Array[Double]
  std : Array[Double]
  variance : Array[Double]
  lower95 : Array[Double]
  upper95 : Array[Double]
  covariance : Array[Double]?
}

///|
/// Exact closed-form Leave-One-Out Cross-Validation (LOOCV) metrics (Rasmussen & Williams Eq. 5.12).
pub(all) struct LoocvResult {
  loo_mean : Array[Double]
  loo_var : Array[Double]
  loo_std : Array[Double]
  loo_rmse : Double
  loo_mae : Double
  loo_r2 : Double
  loo_nlpd : Double
}

///|
fn compute_y_normalization(
  y : Array[Double],
  normalize_y : Bool,
) -> (Double, Double, Array[Double]) {
  let n = y.length()
  if !normalize_y {
    let copy = Array::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      copy[i] = y[i]
    }
    return (0.0, 1.0, copy)
  }
  let mut sum = 0.0
  for i = 0; i < n; i = i + 1 {
    sum = sum + y[i]
  }
  let mean = sum / n.to_double()
  let mut sq = 0.0
  for i = 0; i < n; i = i + 1 {
    let d = y[i] - mean
    sq = sq + d * d
  }
  let raw_std = (sq / n.to_double()).sqrt()
  let std = if raw_std > 1.0e-15 { raw_std } else { 1.0 }
  let norm = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    norm[i] = (y[i] - mean) / std
  }
  (mean, std, norm)
}

///|
fn validate_alpha_per_sample(
  alpha_per_sample : Array[Double]?,
  expected_n : Int32,
) -> Result[Array[Double]?, GpError] {
  match alpha_per_sample {
    None => Ok(None)
    Some(arr) => {
      if arr.length() != expected_n {
        return Err(
          DimensionMismatch(
            "alpha_per_sample length (" +
            arr.length().to_string() +
            ") does not match sample count (" +
            expected_n.to_string() +
            ")",
          ),
        )
      }
      let out = Array::make(expected_n, 0.0)
      for i = 0; i < expected_n; i = i + 1 {
        if !arr[i].is_finite() || arr[i] < 0.0 {
          return Err(
            InvalidConfig(
              "alpha_per_sample[" + i.to_string() + "] must be finite and >= 0",
            ),
          )
        }
        out[i] = arr[i]
      }
      Ok(Some(out))
    }
  }
}

///|
fn evaluate_lml_and_grad_norm(
  kernel : Kernel,
  x : Array[Array[Double]],
  y_norm : Array[Double],
  alpha_noise : Double,
  alpha_per_sample : Array[Double]?,
) -> Result[
  (Double, Array[Double], Array[Double], Array[Double], Double, Int32),
  GpError,
] {
  let n = x.length()
  let (kmat, dk_list) = match kernel_matrix_and_grad(kernel, x) {
    Err(e) => return Err(e)
    Ok(res) => res
  }
  match alpha_per_sample {
    Some(arr) =>
      for i = 0; i < n; i = i + 1 {
        kmat[i * n + i] = kmat[i * n + i] + arr[i]
      }
    None => ()
  }
  let (chol_l, jitter_used, jitter_retries) = match
    cholesky_with_jitter(kmat, n, alpha_noise, 6) {
    Err(e) => return Err(e)
    Ok(res) => res
  }
  let alpha_vec = match cholesky_solve_vec(chol_l, n, y_norm) {
    Err(e) => return Err(e)
    Ok(v) => v
  }
  // Exact log marginal likelihood:
  // -0.5 * y^T alpha - sum_i ln(L_ii) - 0.5 * n * ln(2*pi)
  let mut data_fit = 0.0
  let mut log_det = 0.0
  for i = 0; i < n; i = i + 1 {
    data_fit = data_fit + y_norm[i] * alpha_vec[i]
    log_det = log_det + @math.ln(chol_l[i * n + i])
  }
  let lml = -0.5 * data_fit - log_det - 0.5 * n.to_double() * log_2pi
  // Exact analytical gradient: 0.5 * tr((alpha * alpha^T - K^{-1}) dK/d(log theta_p))
  let kinv = match cholesky_inverse(chol_l, n) {
    Err(e) => return Err(e)
    Ok(inv) => inv
  }
  let n_params = dk_list.length()
  let grad = Array::make(n_params, 0.0)
  for p = 0; p < n_params; p = p + 1 {
    let dk = dk_list[p]
    let mut tr = 0.0
    for i = 0; i < n; i = i + 1 {
      let ai = alpha_vec[i]
      for j = 0; j < n; j = j + 1 {
        let w = ai * alpha_vec[j] - kinv[i * n + j]
        tr = tr + w * dk[i * n + j]
      }
    }
    grad[p] = 0.5 * tr
  }
  Ok((lml, grad, chol_l, alpha_vec, jitter_used, jitter_retries))
}

///|
/// Compute exact Log Marginal Likelihood (LML) and analytical log-hyperparameter
/// gradients d(LML)/d(log theta) for a given kernel and dataset.
pub fn gpr_log_marginal_likelihood(
  kernel : Kernel,
  x : Array[Array[Double]],
  y : Array[Double],
  alpha_noise~ : Double = 1.0e-10,
  alpha_per_sample~ : Array[Double]? = None,
  normalize_y~ : Bool = false,
) -> Result[(Double, Array[Double]), GpError] {
  let (n, d) = match validate_matrix_x(x, "X") {
    Err(e) => return Err(e)
    Ok(nd) => nd
  }
  if validate_vector_y(y, n) is Err(e) {
    return Err(e)
  }
  if !alpha_noise.is_finite() || alpha_noise < 0.0 {
    return Err(InvalidConfig("alpha_noise must be finite and >= 0"))
  }
  let alpha_vec_opt = match validate_alpha_per_sample(alpha_per_sample, n) {
    Err(e) => return Err(e)
    Ok(a) => a
  }
  if kernel_validate(kernel, d) is Err(e) {
    return Err(e)
  }
  let (_, _, y_norm) = compute_y_normalization(y, normalize_y)
  match
    evaluate_lml_and_grad_norm(kernel, x, y_norm, alpha_noise, alpha_vec_opt) {
    Err(e) => Err(e)
    Ok((lml, grad, _, _, _, _)) => Ok((lml, grad))
  }
}

///|
fn copy_matrix_x(x : Array[Array[Double]]) -> Array[Array[Double]] {
  let n = x.length()
  let out : Array[Array[Double]] = []
  for i = 0; i < n; i = i + 1 {
    let row = x[i]
    let copy = Array::make(row.length(), 0.0)
    for j = 0; j < row.length(); j = j + 1 {
      copy[j] = row[j]
    }
    out.push(copy)
  }
  out
}

///|
fn copy_vector(v : Array[Double]) -> Array[Double] {
  let out = Array::make(v.length(), 0.0)
  for i = 0; i < v.length(); i = i + 1 {
    out[i] = v[i]
  }
  out
}

///|
/// Fit a Gaussian Process Regressor using exact Cholesky factorization and optional
/// multi-start Projected L-BFGS-B maximization of the Log Marginal Likelihood.
pub fn gpr_fit(
  x : Array[Array[Double]],
  y : Array[Double],
  config : GprConfig,
) -> Result[GprModel, GpError] {
  let (n, d) = match validate_matrix_x(x, "X_train") {
    Err(e) => return Err(e)
    Ok(nd) => nd
  }
  if validate_vector_y(y, n) is Err(e) {
    return Err(e)
  }
  if !config.alpha.is_finite() || config.alpha < 0.0 {
    return Err(InvalidConfig("GprConfig.alpha must be finite and >= 0"))
  }
  let alpha_per_sample_copy = match
    validate_alpha_per_sample(config.alpha_per_sample, n) {
    Err(e) => return Err(e)
    Ok(a) => a
  }
  if config.n_restarts < 0 || config.max_iter < 0 {
    return Err(
      InvalidConfig("GprConfig.n_restarts and max_iter must be non-negative"),
    )
  }
  if kernel_validate(config.kernel, d) is Err(e) {
    return Err(e)
  }
  let (y_mean, y_std, y_norm) = compute_y_normalization(y, config.normalize_y)
  let x_copy = copy_matrix_x(x)
  let y_copy = copy_vector(y)
  let mut best_kernel = config.kernel
  let mut total_evals = 0
  let mut restarts_run = 0
  if config.optimize_hyperparams && kernel_num_params(config.kernel) > 0 {
    let init_theta = match kernel_get_log_theta(config.kernel) {
      Err(e) => return Err(e)
      Ok(th) => th
    }
    let bounds = match config.bounds {
      Some(b) => b
      None => kernel_default_bounds(config.kernel)
    }
    if validate_bounds(bounds, init_theta.length()) is Err(e) {
      return Err(e)
    }
    let neg_lml_eval = fn(
      log_theta : Array[Double],
    ) -> Result[(Double, Array[Double]), GpError] {
      let cand_k = match kernel_set_log_theta(config.kernel, log_theta) {
        Err(e) => return Err(e)
        Ok(ck) => ck
      }
      match
        evaluate_lml_and_grad_norm(
          cand_k,
          x_copy,
          y_norm,
          config.alpha,
          alpha_per_sample_copy,
        ) {
        Err(e) => Err(e)
        Ok((lml, grad, _, _, _, _)) => {
          let neg_grad = Array::make(grad.length(), 0.0)
          for i = 0; i < grad.length(); i = i + 1 {
            neg_grad[i] = -grad[i]
          }
          Ok((-lml, neg_grad))
        }
      }
    }
    let mut best_lml = -1.0e300
    let mut has_best = false
    let mut failed_starts = 0
    // Start 0: initial hyperparameters
    match
      minimize_lbfgs_box(
        neg_lml_eval,
        init_theta,
        bounds,
        max_iter=config.max_iter,
      ) {
      Ok(res) => {
        total_evals = total_evals + res.n_evals
        let cand_lml = -res.fun_val
        if cand_lml.is_finite() {
          match kernel_set_log_theta(config.kernel, res.x) {
            Ok(ck) => {
              best_kernel = ck
              best_lml = cand_lml
              has_best = true
            }
            Err(e) => return Err(e)
          }
        }
      }
      Err(NotPositiveDefinite(_)) | Err(OptimizationError(_)) =>
        failed_starts = failed_starts + 1
      Err(other) => return Err(other)
    }
    // Additional deterministic multi-start restarts inside sensible log-space subregion
    let rng = SplitMix64::new(config.seed)
    for _r = 0; _r < config.n_restarts; _r = _r + 1 {
      restarts_run = restarts_run + 1
      let start_theta = Array::make(init_theta.length(), 0.0)
      for p = 0; p < init_theta.length(); p = p + 1 {
        let (lo, hi) = bounds[p]
        let eff_lo = if lo < -4.5 { -4.5 } else { lo }
        let eff_hi = if hi > 4.5 { 4.5 } else { hi }
        let span = if eff_hi > eff_lo { eff_hi - eff_lo } else { hi - lo }
        let base = if eff_hi > eff_lo { eff_lo } else { lo }
        start_theta[p] = base + rng.next_unit() * span
      }
      match
        minimize_lbfgs_box(
          neg_lml_eval,
          start_theta,
          bounds,
          max_iter=config.max_iter,
        ) {
        Ok(res) => {
          total_evals = total_evals + res.n_evals
          let cand_lml = -res.fun_val
          if cand_lml.is_finite() && (!has_best || cand_lml > best_lml) {
            match kernel_set_log_theta(config.kernel, res.x) {
              Ok(ck) => {
                best_kernel = ck
                best_lml = cand_lml
                has_best = true
              }
              Err(e) => return Err(e)
            }
          }
        }
        Err(NotPositiveDefinite(_)) | Err(OptimizationError(_)) =>
          failed_starts = failed_starts + 1
        Err(other) => return Err(other)
      }
    }
    if !has_best && failed_starts > config.n_restarts {
      return Err(
        OptimizationError(
          "All hyperparameter optimization starts failed numerically",
        ),
      )
    }
  }
  let (lml, grad, chol_l, alpha_vec, jitter_used, jitter_retries) = match
    evaluate_lml_and_grad_norm(
      best_kernel,
      x_copy,
      y_norm,
      config.alpha,
      alpha_per_sample_copy,
    ) {
    Err(e) => return Err(e)
    Ok(res) => res
  }
  total_evals = total_evals + 1
  Ok({
    kernel: best_kernel,
    x_train: x_copy,
    y_train: y_copy,
    y_mean,
    y_std,
    normalize_y: config.normalize_y,
    alpha_noise: config.alpha,
    alpha_per_sample: alpha_per_sample_copy,
    jitter_used,
    jitter_retries,
    chol_l,
    alpha_vec,
    log_marginal_likelihood: lml,
    lml_grad: grad,
    n_restarts_run: restarts_run,
    n_evals: total_evals,
  })
}

///|
/// Predict posterior mean, predictive standard deviation, 95% credible intervals,
/// and optionally the full M x M posterior covariance matrix at query points `x_test`.
pub fn gpr_predict(
  model : GprModel,
  x_test : Array[Array[Double]],
  return_cov~ : Bool = false,
) -> Result[GprPrediction, GpError] {
  let n = model.x_train.length()
  if n == 0 || model.chol_l.length() != n * n || model.alpha_vec.length() != n {
    return Err(
      NotFitted("GprModel has invalid or uninitialized training state"),
    )
  }
  let (m, d_test) = match validate_matrix_x(x_test, "X_test") {
    Err(e) => return Err(e)
    Ok(md) => md
  }
  let d_train = model.x_train[0].length()
  if d_test != d_train {
    return Err(
      DimensionMismatch(
        "X_test feature dimension (" +
        d_test.to_string() +
        ") does not match training dimension (" +
        d_train.to_string() +
        ")",
      ),
    )
  }
  // K_star is N x M: K(X_train, X_test)
  let k_star = match kernel_matrix(model.kernel, model.x_train, x_test, false) {
    Err(e) => return Err(e)
    Ok(ks) => ks
  }
  // Posterior mean: mu = y_mean + y_std * K_star^T alpha_vec
  let mean = Array::make(m, 0.0)
  for j = 0; j < m; j = j + 1 {
    let mut s = 0.0
    for i = 0; i < n; i = i + 1 {
      s = s + k_star[i * m + j] * model.alpha_vec[i]
    }
    mean[j] = model.y_mean + model.y_std * s
  }
  // Solve L V = K_star (N x M)
  let v_mat = match solve_lower_mat(model.chol_l, n, k_star, m) {
    Err(e) => return Err(e)
    Ok(v) => v
  }
  let y_var_scale = model.y_std * model.y_std
  let variance = Array::make(m, 0.0)
  let std = Array::make(m, 0.0)
  let lower95 = Array::make(m, 0.0)
  let upper95 = Array::make(m, 0.0)
  let cov_opt : Array[Double]? = if return_cov {
    let k_ss = match kernel_matrix(model.kernel, x_test, x_test, true) {
      Err(e) => return Err(e)
      Ok(k) => k
    }
    let cov = Array::make(m * m, 0.0)
    for i = 0; i < m; i = i + 1 {
      for j = i; j < m; j = j + 1 {
        let mut dot_v = 0.0
        for r = 0; r < n; r = r + 1 {
          dot_v = dot_v + v_mat[r * m + i] * v_mat[r * m + j]
        }
        let c = y_var_scale * (k_ss[i * m + j] - dot_v)
        cov[i * m + j] = c
        cov[j * m + i] = c
      }
      let raw_v = cov[i * m + i]
      let clamped_v = if raw_v > 0.0 { raw_v } else { 0.0 }
      variance[i] = clamped_v
      let s = clamped_v.sqrt()
      std[i] = s
      lower95[i] = mean[i] - z_95 * s
      upper95[i] = mean[i] + z_95 * s
    }
    Some(cov)
  } else {
    let diag = match kernel_diag(model.kernel, x_test) {
      Err(e) => return Err(e)
      Ok(dg) => dg
    }
    for j = 0; j < m; j = j + 1 {
      let mut dot_v = 0.0
      for r = 0; r < n; r = r + 1 {
        let vr = v_mat[r * m + j]
        dot_v = dot_v + vr * vr
      }
      let raw_v = y_var_scale * (diag[j] - dot_v)
      let clamped_v = if raw_v > 0.0 { raw_v } else { 0.0 }
      variance[j] = clamped_v
      let s = clamped_v.sqrt()
      std[j] = s
      lower95[j] = mean[j] - z_95 * s
      upper95[j] = mean[j] + z_95 * s
    }
    None
  }
  Ok({ mean, std, variance, lower95, upper95, covariance: cov_opt, })
}

///|
/// Draw deterministic posterior function trajectories f ~ N(mu_*, Sigma_*)
/// using Cholesky decomposition of the full posterior covariance matrix.
pub fn gpr_sample_posterior(
  model : GprModel,
  x_test : Array[Array[Double]],
  n_samples : Int32,
  seed~ : UInt64 = 12345UL,
) -> Result[Array[Array[Double]], GpError] {
  if n_samples <= 0 {
    return Err(InvalidConfig("n_samples must be positive"))
  }
  let pred = match gpr_predict(model, x_test, return_cov=true) {
    Err(e) => return Err(e)
    Ok(p) => p
  }
  let cov = match pred.covariance {
    Some(c) => c
    None =>
      return Err(
        NotFitted("Posterior covariance missing in gpr_sample_posterior"),
      )
  }
  let m = pred.mean.length()
  let (l_post, _, _) = match cholesky_with_jitter(cov, m, 1.0e-10, 6) {
    Err(e) => return Err(e)
    Ok(res) => res
  }
  let rng = SplitMix64::new(seed)
  let samples : Array[Array[Double]] = []
  for _s = 0; _s < n_samples; _s = _s + 1 {
    let z = Array::make(m, 0.0)
    for i = 0; i < m; i = i + 1 {
      z[i] = rng.next_normal()
    }
    let traj = Array::make(m, 0.0)
    for i = 0; i < m; i = i + 1 {
      let mut acc = pred.mean[i]
      for j = 0; j <= i; j = j + 1 {
        acc = acc + l_post[i * m + j] * z[j]
      }
      traj[i] = acc
    }
    samples.push(traj)
  }
  Ok(samples)
}

///|
/// Exact closed-form Leave-One-Out Cross-Validation (LOOCV) shortcut for Gaussian Processes
/// (Rasmussen & Williams Eq. 5.12):
///   y_hat_{-i} = y_i - y_std * alpha_i / [K^{-1}]_{ii}
///   sigma_{-i}^2 = y_std^2 / [K^{-1}]_{ii}
pub fn gpr_loocv(model : GprModel) -> Result[LoocvResult, GpError] {
  let n = model.x_train.length()
  if n == 0 || model.chol_l.length() != n * n || model.alpha_vec.length() != n {
    return Err(NotFitted("GprModel has invalid training state for LOOCV"))
  }
  let kinv = match cholesky_inverse(model.chol_l, n) {
    Err(e) => return Err(e)
    Ok(inv) => inv
  }
  let loo_mean = Array::make(n, 0.0)
  let loo_var = Array::make(n, 0.0)
  let loo_std = Array::make(n, 0.0)
  let y_var_scale = model.y_std * model.y_std
  let mut sum_sq_err = 0.0
  let mut sum_abs_err = 0.0
  let mut sum_nlpd = 0.0
  let mut y_sum = 0.0
  for i = 0; i < n; i = i + 1 {
    y_sum = y_sum + model.y_train[i]
  }
  let y_bar = y_sum / n.to_double()
  let mut ss_tot = 0.0
  for i = 0; i < n; i = i + 1 {
    let c_ii = kinv[i * n + i]
    if !c_ii.is_finite() || c_ii <= 0.0 {
      return Err(
        NotPositiveDefinite(
          "Non-positive inverse covariance diagonal at " + i.to_string(),
        ),
      )
    }
    let mu_i = model.y_train[i] - model.y_std * model.alpha_vec[i] / c_ii
    let var_i = y_var_scale / c_ii
    let std_i = var_i.sqrt()
    loo_mean[i] = mu_i
    loo_var[i] = var_i
    loo_std[i] = std_i
    let err = model.y_train[i] - mu_i
    sum_sq_err = sum_sq_err + err * err
    sum_abs_err = sum_abs_err + err.abs()
    sum_nlpd = sum_nlpd +
      0.5 * (@math.ln(2.0 * @math.PI * var_i) + err * err / var_i)
    let dy = model.y_train[i] - y_bar
    ss_tot = ss_tot + dy * dy
  }
  let n_f = n.to_double()
  let loo_rmse = (sum_sq_err / n_f).sqrt()
  let loo_mae = sum_abs_err / n_f
  let loo_r2 = if ss_tot > 1.0e-15 { 1.0 - sum_sq_err / ss_tot } else { 1.0 }
  let loo_nlpd = sum_nlpd / n_f
  Ok({ loo_mean, loo_var, loo_std, loo_rmse, loo_mae, loo_r2, loo_nlpd, })
}

///|
/// Draw deterministic zero-mean GP prior trajectories f ~ N(0, K(X, X))
/// using Cholesky decomposition with adaptive jitter (mirrors `sklearn` `sample_y` on prior).
pub fn gpr_sample_prior(
  kernel : Kernel,
  x : Array[Array[Double]],
  n_samples : Int32,
  seed~ : UInt64 = 12345UL,
) -> Result[Array[Array[Double]], GpError] {
  if n_samples <= 0 {
    return Err(InvalidConfig("n_samples must be positive"))
  }
  let (m, d) = match validate_matrix_x(x, "X") {
    Err(e) => return Err(e)
    Ok(md) => md
  }
  if kernel_validate(kernel, d) is Err(e) {
    return Err(e)
  }
  let kmat = match kernel_matrix(kernel, x, x, true) {
    Err(e) => return Err(e)
    Ok(k) => k
  }
  let (l_prior, _, _) = match cholesky_with_jitter(kmat, m, 1.0e-10, 6) {
    Err(e) => return Err(e)
    Ok(res) => res
  }
  let rng = SplitMix64::new(seed)
  let samples : Array[Array[Double]] = []
  for _s = 0; _s < n_samples; _s = _s + 1 {
    let z = Array::make(m, 0.0)
    for i = 0; i < m; i = i + 1 {
      z[i] = rng.next_normal()
    }
    let traj = Array::make(m, 0.0)
    for i = 0; i < m; i = i + 1 {
      let mut acc = 0.0
      for j = 0; j <= i; j = j + 1 {
        acc = acc + l_prior[i * m + j] * z[j]
      }
      traj[i] = acc
    }
    samples.push(traj)
  }
  Ok(samples)
}

///|
/// Evaluate held-out regression accuracy (RMSE, MAE, R^2) and probabilistic calibration
/// (NLPD, empirical 95% credible-interval coverage) on `(x_test, y_test)`.
pub fn gpr_evaluate(
  model : GprModel,
  x_test : Array[Array[Double]],
  y_test : Array[Double],
) -> Result[GprEvalMetrics, GpError] {
  let pred = match gpr_predict(model, x_test, return_cov=false) {
    Err(e) => return Err(e)
    Ok(p) => p
  }
  let m = pred.mean.length()
  if validate_vector_y(y_test, m) is Err(e) {
    return Err(e)
  }
  let mut y_sum = 0.0
  for i = 0; i < m; i = i + 1 {
    y_sum = y_sum + y_test[i]
  }
  let y_bar = y_sum / m.to_double()
  let mut ss_res = 0.0
  let mut ss_tot = 0.0
  let mut sum_abs = 0.0
  let mut sum_nlpd = 0.0
  let mut max_abs = 0.0
  let mut inside95 = 0
  for i = 0; i < m; i = i + 1 {
    let err = y_test[i] - pred.mean[i]
    let ae = err.abs()
    if ae > max_abs {
      max_abs = ae
    }
    ss_res = ss_res + err * err
    sum_abs = sum_abs + ae
    let dy = y_test[i] - y_bar
    ss_tot = ss_tot + dy * dy
    let v = if pred.variance[i] > 1.0e-15 { pred.variance[i] } else { 1.0e-15 }
    sum_nlpd = sum_nlpd + 0.5 * (@math.ln(2.0 * @math.PI * v) + err * err / v)
    if y_test[i] >= pred.lower95[i] && y_test[i] <= pred.upper95[i] {
      inside95 = inside95 + 1
    }
  }
  let mf = m.to_double()
  let rmse = (ss_res / mf).sqrt()
  let mae = sum_abs / mf
  let r2 = if ss_tot > 1.0e-15 { 1.0 - ss_res / ss_tot } else { 1.0 }
  let nlpd = sum_nlpd / mf
  let coverage95 = inside95.to_double() / mf
  Ok({ rmse, mae, r2, nlpd, coverage95, max_abs_error: max_abs, })
}

///|
/// Condition an existing `GprModel` on newly observed data `(x_new, y_new)` for online
/// active learning or sequential Bayesian optimization, with optional hyperparameter re-tuning.
pub fn gpr_update(
  model : GprModel,
  x_new : Array[Array[Double]],
  y_new : Array[Double],
  alpha_new~ : Array[Double]? = None,
  reoptimize~ : Bool = false,
  n_restarts~ : Int32 = 1,
  seed~ : UInt64 = 42UL,
) -> Result[GprModel, GpError] {
  let n_old = model.x_train.length()
  if n_old == 0 {
    return Err(NotFitted("Cannot update empty GprModel"))
  }
  let (n_add, d_new) = match validate_matrix_x(x_new, "X_new") {
    Err(e) => return Err(e)
    Ok(nd) => nd
  }
  let d_old = model.x_train[0].length()
  if d_new != d_old {
    return Err(
      DimensionMismatch(
        "X_new feature dim (" +
        d_new.to_string() +
        ") does not match model dim (" +
        d_old.to_string() +
        ")",
      ),
    )
  }
  if validate_vector_y(y_new, n_add) is Err(e) {
    return Err(e)
  }
  let alpha_add_opt = match validate_alpha_per_sample(alpha_new, n_add) {
    Err(e) => return Err(e)
    Ok(a) => a
  }
  let x_all = copy_matrix_x(model.x_train)
  let y_all = copy_vector(model.y_train)
  for i = 0; i < n_add; i = i + 1 {
    x_all.push(copy_vector(x_new[i]))
    y_all.push(y_new[i])
  }
  let merged_alpha : Array[Double]? = match
    (model.alpha_per_sample, alpha_add_opt) {
    (None, None) => None
    (Some(old_a), Some(new_a)) => {
      let arr = copy_vector(old_a)
      for i = 0; i < new_a.length(); i = i + 1 {
        arr.push(new_a[i])
      }
      Some(arr)
    }
    (Some(old_a), None) => {
      let arr = copy_vector(old_a)
      for _i = 0; _i < n_add; _i = _i + 1 {
        arr.push(0.0)
      }
      Some(arr)
    }
    (None, Some(new_a)) => {
      let arr = Array::make(n_old, 0.0)
      for i = 0; i < new_a.length(); i = i + 1 {
        arr.push(new_a[i])
      }
      Some(arr)
    }
  }
  let cfg : GprConfig = {
    ..default_gpr_config(model.kernel),
    alpha: model.alpha_noise,
    alpha_per_sample: merged_alpha,
    normalize_y: model.normalize_y,
    optimize_hyperparams: reoptimize,
    n_restarts: if reoptimize {
      n_restarts
    } else {
      0
    },
    seed,
  }
  gpr_fit(x_all, y_all, cfg)
}
