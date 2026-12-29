///|
/// Single auditable verification invariant inside an audit certificate.
pub(all) struct AuditCheck {
  name : String
  passed : Bool
  metric : Double
  tolerance : Double
  detail : String
}

///|
/// Independent numerical audit certificate for a fitted `GprModel`.
pub(all) struct GpAuditCertificate {
  certified : Bool
  chol_recon_error : Double
  train_solve_residual : Double
  lml_recomputed_diff : Double
  grad_fd_max_error : Double
  loocv_identity_error : Double
  cov_min_eigenvalue : Double
  interpolation_max_error : Double
  checks : Array[AuditCheck]
}

///|
/// Independent audit certificate for a closed-loop Bayesian Optimization result.
pub(all) struct BoAuditCertificate {
  certified : Bool
  all_within_bounds : Bool
  best_y_consistent : Bool
  final_gp_certified : Bool
  checks : Array[AuditCheck]
}

///|
fn make_default_probe_points(
  x_train : Array[Array[Double]],
) -> Array[Array[Double]] {
  let n = x_train.length()
  let d = x_train[0].length()
  let lo = Array::make(d, 0.0)
  let hi = Array::make(d, 0.0)
  for j = 0; j < d; j = j + 1 {
    lo[j] = x_train[0][j]
    hi[j] = x_train[0][j]
  }
  for i = 1; i < n; i = i + 1 {
    for j = 0; j < d; j = j + 1 {
      if x_train[i][j] < lo[j] {
        lo[j] = x_train[i][j]
      }
      if x_train[i][j] > hi[j] {
        hi[j] = x_train[i][j]
      }
    }
  }
  let probes : Array[Array[Double]] = []
  let m = 8
  for k = 0; k < m; k = k + 1 {
    let frac = (k.to_double() + 0.5) / m.to_double()
    let pt = Array::make(d, 0.0)
    for j = 0; j < d; j = j + 1 {
      let span = hi[j] - lo[j]
      let eff_span = if span > 1.0e-12 { span } else { 1.0 }
      pt[j] = lo[j] + frac * eff_span
    }
    probes.push(pt)
  }
  probes
}

///|
fn compute_naive_loocv_for_index(
  model : GprModel,
  leave_idx : Int32,
) -> Result[(Double, Double), GpError] {
  let n = model.x_train.length()
  let x_sub : Array[Array[Double]] = []
  let y_sub : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    if i != leave_idx {
      x_sub.push(model.x_train[i])
      y_sub.push((model.y_train[i] - model.y_mean) / model.y_std)
    }
  }
  let m = n - 1
  let k_sub = match kernel_matrix(model.kernel, x_sub, x_sub, true) {
    Err(e) => return Err(e)
    Ok(k) => k
  }
  let diag_add = model.alpha_noise + model.jitter_used
  let mut sub_row = 0
  for i = 0; i < n; i = i + 1 {
    if i != leave_idx {
      let extra_i = match model.alpha_per_sample {
        Some(arr) => arr[i]
        None => 0.0
      }
      k_sub[sub_row * m + sub_row] = k_sub[sub_row * m + sub_row] +
        diag_add +
        extra_i
      sub_row = sub_row + 1
    }
  }
  let l_sub = match cholesky_decompose(k_sub, m) {
    Err(e) => return Err(e)
    Ok(l) => l
  }
  let alpha_sub = match cholesky_solve_vec(l_sub, m, y_sub) {
    Err(e) => return Err(e)
    Ok(a) => a
  }
  let q = [model.x_train[leave_idx]]
  let k_star = match kernel_matrix(model.kernel, x_sub, q, false) {
    Err(e) => return Err(e)
    Ok(ks) => ks
  }
  let mut mu_norm = 0.0
  for i = 0; i < m; i = i + 1 {
    mu_norm = mu_norm + k_star[i] * alpha_sub[i]
  }
  let v = match solve_lower_vec(l_sub, m, k_star) {
    Err(e) => return Err(e)
    Ok(vv) => vv
  }
  let mut v_norm2 = 0.0
  for i = 0; i < m; i = i + 1 {
    v_norm2 = v_norm2 + v[i] * v[i]
  }
  let leave_extra = match model.alpha_per_sample {
    Some(arr) => arr[leave_idx]
    None => 0.0
  }
  let k_ii = kernel_eval_pair(
      model.kernel,
      model.x_train[leave_idx],
      model.x_train[leave_idx],
      true,
    ) +
    diag_add +
    leave_extra
  let var_norm = k_ii - v_norm2
  let mu_orig = model.y_mean + model.y_std * mu_norm
  let var_orig = model.y_std * model.y_std * var_norm
  Ok((mu_orig, var_orig))
}

///|
/// Run independent fail-closed mathematical audit of a fitted `GprModel`.
/// Never swallows sub-errors; detects tampered Cholesky factors, alpha vectors,
/// LML values, analytical gradients, LOOCV identities, or non-PSD covariances.
pub fn audit_gp(
  model : GprModel,
  x_probe~ : Array[Array[Double]] = [],
) -> GpAuditCertificate {
  let checks : Array[AuditCheck] = []
  let mut all_ok = true
  // 1. Validate core dimensions, finiteness, and strict lower-triangular positive diagonal of L
  let n = model.x_train.length()
  let mut state_ok = true
  let mut state_detail = "ok"
  if n == 0 ||
    model.y_train.length() != n ||
    model.chol_l.length() != n * n ||
    model.alpha_vec.length() != n {
    state_ok = false
    state_detail = "Empty or mismatched GprModel training dimensions"
  } else if !model.y_mean.is_finite() ||
    !model.y_std.is_finite() ||
    model.y_std <= 0.0 ||
    !model.alpha_noise.is_finite() ||
    model.alpha_noise < 0.0 ||
    !model.jitter_used.is_finite() ||
    model.jitter_used < 0.0 ||
    !model.log_marginal_likelihood.is_finite() {
    state_ok = false
    state_detail = "Non-finite scalar state in GprModel"
  } else if validate_matrix_x(model.x_train, "x_train") is Err(e) {
    state_ok = false
    state_detail = e.message()
  } else if validate_vector_y(model.y_train, n) is Err(e) {
    state_ok = false
    state_detail = e.message()
  } else if validate_alpha_per_sample(model.alpha_per_sample, n) is Err(e) {
    state_ok = false
    state_detail = e.message()
  } else {
    for i = 0; i < n; i = i + 1 {
      if !model.alpha_vec[i].is_finite() {
        state_ok = false
        state_detail = "Non-finite alpha_vec entry"
      }
      if !model.chol_l[i * n + i].is_finite() || model.chol_l[i * n + i] <= 0.0 {
        state_ok = false
        state_detail = "Non-positive or non-finite Cholesky diagonal"
      }
      for j = i + 1; j < n; j = j + 1 {
        if model.chol_l[i * n + j].abs() > 1.0e-15 {
          state_ok = false
          state_detail = "Cholesky factor L has non-zero upper-triangular entry"
        }
      }
    }
  }
  checks.push({
    name: "finite_and_valid_state",
    passed: state_ok,
    metric: if state_ok {
      0.0
    } else {
      1.0
    },
    tolerance: 0.0,
    detail: state_detail,
  })
  if !state_ok {
    return {
      certified: false,
      chol_recon_error: 1.0e30,
      train_solve_residual: 1.0e30,
      lml_recomputed_diff: 1.0e30,
      grad_fd_max_error: 1.0e30,
      loocv_identity_error: 1.0e30,
      cov_min_eigenvalue: -1.0e30,
      interpolation_max_error: 1.0e30,
      checks,
    }
  }
  // 2. Cholesky reconstruction: || L L^T - (K + (alpha + jitter)I) ||_F / max(1, ||K||_F)
  let diag_add = model.alpha_noise + model.jitter_used
  let mut chol_recon_error = 1.0e30
  let mut train_solve_residual = 1.0e30
  let k_mat_res = kernel_matrix(
    model.kernel,
    model.x_train,
    model.x_train,
    true,
  )
  match k_mat_res {
    Err(e) => {
      all_ok = false
      checks.push({
        name: "cholesky_reconstruction",
        passed: false,
        metric: chol_recon_error,
        tolerance: 1.0e-10,
        detail: e.message(),
      })
      checks.push({
        name: "linear_solve_residual",
        passed: false,
        metric: train_solve_residual,
        tolerance: 1.0e-9,
        detail: e.message(),
      })
    }
    Ok(k_mat) => {
      let k_reg = copy_vector(k_mat)
      for i = 0; i < n; i = i + 1 {
        let extra_i = match model.alpha_per_sample {
          Some(arr) => arr[i]
          None => 0.0
        }
        k_reg[i * n + i] = k_reg[i * n + i] + diag_add + extra_i
      }
      let llt = lower_mul_transpose(model.chol_l, n)
      let diff = Array::make(n * n, 0.0)
      for idx = 0; idx < n * n; idx = idx + 1 {
        diff[idx] = llt[idx] - k_reg[idx]
      }
      let denom = frobenius_norm(k_reg)
      let scale = if denom > 1.0 { denom } else { 1.0 }
      chol_recon_error = frobenius_norm(diff) / scale
      let chol_ok = chol_recon_error.is_finite() && chol_recon_error <= 1.0e-10
      if !chol_ok {
        all_ok = false
      }
      checks.push({
        name: "cholesky_reconstruction",
        passed: chol_ok,
        metric: chol_recon_error,
        tolerance: 1.0e-10,
        detail: "rel_frobenius_err=" + chol_recon_error.to_string(),
      })
      // 3. Linear solve residual (Higham/LAPACK normwise backward error):
      // || (K + diag_add I) alpha_vec - y_norm ||_inf / (||K_reg||_inf * ||alpha_vec||_inf + ||y_norm||_inf)
      let mut max_res = 0.0
      let mut y_inf = 0.0
      let mut a_inf = 0.0
      let mut k_inf = 0.0
      for i = 0; i < n; i = i + 1 {
        let yi = (model.y_train[i] - model.y_mean) / model.y_std
        if yi.abs() > y_inf {
          y_inf = yi.abs()
        }
        if model.alpha_vec[i].abs() > a_inf {
          a_inf = model.alpha_vec[i].abs()
        }
        let mut lhs = 0.0
        let mut row_abs = 0.0
        for j = 0; j < n; j = j + 1 {
          let kij = k_reg[i * n + j]
          lhs = lhs + kij * model.alpha_vec[j]
          row_abs = row_abs + kij.abs()
        }
        if row_abs > k_inf {
          k_inf = row_abs
        }
        let r = (lhs - yi).abs()
        if r > max_res {
          max_res = r
        }
      }
      let denom_solve = k_inf * a_inf + y_inf
      let eff_denom = if denom_solve > 1.0 { denom_solve } else { 1.0 }
      train_solve_residual = max_res / eff_denom
      let solve_ok = train_solve_residual.is_finite() &&
        train_solve_residual <= 1.0e-11
      if !solve_ok {
        all_ok = false
      }
      checks.push({
        name: "linear_solve_residual",
        passed: solve_ok,
        metric: train_solve_residual,
        tolerance: 1.0e-11,
        detail: "backward_err=" + train_solve_residual.to_string(),
      })
    }
  }
  // 4. Independent LML recomputation
  let mut data_fit = 0.0
  let mut log_det = 0.0
  for i = 0; i < n; i = i + 1 {
    let yi = (model.y_train[i] - model.y_mean) / model.y_std
    data_fit = data_fit + yi * model.alpha_vec[i]
    log_det = log_det + @math.ln(model.chol_l[i * n + i])
  }
  let lml_recomp = -0.5 * data_fit - log_det - 0.5 * n.to_double() * log_2pi
  let lml_recomputed_diff = (lml_recomp - model.log_marginal_likelihood).abs()
  let lml_ok = lml_recomputed_diff.is_finite() && lml_recomputed_diff <= 1.0e-10
  if !lml_ok {
    all_ok = false
  }
  checks.push({
    name: "lml_independent_recompute",
    passed: lml_ok,
    metric: lml_recomputed_diff,
    tolerance: 1.0e-10,
    detail: "abs_diff=" + lml_recomputed_diff.to_string(),
  })
  // 5. Independent analytical gradient recomputation (exact < 1e-10) + central finite-difference check
  let n_params = kernel_num_params(model.kernel)
  let mut grad_fd_max_error = 0.0
  let mut grad_ok = true
  let mut grad_detail = "ok"
  if model.lml_grad.length() != n_params {
    grad_ok = false
    grad_fd_max_error = 1.0e30
    grad_detail = "lml_grad length mismatch"
  } else {
    let eff_alpha = model.alpha_noise + model.jitter_used
    // 5a. Exact independent analytical recomputation catches any tampering >= 1e-10
    match
      gpr_log_marginal_likelihood(
        model.kernel,
        model.x_train,
        model.y_train,
        alpha_noise=eff_alpha,
        alpha_per_sample=model.alpha_per_sample,
        normalize_y=model.normalize_y,
      ) {
      Err(e) => {
        grad_ok = false
        grad_fd_max_error = 1.0e30
        grad_detail = e.message()
      }
      Ok((_, exact_grad)) => {
        let mut exact_diff = 0.0
        for p = 0; p < n_params; p = p + 1 {
          if !model.lml_grad[p].is_finite() {
            grad_ok = false
            exact_diff = 1.0e30
            grad_detail = "Non-finite lml_grad entry"
            break
          }
          let sc = if exact_grad[p].abs() > 1.0 {
            exact_grad[p].abs()
          } else {
            1.0
          }
          let d = (model.lml_grad[p] - exact_grad[p]).abs() / sc
          if d > exact_diff {
            exact_diff = d
          }
        }
        if exact_diff > 1.0e-10 {
          grad_ok = false
          grad_fd_max_error = exact_diff
          grad_detail = "exact_grad_mismatch=" + exact_diff.to_string()
        } else {
          // 5b. Non-circular central finite-difference verification (h = 1e-5)
          match kernel_get_log_theta(model.kernel) {
            Err(e) => {
              grad_ok = false
              grad_fd_max_error = 1.0e30
              grad_detail = e.message()
            }
            Ok(base_theta) => {
              // Estimate Cholesky condition number (max L_ii / min L_ii)^2 for FD roundoff bound
              let mut l_min = model.chol_l[0]
              let mut l_max = model.chol_l[0]
              for i = 1; i < n; i = i + 1 {
                let d_ii = model.chol_l[i * n + i]
                if d_ii < l_min {
                  l_min = d_ii
                }
                if d_ii > l_max {
                  l_max = d_ii
                }
              }
              let ratio = if l_min > 1.0e-15 { l_max / l_min } else { 1.0e15 }
              let cond_est = ratio * ratio
              let h = 1.0e-5
              let lml_scale = 0.01 * model.log_marginal_likelihood.abs()
              let fd_tol = {
                let roundoff_bound = 1.0e-14 * cond_est / h
                if roundoff_bound > 1.0e-3 {
                  roundoff_bound
                } else {
                  1.0e-3
                }
              }
              for p = 0; p < n_params; p = p + 1 {
                let th_plus = copy_vector(base_theta)
                let th_minus = copy_vector(base_theta)
                th_plus[p] = th_plus[p] + h
                th_minus[p] = th_minus[p] - h
                let kp = match kernel_set_log_theta(model.kernel, th_plus) {
                  Err(e) => {
                    grad_ok = false
                    grad_detail = e.message()
                    break
                  }
                  Ok(k) => k
                }
                let km = match kernel_set_log_theta(model.kernel, th_minus) {
                  Err(e) => {
                    grad_ok = false
                    grad_detail = e.message()
                    break
                  }
                  Ok(k) => k
                }
                let lp = match
                  gpr_log_marginal_likelihood(
                    kp,
                    model.x_train,
                    model.y_train,
                    alpha_noise=eff_alpha,
                    alpha_per_sample=model.alpha_per_sample,
                    normalize_y=model.normalize_y,
                  ) {
                  Err(e) => {
                    grad_ok = false
                    grad_detail = e.message()
                    break
                  }
                  Ok((v, _)) => v
                }
                let lm = match
                  gpr_log_marginal_likelihood(
                    km,
                    model.x_train,
                    model.y_train,
                    alpha_noise=eff_alpha,
                    alpha_per_sample=model.alpha_per_sample,
                    normalize_y=model.normalize_y,
                  ) {
                  Err(e) => {
                    grad_ok = false
                    grad_detail = e.message()
                    break
                  }
                  Ok((v, _)) => v
                }
                let fd = (lp - lm) / (2.0 * h)
                let mut scale = if model.lml_grad[p].abs() > 1.0 {
                  model.lml_grad[p].abs()
                } else {
                  1.0
                }
                if lml_scale > scale {
                  scale = lml_scale
                }
                let rel_err = (fd - model.lml_grad[p]).abs() / scale
                if rel_err > grad_fd_max_error {
                  grad_fd_max_error = rel_err
                }
              }
              if grad_fd_max_error > fd_tol {
                grad_ok = false
              }
              grad_detail = "max_rel_fd_err=" + grad_fd_max_error.to_string()
            }
          }
        }
      }
    }
  }
  if !grad_ok {
    all_ok = false
  }
  checks.push({
    name: "grad_central_finite_diff",
    passed: grad_ok,
    metric: grad_fd_max_error,
    tolerance: 1.0e-3,
    detail: grad_detail,
  })
  // 6. Exact LOOCV identity check: closed-form Eq. 5.12 vs naive leave-one-out refits
  let mut loocv_identity_error = 0.0
  let mut loocv_ok = true
  let mut loocv_detail = "ok"
  if n >= 3 {
    match gpr_loocv(model) {
      Err(e) => {
        loocv_ok = false
        loocv_identity_error = 1.0e30
        loocv_detail = e.message()
      }
      Ok(loo) => {
        let check_indices : Array[Int32] = [0, n / 2, n - 1]
        for ci = 0; ci < check_indices.length(); ci = ci + 1 {
          let idx = check_indices[ci]
          match compute_naive_loocv_for_index(model, idx) {
            Err(e) => {
              loocv_ok = false
              loocv_identity_error = 1.0e30
              loocv_detail = e.message()
            }
            Ok((mu_ref, var_ref)) => {
              let m_scale = if mu_ref.abs() > 1.0 { mu_ref.abs() } else { 1.0 }
              let v_scale = if var_ref.abs() > 1.0 {
                var_ref.abs()
              } else {
                1.0
              }
              let em = (loo.loo_mean[idx] - mu_ref).abs() / m_scale
              let ev = (loo.loo_var[idx] - var_ref).abs() / v_scale
              if em > loocv_identity_error {
                loocv_identity_error = em
              }
              if ev > loocv_identity_error {
                loocv_identity_error = ev
              }
            }
          }
        }
        if loocv_identity_error > 1.0e-8 {
          loocv_ok = false
        }
        loocv_detail = "max_rel_err=" + loocv_identity_error.to_string()
      }
    }
  }
  if !loocv_ok {
    all_ok = false
  }
  checks.push({
    name: "loocv_exact_identity",
    passed: loocv_ok,
    metric: loocv_identity_error,
    tolerance: 1.0e-8,
    detail: loocv_detail,
  })
  // 7. Posterior covariance PSD via Jacobi minimum eigenvalue + training consistency
  let probes = if x_probe.length() > 0 {
    x_probe
  } else {
    make_default_probe_points(model.x_train)
  }
  let mut cov_min_eigenvalue = -1.0e30
  let mut psd_ok = false
  let mut psd_detail = "ok"
  match gpr_predict(model, probes, return_cov=true) {
    Err(e) => psd_detail = e.message()
    Ok(pred) =>
      match pred.covariance {
        None => psd_detail = "Missing posterior covariance"
        Some(cov) =>
          match symmetric_min_eigenvalue(cov, probes.length()) {
            Err(e) => psd_detail = e.message()
            Ok(min_ev) => {
              cov_min_eigenvalue = min_ev
              psd_ok = min_ev.is_finite() && min_ev >= -1.0e-9
              psd_detail = "min_eigenvalue=" + min_ev.to_string()
            }
          }
      }
  }
  if !psd_ok {
    all_ok = false
  }
  checks.push({
    name: "posterior_covariance_psd",
    passed: psd_ok,
    metric: cov_min_eigenvalue,
    tolerance: -1.0e-9,
    detail: psd_detail,
  })
  // Training prediction residual (diagnostic, tight for noiseless models)
  let mut interpolation_max_error = 1.0e30
  let mut train_pred_ok = false
  let mut train_pred_detail = "ok"
  match gpr_predict(model, model.x_train, return_cov=false) {
    Err(e) => train_pred_detail = e.message()
    Ok(tp) => {
      let mut max_err = 0.0
      for i = 0; i < n; i = i + 1 {
        let e = (tp.mean[i] - model.y_train[i]).abs()
        if e > max_err {
          max_err = e
        }
      }
      interpolation_max_error = max_err
      train_pred_ok = max_err.is_finite()
      train_pred_detail = "max_train_abs_err=" + max_err.to_string()
    }
  }
  if !train_pred_ok {
    all_ok = false
  }
  checks.push({
    name: "training_prediction_finite",
    passed: train_pred_ok,
    metric: interpolation_max_error,
    tolerance: 1.0e30,
    detail: train_pred_detail,
  })
  {
    certified: all_ok,
    chol_recon_error,
    train_solve_residual,
    lml_recomputed_diff,
    grad_fd_max_error,
    loocv_identity_error,
    cov_min_eigenvalue,
    interpolation_max_error,
    checks,
  }
}

///|
/// Run independent fail-closed audit of a Bayesian Optimization result.
pub fn audit_bo(
  result : BoResult,
  bounds : Array[(Double, Double)],
  direction : OptDirection,
) -> BoAuditCertificate {
  let checks : Array[AuditCheck] = []
  let mut all_ok = true
  let d = bounds.length()
  let hist_ok = result.history.length() >= 2 && result.best_x.length() == d
  if !hist_ok {
    all_ok = false
  }
  checks.push({
    name: "non_empty_bo_history",
    passed: hist_ok,
    metric: result.history.length().to_double(),
    tolerance: 2.0,
    detail: "steps=" + result.history.length().to_string(),
  })
  // Check bounds compliance for every history point and best_x
  let mut within_bounds = true
  let mut max_bound_viol = 0.0
  for i = 0; i < result.history.length(); i = i + 1 {
    let pt = result.history[i].x
    if pt.length() != d {
      within_bounds = false
      max_bound_viol = 1.0e30
    } else {
      for j = 0; j < d; j = j + 1 {
        let (lo, hi) = bounds[j]
        if !pt[j].is_finite() {
          within_bounds = false
          max_bound_viol = 1.0e30
        } else {
          let vlo = lo - pt[j]
          let vhi = pt[j] - hi
          if vlo > max_bound_viol {
            max_bound_viol = vlo
          }
          if vhi > max_bound_viol {
            max_bound_viol = vhi
          }
          if vlo > 1.0e-12 || vhi > 1.0e-12 {
            within_bounds = false
          }
        }
      }
    }
  }
  if result.best_x.length() == d {
    for j = 0; j < d; j = j + 1 {
      let (lo, hi) = bounds[j]
      if !result.best_x[j].is_finite() ||
        result.best_x[j] < lo - 1.0e-12 ||
        result.best_x[j] > hi + 1.0e-12 {
        within_bounds = false
      }
    }
  } else {
    within_bounds = false
  }
  if !within_bounds {
    all_ok = false
  }
  checks.push({
    name: "all_points_within_bounds",
    passed: within_bounds,
    metric: max_bound_viol,
    tolerance: 1.0e-12,
    detail: "max_bound_violation=" + max_bound_viol.to_string(),
  })
  // Check exact incumbent consistency & monotonicity of history best_y
  let mut best_y_consistent = false
  let mut best_diff = 1.0e30
  if result.history.length() > 0 {
    let mut running_best = result.history[0].y
    let mut mono_ok = (result.history[0].best_y - running_best).abs() <= 1.0e-12
    for i = 1; i < result.history.length(); i = i + 1 {
      let yi = result.history[i].y
      if is_better_y(yi, running_best, direction) {
        running_best = yi
      }
      if (result.history[i].best_y - running_best).abs() > 1.0e-12 {
        mono_ok = false
      }
    }
    best_diff = (running_best - result.best_y).abs()
    let expected_red = match direction {
      Minimize => result.initial_best_y - running_best
      Maximize => running_best - result.initial_best_y
    }
    let red_ok = (expected_red - result.regret_reduction).abs() <= 1.0e-12 &&
      result.regret_reduction >= -1.0e-12
    best_y_consistent = mono_ok && best_diff <= 1.0e-12 && red_ok
  }
  if !best_y_consistent {
    all_ok = false
  }
  checks.push({
    name: "incumbent_and_regret_consistency",
    passed: best_y_consistent,
    metric: best_diff,
    tolerance: 1.0e-12,
    detail: "best_y_abs_diff=" + best_diff.to_string(),
  })
  // Audit the final GP surrogate model independently
  let gp_cert = audit_gp(result.final_model)
  if !gp_cert.certified {
    all_ok = false
  }
  let mut gp_detail = "final GP surrogate certified"
  if !gp_cert.certified {
    let sb = StringBuilder::StringBuilder()
    sb.write_string("final GP audit failed:")
    for i = 0; i < gp_cert.checks.length(); i = i + 1 {
      if !gp_cert.checks[i].passed {
        sb.write_string(
          " " + gp_cert.checks[i].name + "(" + gp_cert.checks[i].detail + ")",
        )
      }
    }
    gp_detail = sb.to_string()
  }
  checks.push({
    name: "final_gp_certified",
    passed: gp_cert.certified,
    metric: gp_cert.chol_recon_error,
    tolerance: 1.0e-10,
    detail: gp_detail,
  })
  {
    certified: all_ok,
    all_within_bounds: within_bounds,
    best_y_consistent,
    final_gp_certified: gp_cert.certified,
    checks,
  }
}
