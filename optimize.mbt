///|
/// Pure-MoonBit box-constrained Projected L-BFGS-B optimizer for GP hyperparameter tuning.
pub(all) struct LbfgsResult {
  x : Array[Double]
  fun_val : Double
  grad : Array[Double]
  iterations : Int32
  n_evals : Int32
  converged : Bool
  proj_grad_inf : Double
}

///|
fn clamp_to_bounds(
  x : Array[Double],
  bounds : Array[(Double, Double)],
) -> Array[Double] {
  let n = x.length()
  let out = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let (lo, hi) = bounds[i]
    let mut v = x[i]
    if v < lo {
      v = lo
    }
    if v > hi {
      v = hi
    }
    out[i] = v
  }
  out
}

///|
fn validate_bounds(
  bounds : Array[(Double, Double)],
  dim : Int32,
) -> Result[Unit, GpError] {
  if bounds.length() != dim {
    return Err(
      DimensionMismatch(
        "bounds length " +
        bounds.length().to_string() +
        " does not match parameter dimension " +
        dim.to_string(),
      ),
    )
  }
  for i = 0; i < dim; i = i + 1 {
    let (lo, hi) = bounds[i]
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
      return Err(
        InvalidConfig(
          "Invalid optimization bound at index " +
          i.to_string() +
          ": [" +
          lo.to_string() +
          ", " +
          hi.to_string() +
          "]",
        ),
      )
    }
  }
  Ok(())
}

///|
fn vec_dot(a : Array[Double], b : Array[Double]) -> Double {
  let mut s = 0.0
  for i = 0; i < a.length(); i = i + 1 {
    s = s + a[i] * b[i]
  }
  s
}

///|
fn proj_grad_norm_inf(
  x : Array[Double],
  g : Array[Double],
  bounds : Array[(Double, Double)],
) -> Double {
  let mut max_pg = 0.0
  for i = 0; i < x.length(); i = i + 1 {
    let (lo, hi) = bounds[i]
    let mut shifted = x[i] - g[i]
    if shifted < lo {
      shifted = lo
    }
    if shifted > hi {
      shifted = hi
    }
    let pg = (x[i] - shifted).abs()
    if pg > max_pg {
      max_pg = pg
    }
  }
  max_pg
}

///|
/// Minimize a smooth box-constrained function f(x) with analytical gradient g(x)
/// using Projected L-BFGS-B (two-loop recursion with active-set projection and
/// backtracking Armijo line search).
pub fn minimize_lbfgs_box(
  eval_fn : (Array[Double]) -> Result[(Double, Array[Double]), GpError],
  x0 : Array[Double],
  bounds : Array[(Double, Double)],
  max_iter~ : Int32 = 100,
  gtol~ : Double = 1.0e-7,
  ftol~ : Double = 1.0e-12,
) -> Result[LbfgsResult, GpError] {
  let dim = x0.length()
  if dim == 0 {
    return Err(DimensionMismatch("L-BFGS-B requires at least one parameter"))
  }
  if validate_bounds(bounds, dim) is Err(e) {
    return Err(e)
  }
  for i = 0; i < dim; i = i + 1 {
    if !x0[i].is_finite() {
      return Err(
        NonFiniteInput(
          "Initial x0 contains non-finite value at " + i.to_string(),
        ),
      )
    }
  }
  let mut x = clamp_to_bounds(x0, bounds)
  let mut n_evals = 0
  let (f0, g0) = match eval_fn(x) {
    Err(e) => return Err(e)
    Ok(res) => res
  }
  n_evals = n_evals + 1
  if !f0.is_finite() || g0.length() != dim {
    return Err(
      OptimizationError(
        "Objective returned non-finite value or invalid gradient",
      ),
    )
  }
  let mut f = f0
  let mut g = g0
  let m_hist = 10
  let s_hist : Array[Array[Double]] = []
  let y_hist : Array[Array[Double]] = []
  let rho_hist : Array[Double] = []
  let mut converged = false
  let mut iters_done = 0
  let mut pg_inf = proj_grad_norm_inf(x, g, bounds)
  if pg_inf <= gtol {
    return Ok({
      x,
      fun_val: f,
      grad: g,
      iterations: 0,
      n_evals,
      converged: true,
      proj_grad_inf: pg_inf,
    })
  }
  for iter = 0; iter < max_iter; iter = iter + 1 {
    iters_done = iter + 1
    pg_inf = proj_grad_norm_inf(x, g, bounds)
    if pg_inf <= gtol {
      converged = true
      break
    }
    // Determine active-set free coordinates
    let free = Array::make(dim, true)
    let mut any_free = false
    for i = 0; i < dim; i = i + 1 {
      let (lo, hi) = bounds[i]
      if (x[i] <= lo + 1.0e-12 && g[i] >= 0.0) ||
        (x[i] >= hi - 1.0e-12 && g[i] <= 0.0) {
        free[i] = false
      } else {
        any_free = true
      }
    }
    if !any_free {
      converged = true
      break
    }
    // Projected L-BFGS two-loop recursion on free subspace
    let q = Array::make(dim, 0.0)
    for i = 0; i < dim; i = i + 1 {
      q[i] = if free[i] { g[i] } else { 0.0 }
    }
    let hlen = s_hist.length()
    let alphas = Array::make(hlen, 0.0)
    let mut k = hlen - 1
    while k >= 0 {
      let mut dot_sq = 0.0
      for i = 0; i < dim; i = i + 1 {
        if free[i] {
          dot_sq = dot_sq + s_hist[k][i] * q[i]
        }
      }
      let a = rho_hist[k] * dot_sq
      alphas[k] = a
      for i = 0; i < dim; i = i + 1 {
        if free[i] {
          q[i] = q[i] - a * y_hist[k][i]
        }
      }
      k = k - 1
    }
    let mut gamma = 1.0
    if hlen > 0 {
      let last = hlen - 1
      let mut sy = 0.0
      let mut yy = 0.0
      for i = 0; i < dim; i = i + 1 {
        if free[i] {
          sy = sy + s_hist[last][i] * y_hist[last][i]
          yy = yy + y_hist[last][i] * y_hist[last][i]
        }
      }
      if sy > 1.0e-14 && yy > 1.0e-14 {
        gamma = sy / yy
        if gamma > 1.0e4 {
          gamma = 1.0e4
        }
        if gamma < 1.0e-4 {
          gamma = 1.0e-4
        }
      }
    }
    let r = Array::make(dim, 0.0)
    for i = 0; i < dim; i = i + 1 {
      r[i] = if free[i] { gamma * q[i] } else { 0.0 }
    }
    for j = 0; j < hlen; j = j + 1 {
      let mut dot_yr = 0.0
      for i = 0; i < dim; i = i + 1 {
        if free[i] {
          dot_yr = dot_yr + y_hist[j][i] * r[i]
        }
      }
      let beta = rho_hist[j] * dot_yr
      let coeff = alphas[j] - beta
      for i = 0; i < dim; i = i + 1 {
        if free[i] {
          r[i] = r[i] + s_hist[j][i] * coeff
        }
      }
    }
    let p = Array::make(dim, 0.0)
    let mut dir_deriv = 0.0
    for i = 0; i < dim; i = i + 1 {
      if free[i] {
        p[i] = -r[i]
        dir_deriv = dir_deriv + g[i] * p[i]
      }
    }
    // Reset to scaled projected steepest descent if non-descent
    if !dir_deriv.is_finite() || dir_deriv >= -1.0e-15 {
      s_hist.clear()
      y_hist.clear()
      rho_hist.clear()
      let mut gnorm2 = 0.0
      for i = 0; i < dim; i = i + 1 {
        if free[i] {
          gnorm2 = gnorm2 + g[i] * g[i]
        }
      }
      let gnorm = gnorm2.sqrt()
      let scale = if gnorm > 1.0 { 1.0 / gnorm } else { 1.0 }
      dir_deriv = 0.0
      for i = 0; i < dim; i = i + 1 {
        if free[i] {
          p[i] = -g[i] * scale
          dir_deriv = dir_deriv + g[i] * p[i]
        } else {
          p[i] = 0.0
        }
      }
    }
    // Clamp maximum trial step length in log-parameter space for numerical stability
    let mut p_inf = 0.0
    for i = 0; i < dim; i = i + 1 {
      if p[i].abs() > p_inf {
        p_inf = p[i].abs()
      }
    }
    if p_inf > 5.0 {
      let scale = 5.0 / p_inf
      for i = 0; i < dim; i = i + 1 {
        p[i] = p[i] * scale
      }
    }
    // Projected backtracking Armijo line search
    let mut step = 1.0
    let mut accepted = false
    let mut next_x = x
    let mut next_f = f
    let mut next_g = g
    let mut best_fallback_x = x
    let mut best_fallback_f = f
    let mut best_fallback_g = g
    let mut has_fallback = false
    for _ls = 0; _ls < 24; _ls = _ls + 1 {
      let cand = Array::make(dim, 0.0)
      let mut proj_dir_deriv = 0.0
      let mut step_norm2 = 0.0
      for i = 0; i < dim; i = i + 1 {
        let (lo, hi) = bounds[i]
        let mut v = x[i] + step * p[i]
        if v < lo {
          v = lo
        }
        if v > hi {
          v = hi
        }
        cand[i] = v
        let dx = v - x[i]
        proj_dir_deriv = proj_dir_deriv + g[i] * dx
        step_norm2 = step_norm2 + dx * dx
      }
      if step_norm2 <= 1.0e-30 {
        break
      }
      n_evals = n_evals + 1
      match eval_fn(cand) {
        Err(_eval_err) => step = step * 0.5
        Ok((fc, gc)) =>
          if !fc.is_finite() || gc.length() != dim {
            step = step * 0.5
          } else {
            if fc < best_fallback_f {
              best_fallback_f = fc
              best_fallback_x = cand
              best_fallback_g = gc
              has_fallback = true
            }
            if fc <= f + 1.0e-4 * proj_dir_deriv {
              next_x = cand
              next_f = fc
              next_g = gc
              accepted = true
              break
            }
            step = step * 0.5
          }
      }
    }
    if !accepted && has_fallback {
      next_x = best_fallback_x
      next_f = best_fallback_f
      next_g = best_fallback_g
      accepted = true
    }
    if !accepted {
      // If we were using L-BFGS history and failed line search, try clearing history once
      if s_hist.length() > 0 {
        s_hist.clear()
        y_hist.clear()
        rho_hist.clear()
        continue
      }
      break
    }
    let s = Array::make(dim, 0.0)
    let y = Array::make(dim, 0.0)
    for i = 0; i < dim; i = i + 1 {
      s[i] = next_x[i] - x[i]
      y[i] = next_g[i] - g[i]
    }
    let sy = vec_dot(s, y)
    let ss = vec_dot(s, s)
    let yy = vec_dot(y, y)
    if sy > 1.0e-12 * (ss * yy).sqrt() && sy > 1.0e-20 {
      if s_hist.length() >= m_hist {
        let _ = s_hist.remove(0)
        let _ = y_hist.remove(0)
        let _ = rho_hist.remove(0)
      }
      s_hist.push(s)
      y_hist.push(y)
      rho_hist.push(1.0 / sy)
    }
    let f_diff = (f - next_f).abs()
    x = next_x
    f = next_f
    g = next_g
    pg_inf = proj_grad_norm_inf(x, g, bounds)
    if pg_inf <= gtol ||
      (f_diff <= ftol * (1.0 + f.abs()) && ss.sqrt() <= 1.0e-9) {
      converged = true
      break
    }
  }
  Ok({
    x,
    fun_val: f,
    grad: g,
    iterations: iters_done,
    n_evals,
    converged,
    proj_grad_inf: pg_inf,
  })
}
