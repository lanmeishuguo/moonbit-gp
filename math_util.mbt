///|
/// Mathematical constants and pure-MoonBit numerical linear algebra & special functions.
let sqrt_pi : Double = 1.772453850905516027298167483341

///|
let sqrt_2 : Double = 1.414213562373095048801688724210

///|
let inv_sqrt_2pi : Double = 0.398942280401432677939946059934

///|
let log_2pi : Double = 1.837877066409345483560659472811

///|
let z_95 : Double = 1.959963984540054

///|
/// Check whether a floating-point value is finite (not NaN and not +/-Inf).
pub fn is_finite_double(x : Double) -> Bool {
  x.is_finite()
}

///|
/// Validate that a 2D feature matrix is non-empty, rectangular, and strictly finite.
pub fn validate_matrix_x(
  x : Array[Array[Double]],
  label : String,
) -> Result[(Int32, Int32), GpError] {
  let n = x.length()
  if n == 0 {
    return Err(DimensionMismatch(label + " must contain at least one sample"))
  }
  let d = x[0].length()
  if d == 0 {
    return Err(DimensionMismatch(label + " must contain at least one feature"))
  }
  for i = 0; i < n; i = i + 1 {
    if x[i].length() != d {
      return Err(
        DimensionMismatch(
          label +
          " row " +
          i.to_string() +
          " has length " +
          x[i].length().to_string() +
          ", expected " +
          d.to_string(),
        ),
      )
    }
    for j = 0; j < d; j = j + 1 {
      if !x[i][j].is_finite() {
        return Err(
          NonFiniteInput(
            label +
            " contains non-finite value at (" +
            i.to_string() +
            "," +
            j.to_string() +
            ")",
          ),
        )
      }
    }
  }
  Ok((n, d))
}

///|
/// Validate a target vector y against expected sample count n.
pub fn validate_vector_y(
  y : Array[Double],
  expected_n : Int32,
) -> Result[Unit, GpError] {
  if y.length() != expected_n {
    return Err(
      DimensionMismatch(
        "y length " +
        y.length().to_string() +
        " does not match X row count " +
        expected_n.to_string(),
      ),
    )
  }
  for i = 0; i < y.length(); i = i + 1 {
    if !y[i].is_finite() {
      return Err(
        NonFiniteInput("y contains non-finite value at index " + i.to_string()),
      )
    }
  }
  Ok(())
}

///|
/// Scaled complementary error function erfcx(x) = exp(x^2) * erfc(x) for x >= 0,
/// derived cleanly from Taylor series (x < 1.2) and Lentz continued fraction (x >= 1.2).
pub fn erfcx_pos(x : Double) -> Double {
  if x < 1.2 {
    let x2 = x * x
    let mut term = x
    let mut sum = x
    let mut k = 1
    while k <= 80 {
      term = term * (2.0 * x2) / (2 * k + 1).to_double()
      sum = sum + term
      if term.abs() <= 1.0e-17 * sum.abs() {
        break
      }
      k = k + 1
    }
    let erf_val = 2.0 / sqrt_pi * @math.exp(-x2) * sum
    (1.0 - erf_val) * @math.exp(x2)
  } else {
    let tiny = 1.0e-300
    let mut f = tiny
    let mut c = f
    let mut d = 0.0
    for k = 1; k <= 250; k = k + 1 {
      let a = if k == 1 { 1.0 } else { (k - 1).to_double() * 0.5 }
      d = x + a * d
      if d.abs() < tiny {
        d = tiny
      }
      c = x + a / c
      if c.abs() < tiny {
        c = tiny
      }
      d = 1.0 / d
      let delta = c * d
      f = f * delta
      if (delta - 1.0).abs() < 1.0e-15 {
        break
      }
    }
    f / sqrt_pi
  }
}

///|
/// Complementary error function erfc(x) accurate to < 1e-14 across all finite Double values.
pub fn erfc(x : Double) -> Double {
  if x.is_nan() {
    return x
  }
  if x == 0.0 {
    return 1.0
  }
  if x < 0.0 {
    return 2.0 - erfc(-x)
  }
  if x > 27.5 {
    return 0.0
  }
  @math.exp(-(x * x)) * erfcx_pos(x)
}

///|
/// Standard normal probability density function phi(z).
pub fn norm_pdf(z : Double) -> Double {
  inv_sqrt_2pi * @math.exp(-0.5 * z * z)
}

///|
/// Standard normal log-density log phi(z).
pub fn norm_log_pdf(z : Double) -> Double {
  -0.5 * log_2pi - 0.5 * z * z
}

///|
/// Standard normal cumulative distribution function Phi(z).
pub fn norm_cdf(z : Double) -> Double {
  0.5 * erfc(-z / sqrt_2)
}

///|
/// Numerically stable log Phi(z) without underflow in deep negative tails.
pub fn log_norm_cdf(z : Double) -> Double {
  if z >= -5.0 {
    @math.ln(norm_cdf(z))
  } else {
    let t = -z / sqrt_2
    -0.5 * z * z + @math.ln(0.5 * erfcx_pos(t))
  }
}

///|
/// Continued fraction C1(t) = 1 / (t + 2 / (t + 3 / (t + ...))) for t > 0,
/// enabling cancellation-free evaluation of 1 - t * Phi(-t) / phi(t) = C1(t) / (t + C1(t)).
fn mills_c1(t : Double) -> Double {
  let tiny = 1.0e-300
  let mut f = tiny
  let mut c = f
  let mut d = 0.0
  for k = 1; k <= 300; k = k + 1 {
    let a = k.to_double()
    d = t + a * d
    if d.abs() < tiny {
      d = tiny
    }
    c = t + a / c
    if c.abs() < tiny {
      c = tiny
    }
    d = 1.0 / d
    let delta = c * d
    f = f * delta
    if (delta - 1.0).abs() < 1.0e-15 {
      break
    }
  }
  f
}

///|
/// Numerically stable log_h(z) = log(z * Phi(z) + phi(z)) for Log-Expected Improvement
/// (Ament et al. 2023), evaluated without subtraction cancellation or underflow for any z.
pub fn log_h_ei(z : Double) -> Double {
  if z > -1.0 {
    @math.ln(z * norm_cdf(z) + norm_pdf(z))
  } else {
    let t = -z
    let c1 = mills_c1(t)
    norm_log_pdf(z) + @math.ln(c1 / (t + c1))
  }
}

///|
/// Compute lower-triangular Cholesky factor L of symmetric n x n matrix A (A = L L^T).
/// Returns Err(NotPositiveDefinite) if any diagonal pivot is <= 0 or non-finite.
pub fn cholesky_decompose(
  a : Array[Double],
  n : Int32,
) -> Result[Array[Double], GpError] {
  if n <= 0 || a.length() != n * n {
    return Err(
      DimensionMismatch("cholesky_decompose expects a non-empty n x n matrix"),
    )
  }
  let l = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j <= i; j = j + 1 {
      let mut sum = a[i * n + j]
      if !sum.is_finite() {
        return Err(
          NonFiniteInput(
            "Non-finite entry in covariance matrix at (" +
            i.to_string() +
            "," +
            j.to_string() +
            ")",
          ),
        )
      }
      for k = 0; k < j; k = k + 1 {
        sum = sum - l[i * n + k] * l[j * n + k]
      }
      if i == j {
        if sum <= 0.0 || !sum.is_finite() {
          return Err(
            NotPositiveDefinite(
              "Matrix is not positive definite at pivot " +
              i.to_string() +
              " (pivot=" +
              sum.to_string() +
              ")",
            ),
          )
        }
        l[i * n + j] = sum.sqrt()
      } else {
        let diag = l[j * n + j]
        if diag <= 0.0 || !diag.is_finite() {
          return Err(
            NotPositiveDefinite(
              "Zero or non-finite Cholesky diagonal at " + j.to_string(),
            ),
          )
        }
        l[i * n + j] = sum / diag
      }
    }
  }
  Ok(l)
}

///|
/// Cholesky decomposition of K + (alpha_noise + jitter) * I with adaptive jitter escalation.
/// Starts at exact jitter = 0.0 and records exact jitter_used and retry count for auditing.
pub fn cholesky_with_jitter(
  k_mat : Array[Double],
  n : Int32,
  alpha_noise : Double,
  max_retries : Int32,
) -> Result[(Array[Double], Double, Int32), GpError] {
  if !alpha_noise.is_finite() || alpha_noise < 0.0 {
    return Err(
      InvalidHyperparameter("alpha noise variance must be finite and >= 0"),
    )
  }
  let work = Array::make(n * n, 0.0)
  for idx = 0; idx < n * n; idx = idx + 1 {
    if !k_mat[idx].is_finite() {
      return Err(NonFiniteInput("Non-finite value in Gram matrix"))
    }
    work[idx] = k_mat[idx]
  }
  for i = 0; i < n; i = i + 1 {
    work[i * n + i] = k_mat[i * n + i] + alpha_noise
  }
  match cholesky_decompose(work, n) {
    Ok(l) => return Ok((l, 0.0, 0))
    Err(NotPositiveDefinite(_)) => {
      let mut jitter = 1.0e-10
      for attempt = 1; attempt <= max_retries; attempt = attempt + 1 {
        for i = 0; i < n; i = i + 1 {
          work[i * n + i] = k_mat[i * n + i] + alpha_noise + jitter
        }
        match cholesky_decompose(work, n) {
          Ok(l) => return Ok((l, jitter, attempt))
          Err(NotPositiveDefinite(_)) => jitter = jitter * 10.0
          Err(other) => return Err(other)
        }
      }
      Err(
        NotPositiveDefinite(
          "Cholesky decomposition failed even after " +
          max_retries.to_string() +
          " adaptive jitter escalations",
        ),
      )
    }
    Err(other) => Err(other)
  }
}

///|
/// Solve L x = b where L is lower-triangular n x n.
pub fn solve_lower_vec(
  l : Array[Double],
  n : Int32,
  b : Array[Double],
) -> Result[Array[Double], GpError] {
  if b.length() != n || l.length() != n * n {
    return Err(DimensionMismatch("solve_lower_vec dimension mismatch"))
  }
  let x = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut sum = b[i]
    for j = 0; j < i; j = j + 1 {
      sum = sum - l[i * n + j] * x[j]
    }
    let diag = l[i * n + i]
    if diag <= 0.0 || !diag.is_finite() {
      return Err(
        NotPositiveDefinite(
          "Non-positive diagonal in solve_lower_vec at " + i.to_string(),
        ),
      )
    }
    x[i] = sum / diag
  }
  Ok(x)
}

///|
/// Solve L^T x = b where L is lower-triangular n x n.
pub fn solve_upper_from_lower_vec(
  l : Array[Double],
  n : Int32,
  b : Array[Double],
) -> Result[Array[Double], GpError] {
  if b.length() != n || l.length() != n * n {
    return Err(
      DimensionMismatch("solve_upper_from_lower_vec dimension mismatch"),
    )
  }
  let x = Array::make(n, 0.0)
  let mut i = n - 1
  while i >= 0 {
    let mut sum = b[i]
    for j = i + 1; j < n; j = j + 1 {
      sum = sum - l[j * n + i] * x[j]
    }
    let diag = l[i * n + i]
    if diag <= 0.0 || !diag.is_finite() {
      return Err(
        NotPositiveDefinite(
          "Non-positive diagonal in solve_upper_from_lower_vec at " +
          i.to_string(),
        ),
      )
    }
    x[i] = sum / diag
    i = i - 1
  }
  Ok(x)
}

///|
/// Solve (L L^T) x = b.
pub fn cholesky_solve_vec(
  l : Array[Double],
  n : Int32,
  b : Array[Double],
) -> Result[Array[Double], GpError] {
  match solve_lower_vec(l, n, b) {
    Err(e) => Err(e)
    Ok(y) => solve_upper_from_lower_vec(l, n, y)
  }
}

///|
/// Solve L V = B where L is n x n lower-triangular and B is n x m (row-major).
pub fn solve_lower_mat(
  l : Array[Double],
  n : Int32,
  b : Array[Double],
  m : Int32,
) -> Result[Array[Double], GpError] {
  if l.length() != n * n || b.length() != n * m {
    return Err(DimensionMismatch("solve_lower_mat dimension mismatch"))
  }
  let v = Array::make(n * m, 0.0)
  for col = 0; col < m; col = col + 1 {
    for i = 0; i < n; i = i + 1 {
      let mut sum = b[i * m + col]
      for j = 0; j < i; j = j + 1 {
        sum = sum - l[i * n + j] * v[j * m + col]
      }
      let diag = l[i * n + i]
      if diag <= 0.0 || !diag.is_finite() {
        return Err(
          NotPositiveDefinite(
            "Non-positive diagonal in solve_lower_mat at " + i.to_string(),
          ),
        )
      }
      v[i * m + col] = sum / diag
    }
  }
  Ok(v)
}

///|
/// Compute exact inverse K^{-1} = (L L^T)^{-1} as an n x n symmetric row-major matrix.
pub fn cholesky_inverse(
  l : Array[Double],
  n : Int32,
) -> Result[Array[Double], GpError] {
  if l.length() != n * n || n <= 0 {
    return Err(DimensionMismatch("cholesky_inverse dimension mismatch"))
  }
  // Compute L^{-1} (lower triangular)
  let linv = Array::make(n * n, 0.0)
  for j = 0; j < n; j = j + 1 {
    let diag_j = l[j * n + j]
    if diag_j <= 0.0 || !diag_j.is_finite() {
      return Err(
        NotPositiveDefinite(
          "Non-positive diagonal in cholesky_inverse at " + j.to_string(),
        ),
      )
    }
    linv[j * n + j] = 1.0 / diag_j
    for i = j + 1; i < n; i = i + 1 {
      let mut sum = 0.0
      for k = j; k < i; k = k + 1 {
        sum = sum - l[i * n + k] * linv[k * n + j]
      }
      let diag_i = l[i * n + i]
      if diag_i <= 0.0 || !diag_i.is_finite() {
        return Err(
          NotPositiveDefinite(
            "Non-positive diagonal in cholesky_inverse at " + i.to_string(),
          ),
        )
      }
      linv[i * n + j] = sum / diag_i
    }
  }
  // K^{-1} = L^{-T} L^{-1}
  let kinv = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j <= i; j = j + 1 {
      let mut sum = 0.0
      for k = i; k < n; k = k + 1 {
        sum = sum + linv[k * n + i] * linv[k * n + j]
      }
      kinv[i * n + j] = sum
      kinv[j * n + i] = sum
    }
  }
  Ok(kinv)
}

///|
/// Compute L * L^T for lower-triangular n x n matrix L.
pub fn lower_mul_transpose(l : Array[Double], n : Int32) -> Array[Double] {
  let out = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j <= i; j = j + 1 {
      let mut sum = 0.0
      for k = 0; k <= j; k = k + 1 {
        sum = sum + l[i * n + k] * l[j * n + k]
      }
      out[i * n + j] = sum
      out[j * n + i] = sum
    }
  }
  out
}

///|
/// Frobenius norm of an n x m flat matrix.
pub fn frobenius_norm(a : Array[Double]) -> Double {
  let mut sum = 0.0
  for i = 0; i < a.length(); i = i + 1 {
    sum = sum + a[i] * a[i]
  }
  sum.sqrt()
}

///|
/// Minimum eigenvalue of a symmetric n x n matrix via cyclic Jacobi rotations.
/// Used by `audit_gp` to verify posterior covariance PSD compliance.
pub fn symmetric_min_eigenvalue(
  sym : Array[Double],
  n : Int32,
) -> Result[Double, GpError] {
  if n <= 0 || sym.length() != n * n {
    return Err(DimensionMismatch("symmetric_min_eigenvalue dimension mismatch"))
  }
  let a = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      let v = 0.5 * (sym[i * n + j] + sym[j * n + i])
      if !v.is_finite() {
        return Err(
          NonFiniteInput("Non-finite entry in symmetric matrix eigensolver"),
        )
      }
      a[i * n + j] = v
    }
  }
  if n == 1 {
    return Ok(a[0])
  }
  let max_sweeps = 60
  for _sweep = 0; _sweep < max_sweeps; _sweep = _sweep + 1 {
    let mut max_off = 0.0
    for p = 0; p < n; p = p + 1 {
      for q = p + 1; q < n; q = q + 1 {
        let apq = a[p * n + q]
        if apq.abs() > max_off {
          max_off = apq.abs()
        }
        if apq.abs() > 1.0e-14 {
          let app = a[p * n + p]
          let aqq = a[q * n + q]
          let tau = (aqq - app) / (2.0 * apq)
          let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
          } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
          }
          let c = 1.0 / (1.0 + t * t).sqrt()
          let s = t * c
          let rho = s / (1.0 + c)
          a[p * n + p] = app - t * apq
          a[q * n + q] = aqq + t * apq
          a[p * n + q] = 0.0
          a[q * n + p] = 0.0
          for r = 0; r < n; r = r + 1 {
            if r != p && r != q {
              let arp = a[r * n + p]
              let arq = a[r * n + q]
              let new_rp = arp - s * (arq + rho * arp)
              let new_rq = arq + s * (arp - rho * arq)
              a[r * n + p] = new_rp
              a[p * n + r] = new_rp
              a[r * n + q] = new_rq
              a[q * n + r] = new_rq
            }
          }
        }
      }
    }
    if max_off <= 1.0e-13 {
      break
    }
  }
  let mut min_ev = a[0]
  for i = 1; i < n; i = i + 1 {
    let ev = a[i * n + i]
    if ev < min_ev {
      min_ev = ev
    }
  }
  Ok(min_ev)
}

///|
/// Deterministic SplitMix64 PRNG portable across js, wasm-gc, and native targets.
priv struct SplitMix64 {
  mut state : UInt64
}

///|
fn SplitMix64::new(seed : UInt64) -> SplitMix64 {
  { state: seed, }
}

///|
fn SplitMix64::next_u64(self : SplitMix64) -> UInt64 {
  self.state = self.state + 0x9E3779B97F4A7C15UL
  let mut z = self.state
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL
  z ^ (z >> 31)
}

///|
/// Uniform float in [0, 1) using top 53 bits of SplitMix64 output.
fn SplitMix64::next_unit(self : SplitMix64) -> Double {
  let u = self.next_u64() >> 11
  u.to_double() / 9007199254740992.0
}

///|
/// Standard normal N(0, 1) draw via Box-Muller transform.
fn SplitMix64::next_normal(self : SplitMix64) -> Double {
  let mut u1 = self.next_unit()
  if u1 < 1.0e-15 {
    u1 = 1.0e-15
  }
  let u2 = self.next_unit()
  (-2.0 * @math.ln(u1)).sqrt() * @math.cos(2.0 * @math.PI * u2)
}

///|
/// Van der Corput radical inverse in prime base for deterministic quasi-random exploration.
fn van_der_corput(index : Int32, base : Int32) -> Double {
  let mut f = 1.0
  let mut r = 0.0
  let mut n = index
  let bf = base.to_double()
  while n > 0 {
    f = f / bf
    r = r + f * (n % base).to_double()
    n = n / base
  }
  r
}

///|
/// First 16 prime numbers for low-discrepancy Halton quasi-random sequences.
let halton_primes : Array[Int32] = [
  2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
]

///|
/// Generate a deterministic Halton point in [0, 1]^d for 1-based index.
fn halton_point(index : Int32, dim : Int32, rng : SplitMix64) -> Array[Double] {
  let pt = Array::make(dim, 0.0)
  for d = 0; d < dim; d = d + 1 {
    if d < halton_primes.length() {
      pt[d] = van_der_corput(index, halton_primes[d])
    } else {
      pt[d] = rng.next_unit()
    }
  }
  pt
}
