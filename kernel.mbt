///|
/// Composable algebraic covariance kernel AST with exact analytical log-hyperparameter gradients.
/// Matches the mathematical semantics of `scikit-learn.gaussian_process.kernels`.
#derive(Eq, Debug)
pub(all) enum Kernel {
  RBF(Array[Double])
  Matern12(Array[Double])
  Matern32(Array[Double])
  Matern52(Array[Double])
  RationalQuadratic(Double, Double)
  Periodic(Double, Double)
  DotProduct(Double)
  ConstantKernel(Double)
  WhiteKernel(Double)
  SumKernel(Kernel, Kernel)
  ProductKernel(Kernel, Kernel)
  ExpKernel(Kernel, Double)
}

///|
/// Isotropic Squared Exponential (RBF) kernel with scalar length scale.
pub fn rbf(length_scale : Double) -> Kernel {
  RBF([length_scale])
}

///|
/// Anisotropic (ARD) Squared Exponential (RBF) kernel with per-dimension length scales.
pub fn rbf_ard(length_scales : Array[Double]) -> Kernel {
  RBF(length_scales)
}

///|
/// Isotropic Matérn nu=1/2 (Exponential) kernel.
pub fn matern12(length_scale : Double) -> Kernel {
  Matern12([length_scale])
}

///|
/// Anisotropic (ARD) Matérn nu=1/2 kernel.
pub fn matern12_ard(length_scales : Array[Double]) -> Kernel {
  Matern12(length_scales)
}

///|
/// Isotropic Matérn nu=3/2 kernel.
pub fn matern32(length_scale : Double) -> Kernel {
  Matern32([length_scale])
}

///|
/// Anisotropic (ARD) Matérn nu=3/2 kernel.
pub fn matern32_ard(length_scales : Array[Double]) -> Kernel {
  Matern32(length_scales)
}

///|
/// Isotropic Matérn nu=5/2 kernel.
pub fn matern52(length_scale : Double) -> Kernel {
  Matern52([length_scale])
}

///|
/// Anisotropic (ARD) Matérn nu=5/2 kernel.
pub fn matern52_ard(length_scales : Array[Double]) -> Kernel {
  Matern52(length_scales)
}

///|
/// Rational Quadratic kernel (infinite scale mixture of RBF kernels) with length_scale and alpha.
pub fn rational_quadratic(length_scale : Double, alpha : Double) -> Kernel {
  RationalQuadratic(length_scale, alpha)
}

///|
/// Periodic (ExpSineSquared) kernel with length_scale and periodicity.
pub fn periodic(length_scale : Double, periodicity : Double) -> Kernel {
  Periodic(length_scale, periodicity)
}

///|
/// Non-stationary DotProduct (Linear) kernel k(x, x') = sigma_0^2 + x . x'.
pub fn dot_product(sigma_0 : Double) -> Kernel {
  DotProduct(sigma_0)
}

///|
/// Constant variance scale kernel k(x, x') = constant_value.
pub fn constant_kernel(constant_value : Double) -> Kernel {
  ConstantKernel(constant_value)
}

///|
/// Independent white observation noise kernel k(x_i, x_j) = noise_level * delta_{ij}.
pub fn white_kernel(noise_level : Double) -> Kernel {
  WhiteKernel(noise_level)
}

///|
/// Additive kernel combinator k1 + k2.
pub fn sum_kernel(k1 : Kernel, k2 : Kernel) -> Kernel {
  SumKernel(k1, k2)
}

///|
/// Multiplicative kernel combinator k1 * k2.
pub fn product_kernel(k1 : Kernel, k2 : Kernel) -> Kernel {
  ProductKernel(k1, k2)
}

///|
/// Exponentiation kernel combinator k ^ exponent (mirrors `sklearn` `Exponentiation`, e.g. polynomial kernels).
pub fn pow_kernel(k : Kernel, exponent : Double) -> Kernel {
  ExpKernel(k, exponent)
}

///|
fn eval_kernel_pow(base : Double, p : Double) -> Double {
  if p == 1.0 {
    return base
  }
  if p == 2.0 {
    return base * base
  }
  if p == 3.0 {
    return base * base * base
  }
  if p >= 0.0 && p <= 100.0 && p == p.floor() {
    let mut n = p.to_int()
    let mut res = 1.0
    let mut b = base
    while n > 0 {
      if (n & 1) == 1 {
        res = res * b
      }
      b = b * b
      n = n >> 1
    }
    return res
  }
  @math.pow(base, p)
}

///|
pub impl Add for Kernel with fn add(self, other) {
  SumKernel(self, other)
}

///|
pub impl Mul for Kernel with fn mul(self, other) {
  ProductKernel(self, other)
}

///|
fn format_ls_array(ls : Array[Double]) -> String {
  let sb = StringBuilder::StringBuilder()
  for i = 0; i < ls.length(); i = i + 1 {
    if i > 0 {
      sb.write_string(", ")
    }
    sb.write_string(ls[i].to_string())
  }
  sb.to_string()
}

///|
/// Format a kernel AST into a canonical parseable expression string.
pub fn kernel_to_string(k : Kernel) -> String {
  match k {
    RBF(ls) => "RBF(" + format_ls_array(ls) + ")"
    Matern12(ls) => "Matern12(" + format_ls_array(ls) + ")"
    Matern32(ls) => "Matern32(" + format_ls_array(ls) + ")"
    Matern52(ls) => "Matern52(" + format_ls_array(ls) + ")"
    RationalQuadratic(l, a) =>
      "RationalQuadratic(" + l.to_string() + ", " + a.to_string() + ")"
    Periodic(l, p) => "Periodic(" + l.to_string() + ", " + p.to_string() + ")"
    DotProduct(s0) => "DotProduct(" + s0.to_string() + ")"
    ConstantKernel(c) => "Constant(" + c.to_string() + ")"
    WhiteKernel(w) => "White(" + w.to_string() + ")"
    SumKernel(a, b) => kernel_to_string(a) + " + " + kernel_to_string(b)
    ProductKernel(a, b) => {
      let sa = match a {
        SumKernel(_, _) => "(" + kernel_to_string(a) + ")"
        RBF(_)
        | Matern12(_)
        | Matern32(_)
        | Matern52(_)
        | RationalQuadratic(_, _)
        | Periodic(_, _)
        | DotProduct(_)
        | ConstantKernel(_)
        | WhiteKernel(_)
        | ProductKernel(_, _)
        | ExpKernel(_, _) => kernel_to_string(a)
      }
      let sb_str = match b {
        SumKernel(_, _) => "(" + kernel_to_string(b) + ")"
        RBF(_)
        | Matern12(_)
        | Matern32(_)
        | Matern52(_)
        | RationalQuadratic(_, _)
        | Periodic(_, _)
        | DotProduct(_)
        | ConstantKernel(_)
        | WhiteKernel(_)
        | ProductKernel(_, _)
        | ExpKernel(_, _) => kernel_to_string(b)
      }
      sa + " * " + sb_str
    }
    ExpKernel(inner, p) => {
      let si = match inner {
        SumKernel(_, _) | ProductKernel(_, _) | ExpKernel(_, _) =>
          "(" + kernel_to_string(inner) + ")"
        RBF(_)
        | Matern12(_)
        | Matern32(_)
        | Matern52(_)
        | RationalQuadratic(_, _)
        | Periodic(_, _)
        | DotProduct(_)
        | ConstantKernel(_)
        | WhiteKernel(_) => kernel_to_string(inner)
      }
      si + " ^ " + p.to_string()
    }
  }
}

///|
pub impl Show for Kernel with fn output(self, logger) {
  logger.write_string(kernel_to_string(self))
}

///|
/// Return the number of positive hyperparameters in a kernel tree.
pub fn kernel_num_params(k : Kernel) -> Int32 {
  match k {
    RBF(ls) => ls.length()
    Matern12(ls) => ls.length()
    Matern32(ls) => ls.length()
    Matern52(ls) => ls.length()
    RationalQuadratic(_, _) => 2
    Periodic(_, _) => 2
    DotProduct(_) => 1
    ConstantKernel(_) => 1
    WhiteKernel(_) => 1
    SumKernel(a, b) => kernel_num_params(a) + kernel_num_params(b)
    ProductKernel(a, b) => kernel_num_params(a) + kernel_num_params(b)
    ExpKernel(inner, _) => kernel_num_params(inner)
  }
}

///|
fn validate_length_scales(
  name : String,
  ls : Array[Double],
  n_features : Int32,
) -> Result[Unit, GpError] {
  if ls.length() == 0 {
    return Err(
      InvalidHyperparameter(name + " length_scales array must be non-empty"),
    )
  }
  if n_features > 0 && ls.length() != 1 && ls.length() != n_features {
    return Err(
      DimensionMismatch(
        name +
        " ARD length_scales length (" +
        ls.length().to_string() +
        ") must be 1 or match n_features (" +
        n_features.to_string() +
        ")",
      ),
    )
  }
  for i = 0; i < ls.length(); i = i + 1 {
    if !ls[i].is_finite() || ls[i] <= 0.0 {
      return Err(
        InvalidHyperparameter(
          name +
          " length_scale[" +
          i.to_string() +
          "] must be finite and > 0, got " +
          ls[i].to_string(),
        ),
      )
    }
  }
  Ok(())
}

///|
/// Validate all hyperparameters and ARD dimensionality of a kernel against n_features
/// (pass n_features = 0 to skip dimensionality check).
pub fn kernel_validate(k : Kernel, n_features : Int32) -> Result[Unit, GpError] {
  match k {
    RBF(ls) => validate_length_scales("RBF", ls, n_features)
    Matern12(ls) => validate_length_scales("Matern12", ls, n_features)
    Matern32(ls) => validate_length_scales("Matern32", ls, n_features)
    Matern52(ls) => validate_length_scales("Matern52", ls, n_features)
    RationalQuadratic(l, a) => {
      if !l.is_finite() || l <= 0.0 {
        return Err(
          InvalidHyperparameter(
            "RationalQuadratic length_scale must be finite and > 0",
          ),
        )
      }
      if !a.is_finite() || a <= 0.0 {
        return Err(
          InvalidHyperparameter(
            "RationalQuadratic alpha must be finite and > 0",
          ),
        )
      }
      Ok(())
    }
    Periodic(l, p) => {
      if !l.is_finite() || l <= 0.0 {
        return Err(
          InvalidHyperparameter("Periodic length_scale must be finite and > 0"),
        )
      }
      if !p.is_finite() || p <= 0.0 {
        return Err(
          InvalidHyperparameter("Periodic periodicity must be finite and > 0"),
        )
      }
      Ok(())
    }
    DotProduct(s0) => {
      if !s0.is_finite() || s0 <= 0.0 {
        return Err(
          InvalidHyperparameter("DotProduct sigma_0 must be finite and > 0"),
        )
      }
      Ok(())
    }
    ConstantKernel(c) => {
      if !c.is_finite() || c <= 0.0 {
        return Err(
          InvalidHyperparameter(
            "ConstantKernel constant_value must be finite and > 0",
          ),
        )
      }
      Ok(())
    }
    WhiteKernel(w) => {
      if !w.is_finite() || w <= 0.0 {
        return Err(
          InvalidHyperparameter(
            "WhiteKernel noise_level must be finite and > 0",
          ),
        )
      }
      Ok(())
    }
    SumKernel(a, b) =>
      match kernel_validate(a, n_features) {
        Err(e) => Err(e)
        Ok(_) => kernel_validate(b, n_features)
      }
    ProductKernel(a, b) =>
      match kernel_validate(a, n_features) {
        Err(e) => Err(e)
        Ok(_) => kernel_validate(b, n_features)
      }
    ExpKernel(inner, p) => {
      if !p.is_finite() || p <= 0.0 {
        return Err(
          InvalidHyperparameter("ExpKernel exponent must be finite and > 0"),
        )
      }
      kernel_validate(inner, n_features)
    }
  }
}

///|
fn append_param_names(k : Kernel, prefix : String, out : Array[String]) -> Unit {
  match k {
    RBF(ls) =>
      if ls.length() == 1 {
        out.push(prefix + "rbf.length_scale")
      } else {
        for i = 0; i < ls.length(); i = i + 1 {
          out.push(prefix + "rbf.length_scale_" + i.to_string())
        }
      }
    Matern12(ls) =>
      if ls.length() == 1 {
        out.push(prefix + "matern12.length_scale")
      } else {
        for i = 0; i < ls.length(); i = i + 1 {
          out.push(prefix + "matern12.length_scale_" + i.to_string())
        }
      }
    Matern32(ls) =>
      if ls.length() == 1 {
        out.push(prefix + "matern32.length_scale")
      } else {
        for i = 0; i < ls.length(); i = i + 1 {
          out.push(prefix + "matern32.length_scale_" + i.to_string())
        }
      }
    Matern52(ls) =>
      if ls.length() == 1 {
        out.push(prefix + "matern52.length_scale")
      } else {
        for i = 0; i < ls.length(); i = i + 1 {
          out.push(prefix + "matern52.length_scale_" + i.to_string())
        }
      }
    RationalQuadratic(_, _) => {
      out.push(prefix + "rq.length_scale")
      out.push(prefix + "rq.alpha")
    }
    Periodic(_, _) => {
      out.push(prefix + "periodic.length_scale")
      out.push(prefix + "periodic.periodicity")
    }
    DotProduct(_) => out.push(prefix + "dot_product.sigma_0")
    ConstantKernel(_) => out.push(prefix + "constant.value")
    WhiteKernel(_) => out.push(prefix + "white.noise_level")
    SumKernel(a, b) => {
      append_param_names(a, prefix + "k1.", out)
      append_param_names(b, prefix + "k2.", out)
    }
    ProductKernel(a, b) => {
      append_param_names(a, prefix + "k1.", out)
      append_param_names(b, prefix + "k2.", out)
    }
    ExpKernel(inner, _) => append_param_names(inner, prefix + "exp.", out)
  }
}

///|
/// Return ordered names for each hyperparameter in the kernel tree.
pub fn kernel_param_names(k : Kernel) -> Array[String] {
  let out : Array[String] = []
  append_param_names(k, "", out)
  out
}

///|
fn append_log_theta(k : Kernel, out : Array[Double]) -> Result[Unit, GpError] {
  match k {
    RBF(ls) | Matern12(ls) | Matern32(ls) | Matern52(ls) => {
      for i = 0; i < ls.length(); i = i + 1 {
        if !ls[i].is_finite() || ls[i] <= 0.0 {
          return Err(
            InvalidHyperparameter("Kernel length_scale must be finite and > 0"),
          )
        }
        out.push(@math.ln(ls[i]))
      }
      Ok(())
    }
    RationalQuadratic(l, a) => {
      if !l.is_finite() || l <= 0.0 || !a.is_finite() || a <= 0.0 {
        return Err(
          InvalidHyperparameter(
            "RationalQuadratic parameters must be finite and > 0",
          ),
        )
      }
      out.push(@math.ln(l))
      out.push(@math.ln(a))
      Ok(())
    }
    Periodic(l, p) => {
      if !l.is_finite() || l <= 0.0 || !p.is_finite() || p <= 0.0 {
        return Err(
          InvalidHyperparameter("Periodic parameters must be finite and > 0"),
        )
      }
      out.push(@math.ln(l))
      out.push(@math.ln(p))
      Ok(())
    }
    DotProduct(s0) => {
      if !s0.is_finite() || s0 <= 0.0 {
        return Err(
          InvalidHyperparameter("DotProduct sigma_0 must be finite and > 0"),
        )
      }
      out.push(@math.ln(s0))
      Ok(())
    }
    ConstantKernel(c) => {
      if !c.is_finite() || c <= 0.0 {
        return Err(
          InvalidHyperparameter("ConstantKernel value must be finite and > 0"),
        )
      }
      out.push(@math.ln(c))
      Ok(())
    }
    WhiteKernel(w) => {
      if !w.is_finite() || w <= 0.0 {
        return Err(
          InvalidHyperparameter(
            "WhiteKernel noise_level must be finite and > 0",
          ),
        )
      }
      out.push(@math.ln(w))
      Ok(())
    }
    SumKernel(a, b) =>
      match append_log_theta(a, out) {
        Err(e) => Err(e)
        Ok(_) => append_log_theta(b, out)
      }
    ProductKernel(a, b) =>
      match append_log_theta(a, out) {
        Err(e) => Err(e)
        Ok(_) => append_log_theta(b, out)
      }
    ExpKernel(inner, p) => {
      if !p.is_finite() || p <= 0.0 {
        return Err(
          InvalidHyperparameter("ExpKernel exponent must be finite and > 0"),
        )
      }
      append_log_theta(inner, out)
    }
  }
}

///|
/// Extract flat vector of log-transformed hyperparameters (theta = ln(params)).
pub fn kernel_get_log_theta(k : Kernel) -> Result[Array[Double], GpError] {
  let out : Array[Double] = []
  match append_log_theta(k, out) {
    Err(e) => Err(e)
    Ok(_) => Ok(out)
  }
}

///|
fn set_log_theta_at(
  k : Kernel,
  log_theta : Array[Double],
  offset : Int32,
) -> Result[(Kernel, Int32), GpError] {
  match k {
    RBF(ls) => {
      let n = ls.length()
      let next = Array::make(n, 0.0)
      for i = 0; i < n; i = i + 1 {
        let v = @math.exp(log_theta[offset + i])
        if !v.is_finite() || v <= 0.0 {
          return Err(
            InvalidHyperparameter("RBF log_theta produced non-finite value"),
          )
        }
        next[i] = v
      }
      Ok((RBF(next), offset + n))
    }
    Matern12(ls) => {
      let n = ls.length()
      let next = Array::make(n, 0.0)
      for i = 0; i < n; i = i + 1 {
        let v = @math.exp(log_theta[offset + i])
        if !v.is_finite() || v <= 0.0 {
          return Err(
            InvalidHyperparameter(
              "Matern12 log_theta produced non-finite value",
            ),
          )
        }
        next[i] = v
      }
      Ok((Matern12(next), offset + n))
    }
    Matern32(ls) => {
      let n = ls.length()
      let next = Array::make(n, 0.0)
      for i = 0; i < n; i = i + 1 {
        let v = @math.exp(log_theta[offset + i])
        if !v.is_finite() || v <= 0.0 {
          return Err(
            InvalidHyperparameter(
              "Matern32 log_theta produced non-finite value",
            ),
          )
        }
        next[i] = v
      }
      Ok((Matern32(next), offset + n))
    }
    Matern52(ls) => {
      let n = ls.length()
      let next = Array::make(n, 0.0)
      for i = 0; i < n; i = i + 1 {
        let v = @math.exp(log_theta[offset + i])
        if !v.is_finite() || v <= 0.0 {
          return Err(
            InvalidHyperparameter(
              "Matern52 log_theta produced non-finite value",
            ),
          )
        }
        next[i] = v
      }
      Ok((Matern52(next), offset + n))
    }
    RationalQuadratic(_, _) => {
      let l = @math.exp(log_theta[offset])
      let a = @math.exp(log_theta[offset + 1])
      if !l.is_finite() || l <= 0.0 || !a.is_finite() || a <= 0.0 {
        return Err(
          InvalidHyperparameter(
            "RationalQuadratic log_theta produced non-finite value",
          ),
        )
      }
      Ok((RationalQuadratic(l, a), offset + 2))
    }
    Periodic(_, _) => {
      let l = @math.exp(log_theta[offset])
      let p = @math.exp(log_theta[offset + 1])
      if !l.is_finite() || l <= 0.0 || !p.is_finite() || p <= 0.0 {
        return Err(
          InvalidHyperparameter("Periodic log_theta produced non-finite value"),
        )
      }
      Ok((Periodic(l, p), offset + 2))
    }
    DotProduct(_) => {
      let s0 = @math.exp(log_theta[offset])
      if !s0.is_finite() || s0 <= 0.0 {
        return Err(
          InvalidHyperparameter(
            "DotProduct log_theta produced non-finite value",
          ),
        )
      }
      Ok((DotProduct(s0), offset + 1))
    }
    ConstantKernel(_) => {
      let c = @math.exp(log_theta[offset])
      if !c.is_finite() || c <= 0.0 {
        return Err(
          InvalidHyperparameter(
            "ConstantKernel log_theta produced non-finite value",
          ),
        )
      }
      Ok((ConstantKernel(c), offset + 1))
    }
    WhiteKernel(_) => {
      let w = @math.exp(log_theta[offset])
      if !w.is_finite() || w <= 0.0 {
        return Err(
          InvalidHyperparameter(
            "WhiteKernel log_theta produced non-finite value",
          ),
        )
      }
      Ok((WhiteKernel(w), offset + 1))
    }
    SumKernel(a, b) =>
      match set_log_theta_at(a, log_theta, offset) {
        Err(e) => Err(e)
        Ok((na, off1)) =>
          match set_log_theta_at(b, log_theta, off1) {
            Err(e) => Err(e)
            Ok((nb, off2)) => Ok((SumKernel(na, nb), off2))
          }
      }
    ProductKernel(a, b) =>
      match set_log_theta_at(a, log_theta, offset) {
        Err(e) => Err(e)
        Ok((na, off1)) =>
          match set_log_theta_at(b, log_theta, off1) {
            Err(e) => Err(e)
            Ok((nb, off2)) => Ok((ProductKernel(na, nb), off2))
          }
      }
    ExpKernel(inner, p) =>
      match set_log_theta_at(inner, log_theta, offset) {
        Err(e) => Err(e)
        Ok((ni, off1)) => Ok((ExpKernel(ni, p), off1))
      }
  }
}

///|
/// Return a new kernel tree populated with exp(log_theta).
pub fn kernel_set_log_theta(
  k : Kernel,
  log_theta : Array[Double],
) -> Result[Kernel, GpError] {
  let expected = kernel_num_params(k)
  if log_theta.length() != expected {
    return Err(
      DimensionMismatch(
        "log_theta length " +
        log_theta.length().to_string() +
        " does not match kernel parameter count " +
        expected.to_string(),
      ),
    )
  }
  for i = 0; i < expected; i = i + 1 {
    if !log_theta[i].is_finite() {
      return Err(
        NonFiniteInput(
          "log_theta contains non-finite value at index " + i.to_string(),
        ),
      )
    }
  }
  match set_log_theta_at(k, log_theta, 0) {
    Err(e) => Err(e)
    Ok((nk, _)) => Ok(nk)
  }
}

///|
fn append_default_bounds(k : Kernel, out : Array[(Double, Double)]) -> Unit {
  let std_lo = @math.ln(1.0e-5)
  let std_hi = @math.ln(1.0e5)
  match k {
    RBF(ls) | Matern12(ls) | Matern32(ls) | Matern52(ls) =>
      for _i = 0; _i < ls.length(); _i = _i + 1 {
        out.push((std_lo, std_hi))
      }
    RationalQuadratic(_, _) => {
      out.push((std_lo, std_hi))
      out.push((std_lo, std_hi))
    }
    Periodic(_, _) => {
      out.push((std_lo, std_hi))
      out.push((std_lo, std_hi))
    }
    DotProduct(_) => out.push((std_lo, std_hi))
    ConstantKernel(_) => out.push((std_lo, std_hi))
    WhiteKernel(_) => out.push((@math.ln(1.0e-8), @math.ln(1.0e2)))
    SumKernel(a, b) => {
      append_default_bounds(a, out)
      append_default_bounds(b, out)
    }
    ProductKernel(a, b) => {
      append_default_bounds(a, out)
      append_default_bounds(b, out)
    }
    ExpKernel(inner, _) => append_default_bounds(inner, out)
  }
}

///|
/// Return default log-space box bounds [(lo, hi), ...] for hyperparameter optimization.
pub fn kernel_default_bounds(k : Kernel) -> Array[(Double, Double)] {
  let out : Array[(Double, Double)] = []
  append_default_bounds(k, out)
  out
}

///|
fn scaled_sq_dist(
  x1 : Array[Double],
  x2 : Array[Double],
  ls : Array[Double],
) -> Double {
  let d = x1.length()
  let mut s = 0.0
  if ls.length() == 1 {
    let inv_l = 1.0 / ls[0]
    for dim = 0; dim < d; dim = dim + 1 {
      let diff = (x1[dim] - x2[dim]) * inv_l
      s = s + diff * diff
    }
  } else {
    for dim = 0; dim < d; dim = dim + 1 {
      let diff = (x1[dim] - x2[dim]) / ls[dim]
      s = s + diff * diff
    }
  }
  s
}

///|
fn euclid_sq_dist(x1 : Array[Double], x2 : Array[Double]) -> Double {
  let d = x1.length()
  let mut s = 0.0
  for dim = 0; dim < d; dim = dim + 1 {
    let diff = x1[dim] - x2[dim]
    s = s + diff * diff
  }
  s
}

///|
fn dot_vec(x1 : Array[Double], x2 : Array[Double]) -> Double {
  let d = x1.length()
  let mut s = 0.0
  for dim = 0; dim < d; dim = dim + 1 {
    s = s + x1[dim] * x2[dim]
  }
  s
}

///|
/// Evaluate scalar kernel k(x1, x2) where `same_sample` controls WhiteKernel delta_{ij}.
pub fn kernel_eval_pair(
  k : Kernel,
  x1 : Array[Double],
  x2 : Array[Double],
  same_sample : Bool,
) -> Double {
  match k {
    RBF(ls) => {
      let r2 = scaled_sq_dist(x1, x2, ls)
      @math.exp(-0.5 * r2)
    }
    Matern12(ls) => {
      let r = scaled_sq_dist(x1, x2, ls).sqrt()
      @math.exp(-r)
    }
    Matern32(ls) => {
      let s = 3.0.sqrt() * scaled_sq_dist(x1, x2, ls).sqrt()
      (1.0 + s) * @math.exp(-s)
    }
    Matern52(ls) => {
      let r = scaled_sq_dist(x1, x2, ls).sqrt()
      let s = 5.0.sqrt() * r
      (1.0 + s + s * s / 3.0) * @math.exp(-s)
    }
    RationalQuadratic(l, a) => {
      let d2 = euclid_sq_dist(x1, x2)
      let base = 1.0 + d2 / (2.0 * a * l * l)
      @math.pow(base, -a)
    }
    Periodic(l, p) => {
      let dist = euclid_sq_dist(x1, x2).sqrt()
      let s = @math.sin(@math.PI * dist / p)
      @math.exp(-2.0 * s * s / (l * l))
    }
    DotProduct(s0) => s0 * s0 + dot_vec(x1, x2)
    ConstantKernel(c) => c
    WhiteKernel(w) => if same_sample { w } else { 0.0 }
    SumKernel(a, b) =>
      kernel_eval_pair(a, x1, x2, same_sample) +
      kernel_eval_pair(b, x1, x2, same_sample)
    ProductKernel(a, b) =>
      kernel_eval_pair(a, x1, x2, same_sample) *
      kernel_eval_pair(b, x1, x2, same_sample)
    ExpKernel(inner, p) =>
      eval_kernel_pow(kernel_eval_pair(inner, x1, x2, same_sample), p)
  }
}

///|
/// Evaluate fast O(N) diagonal vector diag(K(X, X)) including WhiteKernel noise_level.
pub fn kernel_diag(
  k : Kernel,
  x : Array[Array[Double]],
) -> Result[Array[Double], GpError] {
  match validate_matrix_x(x, "X") {
    Err(e) => Err(e)
    Ok((n, d)) =>
      match kernel_validate(k, d) {
        Err(e) => Err(e)
        Ok(_) => {
          let diag = Array::make(n, 0.0)
          for i = 0; i < n; i = i + 1 {
            diag[i] = kernel_eval_pair(k, x[i], x[i], true)
          }
          Ok(diag)
        }
      }
  }
}

///|
/// Compute N1 x N2 covariance matrix K(X1, X2) stored row-major.
/// Set `is_self = true` when computing K(X, X) so WhiteKernel populates diagonal i == j.
pub fn kernel_matrix(
  k : Kernel,
  x1 : Array[Array[Double]],
  x2 : Array[Array[Double]],
  is_self : Bool,
) -> Result[Array[Double], GpError] {
  match validate_matrix_x(x1, "X1") {
    Err(e) => Err(e)
    Ok((n1, d1)) =>
      match validate_matrix_x(x2, "X2") {
        Err(e) => Err(e)
        Ok((n2, d2)) => {
          if d1 != d2 {
            return Err(
              DimensionMismatch(
                "X1 feature dim (" +
                d1.to_string() +
                ") does not match X2 feature dim (" +
                d2.to_string() +
                ")",
              ),
            )
          }
          match kernel_validate(k, d1) {
            Err(e) => Err(e)
            Ok(_) => {
              let out = Array::make(n1 * n2, 0.0)
              if is_self && n1 == n2 {
                for i = 0; i < n1; i = i + 1 {
                  out[i * n1 + i] = kernel_eval_pair(k, x1[i], x1[i], true)
                  for j = i + 1; j < n1; j = j + 1 {
                    let v = kernel_eval_pair(k, x1[i], x1[j], false)
                    out[i * n1 + j] = v
                    out[j * n1 + i] = v
                  }
                }
              } else {
                for i = 0; i < n1; i = i + 1 {
                  for j = 0; j < n2; j = j + 1 {
                    let same = is_self && i == j
                    out[i * n2 + j] = kernel_eval_pair(k, x1[i], x2[j], same)
                  }
                }
              }
              Ok(out)
            }
          }
        }
      }
  }
}

///|
fn eval_k_and_grad_internal(
  k : Kernel,
  x : Array[Array[Double]],
  n : Int32,
  d : Int32,
) -> (Array[Double], Array[Array[Double]]) {
  let nn = n * n
  match k {
    RBF(ls) => {
      let kmat = Array::make(nn, 0.0)
      let np = ls.length()
      let grads : Array[Array[Double]] = []
      for _p = 0; _p < np; _p = _p + 1 {
        grads.push(Array::make(nn, 0.0))
      }
      for i = 0; i < n; i = i + 1 {
        kmat[i * n + i] = 1.0
        for j = i + 1; j < n; j = j + 1 {
          if np == 1 {
            let r2 = scaled_sq_dist(x[i], x[j], ls)
            let kv = @math.exp(-0.5 * r2)
            let g = kv * r2
            kmat[i * n + j] = kv
            kmat[j * n + i] = kv
            grads[0][i * n + j] = g
            grads[0][j * n + i] = g
          } else {
            let mut r2 = 0.0
            let u2 = Array::make(d, 0.0)
            for dim = 0; dim < d; dim = dim + 1 {
              let u = (x[i][dim] - x[j][dim]) / ls[dim]
              let sq = u * u
              u2[dim] = sq
              r2 = r2 + sq
            }
            let kv = @math.exp(-0.5 * r2)
            kmat[i * n + j] = kv
            kmat[j * n + i] = kv
            for dim = 0; dim < d; dim = dim + 1 {
              let g = kv * u2[dim]
              grads[dim][i * n + j] = g
              grads[dim][j * n + i] = g
            }
          }
        }
      }
      (kmat, grads)
    }
    Matern12(ls) => {
      let kmat = Array::make(nn, 0.0)
      let np = ls.length()
      let grads : Array[Array[Double]] = []
      for _p = 0; _p < np; _p = _p + 1 {
        grads.push(Array::make(nn, 0.0))
      }
      for i = 0; i < n; i = i + 1 {
        kmat[i * n + i] = 1.0
        for j = i + 1; j < n; j = j + 1 {
          if np == 1 {
            let r = scaled_sq_dist(x[i], x[j], ls).sqrt()
            let kv = @math.exp(-r)
            let g = r * kv
            kmat[i * n + j] = kv
            kmat[j * n + i] = kv
            grads[0][i * n + j] = g
            grads[0][j * n + i] = g
          } else {
            let mut r2 = 0.0
            let u2 = Array::make(d, 0.0)
            for dim = 0; dim < d; dim = dim + 1 {
              let u = (x[i][dim] - x[j][dim]) / ls[dim]
              let sq = u * u
              u2[dim] = sq
              r2 = r2 + sq
            }
            let r = r2.sqrt()
            let kv = @math.exp(-r)
            kmat[i * n + j] = kv
            kmat[j * n + i] = kv
            if r > 0.0 {
              for dim = 0; dim < d; dim = dim + 1 {
                let g = u2[dim] / r * kv
                grads[dim][i * n + j] = g
                grads[dim][j * n + i] = g
              }
            }
          }
        }
      }
      (kmat, grads)
    }
    Matern32(ls) => {
      let kmat = Array::make(nn, 0.0)
      let np = ls.length()
      let grads : Array[Array[Double]] = []
      for _p = 0; _p < np; _p = _p + 1 {
        grads.push(Array::make(nn, 0.0))
      }
      let sqrt3 = 3.0.sqrt()
      for i = 0; i < n; i = i + 1 {
        kmat[i * n + i] = 1.0
        for j = i + 1; j < n; j = j + 1 {
          if np == 1 {
            let r2 = scaled_sq_dist(x[i], x[j], ls)
            let r = r2.sqrt()
            let s = sqrt3 * r
            let e = @math.exp(-s)
            let kv = (1.0 + s) * e
            let g = 3.0 * r2 * e
            kmat[i * n + j] = kv
            kmat[j * n + i] = kv
            grads[0][i * n + j] = g
            grads[0][j * n + i] = g
          } else {
            let mut r2 = 0.0
            let u2 = Array::make(d, 0.0)
            for dim = 0; dim < d; dim = dim + 1 {
              let u = (x[i][dim] - x[j][dim]) / ls[dim]
              let sq = u * u
              u2[dim] = sq
              r2 = r2 + sq
            }
            let r = r2.sqrt()
            let s = sqrt3 * r
            let e = @math.exp(-s)
            let kv = (1.0 + s) * e
            kmat[i * n + j] = kv
            kmat[j * n + i] = kv
            for dim = 0; dim < d; dim = dim + 1 {
              let g = 3.0 * u2[dim] * e
              grads[dim][i * n + j] = g
              grads[dim][j * n + i] = g
            }
          }
        }
      }
      (kmat, grads)
    }
    Matern52(ls) => {
      let kmat = Array::make(nn, 0.0)
      let np = ls.length()
      let grads : Array[Array[Double]] = []
      for _p = 0; _p < np; _p = _p + 1 {
        grads.push(Array::make(nn, 0.0))
      }
      let sqrt5 = 5.0.sqrt()
      for i = 0; i < n; i = i + 1 {
        kmat[i * n + i] = 1.0
        for j = i + 1; j < n; j = j + 1 {
          if np == 1 {
            let r2 = scaled_sq_dist(x[i], x[j], ls)
            let r = r2.sqrt()
            let s = sqrt5 * r
            let e = @math.exp(-s)
            let kv = (1.0 + s + s * s / 3.0) * e
            let g = 5.0 / 3.0 * r2 * (1.0 + s) * e
            kmat[i * n + j] = kv
            kmat[j * n + i] = kv
            grads[0][i * n + j] = g
            grads[0][j * n + i] = g
          } else {
            let mut r2 = 0.0
            let u2 = Array::make(d, 0.0)
            for dim = 0; dim < d; dim = dim + 1 {
              let u = (x[i][dim] - x[j][dim]) / ls[dim]
              let sq = u * u
              u2[dim] = sq
              r2 = r2 + sq
            }
            let r = r2.sqrt()
            let s = sqrt5 * r
            let e = @math.exp(-s)
            let kv = (1.0 + s + s * s / 3.0) * e
            let factor = 5.0 / 3.0 * (1.0 + s) * e
            kmat[i * n + j] = kv
            kmat[j * n + i] = kv
            for dim = 0; dim < d; dim = dim + 1 {
              let g = factor * u2[dim]
              grads[dim][i * n + j] = g
              grads[dim][j * n + i] = g
            }
          }
        }
      }
      (kmat, grads)
    }
    RationalQuadratic(l, a) => {
      let kmat = Array::make(nn, 0.0)
      let g_l = Array::make(nn, 0.0)
      let g_a = Array::make(nn, 0.0)
      let l2 = l * l
      for i = 0; i < n; i = i + 1 {
        kmat[i * n + i] = 1.0
        for j = i + 1; j < n; j = j + 1 {
          let d2 = euclid_sq_dist(x[i], x[j])
          let base = 1.0 + d2 / (2.0 * a * l2)
          let kv = @math.pow(base, -a)
          let gl = kv * (d2 / (l2 * base))
          let ga = kv * (-a * @math.ln(base) + d2 / (2.0 * l2 * base))
          kmat[i * n + j] = kv
          kmat[j * n + i] = kv
          g_l[i * n + j] = gl
          g_l[j * n + i] = gl
          g_a[i * n + j] = ga
          g_a[j * n + i] = ga
        }
      }
      (kmat, [g_l, g_a])
    }
    Periodic(l, p) => {
      let kmat = Array::make(nn, 0.0)
      let g_l = Array::make(nn, 0.0)
      let g_p = Array::make(nn, 0.0)
      let inv_l2 = 1.0 / (l * l)
      for i = 0; i < n; i = i + 1 {
        kmat[i * n + i] = 1.0
        for j = i + 1; j < n; j = j + 1 {
          let dist = euclid_sq_dist(x[i], x[j]).sqrt()
          let arg = @math.PI * dist / p
          let s = @math.sin(arg)
          let c = @math.cos(arg)
          let kv = @math.exp(-2.0 * s * s * inv_l2)
          let gl = kv * (4.0 * s * s * inv_l2)
          let gp = kv * (4.0 * arg * s * c * inv_l2)
          kmat[i * n + j] = kv
          kmat[j * n + i] = kv
          g_l[i * n + j] = gl
          g_l[j * n + i] = gl
          g_p[i * n + j] = gp
          g_p[j * n + i] = gp
        }
      }
      (kmat, [g_l, g_p])
    }
    DotProduct(s0) => {
      let kmat = Array::make(nn, 0.0)
      let s0_sq = s0 * s0
      let g_s0 = Array::make(nn, 2.0 * s0_sq)
      for i = 0; i < n; i = i + 1 {
        kmat[i * n + i] = s0_sq + dot_vec(x[i], x[i])
        for j = i + 1; j < n; j = j + 1 {
          let kv = s0_sq + dot_vec(x[i], x[j])
          kmat[i * n + j] = kv
          kmat[j * n + i] = kv
        }
      }
      (kmat, [g_s0])
    }
    ConstantKernel(c) => {
      let kmat = Array::make(nn, c)
      let g_c = Array::make(nn, c)
      (kmat, [g_c])
    }
    WhiteKernel(w) => {
      let kmat = Array::make(nn, 0.0)
      let g_w = Array::make(nn, 0.0)
      for i = 0; i < n; i = i + 1 {
        kmat[i * n + i] = w
        g_w[i * n + i] = w
      }
      (kmat, [g_w])
    }
    SumKernel(a, b) => {
      let (ka, ga) = eval_k_and_grad_internal(a, x, n, d)
      let (kb, gb) = eval_k_and_grad_internal(b, x, n, d)
      let kmat = Array::make(nn, 0.0)
      for idx = 0; idx < nn; idx = idx + 1 {
        kmat[idx] = ka[idx] + kb[idx]
      }
      let grads : Array[Array[Double]] = []
      for p = 0; p < ga.length(); p = p + 1 {
        grads.push(ga[p])
      }
      for p = 0; p < gb.length(); p = p + 1 {
        grads.push(gb[p])
      }
      (kmat, grads)
    }
    ProductKernel(a, b) => {
      let (ka, ga) = eval_k_and_grad_internal(a, x, n, d)
      let (kb, gb) = eval_k_and_grad_internal(b, x, n, d)
      let kmat = Array::make(nn, 0.0)
      for idx = 0; idx < nn; idx = idx + 1 {
        kmat[idx] = ka[idx] * kb[idx]
      }
      let grads : Array[Array[Double]] = []
      for p = 0; p < ga.length(); p = p + 1 {
        let gp = Array::make(nn, 0.0)
        for idx = 0; idx < nn; idx = idx + 1 {
          gp[idx] = ga[p][idx] * kb[idx]
        }
        grads.push(gp)
      }
      for p = 0; p < gb.length(); p = p + 1 {
        let gp = Array::make(nn, 0.0)
        for idx = 0; idx < nn; idx = idx + 1 {
          gp[idx] = ka[idx] * gb[p][idx]
        }
        grads.push(gp)
      }
      (kmat, grads)
    }
    ExpKernel(inner, p) => {
      let (ki, gi) = eval_k_and_grad_internal(inner, x, n, d)
      let kmat = Array::make(nn, 0.0)
      let deriv_mult = Array::make(nn, 0.0)
      for idx = 0; idx < nn; idx = idx + 1 {
        let v = ki[idx]
        kmat[idx] = eval_kernel_pow(v, p)
        deriv_mult[idx] = if p == 1.0 {
          1.0
        } else if v == 0.0 && p > 1.0 {
          0.0
        } else {
          p * eval_kernel_pow(v, p - 1.0)
        }
      }
      let grads : Array[Array[Double]] = []
      for m = 0; m < gi.length(); m = m + 1 {
        let gp = Array::make(nn, 0.0)
        for idx = 0; idx < nn; idx = idx + 1 {
          gp[idx] = deriv_mult[idx] * gi[m][idx]
        }
        grads.push(gp)
      }
      (kmat, grads)
    }
  }
}

///|
/// Compute training Gram matrix K(X, X) and exact analytical log-hyperparameter gradients
/// dK(X, X) / d(log theta_p) for every hyperparameter p in the kernel tree.
pub fn kernel_matrix_and_grad(
  k : Kernel,
  x : Array[Array[Double]],
) -> Result[(Array[Double], Array[Array[Double]]), GpError] {
  match validate_matrix_x(x, "X") {
    Err(e) => Err(e)
    Ok((n, d)) =>
      match kernel_validate(k, d) {
        Err(e) => Err(e)
        Ok(_) => Ok(eval_k_and_grad_internal(k, x, n, d))
      }
  }
}
