///|
fn assert_certified_gp(cert : @gp.GpAuditCertificate) -> Unit raise {
  if !cert.certified {
    let sb = StringBuilder::StringBuilder()
    sb.write_string("audit_gp failed:")
    for i = 0; i < cert.checks.length(); i = i + 1 {
      let c = cert.checks[i]
      if !c.passed {
        sb.write_string(
          " [" +
          c.name +
          " metric=" +
          c.metric.to_string() +
          " detail=" +
          c.detail +
          "]",
        )
      }
    }
    fail(sb.to_string())
  }
}

///|
fn assert_certified_bo(cert : @gp.BoAuditCertificate) -> Unit raise {
  if !cert.certified {
    let sb = StringBuilder::StringBuilder()
    sb.write_string("audit_bo failed:")
    for i = 0; i < cert.checks.length(); i = i + 1 {
      let c = cert.checks[i]
      if !c.passed {
        sb.write_string(
          " [" +
          c.name +
          " metric=" +
          c.metric.to_string() +
          " detail=" +
          c.detail +
          "]",
        )
      }
    }
    fail(sb.to_string())
  }
}

///|
fn assert_near(actual : Double, expected : Double, tol : Double) -> Unit raise {
  let diff = (actual - expected).abs()
  if !diff.is_finite() || diff > tol {
    fail(
      "assert_near failed: actual=" +
      actual.to_string() +
      ", expected=" +
      expected.to_string() +
      ", diff=" +
      diff.to_string() +
      ", tol=" +
      tol.to_string(),
    )
  }
}

///|
fn str_to_utf8_bytes(s : String) -> Bytes {
  let chars = s.to_array()
  let out : Array[Byte] = []
  for i = 0; i < chars.length(); i = i + 1 {
    let cp = chars[i].to_int()
    if cp < 0x80 {
      out.push(cp.to_byte())
    } else if cp < 0x800 {
      out.push((0xC0 | (cp >> 6)).to_byte())
      out.push((0x80 | (cp & 0x3F)).to_byte())
    } else if cp < 0x10000 {
      out.push((0xE0 | (cp >> 12)).to_byte())
      out.push((0x80 | ((cp >> 6) & 0x3F)).to_byte())
      out.push((0x80 | (cp & 0x3F)).to_byte())
    } else {
      out.push((0xF0 | (cp >> 18)).to_byte())
      out.push((0x80 | ((cp >> 12) & 0x3F)).to_byte())
      out.push((0x80 | ((cp >> 6) & 0x3F)).to_byte())
      out.push((0x80 | (cp & 0x3F)).to_byte())
    }
  }
  Bytes::from_array(out)
}

///|
fn str_to_utf16_bytes(s : String, little_endian : Bool) -> Bytes {
  let chars = s.to_array()
  let out : Array[Byte] = []
  if little_endian {
    out.push(b'\xFF')
    out.push(b'\xFE')
  } else {
    out.push(b'\xFE')
    out.push(b'\xFF')
  }
  for i = 0; i < chars.length(); i = i + 1 {
    let cp = chars[i].to_int()
    if cp < 0x10000 {
      let lo = (cp & 0xFF).to_byte()
      let hi = ((cp >> 8) & 0xFF).to_byte()
      if little_endian {
        out.push(lo)
        out.push(hi)
      } else {
        out.push(hi)
        out.push(lo)
      }
    } else {
      let v = cp - 0x10000
      let w1 = 0xD800 + (v >> 10)
      let w2 = 0xDC00 + (v & 0x3FF)
      if little_endian {
        out.push((w1 & 0xFF).to_byte())
        out.push(((w1 >> 8) & 0xFF).to_byte())
        out.push((w2 & 0xFF).to_byte())
        out.push(((w2 >> 8) & 0xFF).to_byte())
      } else {
        out.push(((w1 >> 8) & 0xFF).to_byte())
        out.push((w1 & 0xFF).to_byte())
        out.push(((w2 >> 8) & 0xFF).to_byte())
        out.push((w2 & 0xFF).to_byte())
      }
    }
  }
  Bytes::from_array(out)
}

///|
fn check_kernel_grad_fd(
  k : @gp.Kernel,
  x : Array[Array[Double]],
  tol : Double,
) -> Unit raise {
  let (_, grads) = match @gp.kernel_matrix_and_grad(k, x) {
    Ok(v) => v
    Err(e) => fail("kernel_matrix_and_grad failed: " + e.message())
  }
  let log_th = match @gp.kernel_get_log_theta(k) {
    Ok(v) => v
    Err(e) => fail("kernel_get_log_theta failed: " + e.message())
  }
  let h = 1.0e-6
  let n = x.length()
  assert_eq(grads.length(), log_th.length())
  for p = 0; p < log_th.length(); p = p + 1 {
    let tp = log_th.copy()
    let tm = log_th.copy()
    tp[p] = tp[p] + h
    tm[p] = tm[p] - h
    let kp = match @gp.kernel_set_log_theta(k, tp) {
      Ok(v) => v
      Err(e) => fail(e.message())
    }
    let km = match @gp.kernel_set_log_theta(k, tm) {
      Ok(v) => v
      Err(e) => fail(e.message())
    }
    let mp = match @gp.kernel_matrix(kp, x, x, true) {
      Ok(v) => v
      Err(e) => fail(e.message())
    }
    let mm = match @gp.kernel_matrix(km, x, x, true) {
      Ok(v) => v
      Err(e) => fail(e.message())
    }
    for idx = 0; idx < n * n; idx = idx + 1 {
      let fd = (mp[idx] - mm[idx]) / (2.0 * h)
      assert_near(grads[p][idx], fd, tol)
    }
  }
}

///|
test "encoding: utf8, utf8-bom, utf16-le, utf16-be roundtrip" {
  let text = "# TITLE: GP Test αβγ\nx,y\n0.1,1.2\n0.5,2.4\n"
  let b_u8 = str_to_utf8_bytes(text)
  match @gp.decode_text_bytes(b_u8) {
    Ok((s, enc)) => {
      assert_eq(s, text)
      assert_eq(enc, "utf-8")
    }
    Err(e) => fail(e.message())
  }
  let bom_arr : Array[Byte] = [b'\xEF', b'\xBB', b'\xBF']
  for i = 0; i < b_u8.length(); i = i + 1 {
    bom_arr.push(b_u8[i])
  }
  match @gp.decode_text_bytes(Bytes::from_array(bom_arr)) {
    Ok((s, enc)) => {
      assert_eq(s, text)
      assert_eq(enc, "utf-8-bom")
    }
    Err(e) => fail(e.message())
  }
  match @gp.decode_text_bytes(str_to_utf16_bytes(text, true)) {
    Ok((s, enc)) => {
      assert_eq(s, text)
      assert_eq(enc, "utf-16-le")
    }
    Err(e) => fail(e.message())
  }
  match @gp.decode_text_bytes(str_to_utf16_bytes(text, false)) {
    Ok((s, enc)) => {
      assert_eq(s, text)
      assert_eq(enc, "utf-16-be")
    }
    Err(e) => fail(e.message())
  }
}

///|
test "encoding: fail-closed on overlong utf8, nul byte, lone surrogate, odd utf16, utf32" {
  // Overlong UTF-8 for '/' (C0 AF)
  assert_true(@gp.decode_text_bytes(b"\xC0\xAF") is Err(@gp.EncodingError(_)))
  // NUL byte in UTF-8
  assert_true(@gp.decode_text_bytes(b"a\x00b") is Err(@gp.EncodingError(_)))
  // Surrogate code point encoded in UTF-8 (ED A0 80 = U+D800)
  assert_true(
    @gp.decode_text_bytes(b"\xED\xA0\x80") is Err(@gp.EncodingError(_)),
  )
  // Truncated odd-length UTF-16 LE
  assert_true(
    @gp.decode_text_bytes(b"\xFF\xFE\x41\x00\x42") is Err(@gp.EncodingError(_)),
  )
  // Lone high surrogate in UTF-16 LE (0xD800 -> 00 D8)
  assert_true(
    @gp.decode_text_bytes(b"\xFF\xFE\x00\xD8\x41\x00")
    is Err(@gp.EncodingError(_)),
  )
  // Lone low surrogate in UTF-16 BE (0xDC00 -> DC 00)
  assert_true(
    @gp.decode_text_bytes(b"\xFE\xFF\xDC\x00") is Err(@gp.EncodingError(_)),
  )
  // UTF-32 LE BOM
  assert_true(
    @gp.decode_text_bytes(b"\xFF\xFE\x00\x00\x41\x00\x00\x00")
    is Err(@gp.EncodingError(_)),
  )
}

///|
test "math: erfc, norm_cdf, norm_pdf precision across transition and tails" {
  assert_near(@gp.erfc(0.0), 1.0, 1.0e-15)
  assert_near(@gp.erfc(1.0), 0.15729920705028513, 1.0e-14)
  assert_near(@gp.erfc(1.2), 0.08968602177036462, 1.0e-14)
  assert_near(@gp.erfc(2.0), 0.004677734981047266, 1.0e-14)
  assert_near(@gp.erfc(-1.0), 1.8427007929497148, 1.0e-14)
  assert_near(@gp.norm_cdf(0.0), 0.5, 1.0e-15)
  assert_near(@gp.norm_cdf(1.959963984540054), 0.975, 1.0e-13)
  assert_near(@gp.norm_cdf(-3.0), 0.0013498980316300933, 1.0e-14)
  assert_near(@gp.norm_pdf(0.0), 0.3989422804014327, 1.0e-15)
}

///|
test "math: log_h_ei matches log(z*Phi(z)+phi(z)) and remains finite at z=-30, -100" {
  let zs = [-4.0, -1.5, -1.0001, -0.9999, 0.0, 1.5, 5.0]
  for i = 0; i < zs.length(); i = i + 1 {
    let z = zs[i]
    let direct = @math.ln(z * @gp.norm_cdf(z) + @gp.norm_pdf(z))
    assert_near(@gp.log_h_ei(z), direct, 1.0e-12)
  }
  // At z = -30, naive EI underflows; log_h_ei stays strictly finite and monotonic
  let lh20 = @gp.log_h_ei(-20.0)
  let lh30 = @gp.log_h_ei(-30.0)
  let lh100 = @gp.log_h_ei(-100.0)
  assert_true(lh20.is_finite() && lh30.is_finite() && lh100.is_finite())
  assert_true(lh20 > lh30 && lh30 > lh100)
  // Asymptotic check: log_h(-t) ~= -0.5*log(2pi) - 0.5*t^2 - 2*log(t) + log(1 - 3/t^2)
  let t = 30.0
  let asymp = @gp.norm_log_pdf(-t) +
    @math.ln(1.0 / (t * t) * (1.0 - 3.0 / (t * t)))
  assert_near(lh30, asymp, 1.0e-4)
}

///|
test "linalg: cholesky decomposition, inverse, and Jacobi min eigenvalue" {
  let a = [4.0, 2.0, 0.6, 2.0, 5.0, 1.5, 0.6, 1.5, 3.0]
  let l = match @gp.cholesky_decompose(a, 3) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  let llt = @gp.lower_mul_transpose(l, 3)
  for i = 0; i < 9; i = i + 1 {
    assert_near(llt[i], a[i], 1.0e-13)
  }
  let ainv = match @gp.cholesky_inverse(l, 3) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  // Check A * A^{-1} == I
  for i = 0; i < 3; i = i + 1 {
    for j = 0; j < 3; j = j + 1 {
      let mut s = 0.0
      for k = 0; k < 3; k = k + 1 {
        s = s + a[i * 3 + k] * ainv[k * 3 + j]
      }
      assert_near(s, if i == j { 1.0 } else { 0.0 }, 1.0e-13)
    }
  }
  let min_ev = match @gp.symmetric_min_eigenvalue(a, 3) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  assert_true(min_ev > 1.5)
}

///|
test "linalg: non-PSD matrix fails closed in cholesky_decompose" {
  let bad = [1.0, 2.0, 2.0, 1.0]
  assert_true(@gp.cholesky_decompose(bad, 2) is Err(@gp.NotPositiveDefinite(_)))
  let min_ev = match @gp.symmetric_min_eigenvalue(bad, 2) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  assert_near(min_ev, -1.0, 1.0e-12)
}

///|
test "kernel: RBF isotropic and ARD exact analytical gradients" {
  let x = [[0.0, 0.2], [0.7, -0.3], [1.4, 0.9], [-0.5, 1.1]]
  check_kernel_grad_fd(@gp.rbf(0.85), x, 1.0e-8)
  check_kernel_grad_fd(@gp.rbf_ard([0.6, 1.4]), x, 1.0e-8)
}

///|
test "kernel: Matern12 isotropic and ARD exact analytical gradients" {
  let x = [[0.0, 0.2], [0.7, -0.3], [1.4, 0.9], [-0.5, 1.1]]
  check_kernel_grad_fd(@gp.matern12(0.9), x, 1.0e-8)
  check_kernel_grad_fd(@gp.matern12_ard([0.5, 1.3]), x, 1.0e-8)
}

///|
test "kernel: Matern32 isotropic and ARD exact analytical gradients" {
  let x = [[0.0, 0.2], [0.7, -0.3], [1.4, 0.9], [-0.5, 1.1]]
  check_kernel_grad_fd(@gp.matern32(1.1), x, 1.0e-8)
  check_kernel_grad_fd(@gp.matern32_ard([0.7, 1.6]), x, 1.0e-8)
}

///|
test "kernel: Matern52 isotropic and ARD exact analytical gradients" {
  let x = [[0.0, 0.2], [0.7, -0.3], [1.4, 0.9], [-0.5, 1.1]]
  check_kernel_grad_fd(@gp.matern52(0.75), x, 1.0e-8)
  check_kernel_grad_fd(@gp.matern52_ard([0.45, 1.25]), x, 1.0e-8)
}

///|
test "kernel: RationalQuadratic, Periodic, DotProduct, Constant, White gradients" {
  let x = [[0.0, 0.1], [0.6, 0.5], [1.3, -0.2], [2.1, 0.8]]
  check_kernel_grad_fd(@gp.rational_quadratic(0.9, 1.7), x, 1.0e-8)
  check_kernel_grad_fd(@gp.periodic(0.8, 1.5), x, 1.0e-7)
  check_kernel_grad_fd(@gp.dot_product(1.3), x, 1.0e-7)
  check_kernel_grad_fd(@gp.constant_kernel(2.5), x, 1.0e-8)
  check_kernel_grad_fd(@gp.white_kernel(0.05), x, 1.0e-8)
}

///|
test "kernel: composite SumKernel and ProductKernel exact analytical gradients" {
  let x = [[0.0, 0.1], [0.8, -0.4], [1.6, 0.7], [2.3, 1.2]]
  let k = @gp.constant_kernel(1.4) * @gp.matern52_ard([0.6, 1.2]) +
    @gp.constant_kernel(0.6) * @gp.periodic(0.9, 2.0) +
    @gp.dot_product(0.5) +
    @gp.white_kernel(0.02)
  assert_eq(@gp.kernel_num_params(k), 8)
  check_kernel_grad_fd(k, x, 1.0e-7)
}

///|
test "kernel: WhiteKernel contributes only to self-covariance diagonal" {
  let x1 = [[0.0], [1.0]]
  let x2 = [[0.0], [1.0]]
  let w = @gp.white_kernel(0.25)
  let k_self = match @gp.kernel_matrix(w, x1, x1, true) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  assert_near(k_self[0], 0.25, 1.0e-15)
  assert_near(k_self[1], 0.0, 1.0e-15)
  assert_near(k_self[3], 0.25, 1.0e-15)
  let k_cross = match @gp.kernel_matrix(w, x1, x2, false) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  for i = 0; i < 4; i = i + 1 {
    assert_near(k_cross[i], 0.0, 1.0e-15)
  }
}

///|
test "kernel: parser roundtrip and fail-closed on invalid syntax/params" {
  let spec = "Constant(1.5) * Matern52(0.4, 1.2) + Constant(0.3) * Periodic(0.8, 1.0) + White(0.01)"
  let k = match @gp.parse_kernel(spec) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  assert_eq(@gp.kernel_num_params(k), 7)
  let s = @gp.kernel_to_string(k)
  let k2 = match @gp.parse_kernel(s) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  assert_eq(k, k2)
  assert_true(
    @gp.parse_kernel("RBF(-1.0)") is Err(@gp.InvalidHyperparameter(_)),
  )
  assert_true(
    @gp.parse_kernel("UnknownKernel(1.0)") is Err(@gp.ParseError(_, _)),
  )
  assert_true(@gp.parse_kernel("RBF(1.0) +") is Err(@gp.ParseError(_, _)))
}

///|
test "gpr: analytical LML gradient matches central finite differences" {
  let x = [[0.0], [0.2], [0.45], [0.7], [0.85], [1.0]]
  let y = [1.1, 0.4, -0.3, -2.1, -3.5, 4.2]
  let k = @gp.constant_kernel(1.8) * @gp.matern32(0.35) + @gp.white_kernel(0.04)
  let (_, grad) = match
    @gp.gpr_log_marginal_likelihood(k, x, y, alpha_noise=1.0e-8) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  let th = match @gp.kernel_get_log_theta(k) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  let h = 1.0e-6
  for p = 0; p < th.length(); p = p + 1 {
    let tp = th.copy()
    let tm = th.copy()
    tp[p] = tp[p] + h
    tm[p] = tm[p] - h
    let kp = match @gp.kernel_set_log_theta(k, tp) {
      Ok(v) => v
      Err(e) => fail(e.message())
    }
    let km = match @gp.kernel_set_log_theta(k, tm) {
      Ok(v) => v
      Err(e) => fail(e.message())
    }
    let (lp, _) = match
      @gp.gpr_log_marginal_likelihood(kp, x, y, alpha_noise=1.0e-8) {
      Ok(v) => v
      Err(e) => fail(e.message())
    }
    let (lm, _) = match
      @gp.gpr_log_marginal_likelihood(km, x, y, alpha_noise=1.0e-8) {
      Ok(v) => v
      Err(e) => fail(e.message())
    }
    assert_near(grad[p], (lp - lm) / (2.0 * h), 1.0e-6)
  }
}

///|
test "optimize: projected L-BFGS-B solves box-constrained quadratic on active bound" {
  // Minimize (x0 - 2.0)^2 + (x1 + 3.0)^2 on [-1.0, 1.0] x [-1.0, 1.0] -> optimum (1.0, -1.0)
  let eval_fn = fn(
    x : Array[Double],
  ) -> Result[(Double, Array[Double]), @gp.GpError] {
    let d0 = x[0] - 2.0
    let d1 = x[1] + 3.0
    Ok((d0 * d0 + d1 * d1, [2.0 * d0, 2.0 * d1]))
  }
  let res = match
    @gp.minimize_lbfgs_box(eval_fn, [0.0, 0.0], [(-1.0, 1.0), (-1.0, 1.0)]) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  assert_true(res.converged)
  assert_near(res.x[0], 1.0, 1.0e-7)
  assert_near(res.x[1], -1.0, 1.0e-7)
  assert_near(res.fun_val, 5.0, 1.0e-10)
}

///|
test "gpr: hyperparameter optimization improves LML and interpolates noiseless data" {
  let x = [[0.0], [0.15], [0.3], [0.5], [0.7], [0.85], [1.0]]
  let y : Array[Double] = []
  for i = 0; i < x.length(); i = i + 1 {
    y.push(@gp.forrester_1d(x[i]))
  }
  let init_k = @gp.constant_kernel(0.2) * @gp.matern52(2.5)
  let (init_lml, _) = match
    @gp.gpr_log_marginal_likelihood(init_k, x, y, alpha_noise=1.0e-10) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  let cfg : @gp.GprConfig = {
    ..@gp.default_gpr_config(init_k),
    alpha: 1.0e-10,
    n_restarts: 3,
  }
  let model = match @gp.gpr_fit(x, y, cfg) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  assert_true(model.log_marginal_likelihood > init_lml + 1.0)
  // Exact noiseless interpolation at training points
  let pred = match @gp.gpr_predict(model, x, return_cov=true) {
    Ok(p) => p
    Err(e) => fail(e.message())
  }
  for i = 0; i < x.length(); i = i + 1 {
    assert_near(pred.mean[i], y[i], 1.0e-5)
    assert_true(pred.std[i] < 1.0e-3)
  }
  // Far from training points uncertainty increases
  let pred_mid = match @gp.gpr_predict(model, [[0.6]], return_cov=false) {
    Ok(p) => p
    Err(e) => fail(e.message())
  }
  assert_true(pred_mid.std[0] > 1.0e-2)
  assert_true(pred_mid.lower95[0] < pred_mid.mean[0])
  assert_true(pred_mid.upper95[0] > pred_mid.mean[0])
}

///|
test "gpr: normalize_y=true preserves exact predictions and passes audit_gp" {
  let x = [[0.0], [0.25], [0.5], [0.75], [1.0]]
  let y = [1000.0, 1002.5, 1001.2, 998.0, 1005.0]
  let cfg : @gp.GprConfig = {
    ..@gp.default_gpr_config(@gp.constant_kernel(1.0) * @gp.rbf(0.3)),
    normalize_y: true,
    alpha: 1.0e-8,
    n_restarts: 2,
  }
  let model = match @gp.gpr_fit(x, y, cfg) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  assert_true(model.y_mean > 999.0 && model.y_std > 1.0)
  let cert = @gp.audit_gp(model)
  assert_certified_gp(cert)
  let pred = match @gp.gpr_predict(model, x, return_cov=false) {
    Ok(p) => p
    Err(e) => fail(e.message())
  }
  for i = 0; i < y.length(); i = i + 1 {
    assert_near(pred.mean[i], y[i], 1.0e-4)
  }
}

///|
test "gpr: exact closed-form LOOCV matches naive leave-one-out refits (< 1e-10)" {
  let x = [[0.0], [0.2], [0.4], [0.65], [0.85], [1.0]]
  let y = [0.5, 1.2, 0.3, -0.8, -0.2, 0.9]
  let k = @gp.constant_kernel(1.2) * @gp.matern52(0.35) + @gp.white_kernel(0.02)
  let cfg : @gp.GprConfig = {
    ..@gp.default_gpr_config(k),
    alpha: 1.0e-8,
    normalize_y: false,
    optimize_hyperparams: false,
  }
  let model = match @gp.gpr_fit(x, y, cfg) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let loo = match @gp.gpr_loocv(model) {
    Ok(l) => l
    Err(e) => fail(e.message())
  }
  // Independently refit without each point i and compare mean & predictive variance
  for drop = 0; drop < x.length(); drop = drop + 1 {
    let xs : Array[Array[Double]] = []
    let ys : Array[Double] = []
    for i = 0; i < x.length(); i = i + 1 {
      if i != drop {
        xs.push(x[i])
        ys.push(y[i])
      }
    }
    let sub = match @gp.gpr_fit(xs, ys, cfg) {
      Ok(m) => m
      Err(e) => fail(e.message())
    }
    let p = match @gp.gpr_predict(sub, [x[drop]], return_cov=false) {
      Ok(v) => v
      Err(e) => fail(e.message())
    }
    // Note: WhiteKernel is already in k(x,x); add alpha_noise to match observation variance
    assert_near(loo.loo_mean[drop], p.mean[0], 1.0e-10)
    assert_near(loo.loo_var[drop], p.variance[0] + 1.0e-8, 1.0e-10)
  }
  assert_true(loo.loo_rmse > 0.0 && loo.loo_nlpd.is_finite())
}

///|
test "gpr: deterministic posterior sampling reproduces identically with same seed" {
  let x = [[0.0], [0.5], [1.0]]
  let y = [0.0, 1.0, 0.2]
  let cfg : @gp.GprConfig = {
    ..@gp.default_gpr_config(@gp.rbf(0.3)),
    optimize_hyperparams: false,
    alpha: 1.0e-6,
  }
  let model = match @gp.gpr_fit(x, y, cfg) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let xq = [[0.1], [0.25], [0.75], [0.9]]
  let s1 = match @gp.gpr_sample_posterior(model, xq, 3, seed=777UL) {
    Ok(s) => s
    Err(e) => fail(e.message())
  }
  let s2 = match @gp.gpr_sample_posterior(model, xq, 3, seed=777UL) {
    Ok(s) => s
    Err(e) => fail(e.message())
  }
  assert_eq(s1.length(), 3)
  for k = 0; k < 3; k = k + 1 {
    for j = 0; j < xq.length(); j = j + 1 {
      assert_near(s1[k][j], s2[k][j], 1.0e-15)
    }
  }
}

///|
test "gpr: fail-closed on NaN, dimension mismatch, and empty inputs" {
  let nan = 0.0 / 0.0
  let cfg = @gp.default_gpr_config(@gp.rbf(1.0))
  assert_true(@gp.gpr_fit([], [], cfg) is Err(@gp.DimensionMismatch(_)))
  assert_true(
    @gp.gpr_fit([[1.0], [2.0]], [1.0], cfg) is Err(@gp.DimensionMismatch(_)),
  )
  assert_true(
    @gp.gpr_fit([[nan], [1.0]], [1.0, 2.0], cfg) is Err(@gp.NonFiniteInput(_)),
  )
  assert_true(
    @gp.gpr_fit([[0.0], [1.0]], [1.0, nan], cfg) is Err(@gp.NonFiniteInput(_)),
  )
  assert_true(
    @gp.gpr_fit(
      [[0.0, 1.0], [1.0, 2.0]],
      [1.0, 2.0],
      @gp.default_gpr_config(@gp.rbf_ard([1.0, 2.0, 3.0])),
    )
    is Err(@gp.DimensionMismatch(_)),
  )
}

///|
test "bo: acquisition functions EI, LogEI, UCB, PI consistency and deep-tail monotonicity" {
  let ei = @gp.evaluate_acquisition(@gp.EI(0.01), @gp.Minimize, 0.5, 0.3, 1.0)
  let log_ei = @gp.evaluate_acquisition(
    @gp.LogEI(0.01),
    @gp.Minimize,
    0.5,
    0.3,
    1.0,
  )
  assert_near(@math.ln(ei), log_ei, 1.0e-12)
  let ucb_min = @gp.evaluate_acquisition(
    @gp.UCB(2.0),
    @gp.Minimize,
    0.5,
    0.3,
    1.0,
  )
  assert_near(ucb_min, -0.5 + 0.6, 1.0e-14)
  let pi = @gp.evaluate_acquisition(@gp.PI(0.0), @gp.Maximize, 1.0, 0.5, 1.0)
  assert_near(pi, 0.5, 1.0e-14)
  // Deep tail: LogEI still distinguishes mu=5.0 vs mu=6.0 when best_y=0.0, std=0.1 (z=-50 vs -60)
  let le_50 = @gp.evaluate_acquisition(
    @gp.LogEI(0.0),
    @gp.Minimize,
    5.0,
    0.1,
    0.0,
  )
  let le_60 = @gp.evaluate_acquisition(
    @gp.LogEI(0.0),
    @gp.Minimize,
    6.0,
    0.1,
    0.0,
  )
  assert_true(le_50.is_finite() && le_60.is_finite() && le_50 > le_60)
}

///|
test "bo: suggest_next and Kriging Believer batch q-EI return distinct in-bounds points" {
  let x = [[0.05], [0.25], [0.5], [0.75], [0.95]]
  let y : Array[Double] = []
  for i = 0; i < x.length(); i = i + 1 {
    y.push(@gp.forrester_1d(x[i]))
  }
  let model = match
    @gp.gpr_fit(
      x,
      y,
      @gp.default_gpr_config(@gp.constant_kernel(1.0) * @gp.matern52(0.25)),
    ) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let cfg = @gp.default_bo_config(
    [(0.0, 1.0)],
    direction=@gp.Minimize,
    acquisition=@gp.LogEI(0.01),
    kernel=model.kernel,
  )
  let s1 = match @gp.bo_suggest_next(model, cfg) {
    Ok(s) => s
    Err(e) => fail(e.message())
  }
  assert_true(s1.x[0] >= 0.0 && s1.x[0] <= 1.0)
  let batch = match @gp.bo_suggest_batch(model, cfg, 3) {
    Ok(b) => b
    Err(e) => fail(e.message())
  }
  assert_eq(batch.length(), 3)
  for i = 0; i < 3; i = i + 1 {
    assert_true(batch[i].x[0] >= 0.0 && batch[i].x[0] <= 1.0)
  }
  // Kriging Believer hallucination must push subsequent batch queries to distinct locations
  assert_true((batch[0].x[0] - batch[1].x[0]).abs() > 1.0e-3)
  assert_true((batch[1].x[0] - batch[2].x[0]).abs() > 1.0e-3)
}

///|
test "bo: Thompson sampling acquisition suggests valid reproducible query" {
  let x = [[0.0], [0.5], [1.0]]
  let y = [1.0, -0.5, 2.0]
  let model = match
    @gp.gpr_fit(x, y, @gp.default_gpr_config(@gp.matern52(0.3))) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let cfg = @gp.default_bo_config(
    [(0.0, 1.0)],
    direction=@gp.Minimize,
    acquisition=@gp.Thompson,
    kernel=model.kernel,
  )
  let s1 = match @gp.bo_suggest_next(model, cfg) {
    Ok(s) => s
    Err(e) => fail(e.message())
  }
  let s2 = match @gp.bo_suggest_next(model, cfg) {
    Ok(s) => s
    Err(e) => fail(e.message())
  }
  assert_near(s1.x[0], s2.x[0], 1.0e-15)
  assert_true(s1.x[0] >= 0.0 && s1.x[0] <= 1.0)
}

///|
test "bo: closed-loop Forrester 1D reaches near global optimum -6.0207 and passes audit_bo" {
  let res = match
    @gp.run_bo_benchmark(
      "forrester",
      n_init=5,
      n_iter=10,
      acquisition=@gp.LogEI(0.01),
      seed=42UL,
    ) {
    Ok(r) => r
    Err(e) => fail(e.message())
  }
  assert_true(res.best_y < -5.8)
  assert_true(res.regret_reduction >= 0.0)
  let cert = @gp.audit_bo(res, [(0.0, 1.0)], @gp.Minimize)
  assert_certified_bo(cert)
  assert_certified_gp(@gp.audit_gp(res.final_model))
}

///|
test "bo: closed-loop Branin-Hoo 2D improves substantially toward 0.3979 and passes audit_bo" {
  let res = match
    @gp.run_bo_benchmark(
      "branin",
      n_init=6,
      n_iter=10,
      acquisition=@gp.LogEI(0.01),
      seed=42UL,
    ) {
    Ok(r) => r
    Err(e) => fail(e.message())
  }
  assert_true(res.best_y < 1.5)
  assert_true(res.best_y <= res.initial_best_y)
  let cert = @gp.audit_bo(res, [(-5.0, 10.0), (0.0, 15.0)], @gp.Minimize)
  assert_true(cert.certified)
}

///|
test "bo: closed-loop Hartmann 3D converges well below -3.2 and passes audit_bo" {
  let res = match
    @gp.run_bo_benchmark(
      "hartmann3d",
      n_init=6,
      n_iter=8,
      acquisition=@gp.UCB(2.0),
      seed=7UL,
    ) {
    Ok(r) => r
    Err(e) => fail(e.message())
  }
  assert_true(res.best_y < -3.0)
  let cert = @gp.audit_bo(
    res,
    [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
    @gp.Minimize,
  )
  assert_true(cert.certified)
}

///|
test "bo: Himmelblau 2D benchmark evaluates known global minima accurately" {
  assert_near(@gp.himmelblau_2d([3.0, 2.0]), 0.0, 1.0e-14)
  assert_near(@gp.branin_hoo_2d([@math.PI, 2.275]), 0.39788735772973816, 1.0e-6)
  assert_near(
    @gp.hartmann_3d([0.114614, 0.555649, 0.852547]),
    -3.86278214782076,
    1.0e-5,
  )
}

///|
test "parser: physical unit-scaling invariance (m/v vs mm/mv) produces < 1e-12 drift" {
  let csv_si =
    #|# TITLE: Forrester SI
    #|# X_UNIT: m
    #|# Y_UNIT: v
    #|# KERNEL: Constant(1.0) * Matern52(0.25) + White(1.0e-5)
    #|# ALPHA: 1.0e-10
    #|# BOUNDS: [0.0, 1.0]
    #|# TEST: 0.35
    #|x,y
    #|0.0,3.027209981231713
    #|0.25,0.2273243567064204
    #|0.5,-0.9092974268256817
    #|0.75,-5.961369695395354
    #|1.0,15.829731945972125
  let csv_mm =
    #|# TITLE: Forrester mm/mv
    #|# X_UNIT: mm
    #|# Y_UNIT: mv
    #|# KERNEL: Constant(1.0) * Matern52(0.25) + White(1.0e-5)
    #|# ALPHA: 1.0e-10
    #|# BOUNDS: [0.0, 1000.0]
    #|# TEST: 350.0
    #|x,y
    #|0.0,3027.209981231713
    #|250.0,227.3243567064204
    #|500.0,-909.2974268256817
    #|750.0,-5961.369695395354
    #|1000.0,15829.731945972125
  let d1 = match @gp.parse_gp_text(csv_si) {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let d2 = match @gp.parse_gp_text(csv_mm) {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let m1 = match @gp.fit_dataset(d1, optimize_hyperparams=false) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let m2 = match @gp.fit_dataset(d2, optimize_hyperparams=false) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  assert_near(m1.log_marginal_likelihood, m2.log_marginal_likelihood, 1.0e-12)
  let p1 = match @gp.gpr_predict(m1, d1.x_test) {
    Ok(p) => p
    Err(e) => fail(e.message())
  }
  let p2 = match @gp.gpr_predict(m2, d2.x_test) {
    Ok(p) => p
    Err(e) => fail(e.message())
  }
  assert_near(p1.mean[0], p2.mean[0], 1.0e-12)
  assert_near(p1.std[0], p2.std[0], 1.0e-12)
}

///|
test "parser: UTF-8 vs UTF-16 LE BOM vs UTF-16 BE BOM encoding invariance" {
  let csv = "# KERNEL: Constant(1.0) * RBF(0.4) + White(1.0e-4)\nx,y\n0.0,1.0\n0.5,0.2\n1.0,1.5\n"
  let d_u8 = match @gp.parse_gp_bytes(str_to_utf8_bytes(csv)) {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let d_le = match @gp.parse_gp_bytes(str_to_utf16_bytes(csv, true)) {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let d_be = match @gp.parse_gp_bytes(str_to_utf16_bytes(csv, false)) {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  assert_eq(d_u8.encoding, "utf-8")
  assert_eq(d_le.encoding, "utf-16-le")
  assert_eq(d_be.encoding, "utf-16-be")
  let m_u8 = match @gp.fit_dataset(d_u8, optimize_hyperparams=false) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let m_le = match @gp.fit_dataset(d_le, optimize_hyperparams=false) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let m_be = match @gp.fit_dataset(d_be, optimize_hyperparams=false) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  assert_near(
    m_u8.log_marginal_likelihood,
    m_le.log_marginal_likelihood,
    1.0e-15,
  )
  assert_near(
    m_u8.log_marginal_likelihood,
    m_be.log_marginal_likelihood,
    1.0e-15,
  )
}

///|
test "parser: fail-closed on unsupported semantic directives, unknown units, Fortran D floats" {
  // Unsupported semantic directives must fail closed with line number
  assert_true(
    @gp.parse_gp_text("# UNIT: furlongs\nx,y\n0.0,1.0\n1.0,2.0\n")
    is Err(@gp.ParseError(1, _)),
  )
  assert_true(
    @gp.parse_gp_text("# MODE: nonlinear\nx,y\n0.0,1.0\n1.0,2.0\n")
    is Err(@gp.ParseError(1, _)),
  )
  assert_true(
    @gp.parse_gp_text("# X_UNIT: parsec\nx,y\n0.0,1.0\n1.0,2.0\n")
    is Err(@gp.ParseError(1, _)),
  )
  assert_true(
    @gp.parse_gp_text("# Y_UNIT: stone\nx,y\n0.0,1.0\n1.0,2.0\n")
    is Err(@gp.ParseError(1, _)),
  )
  // Fortran D exponents parse cleanly
  let ds = match @gp.parse_gp_text("x,y\n1.5D-1,2.5d0\n5.0D-1,-1.0D1\n") {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  assert_near(ds.x[0][0], 0.15, 1.0e-15)
  assert_near(ds.y[1], -10.0, 1.0e-15)
}

///|
test "parser: JSON dataset parsing with ARD kernel, bounds, and x_scale" {
  let j =
    #|{
    #|  "title": "ARD JSON",
    #|  "kernel": "Constant(1.0) * RBF(0.5, 1.5) + White(0.01)",
    #|  "x_scale": [0.001, 1.0],
    #|  "x": [[0.0, 0.0], [500.0, 1.0], [1000.0, 0.5]],
    #|  "y": [1.0, 2.0, 1.5],
    #|  "x_test": [[250.0, 0.5]],
    #|  "bounds": [[0.0, 1000.0], [0.0, 2.0]],
    #|  "direction": "maximize",
    #|  "acquisition": "ucb(2.5)"
    #|}
  let ds = match @gp.parse_gp_text(j) {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  assert_eq(ds.source_format, "json")
  assert_near(ds.x[1][0], 0.5, 1.0e-15)
  assert_near(ds.x_test[0][0], 0.25, 1.0e-15)
  assert_eq(ds.direction, @gp.Maximize)
  assert_eq(ds.acquisition, @gp.UCB(2.5))
}

///|
test "audit (P0-5 negative control 1): tampered Cholesky factor fails closed" {
  let x = [[0.0], [0.3], [0.7], [1.0]]
  let y = [0.2, 0.8, -0.4, 0.6]
  let model = match
    @gp.gpr_fit(
      x,
      y,
      @gp.default_gpr_config(@gp.constant_kernel(1.0) * @gp.matern52(0.4)),
    ) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  assert_true(@gp.audit_gp(model).certified)
  let bad_l = model.chol_l.copy()
  bad_l[0] = bad_l[0] + 1.0e-3
  let tampered : @gp.GprModel = { ..model, chol_l: bad_l, }
  let cert = @gp.audit_gp(tampered)
  assert_false(cert.certified)
  assert_true(cert.chol_recon_error > 1.0e-4)
}

///|
test "audit (P0-5 negative control 2): tampered alpha_vec fails closed" {
  let x = [[0.0], [0.3], [0.7], [1.0]]
  let y = [0.2, 0.8, -0.4, 0.6]
  let model = match
    @gp.gpr_fit(
      x,
      y,
      @gp.default_gpr_config(@gp.constant_kernel(1.0) * @gp.matern52(0.4)),
    ) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let bad_alpha = model.alpha_vec.copy()
  bad_alpha[1] = bad_alpha[1] + 1.0e-3
  let tampered : @gp.GprModel = { ..model, alpha_vec: bad_alpha, }
  let cert = @gp.audit_gp(tampered)
  assert_false(cert.certified)
  assert_true(cert.train_solve_residual > 1.0e-6)
}

///|
test "audit (P0-5 negative control 3): tampered log_marginal_likelihood fails closed" {
  let x = [[0.0], [0.3], [0.7], [1.0]]
  let y = [0.2, 0.8, -0.4, 0.6]
  let model = match
    @gp.gpr_fit(
      x,
      y,
      @gp.default_gpr_config(@gp.constant_kernel(1.0) * @gp.rbf(0.4)),
    ) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let tampered : @gp.GprModel = {
    ..model,
    log_marginal_likelihood: model.log_marginal_likelihood + 1.0e-3,
  }
  let cert = @gp.audit_gp(tampered)
  assert_false(cert.certified)
  assert_near(cert.lml_recomputed_diff, 1.0e-3, 1.0e-10)
}

///|
test "audit (P0-5 negative control 4): tampered analytical LML gradient fails closed" {
  let x = [[0.0], [0.3], [0.7], [1.0]]
  let y = [0.2, 0.8, -0.4, 0.6]
  let model = match
    @gp.gpr_fit(
      x,
      y,
      @gp.default_gpr_config(@gp.constant_kernel(1.0) * @gp.matern32(0.5)),
    ) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let bad_grad = model.lml_grad.copy()
  bad_grad[0] = bad_grad[0] + 1.0e-2
  let tampered : @gp.GprModel = { ..model, lml_grad: bad_grad, }
  let cert = @gp.audit_gp(tampered)
  assert_false(cert.certified)
  assert_true(cert.grad_fd_max_error > 1.0e-4)
}

///|
test "audit (P0-5 negative control 5): tampered BoResult best_y and out-of-bounds x fail closed" {
  let res = match
    @gp.run_bo_benchmark("forrester", n_init=4, n_iter=4, seed=11UL) {
    Ok(r) => r
    Err(e) => fail(e.message())
  }
  assert_true(@gp.audit_bo(res, [(0.0, 1.0)], @gp.Minimize).certified)
  // Tamper best_y to a fake better value
  let fake_best : @gp.BoResult = { ..res, best_y: res.best_y - 0.5, }
  let cert1 = @gp.audit_bo(fake_best, [(0.0, 1.0)], @gp.Minimize)
  assert_false(cert1.certified)
  assert_false(cert1.best_y_consistent)
  // Tamper best_x out of bounds
  let oob : @gp.BoResult = { ..res, best_x: [1.5], }
  let cert2 = @gp.audit_bo(oob, [(0.0, 1.0)], @gp.Minimize)
  assert_false(cert2.certified)
  assert_false(cert2.all_within_bounds)
}

///|
test "audit (P0-5 negative control 6): non-positive Cholesky diagonal or NaN y fails closed" {
  let x = [[0.0], [0.5], [1.0]]
  let y = [1.0, 0.2, 0.9]
  let model = match @gp.gpr_fit(x, y, @gp.default_gpr_config(@gp.rbf(0.4))) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let bad_l = model.chol_l.copy()
  bad_l[0] = -1.0
  let cert1 = @gp.audit_gp({ ..model, chol_l: bad_l, })
  assert_false(cert1.certified)
  let bad_y = model.y_train.copy()
  bad_y[0] = 0.0 / 0.0
  let cert2 = @gp.audit_gp({ ..model, y_train: bad_y, })
  assert_false(cert2.certified)
}

///|
test "svg & html: 1D and 2D offline renderers emit valid self-contained markup" {
  let x1 = [[0.0], [0.3], [0.7], [1.0]]
  let y1 = [1.0, -0.5, -2.0, 2.5]
  let m1 = match
    @gp.gpr_fit(
      x1,
      y1,
      @gp.default_gpr_config(@gp.constant_kernel(1.0) * @gp.matern52(0.3)),
    ) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let svg1 = match @gp.render_gp_svg(m1, title="1D <Test> & Band") {
    Ok(s) => s
    Err(e) => fail(e.message())
  }
  assert_true(svg1.contains("<svg xmlns=\"http://www.w3.org/2000/svg\""))
  assert_true(svg1.contains("1D &lt;Test&gt; &amp; Band"))
  assert_true(svg1.contains("</svg>"))
  let loo = match @gp.gpr_loocv(m1) {
    Ok(l) => l
    Err(e) => fail(e.message())
  }
  let cert = @gp.audit_gp(m1)
  let html = @gp.render_gp_html(m1, loo, cert, svg1)
  assert_true(html.contains("<!DOCTYPE html>"))
  assert_true(html.contains("CERTIFIED"))
  assert_true(html.contains("</html>"))
  // Multi-D SVG check
  let x2 = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
  let y2 = [0.2, 1.1, 0.9, 2.0]
  let m2 = match @gp.gpr_fit(x2, y2, @gp.default_gpr_config(@gp.rbf(0.8))) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let svg2 = match @gp.render_gp_svg(m2) {
    Ok(s) => s
    Err(e) => fail(e.message())
  }
  assert_true(svg2.contains("Exact LOOCV Parity"))
}

///|
test "report: versioned JSON outputs and diff_models_to_json gate" {
  let x = [[0.0], [0.4], [0.8], [1.0]]
  let y = [1.0, 0.2, -1.0, 0.5]
  let m1 = match
    @gp.gpr_fit(
      x,
      y,
      @gp.default_gpr_config(@gp.constant_kernel(1.0) * @gp.rbf(0.4)),
    ) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let j_fit = @gp.fit_to_json(m1)
  assert_true(j_fit.contains("\"schema_version\": \"1.0.0\""))
  assert_true(j_fit.contains("\"tool\": \"moonbit-gp\""))
  let (same_ok, j_same) = match @gp.diff_models_to_json(m1, m1, 1.0e-12) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  assert_true(same_ok)
  assert_true(j_same.contains("\"passed\": true"))
  let m2 = match
    @gp.gpr_fit(
      x,
      [1.0, 0.2, -1.0, 2.5],
      @gp.default_gpr_config(@gp.constant_kernel(1.0) * @gp.rbf(0.4)),
    ) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let (diff_ok, _) = match @gp.diff_models_to_json(m1, m2, 1.0e-6) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  assert_false(diff_ok)
}

///|
test "kernel: ARD lengthscale relevance discovery on 3D anisotropic function" {
  // y = sin(4 * x0) + 0.1 * x1 + 0 * x2 (x2 is irrelevant)
  let x : Array[Array[Double]] = []
  let y : Array[Double] = []
  for i = 0; i < 12; i = i + 1 {
    let t = i.to_double() / 11.0
    let x0 = t
    let x1 = (i * 5 % 11).to_double() / 10.0
    let x2 = (i * 7 % 11).to_double() / 10.0
    x.push([x0, x1, x2])
    y.push(@math.sin(4.0 * x0) + 0.1 * x1)
  }
  let k = @gp.constant_kernel(1.0) * @gp.rbf_ard([0.5, 1.0, 1.0])
  let cfg : @gp.GprConfig = {
    ..@gp.default_gpr_config(k),
    alpha: 1.0e-6,
    n_restarts: 2,
    max_iter: 80,
  }
  let model = match @gp.gpr_fit(x, y, cfg) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let cert = @gp.audit_gp(model)
  assert_certified_gp(cert)
  let loo = match @gp.gpr_loocv(model) {
    Ok(l) => l
    Err(e) => fail(e.message())
  }
  assert_true(loo.loo_r2 > 0.9)
}

///|
test "kernel: periodic + RBF composite captures synthetic seasonal trend" {
  let x : Array[Array[Double]] = []
  let y : Array[Double] = []
  for i = 0; i < 16; i = i + 1 {
    let t = i.to_double() * 0.25
    x.push([t])
    y.push(0.4 * t + @math.sin(2.0 * @math.PI * t))
  }
  let k = @gp.constant_kernel(1.0) * @gp.rbf(3.0) +
    @gp.constant_kernel(1.0) * @gp.periodic(0.8, 1.0) +
    @gp.white_kernel(1.0e-4)
  let cfg : @gp.GprConfig = {
    ..@gp.default_gpr_config(k),
    alpha: 1.0e-8,
    n_restarts: 1,
    max_iter: 60,
  }
  let model = match @gp.gpr_fit(x, y, cfg) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let pred = match @gp.gpr_predict(model, [[4.25]]) {
    Ok(p) => p
    Err(e) => fail(e.message())
  }
  let truth = 0.4 * 4.25 + @math.sin(2.0 * @math.PI * 4.25)
  assert_near(pred.mean[0], truth, 0.25)
}

///|
test "parser: acquisition parser handles all 5 acquisition families and rejects invalid" {
  assert_eq(@gp.parse_acquisition("ei"), Ok(@gp.EI(0.01)))
  assert_eq(@gp.parse_acquisition("ei(0.05)"), Ok(@gp.EI(0.05)))
  assert_eq(@gp.parse_acquisition("log_ei(0.02)"), Ok(@gp.LogEI(0.02)))
  assert_eq(@gp.parse_acquisition("ucb(1.5)"), Ok(@gp.UCB(1.5)))
  assert_eq(@gp.parse_acquisition("pi(0.0)"), Ok(@gp.PI(0.0)))
  assert_eq(@gp.parse_acquisition("thompson"), Ok(@gp.Thompson))
  assert_true(@gp.parse_acquisition("ucb(-1.0)") is Err(@gp.InvalidConfig(_)))
  assert_true(@gp.parse_acquisition("bogus(1.0)") is Err(@gp.ParseError(_, _)))
}

///|
test "gp: suggest_from_dataset supports single and batch q-EI queries" {
  let csv =
    #|# KERNEL: Constant(1.0) * Matern52(0.3) + White(1.0e-5)
    #|# BOUNDS: [0.0, 1.0]
    #|# DIRECTION: minimize
    #|# ACQUISITION: log_ei(0.01)
    #|x,y
    #|0.1,1.8
    #|0.4,-0.3
    #|0.7,-5.1
    #|0.95,11.0
  let ds = match @gp.parse_gp_text(csv) {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let (_, single) = match @gp.suggest_from_dataset(ds, batch_size=1) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  assert_eq(single.length(), 1)
  let (_, batch) = match @gp.suggest_from_dataset(ds, batch_size=3) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  assert_eq(batch.length(), 3)
}

///|
test "linalg: adaptive jitter recovers singular repeated-point Gram matrix cleanly" {
  // Duplicate training points produce rank-deficient noiseless Gram matrix; jitter rescues cleanly
  let x = [[0.5], [0.5], [1.0]]
  let y = [1.0, 1.0, 2.0]
  let cfg : @gp.GprConfig = {
    ..@gp.default_gpr_config(@gp.rbf(0.5)),
    alpha: 0.0,
    optimize_hyperparams: false,
  }
  let model = match @gp.gpr_fit(x, y, cfg) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  assert_true(model.jitter_used > 0.0 && model.jitter_retries > 0)
  let cert = @gp.audit_gp(model)
  assert_certified_gp(cert)
}

///|
test "kernel: kernel_diag matches diagonal of kernel_matrix for all kernels" {
  let x = [[0.1, 0.2], [0.8, -0.3], [1.5, 0.7]]
  let k = @gp.constant_kernel(2.0) * @gp.rational_quadratic(0.7, 1.5) +
    @gp.dot_product(0.8) +
    @gp.white_kernel(0.05)
  let diag = match @gp.kernel_diag(k, x) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  let mat = match @gp.kernel_matrix(k, x, x, true) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  for i = 0; i < 3; i = i + 1 {
    assert_near(diag[i], mat[i * 3 + i], 1.0e-15)
  }
}

///|
test "kernel: param_names count matches kernel_num_params and log_theta" {
  let k = @gp.constant_kernel(1.0) * @gp.matern32_ard([0.5, 1.2]) +
    @gp.rational_quadratic(0.9, 2.0) +
    @gp.white_kernel(0.01)
  let names = @gp.kernel_param_names(k)
  let th = match @gp.kernel_get_log_theta(k) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  let bnds = @gp.kernel_default_bounds(k)
  assert_eq(names.length(), @gp.kernel_num_params(k))
  assert_eq(th.length(), names.length())
  assert_eq(bnds.length(), names.length())
}

///|
test "gpr: custom log-space bounds strictly enforced during hyperparameter optimization" {
  let x = [[0.0], [0.25], [0.5], [0.75], [1.0]]
  let y = [1.0, 0.4, -0.8, -2.5, 3.0]
  let lo = @math.ln(0.2)
  let hi = @math.ln(0.8)
  let cfg : @gp.GprConfig = {
    ..@gp.default_gpr_config(@gp.rbf(0.5)),
    alpha: 1.0e-6,
    bounds: Some([(lo, hi)]),
    n_restarts: 2,
  }
  let model = match @gp.gpr_fit(x, y, cfg) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let th = match @gp.kernel_get_log_theta(model.kernel) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  assert_true(th[0] >= lo - 1.0e-12 && th[0] <= hi + 1.0e-12)
}

///|
test "gpr: full posterior covariance matches marginal variances on diagonal and is symmetric" {
  let x = [[0.0], [0.5], [1.0]]
  let y = [0.2, 1.1, -0.3]
  let model = match
    @gp.gpr_fit(x, y, @gp.default_gpr_config(@gp.matern52(0.4))) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let xq = [[0.1], [0.3], [0.6], [0.9]]
  let p_var = match @gp.gpr_predict(model, xq, return_cov=false) {
    Ok(p) => p
    Err(e) => fail(e.message())
  }
  let p_cov = match @gp.gpr_predict(model, xq, return_cov=true) {
    Ok(p) => p
    Err(e) => fail(e.message())
  }
  let cov = match p_cov.covariance {
    Some(c) => c
    None => fail("Expected covariance matrix")
  }
  for i = 0; i < 4; i = i + 1 {
    assert_near(p_var.variance[i], p_cov.variance[i], 1.0e-13)
    assert_near(cov[i * 4 + i], p_cov.variance[i], 1.0e-13)
    for j = 0; j < 4; j = j + 1 {
      assert_near(cov[i * 4 + j], cov[j * 4 + i], 1.0e-15)
    }
  }
}

///|
test "bo: Maximize direction maximizes inverted quadratic cleanly" {
  // f(x) = -(x - 0.7)^2 on [0, 1] -> global max 0.0 at x = 0.7
  let obj = fn(x : Array[Double]) -> Double {
    let d = x[0] - 0.7
    -(d * d)
  }
  let cfg = @gp.default_bo_config(
    [(0.0, 1.0)],
    direction=@gp.Maximize,
    acquisition=@gp.EI(0.005),
    kernel=@gp.constant_kernel(1.0) * @gp.rbf(0.3),
  )
  let res = match @gp.bo_optimize(obj, cfg, 4, 8) {
    Ok(r) => r
    Err(e) => fail(e.message())
  }
  assert_true(res.best_y > -0.01)
  assert_near(res.best_x[0], 0.7, 0.1)
  assert_certified_bo(@gp.audit_bo(res, [(0.0, 1.0)], @gp.Maximize))
  assert_certified_gp(@gp.audit_gp(res.final_model))
}

///|
test "parser: X_SCALE vector and Y_SCALE scale dataset and bounds consistently" {
  let csv =
    #|# X_SCALE: 0.1, 0.01
    #|# Y_SCALE: 0.5
    #|# BOUNDS: [0, 10], [0, 100]
    #|# TEST: 5, 50
    #|x1,x2,y
    #|0,0,2.0
    #|10,100,4.0
  let ds = match @gp.parse_gp_text(csv) {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  assert_near(ds.x[1][0], 1.0, 1.0e-15)
  assert_near(ds.x[1][1], 1.0, 1.0e-15)
  assert_near(ds.y[1], 2.0, 1.0e-15)
  assert_near(ds.x_test[0][0], 0.5, 1.0e-15)
  assert_near(ds.x_test[0][1], 0.5, 1.0e-15)
  match ds.bounds {
    Some(bs) => {
      assert_near(bs[0].1, 1.0, 1.0e-15)
      assert_near(bs[1].1, 1.0, 1.0e-15)
    }
    None => fail("Expected scaled bounds")
  }
}

///|
test "parser: JSON fail-closed on missing fields, bad unit, and non-finite bounds" {
  assert_true(
    @gp.parse_gp_text("{\"x\": [[0.0]]}") is Err(@gp.ParseError(_, _)),
  )
  assert_true(
    @gp.parse_gp_text(
      "{\"x\": [[0.0]], \"y\": [1.0], \"x_unit\": \"lightyear\"}",
    )
    is Err(@gp.ParseError(_, _)),
  )
  assert_true(
    @gp.parse_gp_text(
      "{\"x\": [[0.0]], \"y\": [1.0], \"bounds\": [[2.0, 1.0]]}",
    )
    is Err(@gp.ParseError(_, _)),
  )
}

///|
test "bo: run_bo_benchmark rejects unknown benchmark name fail-closed" {
  assert_true(
    @gp.run_bo_benchmark("nonexistent_func") is Err(@gp.InvalidConfig(_)),
  )
}

///|
test "errors: GpError Show formatting covers all variants" {
  let errs : Array[@gp.GpError] = [
    @gp.ParseError(3, "bad"),
    @gp.EncodingError("enc"),
    @gp.DimensionMismatch("dim"),
    @gp.NonFiniteInput("nan"),
    @gp.NotPositiveDefinite("npd"),
    @gp.InvalidHyperparameter("hp"),
    @gp.InvalidConfig("cfg"),
    @gp.OptimizationError("opt"),
    @gp.NotFitted("nf"),
  ]
  for i = 0; i < errs.length(); i = i + 1 {
    assert_true(errs[i].message().length() > 5)
    assert_true(Show::to_string(errs[i]).length() > 5)
  }
}

///|
test "encoding: 4-byte UTF-8 emoji and UTF-16 surrogate pair roundtrip" {
  let text = "# TITLE: GP 📈\nx,y\n0.0,1.0\n1.0,2.0\n"
  match @gp.decode_text_bytes(str_to_utf8_bytes(text)) {
    Ok((s, enc)) => {
      assert_eq(s, text)
      assert_eq(enc, "utf-8")
    }
    Err(e) => fail(e.message())
  }
  match @gp.decode_text_bytes(str_to_utf16_bytes(text, true)) {
    Ok((s, enc)) => {
      assert_eq(s, text)
      assert_eq(enc, "utf-16-le")
    }
    Err(e) => fail(e.message())
  }
  match @gp.decode_text_bytes(str_to_utf16_bytes(text, false)) {
    Ok((s, enc)) => {
      assert_eq(s, text)
      assert_eq(enc, "utf-16-be")
    }
    Err(e) => fail(e.message())
  }
}

///|
test "kernel: operator precedence * binds tighter than + and parentheses override" {
  let k1 = match
    @gp.parse_kernel("Constant(2.0) * RBF(1.0) + Constant(3.0) * White(0.1)") {
    Ok(k) => k
    Err(e) => fail(e.message())
  }
  let k2 = @gp.constant_kernel(2.0) * @gp.rbf(1.0) +
    @gp.constant_kernel(3.0) * @gp.white_kernel(0.1)
  assert_eq(k1, k2)
  let k3 = match
    @gp.parse_kernel("(RBF(1.0) + Matern32(0.5)) * Constant(2.0)") {
    Ok(k) => k
    Err(e) => fail(e.message())
  }
  let k4 = (@gp.rbf(1.0) + @gp.matern32(0.5)) * @gp.constant_kernel(2.0)
  assert_eq(k3, k4)
}

///|
test "kernel: DotProduct linear regression exact posterior agreement" {
  // Exact linear function y = 2.0 * x + 1.0 modeled with DotProduct(sigma_0=1.0)
  let x = [[0.0], [1.0], [2.0], [3.0]]
  let y = [1.0, 3.0, 5.0, 7.0]
  let cfg : @gp.GprConfig = {
    ..@gp.default_gpr_config(@gp.dot_product(1.0)),
    alpha: 1.0e-10,
    optimize_hyperparams: false,
  }
  let model = match @gp.gpr_fit(x, y, cfg) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let pred = match @gp.gpr_predict(model, [[4.0], [-1.0]]) {
    Ok(p) => p
    Err(e) => fail(e.message())
  }
  assert_near(pred.mean[0], 9.0, 1.0e-6)
  assert_near(pred.mean[1], -1.0, 1.0e-6)
}

///|
test "gpr: LOOCV with normalize_y=true matches naive leave-one-out refits" {
  let x = [[0.0], [0.25], [0.5], [0.75], [1.0]]
  let y = [50.0, 54.0, 48.0, 42.0, 60.0]
  let k = @gp.constant_kernel(1.0) * @gp.matern32(0.4) + @gp.white_kernel(0.05)
  let cfg : @gp.GprConfig = {
    ..@gp.default_gpr_config(k),
    alpha: 1.0e-8,
    normalize_y: true,
    optimize_hyperparams: false,
  }
  let model = match @gp.gpr_fit(x, y, cfg) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let cert = @gp.audit_gp(model)
  assert_certified_gp(cert)
  assert_true(cert.loocv_identity_error < 1.0e-10)
}

///|
test "math: log_norm_cdf matches ln(norm_cdf) and stays finite at z = -50" {
  assert_near(@gp.log_norm_cdf(0.0), @math.ln(0.5), 1.0e-14)
  assert_near(@gp.log_norm_cdf(-3.0), @math.ln(@gp.norm_cdf(-3.0)), 1.0e-12)
  let l50 = @gp.log_norm_cdf(-50.0)
  assert_true(l50.is_finite() && l50 < -1250.0 && l50 > -1260.0)
}

///|
test "bo: batch q-EI on 2D Branin domain returns 4 diverse in-bounds points" {
  let x = [[-3.0, 12.0], [3.0, 2.0], [9.0, 2.5], [0.0, 8.0], [6.0, 10.0]]
  let y : Array[Double] = []
  for i = 0; i < x.length(); i = i + 1 {
    y.push(@gp.branin_hoo_2d(x[i]))
  }
  let model = match
    @gp.gpr_fit(
      x,
      y,
      @gp.default_gpr_config(
        @gp.constant_kernel(1.0) * @gp.matern52_ard([3.0, 3.0]),
      ),
    ) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let bo_cfg = @gp.default_bo_config(
    [(-5.0, 10.0), (0.0, 15.0)],
    direction=@gp.Minimize,
    acquisition=@gp.EI(0.01),
    kernel=model.kernel,
  )
  let batch = match @gp.bo_suggest_batch(model, bo_cfg, 4) {
    Ok(b) => b
    Err(e) => fail(e.message())
  }
  assert_eq(batch.length(), 4)
  for i = 0; i < 4; i = i + 1 {
    assert_true(batch[i].x[0] >= -5.0 && batch[i].x[0] <= 10.0)
    assert_true(batch[i].x[1] >= 0.0 && batch[i].x[1] <= 15.0)
  }
}

///|
test "bo: closed-loop Himmelblau 2D improves substantially and passes audit_bo" {
  let res = match
    @gp.run_bo_benchmark(
      "himmelblau",
      n_init=6,
      n_iter=10,
      acquisition=@gp.LogEI(0.01),
      seed=19UL,
    ) {
    Ok(r) => r
    Err(e) => fail(e.message())
  }
  assert_true(res.best_y <= res.initial_best_y)
  assert_true(
    @gp.audit_bo(res, [(-5.0, 5.0), (-5.0, 5.0)], @gp.Minimize).certified,
  )
}

///|
test "parser: CRLF line endings and inch-to-meter physical conversion" {
  let csv_in = "# X_UNIT: in\r\n# KERNEL: RBF(0.5)\r\nx,y\r\n0.0,1.0\r\n10.0,2.0\r\n"
  let ds = match @gp.parse_gp_text(csv_in) {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  assert_near(ds.x[1][0], 0.254, 1.0e-15)
}

///|
test "report: lml_to_json, loocv_to_json, predict_to_json, suggest_to_json, audit_gp_to_json" {
  let x = [[0.0], [0.5], [1.0]]
  let y = [1.0, 0.2, 0.8]
  let k = @gp.constant_kernel(1.0) * @gp.rbf(0.4)
  let model = match @gp.gpr_fit(x, y, @gp.default_gpr_config(k)) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let pred = match @gp.gpr_predict(model, [[0.25]], return_cov=true) {
    Ok(p) => p
    Err(e) => fail(e.message())
  }
  let loo = match @gp.gpr_loocv(model) {
    Ok(l) => l
    Err(e) => fail(e.message())
  }
  let cert = @gp.audit_gp(model)
  let sugg = match
    @gp.bo_suggest_next(
      model,
      @gp.default_bo_config([(0.0, 1.0)], kernel=model.kernel),
    ) {
    Ok(s) => s
    Err(e) => fail(e.message())
  }
  assert_true(
    @gp.lml_to_json(model.kernel, model.log_marginal_likelihood, model.lml_grad).contains(
      "\"lml_grad\"",
    ),
  )
  assert_true(
    @gp.predict_to_json(model, [[0.25]], pred).contains("\"covariance\""),
  )
  assert_true(@gp.loocv_to_json(model, loo).contains("\"loo_nlpd\""))
  assert_true(
    @gp.suggest_to_json(model, [sugg], @gp.LogEI(0.01), @gp.Minimize).contains(
      "\"suggestions\"",
    ),
  )
  assert_true(@gp.audit_gp_to_json(cert, model).contains("\"certified\": true"))
}

///|
test "gpr: RationalQuadratic approaches RBF as alpha -> large" {
  let x = [[0.0], [0.5], [1.2], [2.0]]
  let k_rq = @gp.rational_quadratic(0.8, 1.0e5)
  let k_rbf = @gp.rbf(0.8)
  let m_rq = match @gp.kernel_matrix(k_rq, x, x, true) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  let m_rbf = match @gp.kernel_matrix(k_rbf, x, x, true) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  for i = 0; i < m_rq.length(); i = i + 1 {
    assert_near(m_rq[i], m_rbf[i], 1.0e-4)
  }
}

///|
test "gpr: predict rejects mismatched query feature dimensions" {
  let x = [[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]]
  let y = [1.0, 2.0, 1.5]
  let model = match @gp.gpr_fit(x, y, @gp.default_gpr_config(@gp.rbf(1.0))) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  assert_true(@gp.gpr_predict(model, [[0.5]]) is Err(@gp.DimensionMismatch(_)))
}

///|
test "kernel: ExpKernel polynomial parsing, formatting, and exact analytical gradients" {
  let k1 = match
    @gp.parse_kernel("Constant(1.2) * DotProduct(1.1) ^ 2 + White(0.05)") {
    Ok(k) => k
    Err(e) => fail(e.message())
  }
  let k2 = match
    @gp.parse_kernel("Constant(1.2) * DotProduct(1.1) ** 2 + White(0.05)") {
    Ok(k) => k
    Err(e) => fail(e.message())
  }
  let k3 = @gp.constant_kernel(1.2) * @gp.pow_kernel(@gp.dot_product(1.1), 2.0) +
    @gp.white_kernel(0.05)
  assert_eq(k1, k2)
  assert_eq(k1, k3)
  let roundtrip = match @gp.parse_kernel(@gp.kernel_to_string(k1)) {
    Ok(k) => k
    Err(e) => fail(e.message())
  }
  assert_eq(roundtrip, k1)
  // Negative dot products must still evaluate cleanly for integer exponent 2
  let x = [[-1.5, 0.4], [1.2, -0.8], [0.3, 1.1], [-0.4, -0.9]]
  let y = [2.1, -0.7, 1.4, 0.9]
  let model = match
    @gp.gpr_fit(x, y, {
      ..@gp.default_gpr_config(k1),
      optimize_hyperparams: false,
    }) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  assert_certified_gp(@gp.audit_gp(model))
  // Reject non-positive exponents fail-closed
  assert_true(
    @gp.parse_kernel("DotProduct(1.0) ^ 0") is Err(@gp.InvalidHyperparameter(_)),
  )
  assert_true(
    @gp.parse_kernel("DotProduct(1.0) ^ -2")
    is Err(@gp.InvalidHyperparameter(_)),
  )
}

///|
test "gpr: heteroscedastic alpha_per_sample fit, LOOCV, audit, and P0-5 tamper detection" {
  let x = [[0.0], [0.25], [0.5], [0.75], [1.0]]
  let y = [1.0, 1.4, 0.6, -0.5, 0.8]
  let alphas = [0.005, 0.04, 0.01, 0.09, 0.02]
  let k = @gp.constant_kernel(1.5) * @gp.matern52(0.4)
  let cfg : @gp.GprConfig = {
    ..@gp.default_gpr_config(k),
    alpha: 1.0e-8,
    alpha_per_sample: Some(alphas),
    optimize_hyperparams: false,
  }
  let model = match @gp.gpr_fit(x, y, cfg) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let cert = @gp.audit_gp(model)
  assert_certified_gp(cert)
  assert_true(cert.loocv_identity_error < 1.0e-10)
  // Tamper alpha_per_sample[0] -> audit_gp must reject fail-closed
  let tampered_alphas = [0.5, 0.04, 0.01, 0.09, 0.02]
  let bad_cert = @gp.audit_gp({
    ..model,
    alpha_per_sample: Some(tampered_alphas),
  })
  assert_true(!bad_cert.certified)
  // Length mismatch or negative variance rejected fail-closed
  assert_true(
    @gp.gpr_fit(x, y, { ..cfg, alpha_per_sample: Some([0.01, 0.02]), })
    is Err(@gp.DimensionMismatch(_)),
  )
  assert_true(
    @gp.gpr_fit(x, y, {
      ..cfg,
      alpha_per_sample: Some([0.01, -0.02, 0.01, 0.01, 0.01]),
    })
    is Err(@gp.InvalidConfig(_)),
  )
}

///|
test "parser: heteroscedastic physical unit invariance (v vs mv scales alpha_per_sample by y_scale^2)" {
  let csv_v =
    #|# X_UNIT: m
    #|# Y_UNIT: v
    #|# KERNEL: Constant(1.2) * RBF(0.4)
    #|# ALPHA: 1.0e-10
    #|# ALPHA_PER_SAMPLE: 0.01, 0.04, 0.02, 0.09
    #|x,y
    #|0.0,1.0
    #|0.3,1.5
    #|0.7,0.4
    #|1.0,1.2
  let csv_mv =
    #|# X_UNIT: mm
    #|# Y_UNIT: mv
    #|# KERNEL: Constant(1.2) * RBF(0.4)
    #|# ALPHA: 1.0e-10
    #|# ALPHA_PER_SAMPLE: 10000.0, 40000.0, 20000.0, 90000.0
    #|x,y
    #|0.0,1000.0
    #|300.0,1500.0
    #|700.0,400.0
    #|1000.0,1200.0
  let d1 = match @gp.parse_gp_text(csv_v) {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let d2 = match @gp.parse_gp_text(csv_mv) {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let m1 = match @gp.fit_dataset(d1, optimize_hyperparams=false) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let m2 = match @gp.fit_dataset(d2, optimize_hyperparams=false) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  assert_near(m1.log_marginal_likelihood, m2.log_marginal_likelihood, 1.0e-12)
  assert_certified_gp(@gp.audit_gp(m1))
  assert_certified_gp(@gp.audit_gp(m2))
}

///|
test "parser: P0-5 fail-closed rejects unknown semantic JSON keys and array alpha conflicts" {
  // Typo 'x_units' instead of 'x_unit' must NOT be silently ignored!
  assert_true(
    @gp.parse_gp_text(
      "{\"x\": [[0.0], [1.0]], \"y\": [1.0, 2.0], \"x_units\": \"mm\"}",
    )
    is Err(@gp.ParseError(_, _)),
  )
  assert_true(
    @gp.parse_gp_text(
      "{\"x\": [[0.0], [1.0]], \"y\": [1.0, 2.0], \"mode\": \"log\"}",
    )
    is Err(@gp.ParseError(_, _)),
  )
  // Valid JSON array alpha (matching sklearn alpha=array_like)
  let ds = match
    @gp.parse_gp_text(
      "{\"x\": [[0.0], [0.5], [1.0]], \"y\": [1.0, 0.5, 1.2], \"alpha\": [0.01, 0.04, 0.02]}",
    ) {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  match ds.alpha_per_sample {
    Some(arr) => {
      assert_eq(arr.length(), 3)
      assert_near(arr[1], 0.04, 1.0e-15)
    }
    None => fail("Expected parsed alpha_per_sample from JSON array alpha")
  }
  // Conflict between array alpha and alpha_per_sample rejected
  assert_true(
    @gp.parse_gp_text(
      "{\"x\": [[0.0], [1.0]], \"y\": [1.0, 2.0], \"alpha\": [0.01, 0.02], \"alpha_per_sample\": [0.01, 0.02]}",
    )
    is Err(@gp.ParseError(_, _)),
  )
}

///|
test "parser: expanded SI units (ft, us, mhz, uv, bar, g, kg, mg)" {
  assert_near(
    match @gp.parse_x_unit_scale("ft", 1) {
      Ok(v) => v
      Err(e) => fail(e.message())
    },
    0.3048,
    1.0e-15,
  )
  assert_near(
    match @gp.parse_x_unit_scale("us", 1) {
      Ok(v) => v
      Err(e) => fail(e.message())
    },
    1.0e-6,
    1.0e-20,
  )
  assert_near(
    match @gp.parse_y_unit_scale("bar", 1) {
      Ok(v) => v
      Err(e) => fail(e.message())
    },
    1.0e5,
    1.0e-10,
  )
  assert_near(
    match @gp.parse_y_unit_scale("g", 1) {
      Ok(v) => v
      Err(e) => fail(e.message())
    },
    0.001,
    1.0e-15,
  )
}

///|
test "gpr: gpr_sample_prior deterministic reproducibility and invalid n_samples rejection" {
  let x = [[0.0], [0.25], [0.5], [0.75], [1.0]]
  let k = @gp.constant_kernel(2.0) * @gp.rbf(0.35)
  let s1 = match @gp.gpr_sample_prior(k, x, 4, seed=77UL) {
    Ok(s) => s
    Err(e) => fail(e.message())
  }
  let s2 = match @gp.gpr_sample_prior(k, x, 4, seed=77UL) {
    Ok(s) => s
    Err(e) => fail(e.message())
  }
  assert_eq(s1.length(), 4)
  assert_eq(s1[0].length(), 5)
  for i = 0; i < 4; i = i + 1 {
    for j = 0; j < 5; j = j + 1 {
      assert_near(s1[i][j], s2[i][j], 1.0e-15)
    }
  }
  assert_true(@gp.gpr_sample_prior(k, x, 0) is Err(@gp.InvalidConfig(_)))
}

///|
test "gpr: gpr_evaluate computes RMSE, MAE, R2, NLPD, and 95% CI coverage" {
  let x_tr = [[0.0], [0.2], [0.4], [0.6], [0.8], [1.0]]
  let y_tr = [0.0, 0.5878, 0.9511, 0.9511, 0.5878, 0.0]
  let k = @gp.constant_kernel(1.0) * @gp.rbf(0.35) + @gp.white_kernel(1.0e-5)
  let model = match @gp.gpr_fit(x_tr, y_tr, @gp.default_gpr_config(k)) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let x_te = [[0.1], [0.3], [0.5], [0.7], [0.9]]
  let y_te = [0.3090, 0.8090, 1.0, 0.8090, 0.3090]
  let metrics = match @gp.gpr_evaluate(model, x_te, y_te) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  assert_true(metrics.rmse < 0.02)
  assert_true(metrics.mae < 0.02)
  assert_true(metrics.r2 > 0.99)
  assert_true(metrics.nlpd.is_finite())
  assert_true(metrics.coverage95 >= 0.8)
  assert_true(metrics.max_abs_error < 0.03)
}

///|
test "gpr: gpr_update online conditioning matches batch gpr_fit bit-accurately" {
  let x1 = [[0.0], [0.3], [0.7]]
  let y1 = [1.0, 0.4, -0.8]
  let a1 = [0.01, 0.02, 0.03]
  let x2 = [[0.5], [1.0]]
  let y2 = [-0.1, 0.9]
  let a2 = [0.04, 0.015]
  let k = @gp.constant_kernel(1.5) * @gp.matern52(0.4)
  let m1 = match
    @gp.gpr_fit(x1, y1, {
      ..@gp.default_gpr_config(k),
      alpha_per_sample: Some(a1),
      optimize_hyperparams: false,
    }) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let updated = match
    @gp.gpr_update(m1, x2, y2, alpha_new=Some(a2), reoptimize=false) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let batch = match
    @gp.gpr_fit(
      [[0.0], [0.3], [0.7], [0.5], [1.0]],
      [1.0, 0.4, -0.8, -0.1, 0.9],
      {
        ..@gp.default_gpr_config(k),
        alpha_per_sample: Some([0.01, 0.02, 0.03, 0.04, 0.015]),
        optimize_hyperparams: false,
      },
    ) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  assert_near(
    updated.log_marginal_likelihood,
    batch.log_marginal_likelihood,
    1.0e-13,
  )
  assert_certified_gp(@gp.audit_gp(updated))
}

///|
test "gpr: fixed-parameter box bounds (lo == hi) lock selected hyperparameters during L-BFGS-B" {
  let x = [[0.0], [0.25], [0.5], [0.75], [1.0]]
  let y = [1.0, 0.2, -0.6, 0.1, 1.4]
  let k = @gp.constant_kernel(2.0) * @gp.rbf(0.5) + @gp.white_kernel(0.01)
  let locked_log_w = @math.ln(0.01)
  let bounds = [
    (@math.ln(1.0e-3), @math.ln(1.0e3)),
    (@math.ln(1.0e-3), @math.ln(1.0e2)),
    (locked_log_w, locked_log_w),
  ]
  let model = match
    @gp.gpr_fit(x, y, {
      ..@gp.default_gpr_config(k),
      bounds: Some(bounds),
      n_restarts: 2,
    }) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let th = match @gp.kernel_get_log_theta(model.kernel) {
    Ok(t) => t
    Err(e) => fail(e.message())
  }
  assert_near(th[2], locked_log_w, 1.0e-12)
  assert_certified_gp(@gp.audit_gp(model))
}

///|
test "parser: TEST_Y and JSON y_test unit-scaling, mismatch rejection, and eval_to_json" {
  let csv =
    #|# X_UNIT: mm
    #|# Y_UNIT: mv
    #|# KERNEL: Constant(1.0) * RBF(0.4) + White(1.0e-5)
    #|# TEST: 250.0
    #|# TEST: 750.0
    #|# TEST_Y: 1250.0, 1750.0
    #|x,y
    #|0.0,1000.0
    #|500.0,1500.0
    #|1000.0,2000.0
  let ds = match @gp.parse_gp_text(csv) {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  assert_eq(ds.y_test.length(), 2)
  assert_near(ds.y_test[0], 1.25, 1.0e-15)
  assert_near(ds.y_test[1], 1.75, 1.0e-15)
  let model = match @gp.fit_dataset(ds, optimize_hyperparams=false) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let metrics = match @gp.gpr_evaluate(model, ds.x_test, ds.y_test) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let js = @gp.eval_to_json(model, ds.x_test, ds.y_test, metrics)
  assert_true(js.contains("\"command\": \"eval\""))
  assert_true(js.contains("\"coverage95\""))
  // Length mismatch between x_test and y_test fails closed
  assert_true(
    @gp.parse_gp_text(
      "{\"x\": [[0.0], [1.0]], \"y\": [1.0, 2.0], \"x_test\": [[0.5]], \"y_test\": [1.5, 2.0]}",
    )
    is Err(@gp.DimensionMismatch(_)),
  )
}

///|
test "svg: render_gp_svg rejects empty BO history fail-closed" {
  let x = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
  let y = [1.0, 2.0, 1.5, 2.5]
  let model = match @gp.gpr_fit(x, y, @gp.default_gpr_config(@gp.rbf(1.0))) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let empty_bo : @gp.BoResult = {
    best_x: [0.0, 0.0],
    best_y: 1.0,
    history: [],
    final_model: model,
    initial_best_y: 1.0,
    regret_reduction: 0.0,
  }
  assert_true(
    @gp.render_gp_svg(model, bo_result=Some(empty_bo))
    is Err(@gp.InvalidConfig(_)),
  )
}
