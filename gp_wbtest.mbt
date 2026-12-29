///|
test "wb: SplitMix64 determinism and unit interval bounds" {
  let r1 = SplitMix64::new(42UL)
  let r2 = SplitMix64::new(42UL)
  for _i = 0; _i < 20; _i = _i + 1 {
    let u1 = r1.next_unit()
    let u2 = r2.next_unit()
    assert_eq(u1, u2)
    assert_true(u1 >= 0.0 && u1 < 1.0)
  }
}

///|
test "wb: SplitMix64 Box-Muller normal sample mean and variance sanity" {
  let rng = SplitMix64::new(99UL)
  let n = 400
  let mut sum = 0.0
  let mut sum2 = 0.0
  for _i = 0; _i < n; _i = _i + 1 {
    let z = rng.next_normal()
    assert_true(z.is_finite())
    sum = sum + z
    sum2 = sum2 + z * z
  }
  let mean = sum / n.to_double()
  let variance = sum2 / n.to_double() - mean * mean
  assert_true(mean.abs() < 0.25)
  assert_true(variance > 0.7 && variance < 1.35)
}

///|
test "wb: Halton sequence stays strictly inside [0, 1)^d" {
  let rng = SplitMix64::new(1UL)
  for i = 1; i <= 32; i = i + 1 {
    let pt = halton_point(i, 4, rng)
    assert_eq(pt.length(), 4)
    for d = 0; d < 4; d = d + 1 {
      assert_true(pt[d] >= 0.0 && pt[d] < 1.0)
    }
  }
}

///|
test "wb: mills_c1 identity 1 - t * Phi(-t) / phi(t) == c1 / (t + c1)" {
  let ts = [1.0, 2.0, 5.0, 10.0]
  for i = 0; i < ts.length(); i = i + 1 {
    let t = ts[i]
    let c1 = mills_c1(t)
    let lhs = c1 / (t + c1)
    let rhs = 1.0 - t * norm_cdf(-t) / norm_pdf(t)
    assert_true((lhs - rhs).abs() < 1.0e-12)
  }
}

///|
test "wb: erfcx_pos continuity across x = 1.2 series/CF crossover" {
  let left = erfcx_pos(1.199999)
  let right = erfcx_pos(1.200001)
  assert_true((left - right).abs() < 1.0e-5)
  // erfcx(0) == 1.0
  assert_true((erfcx_pos(0.0) - 1.0).abs() < 1.0e-15)
}

///|
test "wb: parse_x_unit_scale and parse_y_unit_scale exact SI ratios" {
  assert_eq(parse_x_unit_scale("mm", 1), Ok(0.001))
  assert_eq(parse_x_unit_scale("cm", 1), Ok(0.01))
  assert_eq(parse_x_unit_scale("in", 1), Ok(0.0254))
  assert_eq(parse_y_unit_scale("mv", 1), Ok(0.001))
  assert_eq(parse_y_unit_scale("kpa", 1), Ok(1000.0))
  assert_true(parse_x_unit_scale("cubit", 1) is Err(ParseError(1, _)))
}

///|
test "wb: is_uppercase_directive_key distinguishes directives from prose" {
  assert_true(is_uppercase_directive_key("KERNEL"))
  assert_true(is_uppercase_directive_key("X_UNIT"))
  assert_true(is_uppercase_directive_key("UNIT"))
  assert_false(is_uppercase_directive_key("Note"))
  assert_false(is_uppercase_directive_key("x_unit"))
  assert_false(is_uppercase_directive_key(""))
}

///|
test "wb: L-BFGS-B minimizes 2D Rosenbrock interior optimum accurately" {
  let rosen = fn(
    x : Array[Double],
  ) -> Result[(Double, Array[Double]), GpError] {
    let a = 1.0 - x[0]
    let b = x[1] - x[0] * x[0]
    let f = a * a + 100.0 * b * b
    let g0 = -2.0 * a - 400.0 * x[0] * b
    let g1 = 200.0 * b
    Ok((f, [g0, g1]))
  }
  let res = match
    minimize_lbfgs_box(
      rosen,
      [-0.5, 1.5],
      [(-3.0, 3.0), (-3.0, 3.0)],
      max_iter=150,
    ) {
    Ok(r) => r
    Err(e) => fail(e.message())
  }
  assert_true(res.fun_val < 1.0e-8)
  assert_true((res.x[0] - 1.0).abs() < 1.0e-4)
  assert_true((res.x[1] - 1.0).abs() < 1.0e-4)
}
