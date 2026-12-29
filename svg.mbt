///|
/// Offline publication-grade SVG renderer for 1D posterior uncertainty bands,
/// acquisition landscapes, multi-D LOOCV parity plots, and BO convergence traces.
fn escape_xml(s : String) -> String {
  let chars = s.to_array()
  let sb = StringBuilder::StringBuilder(capacity=chars.length() + 16)
  for i = 0; i < chars.length(); i = i + 1 {
    match chars[i] {
      '&' => sb.write_string("&amp;")
      '<' => sb.write_string("&lt;")
      '>' => sb.write_string("&gt;")
      '"' => sb.write_string("&quot;")
      '\'' => sb.write_string("&#39;")
      ch => sb.write_char(ch)
    }
  }
  sb.to_string()
}

///|
fn fmt_fixed(v : Double, decimals : Int32) -> String {
  if !v.is_finite() {
    return "0"
  }
  let mut scale = 1.0
  for _i = 0; _i < decimals; _i = _i + 1 {
    scale = scale * 10.0
  }
  let rounded = (v * scale).round() / scale
  let neg = rounded < 0.0
  let abs_v = rounded.abs()
  let int_part = abs_v.floor().to_int64()
  let frac_scaled = ((abs_v - int_part.to_double()) * scale).round().to_int64()
  let mut ip = int_part
  let mut fp = frac_scaled
  let scale_i = scale.to_int64()
  if fp >= scale_i {
    ip = ip + 1L
    fp = fp - scale_i
  }
  let sb = StringBuilder::StringBuilder()
  if neg && (ip > 0L || fp > 0L) {
    sb.write_char('-')
  }
  sb.write_string(ip.to_string())
  if decimals > 0 {
    sb.write_char('.')
    let fs = fp.to_string()
    let pad = decimals - fs.length()
    for _p = 0; _p < pad; _p = _p + 1 {
      sb.write_char('0')
    }
    sb.write_string(fs)
  }
  sb.to_string()
}

///|
fn map_coord(
  v : Double,
  v_min : Double,
  v_max : Double,
  px_min : Double,
  px_max : Double,
) -> Double {
  let span = v_max - v_min
  let t = if span.abs() > 1.0e-15 { (v - v_min) / span } else { 0.5 }
  px_min + t * (px_max - px_min)
}

///|
/// Render a self-contained offline SVG visualization of a fitted `GprModel`.
/// For 1D inputs, renders posterior mean, 95% credible band, training points,
/// and lower acquisition / BO convergence panel. For D > 1 inputs, renders
/// LOOCV predicted-vs-observed parity and BO convergence / residual panels.
pub fn render_gp_svg(
  model : GprModel,
  acquisition~ : AcquisitionKind = LogEI(0.01),
  direction~ : OptDirection = Minimize,
  bo_result~ : BoResult? = None,
  title~ : String = "moonbit-gp Posterior & Acquisition Diagnostics",
) -> Result[String, GpError] {
  let n = model.x_train.length()
  if n == 0 {
    return Err(NotFitted("Cannot render SVG from empty GprModel"))
  }
  let d = model.x_train[0].length()
  let sb = StringBuilder::StringBuilder(capacity=4096)
  sb.write_string(
    "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 960 560\" width=\"960\" height=\"560\">\n",
  )
  sb.write_string("  <defs>\n")
  sb.write_string(
    "    <linearGradient id=\"bg\" x1=\"0\" y1=\"0\" x2=\"0\" y2=\"1\"><stop offset=\"0%\" stop-color=\"#f8fafc\"/><stop offset=\"100%\" stop-color=\"#f1f5f9\"/></linearGradient>\n",
  )
  sb.write_string("  </defs>\n")
  sb.write_string(
    "  <rect x=\"0\" y=\"0\" width=\"960\" height=\"560\" fill=\"url(#bg)\" rx=\"8\"/>\n",
  )
  sb.write_string(
    "  <text x=\"48\" y=\"34\" font-family=\"system-ui,-apple-system,sans-serif\" font-size=\"18\" font-weight=\"700\" fill=\"#0f172a\">" +
    escape_xml(title) +
    "</text>\n",
  )
  sb.write_string(
    "  <text x=\"48\" y=\"54\" font-family=\"ui-monospace,monospace\" font-size=\"11\" fill=\"#475569\">Kernel: " +
    escape_xml(kernel_to_string(model.kernel)) +
    " | LML=" +
    fmt_fixed(model.log_marginal_likelihood, 4) +
    " | N=" +
    n.to_string() +
    " | D=" +
    d.to_string() +
    "</text>\n",
  )
  if d == 1 {
    // Determine X domain with 5% padding
    let mut x_lo = model.x_train[0][0]
    let mut x_hi = model.x_train[0][0]
    for i = 1; i < n; i = i + 1 {
      let xv = model.x_train[i][0]
      if xv < x_lo {
        x_lo = xv
      }
      if xv > x_hi {
        x_hi = xv
      }
    }
    let x_span = if (x_hi - x_lo).abs() > 1.0e-12 { x_hi - x_lo } else { 1.0 }
    let g_lo = x_lo - 0.05 * x_span
    let g_hi = x_hi + 0.05 * x_span
    let m = 96
    let x_grid : Array[Array[Double]] = []
    for k = 0; k < m; k = k + 1 {
      let xk = g_lo + (g_hi - g_lo) * k.to_double() / (m - 1).to_double()
      x_grid.push([xk])
    }
    let pred = match gpr_predict(model, x_grid, return_cov=false) {
      Err(e) => return Err(e)
      Ok(p) => p
    }
    let mut y_lo = model.y_train[0]
    let mut y_hi = model.y_train[0]
    for i = 0; i < n; i = i + 1 {
      if model.y_train[i] < y_lo {
        y_lo = model.y_train[i]
      }
      if model.y_train[i] > y_hi {
        y_hi = model.y_train[i]
      }
    }
    for k = 0; k < m; k = k + 1 {
      if pred.lower95[k] < y_lo {
        y_lo = pred.lower95[k]
      }
      if pred.upper95[k] > y_hi {
        y_hi = pred.upper95[k]
      }
    }
    let y_pad = if (y_hi - y_lo).abs() > 1.0e-9 {
      0.08 * (y_hi - y_lo)
    } else {
      1.0
    }
    y_lo = y_lo - y_pad
    y_hi = y_hi + y_pad
    // Top panel frame (Posterior Mean +/- 2 sigma)
    let p1_x0 = 72.0
    let p1_x1 = 916.0
    let p1_y0 = 74.0
    let p1_y1 = 330.0
    sb.write_string(
      "  <rect x=\"72\" y=\"74\" width=\"844\" height=\"256\" fill=\"#ffffff\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>\n",
    )
    // Grid lines
    for gi = 1; gi < 4; gi = gi + 1 {
      let gy = p1_y0 + (p1_y1 - p1_y0) * gi.to_double() / 4.0
      sb.write_string(
        "  <line x1=\"72\" y1=\"" +
        fmt_fixed(gy, 1) +
        "\" x2=\"916\" y2=\"" +
        fmt_fixed(gy, 1) +
        "\" stroke=\"#e2e8f0\" stroke-dasharray=\"3,3\"/>\n",
      )
    }
    // 95% confidence band polygon
    sb.write_string(
      "  <polygon fill=\"#3b82f6\" fill-opacity=\"0.18\" points=\"",
    )
    for k = 0; k < m; k = k + 1 {
      let px = map_coord(x_grid[k][0], g_lo, g_hi, p1_x0, p1_x1)
      let py = map_coord(pred.upper95[k], y_lo, y_hi, p1_y1, p1_y0)
      sb.write_string(fmt_fixed(px, 2) + "," + fmt_fixed(py, 2) + " ")
    }
    let mut kr = m - 1
    while kr >= 0 {
      let px = map_coord(x_grid[kr][0], g_lo, g_hi, p1_x0, p1_x1)
      let py = map_coord(pred.lower95[kr], y_lo, y_hi, p1_y1, p1_y0)
      sb.write_string(fmt_fixed(px, 2) + "," + fmt_fixed(py, 2) + " ")
      kr = kr - 1
    }
    sb.write_string("\"/>\n")
    // Posterior mean polyline
    sb.write_string(
      "  <polyline fill=\"none\" stroke=\"#1d4ed8\" stroke-width=\"2.4\" points=\"",
    )
    for k = 0; k < m; k = k + 1 {
      let px = map_coord(x_grid[k][0], g_lo, g_hi, p1_x0, p1_x1)
      let py = map_coord(pred.mean[k], y_lo, y_hi, p1_y1, p1_y0)
      sb.write_string(fmt_fixed(px, 2) + "," + fmt_fixed(py, 2) + " ")
    }
    sb.write_string("\"/>\n")
    // Training observations
    for i = 0; i < n; i = i + 1 {
      let px = map_coord(model.x_train[i][0], g_lo, g_hi, p1_x0, p1_x1)
      let py = map_coord(model.y_train[i], y_lo, y_hi, p1_y1, p1_y0)
      sb.write_string(
        "  <circle cx=\"" +
        fmt_fixed(px, 2) +
        "\" cy=\"" +
        fmt_fixed(py, 2) +
        "\" r=\"4.2\" fill=\"#0f172a\" stroke=\"#ffffff\" stroke-width=\"1.2\"/>\n",
      )
    }
    // Y-axis ticks
    sb.write_string(
      "  <text x=\"66\" y=\"82\" text-anchor=\"end\" font-family=\"ui-monospace,monospace\" font-size=\"10\" fill=\"#475569\">" +
      fmt_fixed(y_hi, 2) +
      "</text>\n",
    )
    sb.write_string(
      "  <text x=\"66\" y=\"330\" text-anchor=\"end\" font-family=\"ui-monospace,monospace\" font-size=\"10\" fill=\"#475569\">" +
      fmt_fixed(y_lo, 2) +
      "</text>\n",
    )
    sb.write_string(
      "  <text x=\"84\" y=\"92\" font-family=\"system-ui,sans-serif\" font-size=\"11\" font-weight=\"600\" fill=\"#1e3a8a\">Posterior Mean &amp; 95% Credible Band (+/-1.96 sigma)</text>\n",
    )
    // Bottom panel: Acquisition landscape (EI/LogEI/UCB/PI) + recommended next query
    let p2_y0 = 356.0
    let p2_y1 = 512.0
    sb.write_string(
      "  <rect x=\"72\" y=\"356\" width=\"844\" height=\"156\" fill=\"#ffffff\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>\n",
    )
    let (_, best_y) = find_incumbent(model.x_train, model.y_train, direction)
    let acq_vals = Array::make(m, 0.0)
    let mut a_lo = 1.0e300
    let mut a_hi = -1.0e300
    let mut best_k = 0
    for k = 0; k < m; k = k + 1 {
      let av = evaluate_acquisition(
        acquisition,
        direction,
        pred.mean[k],
        pred.std[k],
        best_y,
      )
      let clamped = if av.is_finite() { av } else { -100.0 }
      acq_vals[k] = clamped
      if clamped < a_lo {
        a_lo = clamped
      }
      if clamped > a_hi {
        a_hi = clamped
        best_k = k
      }
    }
    if (a_hi - a_lo).abs() <= 1.0e-12 {
      a_lo = a_lo - 1.0
      a_hi = a_hi + 1.0
    }
    sb.write_string(
      "  <polyline fill=\"none\" stroke=\"#059669\" stroke-width=\"2.2\" points=\"",
    )
    for k = 0; k < m; k = k + 1 {
      let px = map_coord(x_grid[k][0], g_lo, g_hi, p1_x0, p1_x1)
      let py = map_coord(acq_vals[k], a_lo, a_hi, p2_y1 - 8.0, p2_y0 + 14.0)
      sb.write_string(fmt_fixed(px, 2) + "," + fmt_fixed(py, 2) + " ")
    }
    sb.write_string("\"/>\n")
    // Mark next query x*
    let next_px = map_coord(x_grid[best_k][0], g_lo, g_hi, p1_x0, p1_x1)
    sb.write_string(
      "  <line x1=\"" +
      fmt_fixed(next_px, 2) +
      "\" y1=\"74\" x2=\"" +
      fmt_fixed(next_px, 2) +
      "\" y2=\"512\" stroke=\"#dc2626\" stroke-width=\"1.4\" stroke-dasharray=\"5,4\"/>\n",
    )
    sb.write_string(
      "  <text x=\"84\" y=\"374\" font-family=\"system-ui,sans-serif\" font-size=\"11\" font-weight=\"600\" fill=\"#065f46\">Acquisition Landscape | Next x*=" +
      fmt_fixed(x_grid[best_k][0], 4) +
      "</text>\n",
    )
    sb.write_string(
      "  <text x=\"72\" y=\"534\" font-family=\"ui-monospace,monospace\" font-size=\"10\" fill=\"#475569\">x=" +
      fmt_fixed(g_lo, 3) +
      "</text>\n",
    )
    sb.write_string(
      "  <text x=\"916\" y=\"534\" text-anchor=\"end\" font-family=\"ui-monospace,monospace\" font-size=\"10\" fill=\"#475569\">x=" +
      fmt_fixed(g_hi, 3) +
      "</text>\n",
    )
  } else {
    // Multi-D mode: Left = LOOCV Predicted vs Observed Parity; Right = BO Convergence or Residuals
    let loo = match gpr_loocv(model) {
      Err(e) => return Err(e)
      Ok(l) => l
    }
    let lx0 = 72.0
    let lx1 = 468.0
    let ly0 = 84.0
    let ly1 = 492.0
    sb.write_string(
      "  <rect x=\"72\" y=\"84\" width=\"396\" height=\"408\" fill=\"#ffffff\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>\n",
    )
    let mut v_lo = model.y_train[0]
    let mut v_hi = model.y_train[0]
    for i = 0; i < n; i = i + 1 {
      if model.y_train[i] < v_lo {
        v_lo = model.y_train[i]
      }
      if model.y_train[i] > v_hi {
        v_hi = model.y_train[i]
      }
      if loo.loo_mean[i] < v_lo {
        v_lo = loo.loo_mean[i]
      }
      if loo.loo_mean[i] > v_hi {
        v_hi = loo.loo_mean[i]
      }
    }
    let pad = if (v_hi - v_lo).abs() > 1.0e-9 {
      0.08 * (v_hi - v_lo)
    } else {
      1.0
    }
    v_lo = v_lo - pad
    v_hi = v_hi + pad
    // y = x identity diagonal
    sb.write_string(
      "  <line x1=\"72\" y1=\"492\" x2=\"468\" y2=\"84\" stroke=\"#94a3b8\" stroke-dasharray=\"5,4\" stroke-width=\"1.4\"/>\n",
    )
    for i = 0; i < n; i = i + 1 {
      let px = map_coord(model.y_train[i], v_lo, v_hi, lx0, lx1)
      let py = map_coord(loo.loo_mean[i], v_lo, v_hi, ly1, ly0)
      let py_hi = map_coord(
        loo.loo_mean[i] + 2.0 * loo.loo_std[i],
        v_lo,
        v_hi,
        ly1,
        ly0,
      )
      let py_lo = map_coord(
        loo.loo_mean[i] - 2.0 * loo.loo_std[i],
        v_lo,
        v_hi,
        ly1,
        ly0,
      )
      sb.write_string(
        "  <line x1=\"" +
        fmt_fixed(px, 2) +
        "\" y1=\"" +
        fmt_fixed(py_lo, 2) +
        "\" x2=\"" +
        fmt_fixed(px, 2) +
        "\" y2=\"" +
        fmt_fixed(py_hi, 2) +
        "\" stroke=\"#93c5fd\" stroke-width=\"1.5\"/>\n",
      )
      sb.write_string(
        "  <circle cx=\"" +
        fmt_fixed(px, 2) +
        "\" cy=\"" +
        fmt_fixed(py, 2) +
        "\" r=\"4\" fill=\"#1d4ed8\" stroke=\"#ffffff\" stroke-width=\"1\"/>\n",
      )
    }
    sb.write_string(
      "  <text x=\"84\" y=\"104\" font-family=\"system-ui,sans-serif\" font-size=\"12\" font-weight=\"600\" fill=\"#1e3a8a\">Exact LOOCV Parity (RMSE=" +
      fmt_fixed(loo.loo_rmse, 4) +
      ", R2=" +
      fmt_fixed(loo.loo_r2, 4) +
      ")</text>\n",
    )
    // Right panel: BO convergence if available, else LOOCV standardized residuals
    let rx0 = 516.0
    let rx1 = 916.0
    sb.write_string(
      "  <rect x=\"516\" y=\"84\" width=\"400\" height=\"408\" fill=\"#ffffff\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>\n",
    )
    match bo_result {
      Some(bo) => {
        let m_steps = bo.history.length()
        if m_steps == 0 {
          return Err(
            InvalidConfig("Cannot render BO convergence from empty history"),
          )
        }
        let mut b_lo = bo.history[0].best_y
        let mut b_hi = bo.history[0].best_y
        for i = 1; i < m_steps; i = i + 1 {
          if bo.history[i].best_y < b_lo {
            b_lo = bo.history[i].best_y
          }
          if bo.history[i].best_y > b_hi {
            b_hi = bo.history[i].best_y
          }
        }
        let b_pad = if (b_hi - b_lo).abs() > 1.0e-9 {
          0.1 * (b_hi - b_lo)
        } else {
          1.0
        }
        b_lo = b_lo - b_pad
        b_hi = b_hi + b_pad
        sb.write_string(
          "  <polyline fill=\"none\" stroke=\"#059669\" stroke-width=\"2.4\" points=\"",
        )
        for i = 0; i < m_steps; i = i + 1 {
          let px = map_coord(
            i.to_double(),
            0.0,
            (m_steps - 1).to_double(),
            rx0 + 16.0,
            rx1 - 16.0,
          )
          let py = map_coord(
            bo.history[i].best_y,
            b_lo,
            b_hi,
            ly1 - 16.0,
            ly0 + 32.0,
          )
          sb.write_string(fmt_fixed(px, 2) + "," + fmt_fixed(py, 2) + " ")
        }
        sb.write_string("\"/>\n")
        sb.write_string(
          "  <text x=\"528\" y=\"104\" font-family=\"system-ui,sans-serif\" font-size=\"12\" font-weight=\"600\" fill=\"#065f46\">BO Incumbent Convergence (best_y=" +
          fmt_fixed(bo.best_y, 4) +
          ")</text>\n",
        )
      }
      None => {
        // Standardized LOOCV residuals z_i = (y_i - mu_{-i}) / sigma_{-i}
        let mut z_max = 3.0
        let z_vals = Array::make(n, 0.0)
        for i = 0; i < n; i = i + 1 {
          let z = (model.y_train[i] - loo.loo_mean[i]) /
            (if loo.loo_std[i] > 1.0e-12 { loo.loo_std[i] } else { 1.0 })
          z_vals[i] = z
          if z.abs() > z_max {
            z_max = z.abs()
          }
        }
        let y_zero = map_coord(0.0, -z_max, z_max, ly1 - 16.0, ly0 + 32.0)
        sb.write_string(
          "  <line x1=\"516\" y1=\"" +
          fmt_fixed(y_zero, 1) +
          "\" x2=\"916\" y2=\"" +
          fmt_fixed(y_zero, 1) +
          "\" stroke=\"#94a3b8\" stroke-dasharray=\"4,4\"/>\n",
        )
        for i = 0; i < n; i = i + 1 {
          let px = map_coord(
            i.to_double(),
            0.0,
            (if n > 1 { n - 1 } else { 1 }).to_double(),
            rx0 + 20.0,
            rx1 - 20.0,
          )
          let py = map_coord(z_vals[i], -z_max, z_max, ly1 - 16.0, ly0 + 32.0)
          sb.write_string(
            "  <line x1=\"" +
            fmt_fixed(px, 2) +
            "\" y1=\"" +
            fmt_fixed(y_zero, 2) +
            "\" x2=\"" +
            fmt_fixed(px, 2) +
            "\" y2=\"" +
            fmt_fixed(py, 2) +
            "\" stroke=\"#0f766e\" stroke-width=\"2\"/>\n",
          )
          sb.write_string(
            "  <circle cx=\"" +
            fmt_fixed(px, 2) +
            "\" cy=\"" +
            fmt_fixed(py, 2) +
            "\" r=\"3.5\" fill=\"#0f766e\"/>\n",
          )
        }
        sb.write_string(
          "  <text x=\"528\" y=\"104\" font-family=\"system-ui,sans-serif\" font-size=\"12\" font-weight=\"600\" fill=\"#115e59\">LOOCV Standardized Residuals (NLPD=" +
          fmt_fixed(loo.loo_nlpd, 4) +
          ")</text>\n",
        )
      }
    }
  }
  sb.write_string("</svg>\n")
  Ok(sb.to_string())
}
