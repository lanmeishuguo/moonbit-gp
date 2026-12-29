///|
/// Offline HTML5 diagnostic dashboard and deterministic versioned JSON report formatters.
fn j_num(v : Double) -> Json {
  Json::number(v)
}

///|
fn j_int(v : Int32) -> Json {
  Json::number(v.to_double())
}

///|
fn j_str(v : String) -> Json {
  Json::string(v)
}

///|
fn j_bool(v : Bool) -> Json {
  Json::boolean(v)
}

///|
fn j_num_array(arr : Array[Double]) -> Json {
  let items : Array[Json] = []
  for i = 0; i < arr.length(); i = i + 1 {
    items.push(j_num(arr[i]))
  }
  Json::array(items)
}

///|
fn j_str_array(arr : Array[String]) -> Json {
  let items : Array[Json] = []
  for i = 0; i < arr.length(); i = i + 1 {
    items.push(j_str(arr[i]))
  }
  Json::array(items)
}

///|
fn j_mat(mat : Array[Array[Double]]) -> Json {
  let rows : Array[Json] = []
  for i = 0; i < mat.length(); i = i + 1 {
    rows.push(j_num_array(mat[i]))
  }
  Json::array(rows)
}

///|
fn audit_checks_to_json_array(checks : Array[AuditCheck]) -> Json {
  let out : Array[Json] = []
  for i = 0; i < checks.length(); i = i + 1 {
    let c = checks[i]
    let m : Map[String, Json] = Map([])
    m["name"] = j_str(c.name)
    m["passed"] = j_bool(c.passed)
    m["metric"] = j_num(c.metric)
    m["tolerance"] = j_num(c.tolerance)
    m["detail"] = j_str(c.detail)
    out.push(Json::object(m))
  }
  Json::array(out)
}

///|
fn model_summary_map(model : GprModel) -> Map[String, Json] {
  let m : Map[String, Json] = Map([])
  m["kernel"] = j_str(kernel_to_string(model.kernel))
  m["param_names"] = j_str_array(kernel_param_names(model.kernel))
  match kernel_get_log_theta(model.kernel) {
    Ok(lth) => {
      m["log_theta"] = j_num_array(lth)
      let th = Array::make(lth.length(), 0.0)
      for i = 0; i < lth.length(); i = i + 1 {
        th[i] = @math.exp(lth[i])
      }
      m["theta"] = j_num_array(th)
    }
    Err(_) => m["log_theta"] = Json::array([])
  }
  m["n_train"] = j_int(model.x_train.length())
  m["n_features"] = j_int(
    if model.x_train.length() > 0 {
      model.x_train[0].length()
    } else {
      0
    },
  )
  m["y_mean"] = j_num(model.y_mean)
  m["y_std"] = j_num(model.y_std)
  m["normalize_y"] = j_bool(model.normalize_y)
  m["alpha"] = j_num(model.alpha_noise)
  m["heteroscedastic"] = j_bool(model.alpha_per_sample is Some(_))
  match model.alpha_per_sample {
    Some(arr) => m["alpha_per_sample"] = j_num_array(arr)
    None => ()
  }
  m["jitter_used"] = j_num(model.jitter_used)
  m["jitter_retries"] = j_int(model.jitter_retries)
  m["log_marginal_likelihood"] = j_num(model.log_marginal_likelihood)
  m["lml_grad"] = j_num_array(model.lml_grad)
  m["n_restarts_run"] = j_int(model.n_restarts_run)
  m["n_evals"] = j_int(model.n_evals)
  m
}

///|
/// Serialize a fitted `GprModel` (plus optional dataset metadata) to versioned JSON.
pub fn fit_to_json(
  model : GprModel,
  encoding~ : String = "utf-8",
  source_format~ : String = "api",
) -> String {
  let root : Map[String, Json] = Map([])
  root["schema_version"] = j_str(SCHEMA_VERSION)
  root["tool"] = j_str("moonbit-gp")
  root["command"] = j_str("fit")
  root["encoding"] = j_str(encoding)
  root["source_format"] = j_str(source_format)
  root["model"] = Json::object(model_summary_map(model))
  Json::object(root).stringify(indent=2)
}

///|
/// Serialize a `GprPrediction` to versioned JSON.
pub fn predict_to_json(
  model : GprModel,
  x_test : Array[Array[Double]],
  pred : GprPrediction,
) -> String {
  let root : Map[String, Json] = Map([])
  root["schema_version"] = j_str(SCHEMA_VERSION)
  root["tool"] = j_str("moonbit-gp")
  root["command"] = j_str("predict")
  root["kernel"] = j_str(kernel_to_string(model.kernel))
  root["log_marginal_likelihood"] = j_num(model.log_marginal_likelihood)
  root["x_test"] = j_mat(x_test)
  root["mean"] = j_num_array(pred.mean)
  root["std"] = j_num_array(pred.std)
  root["variance"] = j_num_array(pred.variance)
  root["lower95"] = j_num_array(pred.lower95)
  root["upper95"] = j_num_array(pred.upper95)
  match pred.covariance {
    Some(cov) => root["covariance"] = j_num_array(cov)
    None => ()
  }
  Json::object(root).stringify(indent=2)
}

///|
/// Serialize held-out evaluation metrics (`GprEvalMetrics`) to versioned JSON.
pub fn eval_to_json(
  model : GprModel,
  x_test : Array[Array[Double]],
  y_test : Array[Double],
  metrics : GprEvalMetrics,
) -> String {
  let root : Map[String, Json] = Map([])
  root["schema_version"] = j_str(SCHEMA_VERSION)
  root["tool"] = j_str("moonbit-gp")
  root["command"] = j_str("eval")
  root["kernel"] = j_str(kernel_to_string(model.kernel))
  root["n_train"] = j_int(model.x_train.length())
  root["n_test"] = j_int(x_test.length())
  root["x_test"] = j_mat(x_test)
  root["y_test"] = j_num_array(y_test)
  root["rmse"] = j_num(metrics.rmse)
  root["mae"] = j_num(metrics.mae)
  root["r2"] = j_num(metrics.r2)
  root["nlpd"] = j_num(metrics.nlpd)
  root["coverage95"] = j_num(metrics.coverage95)
  root["max_abs_error"] = j_num(metrics.max_abs_error)
  Json::object(root).stringify(indent=2)
}

///|
/// Serialize exact LML and analytical log-hyperparameter gradients to versioned JSON.
pub fn lml_to_json(
  kernel : Kernel,
  lml : Double,
  grad : Array[Double],
) -> String {
  let root : Map[String, Json] = Map([])
  root["schema_version"] = j_str(SCHEMA_VERSION)
  root["tool"] = j_str("moonbit-gp")
  root["command"] = j_str("lml")
  root["kernel"] = j_str(kernel_to_string(kernel))
  root["param_names"] = j_str_array(kernel_param_names(kernel))
  root["log_marginal_likelihood"] = j_num(lml)
  root["lml_grad"] = j_num_array(grad)
  Json::object(root).stringify(indent=2)
}

///|
/// Serialize exact closed-form `LoocvResult` to versioned JSON.
pub fn loocv_to_json(model : GprModel, loo : LoocvResult) -> String {
  let root : Map[String, Json] = Map([])
  root["schema_version"] = j_str(SCHEMA_VERSION)
  root["tool"] = j_str("moonbit-gp")
  root["command"] = j_str("loocv")
  root["kernel"] = j_str(kernel_to_string(model.kernel))
  root["log_marginal_likelihood"] = j_num(model.log_marginal_likelihood)
  root["loo_rmse"] = j_num(loo.loo_rmse)
  root["loo_mae"] = j_num(loo.loo_mae)
  root["loo_r2"] = j_num(loo.loo_r2)
  root["loo_nlpd"] = j_num(loo.loo_nlpd)
  root["loo_mean"] = j_num_array(loo.loo_mean)
  root["loo_var"] = j_num_array(loo.loo_var)
  root["loo_std"] = j_num_array(loo.loo_std)
  Json::object(root).stringify(indent=2)
}

///|
/// Format an `AcquisitionKind` as a canonical string.
pub fn acquisition_to_string(kind : AcquisitionKind) -> String {
  match kind {
    EI(xi) => "ei(" + xi.to_string() + ")"
    LogEI(xi) => "log_ei(" + xi.to_string() + ")"
    UCB(k) => "ucb(" + k.to_string() + ")"
    PI(xi) => "pi(" + xi.to_string() + ")"
    Thompson => "thompson"
  }
}

///|
/// Format an `OptDirection` as a canonical string.
pub fn direction_to_string(dir : OptDirection) -> String {
  match dir {
    Minimize => "minimize"
    Maximize => "maximize"
  }
}

///|
/// Serialize one or more Bayesian Optimization suggestions to versioned JSON.
pub fn suggest_to_json(
  model : GprModel,
  suggestions : Array[BoSuggestion],
  acq : AcquisitionKind,
  dir : OptDirection,
) -> String {
  let root : Map[String, Json] = Map([])
  root["schema_version"] = j_str(SCHEMA_VERSION)
  root["tool"] = j_str("moonbit-gp")
  root["command"] = j_str("suggest")
  root["kernel"] = j_str(kernel_to_string(model.kernel))
  root["acquisition"] = j_str(acquisition_to_string(acq))
  root["direction"] = j_str(direction_to_string(dir))
  root["batch_size"] = j_int(suggestions.length())
  let arr : Array[Json] = []
  for i = 0; i < suggestions.length(); i = i + 1 {
    let s = suggestions[i]
    let m : Map[String, Json] = Map([])
    m["rank"] = j_int(i + 1)
    m["x"] = j_num_array(s.x)
    m["acq_value"] = j_num(s.acq_value)
    m["pred_mean"] = j_num(s.pred_mean)
    m["pred_std"] = j_num(s.pred_std)
    arr.push(Json::object(m))
  }
  root["suggestions"] = Json::array(arr)
  Json::object(root).stringify(indent=2)
}

///|
/// Serialize a `BoResult` + `BoAuditCertificate` to versioned JSON.
pub fn bo_result_to_json(
  res : BoResult,
  cert : BoAuditCertificate,
  benchmark_name : String,
) -> String {
  let root : Map[String, Json] = Map([])
  root["schema_version"] = j_str(SCHEMA_VERSION)
  root["tool"] = j_str("moonbit-gp")
  root["command"] = j_str("bo-bench")
  root["benchmark"] = j_str(benchmark_name)
  root["best_x"] = j_num_array(res.best_x)
  root["best_y"] = j_num(res.best_y)
  root["initial_best_y"] = j_num(res.initial_best_y)
  root["regret_reduction"] = j_num(res.regret_reduction)
  root["n_total_evals"] = j_int(res.history.length())
  root["certified"] = j_bool(cert.certified)
  let hist : Array[Json] = []
  for i = 0; i < res.history.length(); i = i + 1 {
    let h = res.history[i]
    let m : Map[String, Json] = Map([])
    m["iteration"] = j_int(h.iteration)
    m["x"] = j_num_array(h.x)
    m["y"] = j_num(h.y)
    m["best_y"] = j_num(h.best_y)
    m["acq_value"] = j_num(h.acq_value)
    m["pred_mean"] = j_num(h.pred_mean)
    m["pred_std"] = j_num(h.pred_std)
    hist.push(Json::object(m))
  }
  root["history"] = Json::array(hist)
  root["audit_checks"] = audit_checks_to_json_array(cert.checks)
  Json::object(root).stringify(indent=2)
}

///|
/// Serialize a `GpAuditCertificate` to versioned JSON.
pub fn audit_gp_to_json(cert : GpAuditCertificate, model : GprModel) -> String {
  let root : Map[String, Json] = Map([])
  root["schema_version"] = j_str(SCHEMA_VERSION)
  root["tool"] = j_str("moonbit-gp")
  root["command"] = j_str("audit")
  root["certified"] = j_bool(cert.certified)
  root["chol_recon_error"] = j_num(cert.chol_recon_error)
  root["train_solve_residual"] = j_num(cert.train_solve_residual)
  root["lml_recomputed_diff"] = j_num(cert.lml_recomputed_diff)
  root["grad_fd_max_error"] = j_num(cert.grad_fd_max_error)
  root["loocv_identity_error"] = j_num(cert.loocv_identity_error)
  root["cov_min_eigenvalue"] = j_num(cert.cov_min_eigenvalue)
  root["interpolation_max_error"] = j_num(cert.interpolation_max_error)
  root["model"] = Json::object(model_summary_map(model))
  root["checks"] = audit_checks_to_json_array(cert.checks)
  Json::object(root).stringify(indent=2)
}

///|
/// Compare two fitted `GprModel` instances (e.g. unit-scaled or UTF-16 twins) against tolerance `tol`.
/// Returns `(passed, json_report)`.
pub fn diff_models_to_json(
  m1 : GprModel,
  m2 : GprModel,
  tol : Double,
) -> Result[(Bool, String), GpError] {
  if m1.x_train.length() != m2.x_train.length() {
    return Err(
      DimensionMismatch(
        "Cannot diff models with different training sample counts",
      ),
    )
  }
  let lml_diff = (m1.log_marginal_likelihood - m2.log_marginal_likelihood).abs()
  let mut max_theta_diff = 0.0
  match (kernel_get_log_theta(m1.kernel), kernel_get_log_theta(m2.kernel)) {
    (Ok(t1), Ok(t2)) =>
      if t1.length() == t2.length() {
        for i = 0; i < t1.length(); i = i + 1 {
          let d = (@math.exp(t1[i]) - @math.exp(t2[i])).abs()
          if d > max_theta_diff {
            max_theta_diff = d
          }
        }
      } else {
        max_theta_diff = 1.0e30
      }
    _ => max_theta_diff = 1.0e30
  }
  let probes = make_default_probe_points(m1.x_train)
  let p1 = match gpr_predict(m1, probes, return_cov=false) {
    Err(e) => return Err(e)
    Ok(p) => p
  }
  let p2 = match gpr_predict(m2, probes, return_cov=false) {
    Err(e) => return Err(e)
    Ok(p) => p
  }
  let mut max_mean_diff = 0.0
  let mut max_std_diff = 0.0
  for i = 0; i < probes.length(); i = i + 1 {
    let dm = (p1.mean[i] - p2.mean[i]).abs()
    let ds = (p1.std[i] - p2.std[i]).abs()
    if dm > max_mean_diff {
      max_mean_diff = dm
    }
    if ds > max_std_diff {
      max_std_diff = ds
    }
  }
  let max_overall = if lml_diff >= max_mean_diff && lml_diff >= max_std_diff {
    lml_diff
  } else if max_mean_diff >= max_std_diff {
    max_mean_diff
  } else {
    max_std_diff
  }
  let passed = max_overall.is_finite() &&
    max_theta_diff.is_finite() &&
    max_overall <= tol &&
    max_theta_diff <= tol * 100.0
  let root : Map[String, Json] = Map([])
  root["schema_version"] = j_str(SCHEMA_VERSION)
  root["tool"] = j_str("moonbit-gp")
  root["command"] = j_str("diff")
  root["passed"] = j_bool(passed)
  root["tolerance"] = j_num(tol)
  root["lml_diff"] = j_num(lml_diff)
  root["max_theta_diff"] = j_num(max_theta_diff)
  root["max_pred_mean_diff"] = j_num(max_mean_diff)
  root["max_pred_std_diff"] = j_num(max_std_diff)
  Ok((passed, Json::object(root).stringify(indent=2)))
}

///|
/// Render a self-contained offline HTML5 diagnostic dashboard embedding the inline SVG,
/// fitted kernel hyperparameters, exact LOOCV metrics, and `audit_gp` verification table.
pub fn render_gp_html(
  model : GprModel,
  loocv : LoocvResult,
  cert : GpAuditCertificate,
  svg_markup : String,
  title~ : String = "moonbit-gp Diagnostic Report",
) -> String {
  let sb = StringBuilder::StringBuilder(capacity=8192)
  sb.write_string("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n")
  sb.write_string("  <meta charset=\"utf-8\">\n")
  sb.write_string("  <title>" + escape_xml(title) + "</title>\n")
  sb.write_string(
    "  <style>body{font-family:system-ui,-apple-system,sans-serif;max-width:1020px;margin:24px auto;padding:0 16px;color:#0f172a;background:#f8fafc}h1{font-size:22px;margin-bottom:4px}.meta{color:#475569;font-family:ui-monospace,monospace;font-size:12px;margin-bottom:18px}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:16px 0}.card{background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:12px}.card .k{font-size:11px;color:#64748b;text-transform:uppercase}.card .v{font-size:18px;font-weight:700;margin-top:4px}.pass{color:#059669}.fail{color:#dc2626}table{width:100%;border-collapse:collapse;background:#fff;border:1px solid #e2e8f0;margin-top:12px;font-size:13px}th,td{padding:8px 10px;border-bottom:1px solid #e2e8f0;text-align:left}th{background:#f1f5f9;font-weight:600}.svg-box{background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:10px;overflow-x:auto}</style>\n",
  )
  sb.write_string("</head>\n<body>\n")
  sb.write_string("  <h1>" + escape_xml(title) + "</h1>\n")
  sb.write_string(
    "  <div class=\"meta\">moonbit-gp v" +
    GP_VERSION +
    " | schema " +
    SCHEMA_VERSION +
    " | Kernel: " +
    escape_xml(kernel_to_string(model.kernel)) +
    "</div>\n",
  )
  let badge_cls = if cert.certified { "pass" } else { "fail" }
  let badge_txt = if cert.certified { "CERTIFIED" } else { "FAILED" }
  sb.write_string("  <div class=\"grid\">\n")
  sb.write_string(
    "    <div class=\"card\"><div class=\"k\">Audit Status</div><div class=\"v " +
    badge_cls +
    "\">" +
    badge_txt +
    "</div></div>\n",
  )
  sb.write_string(
    "    <div class=\"card\"><div class=\"k\">Log Marginal Likelihood</div><div class=\"v\">" +
    fmt_fixed(model.log_marginal_likelihood, 5) +
    "</div></div>\n",
  )
  sb.write_string(
    "    <div class=\"card\"><div class=\"k\">Exact LOOCV RMSE</div><div class=\"v\">" +
    fmt_fixed(loocv.loo_rmse, 5) +
    "</div></div>\n",
  )
  sb.write_string(
    "    <div class=\"card\"><div class=\"k\">Exact LOOCV R&sup2; / NLPD</div><div class=\"v\">" +
    fmt_fixed(loocv.loo_r2, 4) +
    " / " +
    fmt_fixed(loocv.loo_nlpd, 3) +
    "</div></div>\n",
  )
  sb.write_string("  </div>\n")
  sb.write_string("  <div class=\"svg-box\">\n")
  sb.write_string(svg_markup)
  sb.write_string("  </div>\n")
  sb.write_string("  <h2>Independent Audit Certificate</h2>\n")
  sb.write_string(
    "  <table><thead><tr><th>Check</th><th>Status</th><th>Metric</th><th>Tolerance</th><th>Detail</th></tr></thead><tbody>\n",
  )
  for i = 0; i < cert.checks.length(); i = i + 1 {
    let c = cert.checks[i]
    let st_cls = if c.passed { "pass" } else { "fail" }
    let st_txt = if c.passed { "PASS" } else { "FAIL" }
    sb.write_string(
      "    <tr><td><code>" +
      escape_xml(c.name) +
      "</code></td><td class=\"" +
      st_cls +
      "\">" +
      st_txt +
      "</td><td>" +
      escape_xml(c.metric.to_string()) +
      "</td><td>" +
      escape_xml(c.tolerance.to_string()) +
      "</td><td>" +
      escape_xml(c.detail) +
      "</td></tr>\n",
    )
  }
  sb.write_string("  </tbody></table>\n")
  sb.write_string("</body>\n</html>\n")
  sb.to_string()
}
