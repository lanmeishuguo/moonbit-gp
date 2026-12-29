///|
fn envelope_ok(output : String, exit_code~ : Int32 = 0) -> String {
  let m : Map[String, Json] = Map([])
  m["ok"] = Json::boolean(exit_code == 0)
  m["exit_code"] = Json::number(exit_code.to_double())
  m["output"] = Json::string(output)
  Json::object(m).stringify()
}

///|
fn envelope_err(msg : String, exit_code~ : Int32 = 2) -> String {
  let m : Map[String, Json] = Map([])
  m["ok"] = Json::boolean(false)
  m["exit_code"] = Json::number(exit_code.to_double())
  m["error"] = Json::string(msg)
  Json::object(m).stringify()
}

///|
fn apply_overrides(
  ds : @gp.GpDataset,
  kernel_override : String,
  alpha_override : Double,
  normalize_y_override : Int32,
) -> Result[@gp.GpDataset, @gp.GpError] {
  let k = if kernel_override.length() > 0 {
    match @gp.parse_kernel(kernel_override) {
      Err(e) => return Err(e)
      Ok(pk) => pk
    }
  } else {
    ds.kernel
  }
  let a = if alpha_override >= 0.0 { alpha_override } else { ds.alpha }
  let ny = if normalize_y_override == 1 {
    true
  } else if normalize_y_override == 0 {
    false
  } else {
    ds.normalize_y
  }
  if @gp.kernel_validate(k, ds.x[0].length()) is Err(e) {
    return Err(e)
  }
  Ok({ ..ds, kernel: k, alpha: a, normalize_y: ny, })
}

///|
/// Fit GP on raw dataset bytes (UTF-8 / UTF-8 BOM / UTF-16 LE BOM / UTF-16 BE BOM).
#export_name("gp_fit_bytes")
pub fn gp_fit_bytes(
  raw : Bytes,
  kernel_override : String,
  alpha_override : Double,
  normalize_y_override : Int32,
  optimize : Bool,
  n_restarts : Int32,
  seed : Int32,
) -> String {
  let ds0 = match @gp.parse_gp_bytes(raw) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(d) => d
  }
  let ds = match
    apply_overrides(ds0, kernel_override, alpha_override, normalize_y_override) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(d) => d
  }
  match
    @gp.fit_dataset(
      ds,
      optimize_hyperparams=optimize,
      n_restarts~,
      seed=seed.to_uint64(),
    ) {
    Err(e) => envelope_err(e.message(), exit_code=2)
    Ok(model) =>
      envelope_ok(
        @gp.fit_to_json(
          model,
          encoding=ds.encoding,
          source_format=ds.source_format,
        ),
      )
  }
}

///|
/// Fit GP and predict on dataset `x_test` (or training points if `x_test` empty).
#export_name("gp_predict_bytes")
pub fn gp_predict_bytes(
  raw : Bytes,
  kernel_override : String,
  alpha_override : Double,
  normalize_y_override : Int32,
  optimize : Bool,
  return_cov : Bool,
  n_restarts : Int32,
  seed : Int32,
) -> String {
  let ds0 = match @gp.parse_gp_bytes(raw) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(d) => d
  }
  let ds = match
    apply_overrides(ds0, kernel_override, alpha_override, normalize_y_override) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(d) => d
  }
  let model = match
    @gp.fit_dataset(
      ds,
      optimize_hyperparams=optimize,
      n_restarts~,
      seed=seed.to_uint64(),
    ) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(m) => m
  }
  let xq = if ds.x_test.length() > 0 { ds.x_test } else { ds.x }
  match @gp.gpr_predict(model, xq, return_cov~) {
    Err(e) => envelope_err(e.message(), exit_code=2)
    Ok(pred) => envelope_ok(@gp.predict_to_json(model, xq, pred))
  }
}

///|
/// Fit GP and evaluate held-out accuracy & 95% CI calibration on dataset `x_test`/`y_test`.
#export_name("gp_eval_bytes")
pub fn gp_eval_bytes(
  raw : Bytes,
  kernel_override : String,
  alpha_override : Double,
  normalize_y_override : Int32,
  optimize : Bool,
  n_restarts : Int32,
  seed : Int32,
) -> String {
  let ds0 = match @gp.parse_gp_bytes(raw) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(d) => d
  }
  let ds = match
    apply_overrides(ds0, kernel_override, alpha_override, normalize_y_override) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(d) => d
  }
  if ds.x_test.length() == 0 || ds.y_test.length() == 0 {
    return envelope_err(
      "Dataset must provide both x_test (# TEST:) and y_test (# TEST_Y:) for `eval`",
      exit_code=2,
    )
  }
  let model = match
    @gp.fit_dataset(
      ds,
      optimize_hyperparams=optimize,
      n_restarts~,
      seed=seed.to_uint64(),
    ) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(m) => m
  }
  match @gp.gpr_evaluate(model, ds.x_test, ds.y_test) {
    Err(e) => envelope_err(e.message(), exit_code=2)
    Ok(metrics) =>
      envelope_ok(@gp.eval_to_json(model, ds.x_test, ds.y_test, metrics))
  }
}

///|
/// Evaluate exact LML and analytical log-hyperparameter gradients on raw dataset bytes.
#export_name("gp_lml_bytes")
pub fn gp_lml_bytes(
  raw : Bytes,
  kernel_override : String,
  alpha_override : Double,
  normalize_y_override : Int32,
) -> String {
  let ds0 = match @gp.parse_gp_bytes(raw) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(d) => d
  }
  let ds = match
    apply_overrides(ds0, kernel_override, alpha_override, normalize_y_override) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(d) => d
  }
  match
    @gp.gpr_log_marginal_likelihood(
      ds.kernel,
      ds.x,
      ds.y,
      alpha_noise=ds.alpha,
      alpha_per_sample=ds.alpha_per_sample,
      normalize_y=ds.normalize_y,
    ) {
    Err(e) => envelope_err(e.message(), exit_code=2)
    Ok((lml, grad)) => envelope_ok(@gp.lml_to_json(ds.kernel, lml, grad))
  }
}

///|
/// Fit GP and compute exact closed-form LOOCV (Rasmussen & Williams Eq. 5.12).
#export_name("gp_loocv_bytes")
pub fn gp_loocv_bytes(
  raw : Bytes,
  kernel_override : String,
  alpha_override : Double,
  normalize_y_override : Int32,
  optimize : Bool,
  n_restarts : Int32,
  seed : Int32,
) -> String {
  let ds0 = match @gp.parse_gp_bytes(raw) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(d) => d
  }
  let ds = match
    apply_overrides(ds0, kernel_override, alpha_override, normalize_y_override) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(d) => d
  }
  let model = match
    @gp.fit_dataset(
      ds,
      optimize_hyperparams=optimize,
      n_restarts~,
      seed=seed.to_uint64(),
    ) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(m) => m
  }
  match @gp.gpr_loocv(model) {
    Err(e) => envelope_err(e.message(), exit_code=2)
    Ok(loo) => envelope_ok(@gp.loocv_to_json(model, loo))
  }
}

///|
/// Suggest next query or parallel q-EI Kriging Believer batch from raw dataset bytes.
#export_name("gp_suggest_bytes")
pub fn gp_suggest_bytes(
  raw : Bytes,
  acq_override : String,
  batch_size : Int32,
  optimize : Bool,
  seed : Int32,
) -> String {
  let ds0 = match @gp.parse_gp_bytes(raw) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(d) => d
  }
  let acq = if acq_override.length() > 0 {
    match @gp.parse_acquisition(acq_override) {
      Err(e) => return envelope_err(e.message(), exit_code=2)
      Ok(a) => a
    }
  } else {
    ds0.acquisition
  }
  let ds : @gp.GpDataset = { ..ds0, acquisition: acq, }
  match
    @gp.suggest_from_dataset(
      ds,
      batch_size~,
      optimize_hyperparams=optimize,
      seed=seed.to_uint64(),
    ) {
    Err(e) => envelope_err(e.message(), exit_code=2)
    Ok((model, suggs)) =>
      envelope_ok(
        @gp.suggest_to_json(model, suggs, ds.acquisition, ds.direction),
      )
  }
}

///|
/// Run built-in Bayesian Optimization benchmark and return JSON + BO audit certificate.
#export_name("gp_bo_bench")
pub fn gp_bo_bench(
  benchmark_name : String,
  acq_spec : String,
  n_init : Int32,
  n_iter : Int32,
  seed : Int32,
) -> String {
  let acq = if acq_spec.length() > 0 {
    match @gp.parse_acquisition(acq_spec) {
      Err(e) => return envelope_err(e.message(), exit_code=2)
      Ok(a) => a
    }
  } else {
    @gp.LogEI(0.01)
  }
  let bounds : Array[(Double, Double)] = match benchmark_name {
    "forrester" => [(0.0, 1.0)]
    "branin" => [(-5.0, 10.0), (0.0, 15.0)]
    "himmelblau" => [(-5.0, 5.0), (-5.0, 5.0)]
    "hartmann3d" => [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)]
    _ =>
      return envelope_err(
        "Unknown benchmark '" +
        benchmark_name +
        "'; expected forrester, branin, himmelblau, or hartmann3d",
        exit_code=2,
      )
  }
  match
    @gp.run_bo_benchmark(
      benchmark_name,
      n_init~,
      n_iter~,
      acquisition=acq,
      seed=seed.to_uint64(),
    ) {
    Err(e) => envelope_err(e.message(), exit_code=2)
    Ok(res) => {
      let cert = @gp.audit_bo(res, bounds, @gp.Minimize)
      let out = @gp.bo_result_to_json(res, cert, benchmark_name)
      envelope_ok(out, exit_code=if cert.certified { 0 } else { 3 })
    }
  }
}

///|
/// Fit and independently audit a dataset; returns exit_code 0 if certified, 3 if audit failed.
#export_name("gp_audit_bytes")
pub fn gp_audit_bytes(
  raw : Bytes,
  kernel_override : String,
  alpha_override : Double,
  normalize_y_override : Int32,
  optimize : Bool,
  tamper_lml : Bool,
  seed : Int32,
) -> String {
  let ds0 = match @gp.parse_gp_bytes(raw) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(d) => d
  }
  let ds = match
    apply_overrides(ds0, kernel_override, alpha_override, normalize_y_override) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(d) => d
  }
  let model0 = match
    @gp.fit_dataset(ds, optimize_hyperparams=optimize, seed=seed.to_uint64()) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(m) => m
  }
  let model : @gp.GprModel = if tamper_lml {
    {
      ..model0,
      log_marginal_likelihood: model0.log_marginal_likelihood + 1.0e-3,
    }
  } else {
    model0
  }
  let cert = @gp.audit_gp(model, x_probe=ds.x_test)
  let out = @gp.audit_gp_to_json(cert, model)
  envelope_ok(out, exit_code=if cert.certified { 0 } else { 3 })
}

///|
/// Diff two raw datasets (e.g. unit-scaled or UTF-16 twins); exit_code 0 if <= tol, 3 otherwise.
#export_name("gp_diff_bytes")
pub fn gp_diff_bytes(
  raw_a : Bytes,
  raw_b : Bytes,
  optimize : Bool,
  tol : Double,
  seed : Int32,
) -> String {
  let d1 = match @gp.parse_gp_bytes(raw_a) {
    Err(e) => return envelope_err("Input A: " + e.message(), exit_code=2)
    Ok(d) => d
  }
  let d2 = match @gp.parse_gp_bytes(raw_b) {
    Err(e) => return envelope_err("Input B: " + e.message(), exit_code=2)
    Ok(d) => d
  }
  let m1 = match
    @gp.fit_dataset(d1, optimize_hyperparams=optimize, seed=seed.to_uint64()) {
    Err(e) => return envelope_err("Fit A: " + e.message(), exit_code=2)
    Ok(m) => m
  }
  let m2 = match
    @gp.fit_dataset(d2, optimize_hyperparams=optimize, seed=seed.to_uint64()) {
    Err(e) => return envelope_err("Fit B: " + e.message(), exit_code=2)
    Ok(m) => m
  }
  match @gp.diff_models_to_json(m1, m2, tol) {
    Err(e) => envelope_err(e.message(), exit_code=2)
    Ok((passed, out)) => envelope_ok(out, exit_code=if passed { 0 } else { 3 })
  }
}

///|
/// Render offline SVG diagnostic chart from raw dataset bytes.
#export_name("gp_render_svg_bytes")
pub fn gp_render_svg_bytes(
  raw : Bytes,
  optimize : Bool,
  seed : Int32,
) -> String {
  let ds = match @gp.parse_gp_bytes(raw) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(d) => d
  }
  let model = match
    @gp.fit_dataset(ds, optimize_hyperparams=optimize, seed=seed.to_uint64()) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(m) => m
  }
  match
    @gp.render_gp_svg(
      model,
      acquisition=ds.acquisition,
      direction=ds.direction,
      title=ds.title,
    ) {
    Err(e) => envelope_err(e.message(), exit_code=2)
    Ok(svg) => envelope_ok(svg)
  }
}

///|
/// Render offline HTML5 diagnostic dashboard from raw dataset bytes.
#export_name("gp_render_html_bytes")
pub fn gp_render_html_bytes(
  raw : Bytes,
  optimize : Bool,
  seed : Int32,
) -> String {
  let ds = match @gp.parse_gp_bytes(raw) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(d) => d
  }
  let model = match
    @gp.fit_dataset(ds, optimize_hyperparams=optimize, seed=seed.to_uint64()) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(m) => m
  }
  let cert = @gp.audit_gp(model, x_probe=ds.x_test)
  let loo = match @gp.gpr_loocv(model) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(l) => l
  }
  let svg = match
    @gp.render_gp_svg(
      model,
      acquisition=ds.acquisition,
      direction=ds.direction,
      title=ds.title,
    ) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(s) => s
  }
  envelope_ok(@gp.render_gp_html(model, loo, cert, svg, title=ds.title))
}

///|
/// Direct kernel Gram + analytical gradient evaluator for oracle verification.
#export_name("gp_kernel_eval_json")
pub fn gp_kernel_eval_json(raw : Bytes) -> String {
  let ds = match @gp.parse_gp_bytes(raw) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(d) => d
  }
  let (kmat, grads) = match @gp.kernel_matrix_and_grad(ds.kernel, ds.x) {
    Err(e) => return envelope_err(e.message(), exit_code=2)
    Ok(res) => res
  }
  let root : Map[String, Json] = Map([])
  root["kernel"] = Json::string(@gp.kernel_to_string(ds.kernel))
  let ka : Array[Json] = []
  for i = 0; i < kmat.length(); i = i + 1 {
    ka.push(Json::number(kmat[i]))
  }
  root["K"] = Json::array(ka)
  let ga : Array[Json] = []
  for p = 0; p < grads.length(); p = p + 1 {
    let gp_arr : Array[Json] = []
    for i = 0; i < grads[p].length(); i = i + 1 {
      gp_arr.push(Json::number(grads[p][i]))
    }
    ga.push(Json::array(gp_arr))
  }
  root["dK"] = Json::array(ga)
  envelope_ok(Json::object(root).stringify())
}
