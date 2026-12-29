///|
fn encode_utf16le_bom(s : String) -> Bytes {
  let chars = s.to_array()
  let out : Array[Byte] = [b'\xFF', b'\xFE']
  for i = 0; i < chars.length(); i = i + 1 {
    let cp = chars[i].to_int()
    out.push((cp & 0xFF).to_byte())
    out.push(((cp >> 8) & 0xFF).to_byte())
  }
  Bytes::from_array(out)
}

///|
fn encode_utf8(s : String) -> Bytes {
  let chars = s.to_array()
  let out : Array[Byte] = []
  for i = 0; i < chars.length(); i = i + 1 {
    out.push((chars[i].to_int() & 0xFF).to_byte())
  }
  Bytes::from_array(out)
}

///|
fn main {
  // 1. Deterministic fixed-kernel Forrester 1D reference for exact 3-backend & SciPy oracle parity
  let csv_si =
    #|# TITLE: Forrester SI
    #|# X_UNIT: m
    #|# Y_UNIT: v
    #|# KERNEL: Constant(1.5) * Matern52(0.28) + White(1.0e-4)
    #|# ALPHA: 1.0e-10
    #|# TEST: 0.35
    #|# TEST: 0.757
    #|x,y
    #|0.0,3.027209981231713
    #|0.15,0.6186259829089262
    #|0.3,-0.02581296163010608
    #|0.5,-0.9092974268256817
    #|0.7,-5.367978644156859
    #|0.85,-2.523691562285469
    #|1.0,15.829731945972125
  let csv_mm =
    #|# TITLE: Forrester mm/mv
    #|# X_UNIT: mm
    #|# Y_UNIT: mv
    #|# KERNEL: Constant(1.5) * Matern52(0.28) + White(1.0e-4)
    #|# ALPHA: 1.0e-10
    #|# TEST: 350.0
    #|# TEST: 757.0
    #|x,y
    #|0.0,3027.209981231713
    #|150.0,618.6259829089262
    #|300.0,-25.81296163010608
    #|500.0,-909.2974268256817
    #|700.0,-5367.978644156859
    #|850.0,-2523.691562285469
    #|1000.0,15829.731945972125
  let d_si = match @gp.parse_gp_bytes(encode_utf8(csv_si)) {
    Ok(d) => d
    Err(e) => {
      println("{\"all_passed\":false,\"error\":\"" + e.message() + "\"}")
      return
    }
  }
  let d_mm = match @gp.parse_gp_bytes(encode_utf8(csv_mm)) {
    Ok(d) => d
    Err(e) => {
      println("{\"all_passed\":false,\"error\":\"" + e.message() + "\"}")
      return
    }
  }
  let d_u16 = match @gp.parse_gp_bytes(encode_utf16le_bom(csv_si)) {
    Ok(d) => d
    Err(e) => {
      println("{\"all_passed\":false,\"error\":\"" + e.message() + "\"}")
      return
    }
  }
  let m_fixed = match @gp.fit_dataset(d_si, optimize_hyperparams=false) {
    Ok(m) => m
    Err(e) => {
      println("{\"all_passed\":false,\"error\":\"" + e.message() + "\"}")
      return
    }
  }
  let m_mm = match @gp.fit_dataset(d_mm, optimize_hyperparams=false) {
    Ok(m) => m
    Err(e) => {
      println("{\"all_passed\":false,\"error\":\"" + e.message() + "\"}")
      return
    }
  }
  let m_u16 = match @gp.fit_dataset(d_u16, optimize_hyperparams=false) {
    Ok(m) => m
    Err(e) => {
      println("{\"all_passed\":false,\"error\":\"" + e.message() + "\"}")
      return
    }
  }
  let pred = match @gp.gpr_predict(m_fixed, d_si.x_test, return_cov=true) {
    Ok(p) => p
    Err(e) => {
      println("{\"all_passed\":false,\"error\":\"" + e.message() + "\"}")
      return
    }
  }
  let loo = match @gp.gpr_loocv(m_fixed) {
    Ok(l) => l
    Err(e) => {
      println("{\"all_passed\":false,\"error\":\"" + e.message() + "\"}")
      return
    }
  }
  let cert_fixed = @gp.audit_gp(m_fixed, x_probe=d_si.x_test)
  let unit_drift = (m_fixed.log_marginal_likelihood -
  m_mm.log_marginal_likelihood).abs()
  let utf16_drift = (m_fixed.log_marginal_likelihood -
  m_u16.log_marginal_likelihood).abs()
  // 2. Optimized composite model + BO benchmark
  let m_opt = match
    @gp.fit_dataset(d_si, optimize_hyperparams=true, n_restarts=3, seed=42UL) {
    Ok(m) => m
    Err(e) => {
      println("{\"all_passed\":false,\"error\":\"" + e.message() + "\"}")
      return
    }
  }
  let cert_opt = @gp.audit_gp(m_opt, x_probe=d_si.x_test)
  let bo_res = match
    @gp.run_bo_benchmark(
      "forrester",
      n_init=5,
      n_iter=10,
      acquisition=@gp.LogEI(0.01),
      seed=42UL,
    ) {
    Ok(r) => r
    Err(e) => {
      println("{\"all_passed\":false,\"error\":\"" + e.message() + "\"}")
      return
    }
  }
  let cert_bo = @gp.audit_bo(bo_res, [(0.0, 1.0)], @gp.Minimize)
  // 3. P0-5 tamper-detection controls (must all return certified=false)
  let mut tamper_caught = 0
  let bad_l = m_fixed.chol_l.copy()
  bad_l[0] = bad_l[0] + 1.0e-3
  if !@gp.audit_gp({ ..m_fixed, chol_l: bad_l, }).certified {
    tamper_caught = tamper_caught + 1
  }
  let bad_a = m_fixed.alpha_vec.copy()
  bad_a[0] = bad_a[0] + 1.0e-3
  if !@gp.audit_gp({ ..m_fixed, alpha_vec: bad_a, }).certified {
    tamper_caught = tamper_caught + 1
  }
  if !@gp.audit_gp({
      ..m_fixed,
      log_marginal_likelihood: m_fixed.log_marginal_likelihood + 1.0e-3,
    }).certified {
    tamper_caught = tamper_caught + 1
  }
  let bad_g = m_fixed.lml_grad.copy()
  bad_g[0] = bad_g[0] + 1.0e-2
  if !@gp.audit_gp({ ..m_fixed, lml_grad: bad_g, }).certified {
    tamper_caught = tamper_caught + 1
  }
  if !@gp.audit_bo(
      { ..bo_res, best_y: bo_res.best_y - 1.0, },
      [(0.0, 1.0)],
      @gp.Minimize,
    ).certified {
    tamper_caught = tamper_caught + 1
  }
  // 4. Acquisition evaluations for oracle cross-check
  let acq_ei = @gp.evaluate_acquisition(
    @gp.EI(0.01),
    @gp.Minimize,
    pred.mean[1],
    pred.std[1],
    -5.367978644156859,
  )
  let acq_log_ei = @gp.evaluate_acquisition(
    @gp.LogEI(0.01),
    @gp.Minimize,
    pred.mean[1],
    pred.std[1],
    -5.367978644156859,
  )
  let acq_log_ei_tail = @gp.evaluate_acquisition(
    @gp.LogEI(0.0),
    @gp.Minimize,
    30.0,
    1.0,
    0.0,
  )
  let acq_ucb = @gp.evaluate_acquisition(
    @gp.UCB(2.0),
    @gp.Minimize,
    pred.mean[1],
    pred.std[1],
    -5.367978644156859,
  )
  let acq_pi = @gp.evaluate_acquisition(
    @gp.PI(0.01),
    @gp.Minimize,
    pred.mean[1],
    pred.std[1],
    -5.367978644156859,
  )
  let all_passed = cert_fixed.certified &&
    cert_opt.certified &&
    cert_bo.certified &&
    unit_drift <= 1.0e-12 &&
    utf16_drift <= 1.0e-15 &&
    tamper_caught == 5
  let root : Map[String, Json] = Map([])
  root["schema_version"] = Json::string(@gp.SCHEMA_VERSION)
  root["all_passed"] = Json::boolean(all_passed)
  root["fixed_lml"] = Json::number(m_fixed.log_marginal_likelihood)
  let grad_arr : Array[Json] = []
  for i = 0; i < m_fixed.lml_grad.length(); i = i + 1 {
    grad_arr.push(Json::number(m_fixed.lml_grad[i]))
  }
  root["fixed_lml_grad"] = Json::array(grad_arr)
  let pm : Array[Json] = []
  let ps : Array[Json] = []
  for i = 0; i < pred.mean.length(); i = i + 1 {
    pm.push(Json::number(pred.mean[i]))
    ps.push(Json::number(pred.std[i]))
  }
  root["pred_mean"] = Json::array(pm)
  root["pred_std"] = Json::array(ps)
  match pred.covariance {
    Some(cov) => {
      let ca : Array[Json] = []
      for i = 0; i < cov.length(); i = i + 1 {
        ca.push(Json::number(cov[i]))
      }
      root["pred_cov"] = Json::array(ca)
    }
    None => root["pred_cov"] = Json::array([])
  }
  let lm_arr : Array[Json] = []
  let lv_arr : Array[Json] = []
  for i = 0; i < loo.loo_mean.length(); i = i + 1 {
    lm_arr.push(Json::number(loo.loo_mean[i]))
    lv_arr.push(Json::number(loo.loo_var[i]))
  }
  root["loo_mean"] = Json::array(lm_arr)
  root["loo_var"] = Json::array(lv_arr)
  root["loo_rmse"] = Json::number(loo.loo_rmse)
  root["loo_nlpd"] = Json::number(loo.loo_nlpd)
  root["opt_lml"] = Json::number(m_opt.log_marginal_likelihood)
  root["bo_forrester_best_y"] = Json::number(bo_res.best_y)
  root["unit_invariance_drift"] = Json::number(unit_drift)
  root["utf16_invariance_drift"] = Json::number(utf16_drift)
  root["tamper_controls_caught"] = Json::number(tamper_caught.to_double())
  root["acq_ei"] = Json::number(acq_ei)
  root["acq_log_ei"] = Json::number(acq_log_ei)
  root["acq_log_ei_tail_z_minus30"] = Json::number(acq_log_ei_tail)
  root["acq_ucb"] = Json::number(acq_ucb)
  root["acq_pi"] = Json::number(acq_pi)
  println(Json::object(root).stringify(indent=2))
}
