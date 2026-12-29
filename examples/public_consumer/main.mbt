///|
fn main {
  let csv =
    #|# TITLE: Public Consumer Verification
    #|# X_UNIT: mm
    #|# Y_UNIT: mv
    #|# KERNEL: Constant(1.0) * Matern52(0.3) + White(1.0e-5)
    #|# BOUNDS: [0.0, 1000.0]
    #|# DIRECTION: minimize
    #|# ACQUISITION: log_ei(0.01)
    #|x,y
    #|0.0,3027.21
    #|250.0,227.32
    #|500.0,-909.30
    #|750.0,-5961.37
    #|1000.0,15829.73
  let ds = match @gp.parse_gp_text(csv) {
    Ok(d) => d
    Err(e) => {
      println("CONSUMER_FAIL: " + e.message())
      return
    }
  }
  let model = match @gp.fit_dataset(ds, optimize_hyperparams=true, n_restarts=2) {
    Ok(m) => m
    Err(e) => {
      println("CONSUMER_FAIL: " + e.message())
      return
    }
  }
  let cert = @gp.audit_gp(model)
  let loo = match @gp.gpr_loocv(model) {
    Ok(l) => l
    Err(e) => {
      println("CONSUMER_FAIL: " + e.message())
      return
    }
  }
  let bo_cfg = @gp.default_bo_config(
    [(0.0, 1.0)],
    direction=@gp.Minimize,
    acquisition=@gp.LogEI(0.01),
    kernel=model.kernel,
  )
  let sugg = match @gp.bo_suggest_next(model, bo_cfg) {
    Ok(s) => s
    Err(e) => {
      println("CONSUMER_FAIL: " + e.message())
      return
    }
  }
  if cert.certified && loo.loo_rmse.is_finite() && sugg.x[0] >= 0.0 && sugg.x[0] <= 1.0 {
    println(
      "PUBLIC_CONSUMER_OK certified=true lml=" +
      model.log_marginal_likelihood.to_string() +
      " loo_rmse=" +
      loo.loo_rmse.to_string() +
      " next_x=" +
      sugg.x[0].to_string(),
    )
  } else {
    println("CONSUMER_FAIL: audit or prediction check failed")
  }
}
