///|
fn main {
  let x = [[0.0], [0.12], [0.24], [0.36], [0.5], [0.64], [0.76], [0.88], [1.0]]
  let y : Array[Double] = []
  for i = 0; i < x.length(); i = i + 1 {
    y.push(@gp.forrester_1d(x[i]))
  }
  let kernel = @gp.constant_kernel(1.0) * @gp.matern52(0.3) +
    @gp.white_kernel(1.0e-5)
  let cfg : @gp.GprConfig = {
    ..@gp.default_gpr_config(kernel),
    alpha: 1.0e-10,
    n_restarts: 3,
    max_iter: 80,
    seed: 42UL,
  }
  match @gp.gpr_fit(x, y, cfg) {
    Err(e) => println("{\"error\":\"" + e.message() + "\"}")
    Ok(model) => {
      let cert = @gp.audit_gp(model)
      let loo_str = match @gp.gpr_loocv(model) {
        Ok(l) => @gp.loocv_to_json(model, l)
        Err(e) => "{\"error\":\"" + e.message() + "\"}"
      }
      let bo_cfg = @gp.default_bo_config(
        [(0.0, 1.0)],
        direction=@gp.Minimize,
        acquisition=@gp.LogEI(0.01),
        kernel=model.kernel,
      )
      let sugg_str = match @gp.bo_suggest_next(model, bo_cfg) {
        Ok(s) => @gp.suggest_to_json(model, [s], @gp.LogEI(0.01), @gp.Minimize)
        Err(e) => "{\"error\":\"" + e.message() + "\"}"
      }
      println(@gp.audit_gp_to_json(cert, model))
      println(loo_str)
      println(sugg_str)
    }
  }
}
