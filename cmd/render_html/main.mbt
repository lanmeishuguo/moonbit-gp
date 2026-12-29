///|
fn main {
  let x = [[0.0], [0.15], [0.3], [0.5], [0.7], [0.85], [1.0]]
  let y : Array[Double] = []
  for i = 0; i < x.length(); i = i + 1 {
    y.push(@gp.forrester_1d(x[i]))
  }
  let cfg = @gp.default_gpr_config(
    @gp.constant_kernel(1.0) * @gp.matern52(0.3) + @gp.white_kernel(1.0e-5),
  )
  match @gp.gpr_fit(x, y, cfg) {
    Err(e) => println("ERROR: " + e.message())
    Ok(model) => {
      let cert = @gp.audit_gp(model)
      let loo = match @gp.gpr_loocv(model) {
        Ok(l) => l
        Err(e) => {
          println("ERROR: " + e.message())
          return
        }
      }
      let svg = match
        @gp.render_gp_svg(
          model,
          acquisition=@gp.LogEI(0.01),
          direction=@gp.Minimize,
          title="Forrester 1D Surrogate & LogEI Landscape",
        ) {
        Ok(s) => s
        Err(e) => {
          println("ERROR: " + e.message())
          return
        }
      }
      println(
        @gp.render_gp_html(
          model,
          loo,
          cert,
          svg,
          title="moonbit-gp Forrester 1D Diagnostic Dashboard",
        ),
      )
    }
  }
}
