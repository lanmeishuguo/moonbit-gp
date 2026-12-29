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
fn main {
  // End-to-end Scenario 1 (Wasm-GC / JS / Native):
  // UTF-16 LE BOM + physical unit scaling (mm/mv -> SI) -> parse_gp_bytes -> gpr_fit ->
  // gpr_predict -> gpr_loocv -> bo_suggest_batch (parallel q-EI) -> audit_gp -> render_gp_svg.
  let csv =
    #|# TITLE: Forrester 1D Surrogate & Batch q-EI Experimental Design
    #|# X_UNIT: mm
    #|# Y_UNIT: mv
    #|# KERNEL: Constant(1.0) * Matern52(0.3) + White(1.0e-5)
    #|# ALPHA: 1.0e-10
    #|# BOUNDS: [0.0, 1000.0]
    #|# DIRECTION: minimize
    #|# ACQUISITION: log_ei(0.01)
    #|# TEST: 200.0
    #|# TEST: 600.0
    #|# TEST: 757.249
    #|x,y
    #|0.0,3027.209981231713
    #|120.0,1012.790752905743
    #|240.0,275.349000516102
    #|360.0,-49.000505169132
    #|500.0,-909.297426825682
    #|640.0,-3846.817025317271
    #|760.0,-6019.656241366756
    #|880.0,-192.950236567891
    #|1000.0,15829.731945972125
  let ds = match @gp.parse_gp_bytes(encode_utf16le_bom(csv)) {
    Err(e) => {
      println("{\"error\":\"" + e.message() + "\"}")
      return
    }
    Ok(d) => d
  }
  match
    @gp.fit_dataset(
      ds,
      optimize_hyperparams=true,
      n_restarts=3,
      max_iter=80,
      seed=42UL,
    ) {
    Err(e) => println("{\"error\":\"" + e.message() + "\"}")
    Ok(model) => {
      let cert = @gp.audit_gp(model, x_probe=ds.x_test)
      let pred_str = match @gp.gpr_predict(model, ds.x_test, return_cov=false) {
        Ok(p) => @gp.predict_to_json(model, ds.x_test, p)
        Err(e) => "{\"error\":\"" + e.message() + "\"}"
      }
      let loo_str = match @gp.gpr_loocv(model) {
        Ok(l) => @gp.loocv_to_json(model, l)
        Err(e) => "{\"error\":\"" + e.message() + "\"}"
      }
      let bounds = match ds.bounds {
        Some(b) => b
        None => [(0.0, 1.0)]
      }
      let bo_cfg = @gp.default_bo_config(
        bounds,
        direction=ds.direction,
        acquisition=ds.acquisition,
        kernel=model.kernel,
      )
      let batch_str = match @gp.bo_suggest_batch(model, bo_cfg, 3) {
        Ok(bs) => @gp.suggest_to_json(model, bs, ds.acquisition, ds.direction)
        Err(e) => "{\"error\":\"" + e.message() + "\"}"
      }
      let svg_bytes = match
        @gp.render_gp_svg(
          model,
          acquisition=ds.acquisition,
          direction=ds.direction,
          title=ds.title,
        ) {
        Ok(s) => s.length()
        Err(_) => 0
      }
      println(@gp.audit_gp_to_json(cert, model))
      println(pred_str)
      println(loo_str)
      println(batch_str)
      println(
        "{\"encoding\":\"" +
        ds.encoding +
        "\",\"svg_chars\":" +
        svg_bytes.to_string() +
        "}",
      )
    }
  }
}
