///|
/// Package semantic version for `lanmeishuguo/gp`.
pub const GP_VERSION : String = "0.2.1"

///|
/// JSON output schema version emitted by all structured report serializers and CLI commands.
pub const SCHEMA_VERSION : String = "1.0.0"

///|
/// Convenience helper: fit a `GprModel` directly from a parsed `GpDataset`.
pub fn fit_dataset(
  ds : GpDataset,
  optimize_hyperparams~ : Bool = true,
  n_restarts~ : Int32 = 3,
  max_iter~ : Int32 = 100,
  seed~ : UInt64 = 42UL,
) -> Result[GprModel, GpError] {
  let cfg : GprConfig = {
    kernel: ds.kernel,
    alpha: ds.alpha,
    alpha_per_sample: ds.alpha_per_sample,
    normalize_y: ds.normalize_y,
    optimize_hyperparams,
    n_restarts,
    max_iter,
    seed,
    bounds: None,
  }
  gpr_fit(ds.x, ds.y, cfg)
}

///|
/// Infer box bounds from a dataset (explicit `# BOUNDS:` if present, else observed min..max).
pub fn infer_dataset_bounds(
  ds : GpDataset,
) -> Result[Array[(Double, Double)], GpError] {
  match ds.bounds {
    Some(b) => Ok(b)
    None => {
      let (n, d) = match validate_matrix_x(ds.x, "X") {
        Err(e) => return Err(e)
        Ok(nd) => nd
      }
      let out : Array[(Double, Double)] = []
      for j = 0; j < d; j = j + 1 {
        let mut lo = ds.x[0][j]
        let mut hi = ds.x[0][j]
        for i = 1; i < n; i = i + 1 {
          if ds.x[i][j] < lo {
            lo = ds.x[i][j]
          }
          if ds.x[i][j] > hi {
            hi = ds.x[i][j]
          }
        }
        if (hi - lo).abs() <= 1.0e-12 {
          out.push((lo - 0.5, hi + 0.5))
        } else {
          out.push((lo, hi))
        }
      }
      Ok(out)
    }
  }
}

///|
/// Convenience helper: fit a dataset and recommend a single or batch next query point.
pub fn suggest_from_dataset(
  ds : GpDataset,
  batch_size~ : Int32 = 1,
  optimize_hyperparams~ : Bool = true,
  seed~ : UInt64 = 42UL,
) -> Result[(GprModel, Array[BoSuggestion]), GpError] {
  let model = match fit_dataset(ds, optimize_hyperparams~, seed~) {
    Err(e) => return Err(e)
    Ok(m) => m
  }
  let bounds = match infer_dataset_bounds(ds) {
    Err(e) => return Err(e)
    Ok(b) => b
  }
  let cfg : BoConfig = {
    ..default_bo_config(
      bounds,
      direction=ds.direction,
      acquisition=ds.acquisition,
      kernel=model.kernel,
    ),
    alpha: ds.alpha,
    normalize_y: ds.normalize_y,
    seed,
  }
  if batch_size == 1 {
    match bo_suggest_next(model, cfg) {
      Err(e) => Err(e)
      Ok(s) => Ok((model, [s]))
    }
  } else {
    match bo_suggest_batch(model, cfg, batch_size) {
      Err(e) => Err(e)
      Ok(bs) => Ok((model, bs))
    }
  }
}
