///|
/// Acquisition function family for Bayesian Optimization.
#derive(Eq, Debug)
pub(all) enum AcquisitionKind {
  EI(Double)
  LogEI(Double)
  UCB(Double)
  PI(Double)
  Thompson
}

///|
/// Optimization direction for Bayesian Optimization.
#derive(Eq, Debug)
pub(all) enum OptDirection {
  Minimize
  Maximize
}

///|
/// Configuration for Bayesian Optimization query suggestion and closed-loop optimization.
pub(all) struct BoConfig {
  bounds : Array[(Double, Double)]
  direction : OptDirection
  acquisition : AcquisitionKind
  kernel : Kernel
  alpha : Double
  normalize_y : Bool
  n_restarts : Int32
  max_iter : Int32
  n_candidates : Int32
  n_local_refine : Int32
  seed : UInt64
}

///|
/// Single candidate recommendation returned by `bo_suggest_next` or `bo_suggest_batch`.
pub(all) struct BoSuggestion {
  x : Array[Double]
  acq_value : Double
  pred_mean : Double
  pred_std : Double
}

///|
/// Per-iteration trace entry recorded during `bo_optimize`.
pub(all) struct BoHistoryStep {
  iteration : Int32
  x : Array[Double]
  y : Double
  best_y : Double
  acq_value : Double
  pred_mean : Double
  pred_std : Double
}

///|
/// Complete result returned by closed-loop Bayesian Optimization (`bo_optimize`).
pub(all) struct BoResult {
  best_x : Array[Double]
  best_y : Double
  history : Array[BoHistoryStep]
  final_model : GprModel
  initial_best_y : Double
  regret_reduction : Double
}

///|
/// Create a default `BoConfig` for a given box domain, direction, acquisition, and kernel.
pub fn default_bo_config(
  bounds : Array[(Double, Double)],
  direction~ : OptDirection = Minimize,
  acquisition~ : AcquisitionKind = LogEI(0.01),
  kernel~ : Kernel = ProductKernel(ConstantKernel(1.0), Matern52([1.0])),
) -> BoConfig {
  {
    bounds,
    direction,
    acquisition,
    kernel,
    alpha: 1.0e-6,
    normalize_y: true,
    n_restarts: 2,
    max_iter: 60,
    n_candidates: 256,
    n_local_refine: 6,
    seed: 42UL,
  }
}

///|
/// Evaluate scalar acquisition score at a single predictive Gaussian N(mean, std^2).
/// Larger returned values always indicate more desirable query points regardless of direction.
pub fn evaluate_acquisition(
  kind : AcquisitionKind,
  direction : OptDirection,
  mean : Double,
  std : Double,
  best_y : Double,
) -> Double {
  let s = if std > 0.0 { std } else { 0.0 }
  match kind {
    EI(xi) => {
      let imp = match direction {
        Maximize => mean - best_y - xi
        Minimize => best_y - mean - xi
      }
      if s <= 1.0e-15 {
        if imp > 0.0 {
          imp
        } else {
          0.0
        }
      } else {
        let z = imp / s
        let v = s * (z * norm_cdf(z) + norm_pdf(z))
        if v > 0.0 {
          v
        } else {
          0.0
        }
      }
    }
    LogEI(xi) => {
      let imp = match direction {
        Maximize => mean - best_y - xi
        Minimize => best_y - mean - xi
      }
      if s <= 1.0e-15 {
        if imp > 1.0e-300 {
          @math.ln(imp)
        } else {
          -1.0e300
        }
      } else {
        let z = imp / s
        @math.ln(s) + log_h_ei(z)
      }
    }
    UCB(kappa) =>
      match direction {
        Maximize => mean + kappa * s
        Minimize => -mean + kappa * s
      }
    PI(xi) => {
      let imp = match direction {
        Maximize => mean - best_y - xi
        Minimize => best_y - mean - xi
      }
      if s <= 1.0e-15 {
        if imp > 0.0 {
          1.0
        } else {
          0.0
        }
      } else {
        norm_cdf(imp / s)
      }
    }
    Thompson =>
      match direction {
        Maximize => mean
        Minimize => -mean
      }
  }
}

///|
fn is_better_y(a : Double, b : Double, direction : OptDirection) -> Bool {
  match direction {
    Minimize => a < b
    Maximize => a > b
  }
}

///|
fn find_incumbent(
  x_train : Array[Array[Double]],
  y_train : Array[Double],
  direction : OptDirection,
) -> (Array[Double], Double) {
  let mut best_idx = 0
  let mut best_y = y_train[0]
  for i = 1; i < y_train.length(); i = i + 1 {
    if is_better_y(y_train[i], best_y, direction) {
      best_y = y_train[i]
      best_idx = i
    }
  }
  (copy_vector(x_train[best_idx]), best_y)
}

///|
fn validate_bo_bounds(
  bounds : Array[(Double, Double)],
  expected_dim : Int32,
) -> Result[Unit, GpError] {
  if bounds.length() == 0 {
    return Err(InvalidConfig("BO bounds must be non-empty"))
  }
  if expected_dim > 0 && bounds.length() != expected_dim {
    return Err(
      DimensionMismatch(
        "BO bounds dim (" +
        bounds.length().to_string() +
        ") does not match feature dim (" +
        expected_dim.to_string() +
        ")",
      ),
    )
  }
  for i = 0; i < bounds.length(); i = i + 1 {
    let (lo, hi) = bounds[i]
    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
      return Err(
        InvalidConfig(
          "BO bound[" +
          i.to_string() +
          "] must satisfy finite lo < hi, got [" +
          lo.to_string() +
          ", " +
          hi.to_string() +
          "]",
        ),
      )
    }
  }
  Ok(())
}

///|
fn map_unit_to_bounds(
  u : Array[Double],
  bounds : Array[(Double, Double)],
) -> Array[Double] {
  let d = bounds.length()
  let x = Array::make(d, 0.0)
  for i = 0; i < d; i = i + 1 {
    let (lo, hi) = bounds[i]
    x[i] = lo + u[i] * (hi - lo)
  }
  x
}

///|
fn generate_candidates(
  bounds : Array[(Double, Double)],
  incumbent_x : Array[Double],
  n_candidates : Int32,
  seed : UInt64,
) -> Array[Array[Double]] {
  let d = bounds.length()
  let rng = SplitMix64::new(seed)
  let cands : Array[Array[Double]] = []
  let n_global = if n_candidates > 32 {
    n_candidates * 3 / 4
  } else {
    n_candidates
  }
  for i = 1; i <= n_global; i = i + 1 {
    let u = halton_point(i + 7, d, rng)
    // Add slight Cranley-Patterson style random shift modulo 1 for seed diversity
    for dim = 0; dim < d; dim = dim + 1 {
      let mut s = u[dim] + rng.next_unit() * 0.01
      if s >= 1.0 {
        s = s - 1.0
      }
      u[dim] = s
    }
    cands.push(map_unit_to_bounds(u, bounds))
  }
  // Local perturbations around current incumbent to sharpen exploitation
  let n_local = n_candidates - n_global
  for k = 0; k < n_local; k = k + 1 {
    let scale = if k % 2 == 0 { 0.08 } else { 0.25 }
    let pt = Array::make(d, 0.0)
    for dim = 0; dim < d; dim = dim + 1 {
      let (lo, hi) = bounds[dim]
      let span = hi - lo
      let mut v = incumbent_x[dim] + rng.next_normal() * scale * span
      if v < lo {
        v = lo
      }
      if v > hi {
        v = hi
      }
      pt[dim] = v
    }
    cands.push(pt)
  }
  cands
}

///|
fn polish_candidate_pattern_search(
  model : GprModel,
  config : BoConfig,
  best_y : Double,
  start_x : Array[Double],
  start_score : Double,
  start_mean : Double,
  start_std : Double,
) -> Result[BoSuggestion, GpError] {
  let d = config.bounds.length()
  let mut cur_x = copy_vector(start_x)
  let mut cur_score = start_score
  let mut cur_mean = start_mean
  let mut cur_std = start_std
  let steps = Array::make(d, 0.0)
  for dim = 0; dim < d; dim = dim + 1 {
    let (lo, hi) = config.bounds[dim]
    steps[dim] = 0.06 * (hi - lo)
  }
  for _round = 0; _round < 14; _round = _round + 1 {
    let mut improved = false
    for dim = 0; dim < d; dim = dim + 1 {
      let (lo, hi) = config.bounds[dim]
      let h = steps[dim]
      let x_plus = copy_vector(cur_x)
      let mut vp = cur_x[dim] + h
      if vp > hi {
        vp = hi
      }
      x_plus[dim] = vp
      let x_minus = copy_vector(cur_x)
      let mut vm = cur_x[dim] - h
      if vm < lo {
        vm = lo
      }
      x_minus[dim] = vm
      let pred = match gpr_predict(model, [x_plus, x_minus], return_cov=false) {
        Err(e) => return Err(e)
        Ok(p) => p
      }
      let s_plus = evaluate_acquisition(
        config.acquisition,
        config.direction,
        pred.mean[0],
        pred.std[0],
        best_y,
      )
      let s_minus = evaluate_acquisition(
        config.acquisition,
        config.direction,
        pred.mean[1],
        pred.std[1],
        best_y,
      )
      if s_plus > cur_score && s_plus >= s_minus {
        cur_x = x_plus
        cur_score = s_plus
        cur_mean = pred.mean[0]
        cur_std = pred.std[0]
        improved = true
      } else if s_minus > cur_score {
        cur_x = x_minus
        cur_score = s_minus
        cur_mean = pred.mean[1]
        cur_std = pred.std[1]
        improved = true
      }
    }
    if !improved {
      for dim = 0; dim < d; dim = dim + 1 {
        steps[dim] = steps[dim] * 0.5
      }
    }
  }
  Ok({ x: cur_x, acq_value: cur_score, pred_mean: cur_mean, pred_std: cur_std, })
}

///|
/// Recommend the next query point inside `config.bounds` maximizing the configured
/// Bayesian Optimization acquisition function (EI, LogEI, UCB, PI, or Thompson).
pub fn bo_suggest_next(
  model : GprModel,
  config : BoConfig,
) -> Result[BoSuggestion, GpError] {
  if model.x_train.length() == 0 {
    return Err(NotFitted("Cannot suggest next BO query from empty GprModel"))
  }
  let d = model.x_train[0].length()
  if validate_bo_bounds(config.bounds, d) is Err(e) {
    return Err(e)
  }
  if config.n_candidates <= 0 {
    return Err(InvalidConfig("BoConfig.n_candidates must be positive"))
  }
  let (inc_x, best_y) = find_incumbent(
    model.x_train,
    model.y_train,
    config.direction,
  )
  match config.acquisition {
    Thompson => {
      let n_ts = if config.n_candidates > 96 { 96 } else { config.n_candidates }
      let cands = generate_candidates(
        config.bounds,
        inc_x,
        n_ts,
        config.seed + 7919UL,
      )
      let samples = match
        gpr_sample_posterior(model, cands, 1, seed=config.seed + 104729UL) {
        Err(e) => return Err(e)
        Ok(s) => s
      }
      let pred = match gpr_predict(model, cands, return_cov=false) {
        Err(e) => return Err(e)
        Ok(p) => p
      }
      let draw = samples[0]
      let mut best_i = 0
      let mut best_score = match config.direction {
        Maximize => draw[0]
        Minimize => -draw[0]
      }
      for i = 1; i < cands.length(); i = i + 1 {
        let sc = match config.direction {
          Maximize => draw[i]
          Minimize => -draw[i]
        }
        if sc > best_score {
          best_score = sc
          best_i = i
        }
      }
      Ok({
        x: cands[best_i],
        acq_value: best_score,
        pred_mean: pred.mean[best_i],
        pred_std: pred.std[best_i],
      })
    }
    EI(_) | LogEI(_) | UCB(_) | PI(_) => {
      let cands = generate_candidates(
        config.bounds,
        inc_x,
        config.n_candidates,
        config.seed + 7919UL,
      )
      let pred = match gpr_predict(model, cands, return_cov=false) {
        Err(e) => return Err(e)
        Ok(p) => p
      }
      let n_c = cands.length()
      let scores = Array::make(n_c, 0.0)
      for i = 0; i < n_c; i = i + 1 {
        scores[i] = evaluate_acquisition(
          config.acquisition,
          config.direction,
          pred.mean[i],
          pred.std[i],
          best_y,
        )
      }
      // Pick top-K candidates deterministically without mutating order unfairly
      let k_top = if config.n_local_refine > 0 && config.n_local_refine < n_c {
        config.n_local_refine
      } else if n_c < 4 {
        n_c
      } else {
        4
      }
      let used = Array::make(n_c, false)
      let top_indices : Array[Int32] = []
      for _t = 0; _t < k_top; _t = _t + 1 {
        let mut bi = -1
        let mut bs = 0.0
        for i = 0; i < n_c; i = i + 1 {
          if !used[i] && scores[i].is_finite() && (bi < 0 || scores[i] > bs) {
            bs = scores[i]
            bi = i
          }
        }
        if bi >= 0 {
          used[bi] = true
          top_indices.push(bi)
        }
      }
      if top_indices.length() == 0 {
        return Err(
          OptimizationError("No finite acquisition candidate found in bounds"),
        )
      }
      let first_idx = top_indices[0]
      let mut best_sugg : BoSuggestion = {
        x: cands[first_idx],
        acq_value: scores[first_idx],
        pred_mean: pred.mean[first_idx],
        pred_std: pred.std[first_idx],
      }
      for t = 0; t < top_indices.length(); t = t + 1 {
        let idx = top_indices[t]
        let refined = match
          polish_candidate_pattern_search(
            model,
            config,
            best_y,
            cands[idx],
            scores[idx],
            pred.mean[idx],
            pred.std[idx],
          ) {
          Err(e) => return Err(e)
          Ok(r) => r
        }
        if refined.acq_value > best_sugg.acq_value {
          best_sugg = refined
        }
      }
      Ok(best_sugg)
    }
  }
}

///|
/// Recommend a parallel batch of `batch_size` query points using the Kriging Believer
/// heuristic for batch q-EI / parallel Bayesian Optimization (Ginsbourger et al. 2010).
pub fn bo_suggest_batch(
  model : GprModel,
  config : BoConfig,
  batch_size : Int32,
) -> Result[Array[BoSuggestion], GpError] {
  if batch_size <= 0 {
    return Err(InvalidConfig("batch_size must be positive"))
  }
  let cur_x = copy_matrix_x(model.x_train)
  let cur_y = copy_vector(model.y_train)
  let mut cur_model = model
  let batch : Array[BoSuggestion] = []
  for b = 0; b < batch_size; b = b + 1 {
    let iter_cfg : BoConfig = {
      bounds: config.bounds,
      direction: config.direction,
      acquisition: config.acquisition,
      kernel: cur_model.kernel,
      alpha: config.alpha,
      normalize_y: config.normalize_y,
      n_restarts: 0,
      max_iter: 0,
      n_candidates: config.n_candidates,
      n_local_refine: config.n_local_refine,
      seed: config.seed + (b + 1).to_uint64() * 9973UL,
    }
    let sugg = match bo_suggest_next(cur_model, iter_cfg) {
      Err(e) => return Err(e)
      Ok(s) => s
    }
    batch.push(sugg)
    if b + 1 < batch_size {
      cur_x.push(copy_vector(sugg.x))
      // Kriging Believer hallucination: set virtual observation to predictive mean
      cur_y.push(sugg.pred_mean)
      let next_alpha_per_sample : Array[Double]? = match
        cur_model.alpha_per_sample {
        None => None
        Some(old_a) => {
          let arr = copy_vector(old_a)
          arr.push(0.0)
          Some(arr)
        }
      }
      let halluc_cfg : GprConfig = {
        kernel: cur_model.kernel,
        alpha: cur_model.alpha_noise,
        alpha_per_sample: next_alpha_per_sample,
        normalize_y: cur_model.normalize_y,
        optimize_hyperparams: false,
        n_restarts: 0,
        max_iter: 0,
        seed: config.seed,
        bounds: None,
      }
      cur_model = match gpr_fit(cur_x, cur_y, halluc_cfg) {
        Err(e) => return Err(e)
        Ok(m) => m
      }
    }
  }
  Ok(batch)
}

///|
/// Closed-loop Bayesian Optimization over a box-constrained black-box objective function.
pub fn bo_optimize(
  objective : (Array[Double]) -> Double,
  config : BoConfig,
  n_init : Int32,
  n_iter : Int32,
) -> Result[BoResult, GpError] {
  if n_init < 2 {
    return Err(InvalidConfig("bo_optimize requires n_init >= 2"))
  }
  if n_iter < 0 {
    return Err(InvalidConfig("bo_optimize requires n_iter >= 0"))
  }
  let d = config.bounds.length()
  if validate_bo_bounds(config.bounds, d) is Err(e) {
    return Err(e)
  }
  let rng = SplitMix64::new(config.seed)
  let x_obs : Array[Array[Double]] = []
  let y_obs : Array[Double] = []
  let history : Array[BoHistoryStep] = []
  let mut best_x : Array[Double] = []
  let mut best_y = 0.0
  // Initial quasi-random Halton design
  for i = 0; i < n_init; i = i + 1 {
    let u = halton_point(i + 1, d, rng)
    let x = map_unit_to_bounds(u, config.bounds)
    let y = objective(x)
    if !y.is_finite() {
      return Err(
        NonFiniteInput(
          "Objective returned non-finite value during initialization step " +
          i.to_string(),
        ),
      )
    }
    x_obs.push(x)
    y_obs.push(y)
    if i == 0 || is_better_y(y, best_y, config.direction) {
      best_y = y
      best_x = copy_vector(x)
    }
    history.push({
      iteration: i,
      x: copy_vector(x),
      y,
      best_y,
      acq_value: 0.0,
      pred_mean: y,
      pred_std: 0.0,
    })
  }
  let initial_best_y = best_y
  // Sequential Bayesian Optimization loop
  for step = 0; step < n_iter; step = step + 1 {
    let gpr_cfg : GprConfig = {
      kernel: config.kernel,
      alpha: config.alpha,
      alpha_per_sample: None,
      normalize_y: config.normalize_y,
      optimize_hyperparams: true,
      n_restarts: config.n_restarts,
      max_iter: config.max_iter,
      seed: config.seed + (step + 1).to_uint64() * 31337UL,
      bounds: None,
    }
    let model = match gpr_fit(x_obs, y_obs, gpr_cfg) {
      Err(e) => return Err(e)
      Ok(m) => m
    }
    let iter_cfg : BoConfig = {
      bounds: config.bounds,
      direction: config.direction,
      acquisition: config.acquisition,
      kernel: model.kernel,
      alpha: config.alpha,
      normalize_y: config.normalize_y,
      n_restarts: config.n_restarts,
      max_iter: config.max_iter,
      n_candidates: config.n_candidates,
      n_local_refine: config.n_local_refine,
      seed: config.seed + (step + 1).to_uint64() * 65537UL,
    }
    let sugg = match bo_suggest_next(model, iter_cfg) {
      Err(e) => return Err(e)
      Ok(s) => s
    }
    let y = objective(sugg.x)
    if !y.is_finite() {
      return Err(
        NonFiniteInput(
          "Objective returned non-finite value at BO iteration " +
          step.to_string(),
        ),
      )
    }
    x_obs.push(copy_vector(sugg.x))
    y_obs.push(y)
    if is_better_y(y, best_y, config.direction) {
      best_y = y
      best_x = copy_vector(sugg.x)
    }
    history.push({
      iteration: n_init + step,
      x: copy_vector(sugg.x),
      y,
      best_y,
      acq_value: sugg.acq_value,
      pred_mean: sugg.pred_mean,
      pred_std: sugg.pred_std,
    })
  }
  let final_cfg : GprConfig = {
    kernel: config.kernel,
    alpha: config.alpha,
    alpha_per_sample: None,
    normalize_y: config.normalize_y,
    optimize_hyperparams: true,
    n_restarts: config.n_restarts,
    max_iter: config.max_iter,
    seed: config.seed + 999983UL,
    bounds: None,
  }
  let final_model = match gpr_fit(x_obs, y_obs, final_cfg) {
    Err(e) => return Err(e)
    Ok(m) => m
  }
  let regret_reduction = match config.direction {
    Minimize => initial_best_y - best_y
    Maximize => best_y - initial_best_y
  }
  Ok({ best_x, best_y, history, final_model, initial_best_y, regret_reduction, })
}

///|
/// Forrester (2008) 1D benchmark on [0, 1]; global minimum f(0.757249) ~= -6.020740.
pub fn forrester_1d(x : Array[Double]) -> Double {
  let v = x[0]
  let t = 6.0 * v - 2.0
  t * t * @math.sin(12.0 * v - 4.0)
}

///|
/// Branin-Hoo (1972) 2D benchmark on [-5, 10] x [0, 15]; global min ~= 0.3978873577.
pub fn branin_hoo_2d(x : Array[Double]) -> Double {
  let x1 = x[0]
  let x2 = x[1]
  let a = 1.0
  let b = 5.1 / (4.0 * @math.PI * @math.PI)
  let c = 5.0 / @math.PI
  let r = 6.0
  let s = 10.0
  let t = 1.0 / (8.0 * @math.PI)
  let term1 = x2 - b * x1 * x1 + c * x1 - r
  a * term1 * term1 + s * (1.0 - t) * @math.cos(x1) + s
}

///|
/// Himmelblau (1972) 2D benchmark on [-5, 5]^2; four global minima f* = 0.0.
pub fn himmelblau_2d(x : Array[Double]) -> Double {
  let x1 = x[0]
  let x2 = x[1]
  let t1 = x1 * x1 + x2 - 11.0
  let t2 = x1 + x2 * x2 - 7.0
  t1 * t1 + t2 * t2
}

///|
/// Hartmann 3D benchmark (Dixon & Szegő 1978) on [0, 1]^3; global min ~= -3.8627821478.
pub fn hartmann_3d(x : Array[Double]) -> Double {
  let alpha = [1.0, 1.2, 3.0, 3.2]
  let a = [
    [3.0, 10.0, 30.0],
    [0.1, 10.0, 35.0],
    [3.0, 10.0, 30.0],
    [0.1, 10.0, 35.0],
  ]
  let p = [
    [0.3689, 0.1170, 0.2673],
    [0.4699, 0.4387, 0.7470],
    [0.1091, 0.8732, 0.5547],
    [0.03815, 0.5743, 0.8828],
  ]
  let mut outer = 0.0
  for i = 0; i < 4; i = i + 1 {
    let mut inner = 0.0
    for j = 0; j < 3; j = j + 1 {
      let diff = x[j] - p[i][j]
      inner = inner + a[i][j] * diff * diff
    }
    outer = outer + alpha[i] * @math.exp(-inner)
  }
  -outer
}

///|
/// Run a built-in Bayesian Optimization benchmark ("forrester", "branin", "himmelblau", "hartmann3d").
pub fn run_bo_benchmark(
  name : String,
  n_init~ : Int32 = 6,
  n_iter~ : Int32 = 12,
  acquisition~ : AcquisitionKind = LogEI(0.01),
  seed~ : UInt64 = 42UL,
) -> Result[BoResult, GpError] {
  match name {
    "forrester" => {
      let cfg : BoConfig = {
        ..default_bo_config(
          [(0.0, 1.0)],
          direction=Minimize,
          acquisition~,
          kernel=ProductKernel(ConstantKernel(1.0), Matern52([0.3])),
        ),
        seed,
      }
      bo_optimize(forrester_1d, cfg, n_init, n_iter)
    }
    "branin" => {
      let cfg : BoConfig = {
        ..default_bo_config(
          [(-5.0, 10.0), (0.0, 15.0)],
          direction=Minimize,
          acquisition~,
          kernel=ProductKernel(ConstantKernel(1.0), Matern52([3.0, 3.0])),
        ),
        seed,
      }
      bo_optimize(branin_hoo_2d, cfg, n_init, n_iter)
    }
    "himmelblau" => {
      let cfg : BoConfig = {
        ..default_bo_config(
          [(-5.0, 5.0), (-5.0, 5.0)],
          direction=Minimize,
          acquisition~,
          kernel=ProductKernel(ConstantKernel(1.0), Matern52([2.0, 2.0])),
        ),
        seed,
      }
      bo_optimize(himmelblau_2d, cfg, n_init, n_iter)
    }
    "hartmann3d" => {
      let cfg : BoConfig = {
        ..default_bo_config(
          [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
          direction=Minimize,
          acquisition~,
          kernel=ProductKernel(ConstantKernel(1.0), Matern52([0.4, 0.4, 0.4])),
        ),
        seed,
      }
      bo_optimize(hartmann_3d, cfg, n_init, n_iter)
    }
    _ =>
      Err(
        InvalidConfig(
          "Unknown benchmark '" +
          name +
          "'; expected one of: forrester, branin, himmelblau, hartmann3d",
        ),
      )
  }
}
