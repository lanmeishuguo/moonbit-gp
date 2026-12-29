///|
/// Parsed Gaussian Process / Bayesian Optimization dataset with normalized physical units.
pub(all) struct GpDataset {
  x : Array[Array[Double]]
  y : Array[Double]
  x_test : Array[Array[Double]]
  y_test : Array[Double]
  kernel : Kernel
  alpha : Double
  alpha_per_sample : Array[Double]?
  normalize_y : Bool
  x_unit : String
  y_unit : String
  x_scale : Array[Double]
  y_scale : Double
  bounds : Array[(Double, Double)]?
  direction : OptDirection
  acquisition : AcquisitionKind
  encoding : String
  source_format : String
  title : String
}

///|
fn trim_ascii(s : String) -> String {
  let chars = s.to_array()
  let mut start = 0
  let mut end = chars.length()
  while start < end &&
        (
          chars[start] == ' ' ||
          chars[start] == '\t' ||
          chars[start] == '\r' ||
          chars[start] == '\n'
        ) {
    start = start + 1
  }
  while end > start &&
        (
          chars[end - 1] == ' ' ||
          chars[end - 1] == '\t' ||
          chars[end - 1] == '\r' ||
          chars[end - 1] == '\n'
        ) {
    end = end - 1
  }
  let sb = StringBuilder::StringBuilder(capacity=end - start)
  for i = start; i < end; i = i + 1 {
    sb.write_char(chars[i])
  }
  sb.to_string()
}

///|
fn to_lower_ascii(s : String) -> String {
  let chars = s.to_array()
  let sb = StringBuilder::StringBuilder(capacity=chars.length())
  for i = 0; i < chars.length(); i = i + 1 {
    sb.write_char(chars[i].to_ascii_lowercase())
  }
  sb.to_string()
}

///|
fn split_char(s : String, sep : Char) -> Array[String] {
  let out : Array[String] = []
  let chars = s.to_array()
  let sb = StringBuilder::StringBuilder()
  for i = 0; i < chars.length(); i = i + 1 {
    if chars[i] == sep {
      out.push(sb.to_string())
      sb.reset()
    } else {
      sb.write_char(chars[i])
    }
  }
  out.push(sb.to_string())
  out
}

///|
fn split_lines(s : String) -> Array[String] {
  let out : Array[String] = []
  let chars = s.to_array()
  let sb = StringBuilder::StringBuilder()
  let mut i = 0
  while i < chars.length() {
    if chars[i] == '\r' {
      out.push(sb.to_string())
      sb.reset()
      if i + 1 < chars.length() && chars[i + 1] == '\n' {
        i = i + 2
      } else {
        i = i + 1
      }
    } else if chars[i] == '\n' {
      out.push(sb.to_string())
      sb.reset()
      i = i + 1
    } else {
      sb.write_char(chars[i])
      i = i + 1
    }
  }
  out.push(sb.to_string())
  out
}

///|
/// Parse a strict finite floating-point number (supporting optional Fortran D/d exponents,
/// rejecting NaN, Inf, and non-numeric strings fail-closed).
fn parse_finite_double(raw : String, line : Int32) -> Result[Double, GpError] {
  let t = trim_ascii(raw)
  if t.length() == 0 {
    return Err(ParseError(line, "Empty numeric token"))
  }
  let lower = to_lower_ascii(t)
  if lower == "nan" ||
    lower == "+nan" ||
    lower == "-nan" ||
    lower == "inf" ||
    lower == "+inf" ||
    lower == "-inf" ||
    lower == "infinity" ||
    lower == "+infinity" ||
    lower == "-infinity" {
    return Err(NonFiniteInput("Non-finite numeric literal '" + t + "'"))
  }
  // Normalize Fortran D/d exponent notation (e.g. 1.25D-3 -> 1.25e-3)
  let chars = t.to_array()
  let sb = StringBuilder::StringBuilder(capacity=chars.length())
  for i = 0; i < chars.length(); i = i + 1 {
    if chars[i] == 'D' || chars[i] == 'd' {
      sb.write_char('e')
    } else {
      sb.write_char(chars[i])
    }
  }
  let normalized = sb.to_string()
  let parsed : Result[Double, Error] = Ok(@string.parse_double(normalized)) catch {
    e => Err(e)
  }
  match parsed {
    Ok(v) =>
      if !v.is_finite() {
        Err(
          NonFiniteInput("Numeric value overflowed to non-finite: '" + t + "'"),
        )
      } else {
        Ok(v)
      }
    Err(_) => Err(ParseError(line, "Invalid floating-point number '" + t + "'"))
  }
}

///|
/// Canonical physical X-unit conversion factors to SI base units (fail-closed on unknown units).
pub fn parse_x_unit_scale(
  unit_raw : String,
  line : Int32,
) -> Result[Double, GpError] {
  let u = to_lower_ascii(trim_ascii(unit_raw))
  match u {
    "m" | "meter" | "meters" => Ok(1.0)
    "cm" | "centimeter" | "centimeters" => Ok(0.01)
    "mm" | "millimeter" | "millimeters" => Ok(0.001)
    "um" | "micrometer" | "micrometers" => Ok(1.0e-6)
    "km" | "kilometer" | "kilometers" => Ok(1000.0)
    "in" | "inch" | "inches" => Ok(0.0254)
    "ft" | "foot" | "feet" => Ok(0.3048)
    "s" | "sec" | "second" | "seconds" => Ok(1.0)
    "ms" | "millisecond" | "milliseconds" => Ok(0.001)
    "us" | "microsecond" | "microseconds" => Ok(1.0e-6)
    "hz" => Ok(1.0)
    "khz" => Ok(1000.0)
    "mhz" => Ok(1.0e6)
    "year" | "yr" | "years" | "dimensionless" | "none" | "1" => Ok(1.0)
    _ =>
      Err(
        ParseError(
          line,
          "Unsupported X_UNIT '" +
          unit_raw +
          "'; supported: m, cm, mm, um, km, in, ft, s, ms, us, hz, khz, mhz, year, dimensionless",
        ),
      )
  }
}

///|
/// Canonical physical Y-unit conversion factors to SI base units (fail-closed on unknown units).
pub fn parse_y_unit_scale(
  unit_raw : String,
  line : Int32,
) -> Result[Double, GpError] {
  let u = to_lower_ascii(trim_ascii(unit_raw))
  match u {
    "v" | "volt" | "volts" => Ok(1.0)
    "mv" | "millivolt" | "millivolts" => Ok(0.001)
    "uv" | "microvolt" | "microvolts" => Ok(1.0e-6)
    "kv" | "kilovolt" | "kilovolts" => Ok(1000.0)
    "pa" => Ok(1.0)
    "kpa" => Ok(1000.0)
    "mpa" => Ok(1.0e6)
    "bar" => Ok(1.0e5)
    "kg" | "kilogram" | "kilograms" => Ok(1.0)
    "g" | "gram" | "grams" => Ok(0.001)
    "mg" | "milligram" | "milligrams" => Ok(1.0e-6)
    "ppm" | "db" | "k" | "c" | "dimensionless" | "none" | "1" => Ok(1.0)
    _ =>
      Err(
        ParseError(
          line,
          "Unsupported Y_UNIT '" +
          unit_raw +
          "'; supported: v, mv, uv, kv, pa, kpa, mpa, bar, kg, g, mg, ppm, db, k, c, dimensionless",
        ),
      )
  }
}

///|
priv enum KTok {
  Ident(String)
  Num(Double)
  Plus
  Star
  Caret
  LParen
  RParen
  Comma
  Eof
}

///|
fn tokenize_kernel(spec : String) -> Result[Array[KTok], GpError] {
  let chars = spec.to_array()
  let n = chars.length()
  let toks : Array[KTok] = []
  let mut i = 0
  while i < n {
    let ch = chars[i]
    if ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' {
      i = i + 1
    } else if ch == '+' {
      toks.push(Plus)
      i = i + 1
    } else if ch == '*' {
      if i + 1 < n && chars[i + 1] == '*' {
        toks.push(Caret)
        i = i + 2
      } else {
        toks.push(Star)
        i = i + 1
      }
    } else if ch == '^' {
      toks.push(Caret)
      i = i + 1
    } else if ch == '(' {
      toks.push(LParen)
      i = i + 1
    } else if ch == ')' {
      toks.push(RParen)
      i = i + 1
    } else if ch == ',' {
      toks.push(Comma)
      i = i + 1
    } else if ch.is_ascii_alphabetic() || ch == '_' {
      let sb = StringBuilder::StringBuilder()
      while i < n &&
            (
              chars[i].is_ascii_alphabetic() ||
              chars[i].is_ascii_digit() ||
              chars[i] == '_'
            ) {
        sb.write_char(chars[i])
        i = i + 1
      }
      toks.push(Ident(sb.to_string()))
    } else if ch.is_ascii_digit() || ch == '.' || ch == '-' {
      let sb = StringBuilder::StringBuilder()
      if ch == '-' {
        sb.write_char(ch)
        i = i + 1
      }
      while i < n && (chars[i].is_ascii_digit() || chars[i] == '.') {
        sb.write_char(chars[i])
        i = i + 1
      }
      if i < n &&
        (
          chars[i] == 'e' ||
          chars[i] == 'E' ||
          chars[i] == 'd' ||
          chars[i] == 'D'
        ) {
        sb.write_char('e')
        i = i + 1
        if i < n && (chars[i] == '+' || chars[i] == '-') {
          sb.write_char(chars[i])
          i = i + 1
        }
        while i < n && chars[i].is_ascii_digit() {
          sb.write_char(chars[i])
          i = i + 1
        }
      }
      let num_str = sb.to_string()
      match parse_finite_double(num_str, 1) {
        Err(e) => return Err(e)
        Ok(v) => toks.push(Num(v))
      }
    } else {
      return Err(
        ParseError(
          1,
          "Unexpected character '" +
          ch.to_string() +
          "' in kernel specification",
        ),
      )
    }
  }
  toks.push(Eof)
  Ok(toks)
}

///|
priv struct KParser {
  toks : Array[KTok]
  mut pos : Int32
}

///|
fn KParser::peek(self : KParser) -> KTok {
  self.toks[self.pos]
}

///|
fn KParser::advance(self : KParser) -> KTok {
  let t = self.toks[self.pos]
  if self.pos + 1 < self.toks.length() {
    self.pos = self.pos + 1
  }
  t
}

///|
fn KParser::parse_args(self : KParser) -> Result[Array[Double], GpError] {
  if !(self.advance() is LParen) {
    return Err(ParseError(1, "Expected '(' after kernel name"))
  }
  let args : Array[Double] = []
  if self.peek() is RParen {
    let _ = self.advance()
    return Ok(args)
  }
  while true {
    match self.advance() {
      Num(v) => args.push(v)
      Ident(_) | Plus | Star | Caret | LParen | RParen | Comma | Eof =>
        return Err(
          ParseError(1, "Expected numeric argument inside kernel(...)"),
        )
    }
    match self.peek() {
      Comma => {
        let _ = self.advance()
      }
      RParen => {
        let _ = self.advance()
        break
      }
      Ident(_) | Num(_) | Plus | Star | Caret | LParen | Eof =>
        return Err(ParseError(1, "Expected ',' or ')' in kernel argument list"))
    }
  }
  Ok(args)
}

///|
fn KParser::parse_primary(self : KParser) -> Result[Kernel, GpError] {
  match self.peek() {
    LParen => {
      let _ = self.advance()
      let inner = match self.parse_sum() {
        Err(e) => return Err(e)
        Ok(k) => k
      }
      match self.advance() {
        RParen => Ok(inner)
        _ => Err(ParseError(1, "Unclosed '(' in kernel expression"))
      }
    }
    Ident(raw_name) => {
      let _ = self.advance()
      let name = to_lower_ascii(raw_name)
      let args = match self.parse_args() {
        Err(e) => return Err(e)
        Ok(a) => a
      }
      let k : Kernel = match name {
        "rbf" | "se" =>
          if args.length() == 0 {
            return Err(ParseError(1, "RBF requires >= 1 length_scale argument"))
          } else {
            RBF(args)
          }
        "matern12" | "exp" | "exponential" =>
          if args.length() == 0 {
            return Err(
              ParseError(1, "Matern12 requires >= 1 length_scale argument"),
            )
          } else {
            Matern12(args)
          }
        "matern32" =>
          if args.length() == 0 {
            return Err(
              ParseError(1, "Matern32 requires >= 1 length_scale argument"),
            )
          } else {
            Matern32(args)
          }
        "matern52" =>
          if args.length() == 0 {
            return Err(
              ParseError(1, "Matern52 requires >= 1 length_scale argument"),
            )
          } else {
            Matern52(args)
          }
        "rationalquadratic" | "rq" =>
          if args.length() != 2 {
            return Err(
              ParseError(
                1, "RationalQuadratic requires 2 arguments (length_scale, alpha)",
              ),
            )
          } else {
            RationalQuadratic(args[0], args[1])
          }
        "periodic" | "expsinesquared" =>
          if args.length() != 2 {
            return Err(
              ParseError(
                1, "Periodic requires 2 arguments (length_scale, periodicity)",
              ),
            )
          } else {
            Periodic(args[0], args[1])
          }
        "dotproduct" | "linear" =>
          if args.length() != 1 {
            return Err(
              ParseError(1, "DotProduct requires 1 argument (sigma_0)"),
            )
          } else {
            DotProduct(args[0])
          }
        "constant" | "constantkernel" | "const" =>
          if args.length() != 1 {
            return Err(ParseError(1, "Constant requires 1 argument (value)"))
          } else {
            ConstantKernel(args[0])
          }
        "white" | "whitekernel" =>
          if args.length() != 1 {
            return Err(ParseError(1, "White requires 1 argument (noise_level)"))
          } else {
            WhiteKernel(args[0])
          }
        _ =>
          return Err(
            ParseError(1, "Unknown kernel constructor '" + raw_name + "'"),
          )
      }
      if kernel_validate(k, 0) is Err(e) {
        return Err(e)
      }
      Ok(k)
    }
    _ => Err(ParseError(1, "Expected kernel constructor or '('"))
  }
}

///|
fn KParser::parse_pow(self : KParser) -> Result[Kernel, GpError] {
  let mut left = match self.parse_primary() {
    Err(e) => return Err(e)
    Ok(k) => k
  }
  while true {
    match self.peek() {
      Caret => {
        let _ = self.advance()
        match self.advance() {
          Num(exp_val) => {
            let k = ExpKernel(left, exp_val)
            if kernel_validate(k, 0) is Err(e) {
              return Err(e)
            }
            left = k
          }
          Ident(_) | Plus | Star | Caret | LParen | RParen | Comma | Eof =>
            return Err(
              ParseError(
                1, "Expected positive numeric exponent after '^' or '**'",
              ),
            )
        }
      }
      Ident(_) | Num(_) | Plus | Star | LParen | RParen | Comma | Eof => break
    }
  }
  Ok(left)
}

///|
fn KParser::parse_prod(self : KParser) -> Result[Kernel, GpError] {
  let mut left = match self.parse_pow() {
    Err(e) => return Err(e)
    Ok(k) => k
  }
  while true {
    match self.peek() {
      Star => {
        let _ = self.advance()
        let right = match self.parse_pow() {
          Err(e) => return Err(e)
          Ok(k) => k
        }
        left = ProductKernel(left, right)
      }
      Ident(_) | Num(_) | Plus | Caret | LParen | RParen | Comma | Eof => break
    }
  }
  Ok(left)
}

///|
fn KParser::parse_sum(self : KParser) -> Result[Kernel, GpError] {
  let mut left = match self.parse_prod() {
    Err(e) => return Err(e)
    Ok(k) => k
  }
  while true {
    match self.peek() {
      Plus => {
        let _ = self.advance()
        let right = match self.parse_prod() {
          Err(e) => return Err(e)
          Ok(k) => k
        }
        left = SumKernel(left, right)
      }
      Ident(_) | Num(_) | Star | Caret | LParen | RParen | Comma | Eof => break
    }
  }
  Ok(left)
}

///|
/// Parse a composable algebraic kernel expression string (e.g. `Constant(1.0) * Matern52(0.5) + White(1e-4)`).
pub fn parse_kernel(spec : String) -> Result[Kernel, GpError] {
  let trimmed = trim_ascii(spec)
  if trimmed.length() == 0 {
    return Err(ParseError(1, "Empty kernel specification"))
  }
  let toks = match tokenize_kernel(trimmed) {
    Err(e) => return Err(e)
    Ok(t) => t
  }
  let p : KParser = { toks, pos: 0, }
  let k = match p.parse_sum() {
    Err(e) => return Err(e)
    Ok(res) => res
  }
  match p.peek() {
    Eof => Ok(k)
    _ =>
      Err(ParseError(1, "Trailing unexpected tokens in kernel specification"))
  }
}

///|
/// Parse an acquisition specification string: `ei(0.01)`, `log_ei(0.01)`, `ucb(2.0)`, `pi(0.01)`, `thompson`.
pub fn parse_acquisition(spec : String) -> Result[AcquisitionKind, GpError] {
  let s = to_lower_ascii(trim_ascii(spec))
  if s == "thompson" || s == "ts" {
    return Ok(Thompson)
  }
  if s == "ei" {
    return Ok(EI(0.01))
  }
  if s == "log_ei" || s == "logei" {
    return Ok(LogEI(0.01))
  }
  if s == "ucb" {
    return Ok(UCB(2.0))
  }
  if s == "pi" {
    return Ok(PI(0.01))
  }
  let chars = s.to_array()
  let mut lp = -1
  let mut rp = -1
  for i = 0; i < chars.length(); i = i + 1 {
    if chars[i] == '(' && lp < 0 {
      lp = i
    }
    if chars[i] == ')' {
      rp = i
    }
  }
  if lp <= 0 || rp != chars.length() - 1 {
    return Err(
      ParseError(
        1,
        "Invalid acquisition spec '" +
        spec +
        "'; expected ei(xi), log_ei(xi), ucb(kappa), pi(xi), or thompson",
      ),
    )
  }
  let name_sb = StringBuilder::StringBuilder()
  for i = 0; i < lp; i = i + 1 {
    name_sb.write_char(chars[i])
  }
  let arg_sb = StringBuilder::StringBuilder()
  for i = lp + 1; i < rp; i = i + 1 {
    arg_sb.write_char(chars[i])
  }
  let name = trim_ascii(name_sb.to_string())
  let param = match parse_finite_double(arg_sb.to_string(), 1) {
    Err(e) => return Err(e)
    Ok(v) => v
  }
  match name {
    "ei" => Ok(EI(param))
    "log_ei" | "logei" => Ok(LogEI(param))
    "ucb" =>
      if param < 0.0 {
        Err(InvalidConfig("UCB kappa must be >= 0"))
      } else {
        Ok(UCB(param))
      }
    "pi" => Ok(PI(param))
    _ =>
      Err(ParseError(1, "Unknown acquisition '" + name + "' in '" + spec + "'"))
  }
}

///|
fn parse_bounds_spec(
  raw : String,
  line : Int32,
) -> Result[Array[(Double, Double)], GpError] {
  let chars = raw.to_array()
  let bounds : Array[(Double, Double)] = []
  let mut i = 0
  let n = chars.length()
  while i < n {
    while i < n && (chars[i] == ' ' || chars[i] == '\t' || chars[i] == ',') {
      i = i + 1
    }
    if i >= n {
      break
    }
    if chars[i] != '[' {
      return Err(
        ParseError(line, "Expected '[' in BOUNDS specification: " + raw),
      )
    }
    i = i + 1
    let sb = StringBuilder::StringBuilder()
    while i < n && chars[i] != ']' {
      sb.write_char(chars[i])
      i = i + 1
    }
    if i >= n || chars[i] != ']' {
      return Err(ParseError(line, "Unclosed '[' in BOUNDS specification"))
    }
    i = i + 1
    let pair = split_char(sb.to_string(), ',')
    if pair.length() != 2 {
      return Err(
        ParseError(
          line,
          "Each BOUNDS entry must contain [lo, hi], got [" +
          sb.to_string() +
          "]",
        ),
      )
    }
    let lo = match parse_finite_double(pair[0], line) {
      Err(e) => return Err(e)
      Ok(v) => v
    }
    let hi = match parse_finite_double(pair[1], line) {
      Err(e) => return Err(e)
      Ok(v) => v
    }
    if lo >= hi {
      return Err(ParseError(line, "BOUNDS entry requires lo < hi"))
    }
    bounds.push((lo, hi))
  }
  if bounds.length() == 0 {
    return Err(ParseError(line, "Empty BOUNDS specification"))
  }
  Ok(bounds)
}

///|
fn is_uppercase_directive_key(s : String) -> Bool {
  let chars = s.to_array()
  if chars.length() == 0 {
    return false
  }
  if !chars[0].is_ascii_uppercase() {
    return false
  }
  for i = 1; i < chars.length(); i = i + 1 {
    let ch = chars[i]
    if !ch.is_ascii_uppercase() && !ch.is_ascii_digit() && ch != '_' {
      return false
    }
  }
  true
}

///|
fn split_first_colon(s : String) -> (String, String)? {
  let chars = s.to_array()
  for i = 0; i < chars.length(); i = i + 1 {
    if chars[i] == ':' {
      let left = StringBuilder::StringBuilder()
      for j = 0; j < i; j = j + 1 {
        left.write_char(chars[j])
      }
      let right = StringBuilder::StringBuilder()
      for j = i + 1; j < chars.length(); j = j + 1 {
        right.write_char(chars[j])
      }
      return Some((trim_ascii(left.to_string()), trim_ascii(right.to_string())))
    }
  }
  None
}

///|
fn is_csv_header_row(parts : Array[String]) -> Bool {
  if parts.length() < 2 {
    return false
  }
  let first = trim_ascii(parts[0])
  if first.length() == 0 {
    return false
  }
  let chars = first.to_array()
  chars[0].is_ascii_alphabetic() || chars[0] == '_'
}

///|
fn apply_physical_scaling(
  x_raw : Array[Array[Double]],
  y_raw : Array[Double],
  x_test_raw : Array[Array[Double]],
  y_test_raw : Array[Double],
  bounds_raw : Array[(Double, Double)]?,
  alpha_per_sample_raw : Array[Double]?,
  x_unit_scale : Double,
  x_explicit_scale : Array[Double]?,
  y_total_scale : Double,
  line : Int32,
) -> Result[
  (
    Array[Array[Double]],
    Array[Double],
    Array[Array[Double]],
    Array[Double],
    Array[(Double, Double)]?,
    Array[Double]?,
    Array[Double],
  ),
  GpError,
] {
  let (n, d) = match validate_matrix_x(x_raw, "X") {
    Err(e) => return Err(e)
    Ok(nd) => nd
  }
  if validate_vector_y(y_raw, n) is Err(e) {
    return Err(e)
  }
  let eff_x_scale = Array::make(d, x_unit_scale)
  match x_explicit_scale {
    Some(xs) =>
      if xs.length() == 1 {
        for j = 0; j < d; j = j + 1 {
          eff_x_scale[j] = eff_x_scale[j] * xs[0]
        }
      } else if xs.length() == d {
        for j = 0; j < d; j = j + 1 {
          eff_x_scale[j] = eff_x_scale[j] * xs[j]
        }
      } else {
        return Err(
          ParseError(
            line,
            "X_SCALE length (" +
            xs.length().to_string() +
            ") must be 1 or match feature dim (" +
            d.to_string() +
            ")",
          ),
        )
      }
    None => ()
  }
  let x_scaled : Array[Array[Double]] = []
  for i = 0; i < n; i = i + 1 {
    let row = Array::make(d, 0.0)
    for j = 0; j < d; j = j + 1 {
      row[j] = x_raw[i][j] * eff_x_scale[j]
    }
    x_scaled.push(row)
  }
  let y_scaled = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    y_scaled[i] = y_raw[i] * y_total_scale
  }
  let x_test_scaled : Array[Array[Double]] = []
  for i = 0; i < x_test_raw.length(); i = i + 1 {
    if x_test_raw[i].length() != d {
      return Err(
        DimensionMismatch(
          "x_test row " +
          i.to_string() +
          " dim (" +
          x_test_raw[i].length().to_string() +
          ") does not match X dim (" +
          d.to_string() +
          ")",
        ),
      )
    }
    let row = Array::make(d, 0.0)
    for j = 0; j < d; j = j + 1 {
      row[j] = x_test_raw[i][j] * eff_x_scale[j]
    }
    x_test_scaled.push(row)
  }
  let y_test_scaled : Array[Double] = []
  if y_test_raw.length() > 0 {
    if y_test_raw.length() != x_test_raw.length() {
      return Err(
        DimensionMismatch(
          "y_test length (" +
          y_test_raw.length().to_string() +
          ") does not match x_test row count (" +
          x_test_raw.length().to_string() +
          ")",
        ),
      )
    }
    for i = 0; i < y_test_raw.length(); i = i + 1 {
      if !y_test_raw[i].is_finite() {
        return Err(
          NonFiniteInput("y_test contains non-finite value at " + i.to_string()),
        )
      }
      y_test_scaled.push(y_test_raw[i] * y_total_scale)
    }
  }
  let bounds_scaled : Array[(Double, Double)]? = match bounds_raw {
    None => None
    Some(bs) => {
      if bs.length() != d {
        return Err(
          DimensionMismatch(
            "BOUNDS dim (" +
            bs.length().to_string() +
            ") does not match feature dim (" +
            d.to_string() +
            ")",
          ),
        )
      }
      let out : Array[(Double, Double)] = []
      for j = 0; j < d; j = j + 1 {
        let (lo, hi) = bs[j]
        out.push((lo * eff_x_scale[j], hi * eff_x_scale[j]))
      }
      Some(out)
    }
  }
  let alpha_per_sample_scaled : Array[Double]? = match alpha_per_sample_raw {
    None => None
    Some(arr) => {
      if arr.length() != n {
        return Err(
          DimensionMismatch(
            "ALPHA_PER_SAMPLE length (" +
            arr.length().to_string() +
            ") does not match sample count (" +
            n.to_string() +
            ")",
          ),
        )
      }
      let y_var_scale = y_total_scale * y_total_scale
      let out = Array::make(n, 0.0)
      for i = 0; i < n; i = i + 1 {
        if !arr[i].is_finite() || arr[i] < 0.0 {
          return Err(
            ParseError(
              line,
              "ALPHA_PER_SAMPLE[" + i.to_string() + "] must be finite and >= 0",
            ),
          )
        }
        out[i] = arr[i] * y_var_scale
      }
      Some(out)
    }
  }
  Ok(
    (
      x_scaled, y_scaled, x_test_scaled, y_test_scaled, bounds_scaled, alpha_per_sample_scaled,
      eff_x_scale,
    ),
  )
}

///|
fn parse_gp_csv(text : String, encoding : String) -> Result[GpDataset, GpError] {
  let lines = split_lines(text)
  let x_raw : Array[Array[Double]] = []
  let y_raw : Array[Double] = []
  let x_test_raw : Array[Array[Double]] = []
  let y_test_raw : Array[Double] = []
  let mut kernel : Kernel = ProductKernel(ConstantKernel(1.0), Matern52([1.0]))
  let mut alpha = 1.0e-10
  let mut alpha_per_sample_raw : Array[Double]? = None
  let mut normalize_y = false
  let mut x_unit = "dimensionless"
  let mut y_unit = "dimensionless"
  let mut x_unit_scale = 1.0
  let mut y_unit_scale = 1.0
  let mut x_explicit_scale : Array[Double]? = None
  let mut y_explicit_scale = 1.0
  let mut bounds_raw : Array[(Double, Double)]? = None
  let mut direction : OptDirection = Minimize
  let mut acquisition : AcquisitionKind = LogEI(0.01)
  let mut title = "Gaussian Process Dataset"
  let mut header_seen = false
  let mut expected_cols = -1

  for idx = 0; idx < lines.length(); idx = idx + 1 {
    let line_no = idx + 1
    let trimmed = trim_ascii(lines[idx])
    if trimmed.length() == 0 {
      continue
    }
    let chars = trimmed.to_array()
    if chars[0] == '#' {
      let body_sb = StringBuilder::StringBuilder()
      for c = 1; c < chars.length(); c = c + 1 {
        body_sb.write_char(chars[c])
      }
      let body = trim_ascii(body_sb.to_string())
      match split_first_colon(body) {
        Some((key, val)) =>
          if is_uppercase_directive_key(key) {
            match key {
              "TITLE" => title = val
              "KERNEL" =>
                match parse_kernel(val) {
                  Err(e) => return Err(e)
                  Ok(k) => kernel = k
                }
              "ALPHA" =>
                match parse_finite_double(val, line_no) {
                  Err(e) => return Err(e)
                  Ok(a) =>
                    if a < 0.0 {
                      return Err(ParseError(line_no, "ALPHA must be >= 0"))
                    } else {
                      alpha = a
                    }
                }
              "ALPHA_PER_SAMPLE" => {
                let parts = split_char(val, ',')
                let arr : Array[Double] = []
                for p = 0; p < parts.length(); p = p + 1 {
                  match parse_finite_double(parts[p], line_no) {
                    Err(e) => return Err(e)
                    Ok(v) =>
                      if v < 0.0 {
                        return Err(
                          ParseError(
                            line_no, "ALPHA_PER_SAMPLE values must be >= 0",
                          ),
                        )
                      } else {
                        arr.push(v)
                      }
                  }
                }
                alpha_per_sample_raw = Some(arr)
              }
              "NORMALIZE_Y" => {
                let lv = to_lower_ascii(val)
                if lv == "true" || lv == "1" {
                  normalize_y = true
                } else if lv == "false" || lv == "0" {
                  normalize_y = false
                } else {
                  return Err(
                    ParseError(
                      line_no,
                      "NORMALIZE_Y must be true or false, got '" + val + "'",
                    ),
                  )
                }
              }
              "X_UNIT" =>
                match parse_x_unit_scale(val, line_no) {
                  Err(e) => return Err(e)
                  Ok(sc) => {
                    x_unit = to_lower_ascii(val)
                    x_unit_scale = sc
                  }
                }
              "Y_UNIT" =>
                match parse_y_unit_scale(val, line_no) {
                  Err(e) => return Err(e)
                  Ok(sc) => {
                    y_unit = to_lower_ascii(val)
                    y_unit_scale = sc
                  }
                }
              "X_SCALE" => {
                let parts = split_char(val, ',')
                let scs : Array[Double] = []
                for p = 0; p < parts.length(); p = p + 1 {
                  match parse_finite_double(parts[p], line_no) {
                    Err(e) => return Err(e)
                    Ok(v) =>
                      if v <= 0.0 {
                        return Err(
                          ParseError(line_no, "X_SCALE values must be > 0"),
                        )
                      } else {
                        scs.push(v)
                      }
                  }
                }
                x_explicit_scale = Some(scs)
              }
              "Y_SCALE" =>
                match parse_finite_double(val, line_no) {
                  Err(e) => return Err(e)
                  Ok(v) =>
                    if v <= 0.0 {
                      return Err(ParseError(line_no, "Y_SCALE must be > 0"))
                    } else {
                      y_explicit_scale = v
                    }
                }
              "BOUNDS" =>
                match parse_bounds_spec(val, line_no) {
                  Err(e) => return Err(e)
                  Ok(bs) => bounds_raw = Some(bs)
                }
              "DIRECTION" => {
                let lv = to_lower_ascii(val)
                if lv == "minimize" || lv == "min" {
                  direction = Minimize
                } else if lv == "maximize" || lv == "max" {
                  direction = Maximize
                } else {
                  return Err(
                    ParseError(
                      line_no,
                      "DIRECTION must be minimize or maximize, got '" +
                      val +
                      "'",
                    ),
                  )
                }
              }
              "ACQUISITION" =>
                match parse_acquisition(val) {
                  Err(e) => return Err(e)
                  Ok(ac) => acquisition = ac
                }
              "TEST" => {
                let parts = split_char(val, ',')
                let row : Array[Double] = []
                for p = 0; p < parts.length(); p = p + 1 {
                  match parse_finite_double(parts[p], line_no) {
                    Err(e) => return Err(e)
                    Ok(v) => row.push(v)
                  }
                }
                x_test_raw.push(row)
              }
              "TEST_Y" => {
                let parts = split_char(val, ',')
                for p = 0; p < parts.length(); p = p + 1 {
                  match parse_finite_double(parts[p], line_no) {
                    Err(e) => return Err(e)
                    Ok(v) => y_test_raw.push(v)
                  }
                }
              }
              _ =>
                return Err(
                  ParseError(
                    line_no,
                    "Unsupported semantic directive '# " + key + ":'",
                  ),
                )
            }
          }
        None => ()
      }
      continue
    }
    let parts = split_char(trimmed, ',')
    if parts.length() < 2 {
      return Err(
        ParseError(
          line_no, "CSV row must contain at least 2 columns (features..., y)",
        ),
      )
    }
    if !header_seen && x_raw.length() == 0 && is_csv_header_row(parts) {
      header_seen = true
      expected_cols = parts.length()
      continue
    }
    if expected_cols < 0 {
      expected_cols = parts.length()
    } else if parts.length() != expected_cols {
      return Err(
        ParseError(
          line_no,
          "Inconsistent column count: got " +
          parts.length().to_string() +
          ", expected " +
          expected_cols.to_string(),
        ),
      )
    }
    let d = parts.length() - 1
    let row = Array::make(d, 0.0)
    for j = 0; j < d; j = j + 1 {
      match parse_finite_double(parts[j], line_no) {
        Err(e) => return Err(e)
        Ok(v) => row[j] = v
      }
    }
    let yv = match parse_finite_double(parts[d], line_no) {
      Err(e) => return Err(e)
      Ok(v) => v
    }
    x_raw.push(row)
    y_raw.push(yv)
  }
  if x_raw.length() == 0 {
    return Err(ParseError(1, "CSV dataset contains zero data rows"))
  }
  let y_total_scale = y_unit_scale * y_explicit_scale
  let (x, y, x_test, y_test, bounds, alpha_per_sample, eff_x_scale) = match
    apply_physical_scaling(
      x_raw, y_raw, x_test_raw, y_test_raw, bounds_raw, alpha_per_sample_raw, x_unit_scale,
      x_explicit_scale, y_total_scale, 1,
    ) {
    Err(e) => return Err(e)
    Ok(res) => res
  }
  if kernel_validate(kernel, x[0].length()) is Err(e) {
    return Err(e)
  }
  Ok({
    x,
    y,
    x_test,
    y_test,
    kernel,
    alpha,
    alpha_per_sample,
    normalize_y,
    x_unit,
    y_unit,
    x_scale: eff_x_scale,
    y_scale: y_total_scale,
    bounds,
    direction,
    acquisition,
    encoding,
    source_format: "csv",
    title,
  })
}

///|
fn json_number(j : Json, field : String) -> Result[Double, GpError] {
  match j {
    Number(v, ..) =>
      if !v.is_finite() {
        Err(NonFiniteInput("JSON field '" + field + "' is non-finite"))
      } else {
        Ok(v)
      }
    _ => Err(ParseError(1, "JSON field '" + field + "' must be a number"))
  }
}

///|
fn json_matrix(
  j : Json,
  field : String,
) -> Result[Array[Array[Double]], GpError] {
  match j {
    Array(rows) => {
      let out : Array[Array[Double]] = []
      for i = 0; i < rows.length(); i = i + 1 {
        match rows[i] {
          Array(cols) => {
            let row : Array[Double] = []
            for c = 0; c < cols.length(); c = c + 1 {
              match json_number(cols[c], field) {
                Err(e) => return Err(e)
                Ok(v) => row.push(v)
              }
            }
            out.push(row)
          }
          Number(v, ..) =>
            if !v.is_finite() {
              return Err(
                NonFiniteInput("JSON field '" + field + "' contains non-finite"),
              )
            } else {
              out.push([v])
            }
          _ =>
            return Err(
              ParseError(1, "JSON field '" + field + "' rows must be arrays"),
            )
        }
      }
      Ok(out)
    }
    _ => Err(ParseError(1, "JSON field '" + field + "' must be an array"))
  }
}

///|
fn json_vector(j : Json, field : String) -> Result[Array[Double], GpError] {
  match j {
    Array(items) => {
      let out : Array[Double] = []
      for i = 0; i < items.length(); i = i + 1 {
        match json_number(items[i], field) {
          Err(e) => return Err(e)
          Ok(v) => out.push(v)
        }
      }
      Ok(out)
    }
    _ => Err(ParseError(1, "JSON field '" + field + "' must be a number array"))
  }
}

///|
fn is_allowed_json_field(key : String) -> Bool {
  match key {
    "x"
    | "y"
    | "x_test"
    | "y_test"
    | "kernel"
    | "alpha"
    | "alpha_per_sample"
    | "normalize_y"
    | "x_unit"
    | "y_unit"
    | "x_scale"
    | "y_scale"
    | "bounds"
    | "direction"
    | "acquisition"
    | "title" => true
    _ => false
  }
}

///|
fn parse_gp_json(
  text : String,
  encoding : String,
) -> Result[GpDataset, GpError] {
  let parsed : Result[Json, Error] = Ok(@json.parse(text)) catch { e => Err(e) }
  let root = match parsed {
    Ok(j) => j
    Err(e) => return Err(ParseError(1, "Invalid JSON: " + e.to_string()))
  }
  let obj = match root {
    Object(m) => m
    _ => return Err(ParseError(1, "GP JSON root must be an object"))
  }
  // Fail-closed: reject any unrecognized semantic JSON field (prevents silent unit/mode typos)
  for key, _ in obj {
    if !is_allowed_json_field(key) {
      return Err(ParseError(1, "Unsupported JSON field '" + key + "'"))
    }
  }
  let x_raw = match obj.get("x") {
    Some(jx) =>
      match json_matrix(jx, "x") {
        Err(e) => return Err(e)
        Ok(m) => m
      }
    None => return Err(ParseError(1, "GP JSON missing required field 'x'"))
  }
  let y_raw = match obj.get("y") {
    Some(jy) =>
      match json_vector(jy, "y") {
        Err(e) => return Err(e)
        Ok(v) => v
      }
    None => return Err(ParseError(1, "GP JSON missing required field 'y'"))
  }
  let x_test_raw = match obj.get("x_test") {
    Some(jt) =>
      match json_matrix(jt, "x_test") {
        Err(e) => return Err(e)
        Ok(m) => m
      }
    None => []
  }
  let y_test_raw = match obj.get("y_test") {
    Some(jyt) =>
      match json_vector(jyt, "y_test") {
        Err(e) => return Err(e)
        Ok(v) => v
      }
    None => []
  }
  let mut kernel : Kernel = ProductKernel(ConstantKernel(1.0), Matern52([1.0]))
  match obj.get("kernel") {
    Some(String(ks)) =>
      match parse_kernel(ks) {
        Err(e) => return Err(e)
        Ok(k) => kernel = k
      }
    Some(_) => return Err(ParseError(1, "JSON field 'kernel' must be a string"))
    None => ()
  }
  let mut alpha = 1.0e-10
  let mut alpha_per_sample_raw : Array[Double]? = None
  let mut alpha_was_array = false
  match obj.get("alpha") {
    Some(Array(arr)) => {
      let vec : Array[Double] = []
      for i = 0; i < arr.length(); i = i + 1 {
        match json_number(arr[i], "alpha") {
          Err(e) => return Err(e)
          Ok(v) =>
            if v < 0.0 {
              return Err(
                ParseError(1, "JSON array field 'alpha' entries must be >= 0"),
              )
            } else {
              vec.push(v)
            }
        }
      }
      alpha = 0.0
      alpha_per_sample_raw = Some(vec)
      alpha_was_array = true
    }
    Some(ja) =>
      match json_number(ja, "alpha") {
        Err(e) => return Err(e)
        Ok(a) =>
          if a < 0.0 {
            return Err(ParseError(1, "JSON field 'alpha' must be >= 0"))
          } else {
            alpha = a
          }
      }
    None => ()
  }
  match obj.get("alpha_per_sample") {
    Some(japs) =>
      if alpha_was_array {
        return Err(
          ParseError(
            1, "Cannot specify both array 'alpha' and 'alpha_per_sample'",
          ),
        )
      } else {
        match json_vector(japs, "alpha_per_sample") {
          Err(e) => return Err(e)
          Ok(vec) => {
            for i = 0; i < vec.length(); i = i + 1 {
              if vec[i] < 0.0 {
                return Err(
                  ParseError(
                    1, "JSON field 'alpha_per_sample' entries must be >= 0",
                  ),
                )
              }
            }
            alpha_per_sample_raw = Some(vec)
          }
        }
      }
    None => ()
  }
  let mut normalize_y = false
  match obj.get("normalize_y") {
    Some(True) => normalize_y = true
    Some(False) => normalize_y = false
    Some(_) =>
      return Err(ParseError(1, "JSON field 'normalize_y' must be boolean"))
    None => ()
  }
  let mut x_unit = "dimensionless"
  let mut x_unit_scale = 1.0
  match obj.get("x_unit") {
    Some(String(u)) =>
      match parse_x_unit_scale(u, 1) {
        Err(e) => return Err(e)
        Ok(sc) => {
          x_unit = to_lower_ascii(u)
          x_unit_scale = sc
        }
      }
    Some(_) => return Err(ParseError(1, "JSON field 'x_unit' must be string"))
    None => ()
  }
  let mut y_unit = "dimensionless"
  let mut y_unit_scale = 1.0
  match obj.get("y_unit") {
    Some(String(u)) =>
      match parse_y_unit_scale(u, 1) {
        Err(e) => return Err(e)
        Ok(sc) => {
          y_unit = to_lower_ascii(u)
          y_unit_scale = sc
        }
      }
    Some(_) => return Err(ParseError(1, "JSON field 'y_unit' must be string"))
    None => ()
  }
  let mut x_explicit_scale : Array[Double]? = None
  match obj.get("x_scale") {
    Some(Number(v, ..)) =>
      if !v.is_finite() || v <= 0.0 {
        return Err(ParseError(1, "JSON field 'x_scale' must be finite and > 0"))
      } else {
        x_explicit_scale = Some([v])
      }
    Some(Array(arr)) => {
      let scs : Array[Double] = []
      for i = 0; i < arr.length(); i = i + 1 {
        match json_number(arr[i], "x_scale") {
          Err(e) => return Err(e)
          Ok(v) =>
            if v <= 0.0 {
              return Err(ParseError(1, "JSON 'x_scale' entries must be > 0"))
            } else {
              scs.push(v)
            }
        }
      }
      x_explicit_scale = Some(scs)
    }
    Some(_) =>
      return Err(
        ParseError(1, "JSON field 'x_scale' must be a number or number array"),
      )
    None => ()
  }
  let mut y_explicit_scale = 1.0
  match obj.get("y_scale") {
    Some(jy) =>
      match json_number(jy, "y_scale") {
        Err(e) => return Err(e)
        Ok(v) =>
          if v <= 0.0 {
            return Err(ParseError(1, "JSON field 'y_scale' must be > 0"))
          } else {
            y_explicit_scale = v
          }
      }
    None => ()
  }
  let mut bounds_raw : Array[(Double, Double)]? = None
  match obj.get("bounds") {
    Some(Array(rows)) => {
      let bs : Array[(Double, Double)] = []
      for i = 0; i < rows.length(); i = i + 1 {
        match rows[i] {
          Array(pair) =>
            if pair.length() != 2 {
              return Err(
                ParseError(1, "Each JSON 'bounds' entry must be [lo, hi]"),
              )
            } else {
              let lo = match json_number(pair[0], "bounds") {
                Err(e) => return Err(e)
                Ok(v) => v
              }
              let hi = match json_number(pair[1], "bounds") {
                Err(e) => return Err(e)
                Ok(v) => v
              }
              if lo >= hi {
                return Err(ParseError(1, "JSON 'bounds' requires lo < hi"))
              }
              bs.push((lo, hi))
            }
          _ =>
            return Err(
              ParseError(1, "Each JSON 'bounds' entry must be [lo, hi]"),
            )
        }
      }
      bounds_raw = Some(bs)
    }
    Some(_) => return Err(ParseError(1, "JSON field 'bounds' must be an array"))
    None => ()
  }
  let mut direction : OptDirection = Minimize
  match obj.get("direction") {
    Some(String(ds)) => {
      let lv = to_lower_ascii(ds)
      if lv == "minimize" || lv == "min" {
        direction = Minimize
      } else if lv == "maximize" || lv == "max" {
        direction = Maximize
      } else {
        return Err(
          ParseError(1, "JSON 'direction' must be minimize or maximize"),
        )
      }
    }
    Some(_) => return Err(ParseError(1, "JSON 'direction' must be string"))
    None => ()
  }
  let mut acquisition : AcquisitionKind = LogEI(0.01)
  match obj.get("acquisition") {
    Some(String(ac)) =>
      match parse_acquisition(ac) {
        Err(e) => return Err(e)
        Ok(a) => acquisition = a
      }
    Some(_) => return Err(ParseError(1, "JSON 'acquisition' must be string"))
    None => ()
  }
  let mut title = "Gaussian Process JSON Dataset"
  match obj.get("title") {
    Some(String(t)) => title = t
    Some(_) => return Err(ParseError(1, "JSON 'title' must be string"))
    None => ()
  }
  let y_total_scale = y_unit_scale * y_explicit_scale
  let (x, y, x_test, y_test, bounds, alpha_per_sample, eff_x_scale) = match
    apply_physical_scaling(
      x_raw, y_raw, x_test_raw, y_test_raw, bounds_raw, alpha_per_sample_raw, x_unit_scale,
      x_explicit_scale, y_total_scale, 1,
    ) {
    Err(e) => return Err(e)
    Ok(res) => res
  }
  if kernel_validate(kernel, x[0].length()) is Err(e) {
    return Err(e)
  }
  Ok({
    x,
    y,
    x_test,
    y_test,
    kernel,
    alpha,
    alpha_per_sample,
    normalize_y,
    x_unit,
    y_unit,
    x_scale: eff_x_scale,
    y_scale: y_total_scale,
    bounds,
    direction,
    acquisition,
    encoding,
    source_format: "json",
    title,
  })
}

///|
/// Parse a GP dataset from a decoded UTF-8 text string (auto-detecting JSON vs CSV).
pub fn parse_gp_text(
  text : String,
  encoding~ : String = "utf-8",
) -> Result[GpDataset, GpError] {
  let trimmed = trim_ascii(text)
  if trimmed.length() == 0 {
    return Err(ParseError(1, "Input dataset is empty"))
  }
  let first = trimmed.to_array()[0]
  if first == '{' {
    parse_gp_json(trimmed, encoding)
  } else {
    parse_gp_csv(text, encoding)
  }
}

///|
/// Strictly decode raw `Bytes` (UTF-8, UTF-8 BOM, UTF-16 LE BOM, or UTF-16 BE BOM,
/// enforcing `MAX_INPUT_BYTES` fail-closed) and parse the GP dataset.
pub fn parse_gp_bytes(raw : Bytes) -> Result[GpDataset, GpError] {
  match decode_text_bytes(raw) {
    Err(e) => Err(e)
    Ok((text, enc)) => parse_gp_text(text, encoding=enc)
  }
}
