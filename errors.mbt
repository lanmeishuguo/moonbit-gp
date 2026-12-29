///|
/// Structured fail-closed error type for all `moonbit-gp` operations.
#derive(Eq, Debug)
pub(all) enum GpError {
  ParseError(Int32, String)
  EncodingError(String)
  DimensionMismatch(String)
  NonFiniteInput(String)
  NotPositiveDefinite(String)
  InvalidHyperparameter(String)
  InvalidConfig(String)
  OptimizationError(String)
  NotFitted(String)
}

///|
/// Return a human-readable diagnostic message for any `GpError`.
pub fn GpError::message(self : GpError) -> String {
  match self {
    ParseError(line, msg) => "ParseError(line " + line.to_string() + "): " + msg
    EncodingError(msg) => "EncodingError: " + msg
    DimensionMismatch(msg) => "DimensionMismatch: " + msg
    NonFiniteInput(msg) => "NonFiniteInput: " + msg
    NotPositiveDefinite(msg) => "NotPositiveDefinite: " + msg
    InvalidHyperparameter(msg) => "InvalidHyperparameter: " + msg
    InvalidConfig(msg) => "InvalidConfig: " + msg
    OptimizationError(msg) => "OptimizationError: " + msg
    NotFitted(msg) => "NotFitted: " + msg
  }
}

///|
pub impl Show for GpError with fn output(self, logger) {
  logger.write_string(self.message())
}
