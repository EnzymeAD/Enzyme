// RUN: %eopt --convert-enzyme-to-linalg --verify-diagnostics %s

// `shape` leaves the broadcast size unknown, so there is nothing to lower to.
func.func @unknown_size(%x: f64) -> tensor<?xf64> {
  // expected-error @below {{failed to legalize operation 'enzyme.broadcast'}}
  %r = "enzyme.broadcast"(%x) <{shape = array<i64: -9223372036854775808>}> : (f64) -> tensor<?xf64>
  return %r : tensor<?xf64>
}
