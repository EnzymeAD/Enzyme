// RUN: %eopt --print-activity-analysis="dataflow=false annotate=true" %s | FileCheck %s

// The backedge yields two operands, but only scf.condition feeds the result.
// CHECK-LABEL: func.func @while_more_inputs
// CHECK: scf.while
// CHECK: } attributes {{.*}}enzyme.res_icv0 = false
func.func @while_more_inputs(%x: f64, %p: i1) -> f64 {
  %false = arith.constant false
  %res = scf.while (%running = %p, %v = %x) : (i1, f64) -> f64 {
    scf.condition(%running) %v : f64
  } do {
  ^bb0(%arg: f64):
    %next = arith.addf %arg, %x : f64
    scf.yield %false, %next : i1, f64
  }
  return %res : f64
}

// The active backedge must not make the first result active.
// CHECK-LABEL: func.func @while_more_results
// CHECK: scf.while
// CHECK: } attributes {{.*}}enzyme.res_icv0 = true, enzyme.res_icv1 = false
func.func @while_more_results(%x: f64) -> (f64, f64) {
  %zero = arith.constant 0.0 : f64
  %res:2 = scf.while (%v = %x) : (f64) -> (f64, f64) {
    %negative = arith.cmpf olt, %v, %zero : f64
    scf.condition(%negative) %zero, %v : f64, f64
  } do {
  ^bb0(%unused: f64, %arg: f64):
    %next = arith.negf %arg : f64
    scf.yield %next : f64
  }
  return %res#0, %res#1 : f64, f64
}

// Even with equal arities, the backedge carries the active value in a
// different position from the values that can exit the loop.
// CHECK-LABEL: func.func @while_permuted_results
// CHECK: scf.while
// CHECK: } attributes {{.*}}enzyme.res_icv0 = true, enzyme.res_icv1 = false
func.func @while_permuted_results(%x: f64, %p: i1) -> (f64, f64) {
  %zero = arith.constant 0.0 : f64
  %false = arith.constant false
  %res:2 = scf.while (%v = %x, %running = %p) : (f64, i1) -> (f64, f64) {
    scf.condition(%running) %zero, %v : f64, f64
  } do {
  ^bb0(%unused: f64, %arg: f64):
    %next = arith.negf %arg : f64
    scf.yield %next, %false : f64, i1
  }
  return %res#0, %res#1 : f64, f64
}
