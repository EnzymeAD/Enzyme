// RUN: %eopt --remove-unnecessary-enzyme-ops %s | FileCheck %s

// Forward-only IR without Enzyme ops must be left untouched (no preserve_cache
// annotations added and no unrelated folding/DCE performed).
func.func @no_enzyme_ops(%cond: i1, %init: f32) -> f32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %zero = arith.constant 0.0 : f32
  %res = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %init) -> (f32) {
    %v = scf.if %cond -> (f32) {
      %sum = arith.addf %acc, %zero : f32
      scf.yield %sum : f32
    } else {
      scf.yield %acc : f32
    }
    scf.yield %v : f32
  }
  return %res : f32
}

// CHECK-LABEL: func.func @no_enzyme_ops(
// CHECK-SAME:    %[[COND:.+]]: i1, %[[INIT:.+]]: f32) -> f32
// CHECK:         scf.for
// CHECK:           scf.if %[[COND]] -> (f32)
// CHECK:             arith.addf
// CHECK:           } else {
// CHECK:             scf.yield
// CHECK-NOT:       preserve_cache
// CHECK:           scf.yield
// CHECK:         return
