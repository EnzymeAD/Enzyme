// RUN: %eopt --enzyme --inline --canonicalize --remove-unnecessary-enzyme-ops --canonicalize %s | FileCheck %s

// Two predecessors branch to ^bb3, each passing two values, swapped:
// (a, b) = c ? (x, y) : (y, x) and f = 2a + 3b, so df/d(x, y) is (2, 3)
// when c holds and (3, 2) otherwise. Each block argument's adjoint must go
// to the operand its own predecessor passed.
module {
  func.func private @swap(%x: f64, %y: f64, %c: i1) -> f64 {
    cf.cond_br %c, ^bb1, ^bb2
  ^bb1:
    cf.br ^bb3(%x, %y : f64, f64)
  ^bb2:
    cf.br ^bb3(%y, %x : f64, f64)
  ^bb3(%a: f64, %b: f64):
    %two = arith.constant 2.000000e+00 : f64
    %three = arith.constant 3.000000e+00 : f64
    %p = arith.mulf %a, %two : f64
    %q = arith.mulf %b, %three : f64
    %r = arith.addf %p, %q : f64
    return %r : f64
  }

  func.func @taken() -> (f64, f64) {
    %x = arith.constant 5.000000e-01 : f64
    %y = arith.constant 2.500000e-01 : f64
    %c = arith.constant true
    %dr = arith.constant 1.000000e+00 : f64
    %r:2 = enzyme.autodiff @swap(%x, %y, %c, %dr) <{ activity=[#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>], ret_activity=[#enzyme.activity<enzyme_activenoneed>] }> : (f64, f64, i1, f64) -> (f64, f64)
    return %r#0, %r#1 : f64, f64
  }

  func.func @not_taken() -> (f64, f64) {
    %x = arith.constant 5.000000e-01 : f64
    %y = arith.constant 2.500000e-01 : f64
    %c = arith.constant false
    %dr = arith.constant 1.000000e+00 : f64
    %r:2 = enzyme.autodiff @swap(%x, %y, %c, %dr) <{ activity=[#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>], ret_activity=[#enzyme.activity<enzyme_activenoneed>] }> : (f64, f64, i1, f64) -> (f64, f64)
    return %r#0, %r#1 : f64, f64
  }
}

// CHECK-LABEL: func.func @taken() -> (f64, f64) {
// CHECK-DAG:     %[[TWO:.+]] = arith.constant 2.000000e+00 : f64
// CHECK-DAG:     %[[THREE:.+]] = arith.constant 3.000000e+00 : f64
// CHECK:         return %[[TWO]], %[[THREE]] : f64, f64

// CHECK-LABEL: func.func @not_taken() -> (f64, f64) {
// CHECK-DAG:     %[[TWO:.+]] = arith.constant 2.000000e+00 : f64
// CHECK-DAG:     %[[THREE:.+]] = arith.constant 3.000000e+00 : f64
// CHECK:         return %[[THREE]], %[[TWO]] : f64, f64
