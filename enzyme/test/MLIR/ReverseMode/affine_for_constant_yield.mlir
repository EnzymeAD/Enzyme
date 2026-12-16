// RUN: %eopt %s --enzyme-wrap="infn=main outfn= argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-simplify-math | FileCheck %s

// The second iter_arg starts out active, but the body yields a constant for
// it: its slot is active while the yielded value is not, so the reverse loop
// must not zero or seed an adjoint for that constant.

module {
  func.func @main(%x: f32) -> f32 {
    %two = arith.constant 2.0 : f32
    %r:2 = affine.for %i = 0 to 4 iter_args(%z = %x, %y = %x) -> (f32, f32) {
      %m = arith.mulf %z, %y : f32
      affine.yield %m, %two : f32, f32
    }
    return %r#0 : f32
  }
}

// The reverse step derives both adjoints from the incoming adjoint of %z
// alone.

// CHECK-LABEL: func.func @main(
// CHECK:         %[[R:.+]]:2 = affine.for {{.*}}(%[[ADJ:arg[0-9]+]] = %arg1, {{.*}} -> (f32, f32) {
// CHECK:           %[[DZ:.+]] = arith.mulf %[[ADJ]], %{{.+}} fastmath<fast> : f32
// CHECK-NEXT:      %[[DY:.+]] = arith.mulf %[[ADJ]], %{{.+}} fastmath<fast> : f32
// CHECK-NEXT:      affine.yield %[[DZ]], %[[DY]] : f32, f32
// CHECK:         %[[DX:.+]] = arith.addf %[[R]]#0, %[[R]]#1 fastmath<fast> : f32
// CHECK:         return %[[DX]] : f32
