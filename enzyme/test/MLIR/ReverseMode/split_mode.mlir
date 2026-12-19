// RUN: %eopt %s --enzyme --canonicalize --lower-enzyme-split-rules-to-func --remove-unnecessary-enzyme-ops --enzyme-simplify-math | FileCheck %s

module {
  func.func @mul(%a: f32, %b: f32) -> f32 {
    %0 = arith.mulf %a, %b : f32
    %1 = math.exp %0 : f32
    %2 = arith.addf %b, %1 : f32
    return %2 : f32
  }

  // Split mode
  func.func @main(%a: f32, %b: f32) -> (f32, f32, f32) {
    %r, %tape = enzyme.autodiff_split_mode.primal @mul(%a, %b) <{
      activity=[#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>],
      ret_activity=[#enzyme.activity<enzyme_active>]
    }> : (f32, f32) -> (f32, !enzyme.Tape)

    // ---

    %dres = arith.constant 1.0 : f32
    %da, %db = enzyme.autodiff_split_mode.reverse @mul(%dres, %tape) <{
      activity=[#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>],
      ret_activity=[#enzyme.activity<enzyme_active>]
    }> : (f32, !enzyme.Tape) -> (f32, f32)

    return %r, %da, %db : f32, f32, f32
  }
}

// CHECK-LABEL: func.func @main(
// CHECK-SAME:    %[[ARG0:.*]]: f32, %[[ARG1:.*]]: f32) -> (f32, f32, f32) {
// CHECK-NEXT:    %cst = arith.constant 1.000000e+00 : f32
// CHECK-NEXT:    %[[V0:.*]]:3 = call @mul_split_rule_0_primal(%[[ARG0]], %[[ARG1]]) : (f32, f32) -> (f32, f32, f32)
// CHECK-NEXT:    %[[V1:.*]]:2 = call @mul_split_rule_0_reverse(%cst, %[[V0]]#1, %[[V0]]#2) : (f32, f32, f32) -> (f32, f32)
// CHECK-NEXT:    return %[[V0]]#0, %[[V1]]#0, %[[V1]]#1 : f32, f32, f32

// CHECK-LABEL: func.func private @mul_split_rule_0_primal(
// CHECK-SAME:    %[[ARG0:.*]]: f32, %[[ARG1:.*]]: f32) -> (f32, f32, f32) {
// CHECK-NEXT:    %[[V0:.*]] = arith.mulf %[[ARG0]], %[[ARG1]] : f32
// CHECK-NEXT:    %[[V1:.*]] = math.exp %[[V0]] : f32
// CHECK-NEXT:    %[[V2:.*]] = arith.addf %[[ARG1]], %[[V1]] : f32
// CHECK-NEXT:    return %[[V2]], %[[ARG0]], %[[ARG1]] : f32, f32, f32

// The product feeding the exp is recomputed in the reverse rather than put on
// the tape.
// CHECK-LABEL: func.func private @mul_split_rule_0_reverse(
// CHECK-SAME:    %[[ARG0:.*]]: f32, %[[ARG1:.*]]: f32, %[[ARG2:.*]]: f32) -> (f32, f32) {
// CHECK-NEXT:    %[[V0:.*]] = arith.mulf %[[ARG1]], %[[ARG2]] : f32
// CHECK-NEXT:    %[[V1:.*]] = math.exp %[[V0]] fastmath<fast> : f32
// CHECK-NEXT:    %[[V2:.*]] = arith.mulf %[[ARG0]], %[[V1]] fastmath<fast> : f32
// CHECK-NEXT:    %[[V3:.*]] = arith.mulf %[[V2]], %[[ARG2]] fastmath<fast> : f32
// CHECK-NEXT:    %[[V4:.*]] = arith.mulf %[[V2]], %[[ARG1]] fastmath<fast> : f32
// CHECK-NEXT:    %[[V5:.*]] = arith.addf %[[ARG0]], %[[V4]] fastmath<fast> : f32
// CHECK-NEXT:    return %[[V3]], %[[V5]] : f32, f32
