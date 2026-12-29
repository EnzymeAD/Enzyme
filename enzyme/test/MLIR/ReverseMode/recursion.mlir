// RUN: %eopt --enzyme-wrap="infn=f outfn=f_rev retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --canonicalize --lower-enzyme-split-rules-to-func --remove-unnecessary-enzyme-ops --enzyme-simplify-math %s | FileCheck %s

module {
  func.func @f(%arg0: f32) -> f32 {
    %0 = call @g(%arg0) : (f32) -> f32
    return %0 : f32
  }

  func.func @g(%arg0: f32) -> f32 {
    %0 = call @f(%arg0) : (f32) -> f32
    return %0 : f32
  }
}

// The split rules for the mutually recursive @f and @g are lowered to
// func.func pairs. Because the recursion is unbounded, the tape cannot be
// flattened and is threaded through as an opaque !enzyme.Tape.

// CHECK-LABEL: func.func private @f_rev(
// CHECK-SAME:    %[[ARG0:.*]]: f32, %[[ARG1:.*]]: f32) -> f32 {
// CHECK-NEXT:    %[[V0:.*]]:2 = call @g_split_rule_0_primal(%[[ARG0]]) : (f32) -> (f32, !enzyme.Tape)
// CHECK-NEXT:    %[[V1:.*]] = call @g_split_rule_0_reverse(%[[ARG1]], %[[V0]]#1) : (f32, !enzyme.Tape) -> f32
// CHECK-NEXT:    return %[[V1]] : f32

// CHECK-LABEL: func.func private @f_split_rule_0_primal(
// CHECK-SAME:    %[[ARG0:.*]]: f32) -> (f32, !enzyme.Tape) {
// CHECK-NEXT:    %[[V0:.*]]:2 = call @g_split_rule_0_primal(%[[ARG0]]) : (f32) -> (f32, !enzyme.Tape)
// CHECK-NEXT:    return %[[V0]]#0, %[[V0]]#1 : f32, !enzyme.Tape

// CHECK-LABEL: func.func private @f_split_rule_0_reverse(
// CHECK-SAME:    %[[ARG0:.*]]: f32, %[[ARG1:.*]]: !enzyme.Tape) -> f32 {
// CHECK-NEXT:    %[[V0:.*]] = call @g_split_rule_0_reverse(%[[ARG0]], %[[ARG1]]) : (f32, !enzyme.Tape) -> f32
// CHECK-NEXT:    return %[[V0]] : f32

// CHECK-LABEL: func.func private @g_split_rule_0_primal(
// CHECK-SAME:    %[[ARG0:.*]]: f32) -> (f32, !enzyme.Tape) {
// CHECK-NEXT:    %[[V0:.*]]:2 = call @f_split_rule_0_primal(%[[ARG0]]) : (f32) -> (f32, !enzyme.Tape)
// CHECK-NEXT:    return %[[V0]]#0, %[[V0]]#1 : f32, !enzyme.Tape

// CHECK-LABEL: func.func private @g_split_rule_0_reverse(
// CHECK-SAME:    %[[ARG0:.*]]: f32, %[[ARG1:.*]]: !enzyme.Tape) -> f32 {
// CHECK-NEXT:    %[[V0:.*]] = call @f_split_rule_0_reverse(%[[ARG0]], %[[ARG1]]) : (f32, !enzyme.Tape) -> f32
// CHECK-NEXT:    return %[[V0]] : f32
