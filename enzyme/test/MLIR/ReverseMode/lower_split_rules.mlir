// RUN: %eopt %s --lower-enzyme-split-rules-to-func | FileCheck %s

// Each split rule becomes a pair of functions, and the caches between its
// augmented primal and reverse become values on the tape.

module {
  func.func @square(%x: f32) -> f32 {
    %0 = arith.mulf %x, %x : f32
    return %0 : f32
  }

  enzyme.split_rule_set @square_split_rules for @square {
    enzyme.split_rule @rule_0 {
      %cache = "enzyme.init"() : () -> !enzyme.Cache<f32>
      enzyme.split_rule.augmented_primal (%x: f32) -> f32 {
        "enzyme.push"(%cache, %x) : (!enzyme.Cache<f32>, f32) -> ()
        %0 = arith.mulf %x, %x : f32
        enzyme.yield %0 : f32
      }
      enzyme.split_rule.reverse (%dr: f32) -> f32 {
        %x = "enzyme.pop"(%cache) : (!enzyme.Cache<f32>) -> f32
        %0 = arith.mulf %dr, %x : f32
        %1 = arith.addf %0, %0 : f32
        enzyme.yield %1 : f32
      }
      enzyme.yield
    } <{function_type = (f32) -> f32,
        activity = [#enzyme.activity<enzyme_active>],
        ret_activity = [#enzyme.activity<enzyme_active>]}>
  }

  func.func @call_rule(%x: f32, %dr: f32) -> (f32, f32) {
    %r, %tape = enzyme.call_augmented_primal @square_split_rules[@rule_0](%x) : (f32) -> (f32, !enzyme.Tape)
    %dx = enzyme.call_reverse @square_split_rules[@rule_0](%dr, %tape) : (f32, !enzyme.Tape) -> f32
    return %r, %dx : f32, f32
  }
}

// CHECK-LABEL: func.func @call_rule(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: f32, %[[ARG1:[a-zA-Z0-9_]+]]: f32) -> (f32, f32) {
// CHECK-NEXT:    %[[V0:[a-zA-Z0-9_]+]]:2 = call @square_split_rule_0_primal(%[[ARG0]]) : (f32) -> (f32, f32)
// CHECK-NEXT:    %[[V1:[a-zA-Z0-9_]+]] = call @square_split_rule_0_reverse(%[[ARG1]], %[[V0]]#1) : (f32, f32) -> f32
// CHECK-NEXT:    return %[[V0]]#0, %[[V1]] : f32, f32

// CHECK-LABEL: func.func private @square_split_rule_0_primal(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: f32) -> (f32, f32) {
// CHECK-NEXT:    %[[V0:[a-zA-Z0-9_]+]] = arith.mulf %[[ARG0]], %[[ARG0]] : f32
// CHECK-NEXT:    return %[[V0]], %[[ARG0]] : f32, f32

// CHECK-LABEL: func.func private @square_split_rule_0_reverse(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: f32, %[[ARG1:[a-zA-Z0-9_]+]]: f32) -> f32 {
// CHECK-NEXT:    %[[V0:[a-zA-Z0-9_]+]] = arith.mulf %[[ARG0]], %[[ARG1]] : f32
// CHECK-NEXT:    %[[V1:[a-zA-Z0-9_]+]] = arith.addf %[[V0]], %[[V0]] : f32
// CHECK-NEXT:    return %[[V1]] : f32
