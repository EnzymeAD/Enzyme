// RUN: %eopt --enzyme-wrap="infn=main outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --lower-enzyme-split-rules-to-func --canonicalize --remove-unnecessary-enzyme-ops --enzyme-simplify-math %s | FileCheck %s

module {
    func.func @square(%arg0: f32) -> f32 {
        %0 = arith.mulf %arg0, %arg0 : f32
        return %0 : f32
    }

    func.func @inactive(%arg0: f32, %arg1: i32) -> (f32, i32) {
        %0 = arith.constant 42.0 : f32
        %1 = arith.constant 42 : i32
        return %0, %1 : f32, i32
    }

    func.func @main(%arg0: f32) -> f32 {
        %0 = func.call @square(%arg0) : (f32) -> f32
        %1 = arith.constant 10 : i32
        %2:2 = func.call @inactive(%arg0, %1) : (f32, i32) -> (f32, i32)
        %3 = arith.addf %0, %2#0 : f32
        return %3 : f32
    }
}

// CHECK-LABEL: func.func @main(
// CHECK-SAME:    %[[ARG0:.*]]: f32, %[[ARG1:.*]]: f32) -> f32 {
// CHECK-NEXT:    %c10_i32 = arith.constant 10 : i32
// CHECK-NEXT:    %[[V0:.*]]:2 = call @square_split_rule_0_primal(%[[ARG0]]) : (f32) -> (f32, f32)
// CHECK-NEXT:    %[[V1:.*]]:2 = call @inactive_split_rule_0_primal(%[[ARG0]], %c10_i32) : (f32, i32) -> (f32, i32)
// CHECK-NEXT:    %[[V2:.*]] = call @inactive_split_rule_0_reverse(%[[ARG1]]) : (f32) -> f32
// CHECK-NEXT:    %[[V3:.*]] = call @square_split_rule_0_reverse(%[[ARG1]], %[[V0]]#1) : (f32, f32) -> f32
// CHECK-NEXT:    %[[V4:.*]] = arith.addf %[[V2]], %[[V3]] fastmath<fast> : f32
// CHECK-NEXT:    return %[[V4]] : f32

// CHECK-LABEL: func.func private @square_split_rule_0_primal(
// CHECK-SAME:    %[[ARG0:.*]]: f32) -> (f32, f32) {
// CHECK-NEXT:    %[[V0:.*]] = arith.mulf %[[ARG0]], %[[ARG0]] : f32
// CHECK-NEXT:    return %[[V0]], %[[ARG0]] : f32, f32

// CHECK-LABEL: func.func private @square_split_rule_0_reverse(
// CHECK-SAME:    %[[ARG0:.*]]: f32, %[[ARG1:.*]]: f32) -> f32 {
// CHECK-NEXT:    %[[V0:.*]] = arith.mulf %[[ARG0]], %[[ARG1]] fastmath<fast> : f32
// CHECK-NEXT:    %[[V1:.*]] = arith.mulf %[[ARG0]], %[[ARG1]] fastmath<fast> : f32
// CHECK-NEXT:    %[[V2:.*]] = arith.addf %[[V0]], %[[V1]] fastmath<fast> : f32
// CHECK-NEXT:    return %[[V2]] : f32

// CHECK-LABEL: func.func private @inactive_split_rule_0_primal(
// CHECK-SAME:    %[[ARG0:.*]]: f32, %[[ARG1:.*]]: i32) -> (f32, i32) {
// CHECK-NEXT:    %cst = arith.constant 4.200000e+01 : f32
// CHECK-NEXT:    %c42_i32 = arith.constant 42 : i32
// CHECK-NEXT:    return %cst, %c42_i32 : f32, i32

// CHECK-LABEL: func.func private @inactive_split_rule_0_reverse(
// CHECK-SAME:    %[[ARG0:.*]]: f32) -> f32 {
// CHECK-NEXT:    %cst = arith.constant 0.000000e+00 : f32
// CHECK-NEXT:    return %cst : f32
