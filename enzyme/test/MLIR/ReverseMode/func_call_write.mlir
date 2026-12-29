// RUN: %eopt %s --enzyme-wrap="infn=main outfn= argTys=enzyme_dup,enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --lower-enzyme-split-rules-to-func --canonicalize --remove-unnecessary-enzyme-ops --enzyme-simplify-math | FileCheck %s
// The callee writes through its dup memref argument. Split mode gets this
// right without the overwritten-args caching the combined-mode call handler
// would need (https://github.com/EnzymeAD/Enzyme/issues/3109): whatever the
// reverse reads was put on the tape while the augmented primal ran.

module {
  func.func @main(%a: memref<f32>, %b: f32) -> f32 {
    %0 = func.call @f(%a, %b) : (memref<f32>, f32) -> f32
    return %0 : f32
  }

  func.func @f(%a: memref<f32>, %b: f32) -> f32 {
    memref.store %b, %a[] : memref<f32>
    %0 = memref.load %a[] : memref<f32>
    return %0 : f32
  }

}

// CHECK-LABEL: func.func @main(
// CHECK-SAME:    %[[ARG0:.*]]: memref<f32>, %[[ARG1:.*]]: memref<f32>, %[[ARG2:.*]]: f32, %[[ARG3:.*]]: f32) -> f32 {
// CHECK-NEXT:    %[[V0:.*]]:2 = call @f_split_rule_0_primal(%[[ARG0]], %[[ARG1]], %[[ARG2]]) : (memref<f32>, memref<f32>, f32) -> (f32, memref<f32>)
// CHECK-NEXT:    %[[V1:.*]] = call @f_split_rule_0_reverse(%[[ARG3]], %[[V0]]#1) : (f32, memref<f32>) -> f32
// CHECK-NEXT:    return %[[V1]] : f32

// CHECK-LABEL: func.func private @f_split_rule_0_primal(
// CHECK-SAME:    %[[ARG0:.*]]: memref<f32>, %[[ARG1:.*]]: memref<f32>, %[[ARG2:.*]]: f32) -> (f32, memref<f32>) {
// CHECK-NEXT:    memref.store %[[ARG2]], %[[ARG0]][] : memref<f32>
// CHECK-NEXT:    %[[V0:.*]] = memref.load %[[ARG0]][] : memref<f32>
// CHECK-NEXT:    return %[[V0]], %[[ARG1]] : f32, memref<f32>

// CHECK-LABEL: func.func private @f_split_rule_0_reverse(
// CHECK-SAME:    %[[ARG0:.*]]: f32, %[[ARG1:.*]]: memref<f32>) -> f32 {
// CHECK-NEXT:    %cst = arith.constant 0.000000e+00 : f32
// CHECK-NEXT:    %[[V0:.*]] = memref.load %[[ARG1]][] : memref<f32>
// CHECK-NEXT:    %[[V1:.*]] = arith.addf %[[V0]], %[[ARG0]] fastmath<fast> : f32
// CHECK-NEXT:    memref.store %[[V1]], %[[ARG1]][] : memref<f32>
// CHECK-NEXT:    %[[V2:.*]] = memref.load %[[ARG1]][] : memref<f32>
// CHECK-NEXT:    memref.store %cst, %[[ARG1]][] : memref<f32>
// CHECK-NEXT:    return %[[V2]] : f32
