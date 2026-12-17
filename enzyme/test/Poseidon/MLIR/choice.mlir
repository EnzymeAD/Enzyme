// REQUIRES: poseidon-mlir
// RUN: %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choice=most-accurate herbie-results=%S/Inputs/choice_results.json" \
// RUN:   %s | FileCheck %s

// With choice=most-accurate, the rewrite is the candidate that can be built
// with the lowest error Herbie estimates, and of those the lowest cost. A
// literal used twice is one constant, and the splat constants only the
// replaced ops used are erased.

// Herbie's output uses fdim, which no op computes; of the two alternatives at
// 0.25 bits, the one at cost 2 is chosen.
// CHECK-LABEL: func.func @sqrt_difference
// CHECK-NEXT:    %[[ONE:.*]] = arith.constant dense<1.000000e+00> : tensor<4xf64>
// CHECK-NEXT:    %[[S:.*]] = math.sqrt %arg0
// CHECK-NEXT:    %[[P:.*]] = arith.addf %[[ONE]], %arg0
// CHECK-NEXT:    %[[Q:.*]] = math.sqrt %[[P]]
// CHECK-NEXT:    %[[D:.*]] = arith.addf %[[S]], %[[Q]]
// CHECK-NEXT:    %[[R:.*]] = arith.divf %[[ONE]], %[[D]]
// CHECK-NEXT:    return %[[R]]
func.func @sqrt_difference(%x: tensor<4xf64>) -> tensor<4xf64> {
  %one = arith.constant dense<1.0> : tensor<4xf64>
  %0 = arith.addf %x, %one : tensor<4xf64>
  %1 = math.sqrt %0 : tensor<4xf64>
  %2 = math.sqrt %x : tensor<4xf64>
  %3 = arith.subf %1, %2 : tensor<4xf64>
  return %3 : tensor<4xf64>
}

// A constant something else still uses is kept.
// CHECK-LABEL: func.func @quarter
// CHECK-NEXT:    %[[HALF:.*]] = arith.constant dense<5.000000e-01>
// CHECK-NEXT:    %[[Q:.*]] = arith.constant dense<2.500000e-01>
// CHECK-NEXT:    %[[A:.*]] = arith.mulf %arg0, %[[Q]]
// CHECK-NEXT:    %[[B:.*]] = arith.addf %arg0, %[[Q]]
// CHECK-NEXT:    %[[R:.*]] = arith.mulf %[[A]], %[[B]]
// CHECK-NEXT:    %[[U:.*]] = arith.mulf %arg0, %[[HALF]]
// CHECK-NEXT:    return %[[R]], %[[U]]
func.func @quarter(%x: tensor<4xf64>) -> (tensor<4xf64>, tensor<4xf64>) {
  %half = arith.constant dense<0.5> : tensor<4xf64>
  %0 = arith.mulf %x, %half : tensor<4xf64>
  %1 = arith.mulf %0, %half : tensor<4xf64>
  %2 = math.exp %1 : tensor<4xf64>
  %3 = arith.mulf %x, %half : tensor<4xf64>
  return %2, %3 : tensor<4xf64>, tensor<4xf64>
}
