// REQUIRES: poseidon-mlir
// RUN: %poseidon_mlir_opt --poseidon-profile=precision=true %s | FileCheck %s

// A unit with more than one output also has SumSqErr of each output alone,
// after its other statistics.

// CHECK-LABEL: func.func @two
// CHECK-SAME:    -> (tensor<4xf64>, tensor<4xf64>,
// CHECK-SAME:    tensor<f64> {poseidon.core = "two/c0", poseidon.precision = "SumSqErr"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "two/c0", poseidon.precision = "MaxAbsAdjoint"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "two/c0", poseidon.precision = "SumSqErr@0"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "two/c0", poseidon.precision = "SumSqErr@1"})
func.func @two(%x: tensor<4xf64>) -> (tensor<4xf64>, tensor<4xf64>) {
  %0 = arith.mulf %x, %x : tensor<4xf64>
  %1 = arith.addf %0, %x : tensor<4xf64>
  return %0, %1 : tensor<4xf64>, tensor<4xf64>
}
