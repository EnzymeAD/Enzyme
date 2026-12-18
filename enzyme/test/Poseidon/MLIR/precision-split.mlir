// REQUIRES: poseidon-mlir
// RUN: rm -rf %t && %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choice=measured precision-units=true split=%S/Inputs/precision-split.json candidates=%t choices=%S/Inputs/precision-split-choices.json" \
// RUN:   %s | FileCheck %s --check-prefix=REST
// RUN: FileCheck %s --check-prefix=UNITS < %t/split.json
// RUN: %poseidon_mlir_opt \
// RUN:   --poseidon-profile="precision=true split=%S/Inputs/precision-split.json ops-of=split/c0.s" \
// RUN:   %s | FileCheck %s --check-prefix=OPS

// A unit split at its op 1 becomes that op with the ops computed from it,
// c0.s, and the others, c0.r; each is a precision unit of its own.
// UNITS: "split/c0.r":{"candidates":[{"cost":null,"error":null,"expr":"f32"},{"cost":null,"error":null,"expr":"f32x2"}],"kinds":{"*/2":1},
// UNITS: "split/c0.s":{"candidates":[{"cost":null,"error":null,"expr":"f32"},{"cost":null,"error":null,"expr":"f32x2"}],"kinds":{"*/2":1,"+/2":1},

// REST-LABEL: func.func @split
// REST:         %[[Y:.*]] = arith.truncf %arg1 : tensor<4xf64> to tensor<4xf32>
// REST:         %[[X:.*]] = arith.truncf %arg0 : tensor<4xf64> to tensor<4xf32>
// REST:         %[[A:.*]] = arith.mulf %[[X]], %[[Y]] : tensor<4xf32>
// REST:         %[[A64:.*]] = arith.extf %[[A]] : tensor<4xf32> to tensor<4xf64>
// REST:         %[[B:.*]] = arith.addf %[[A64]], %arg0 : tensor<4xf64>
// REST:         %[[C:.*]] = arith.mulf %[[B]], %arg1 : tensor<4xf64>
// REST:         return %[[C]] : tensor<4xf64>

// With ops-of, each op of the unit has SumSqBound of its result alone, and
// the sum of its adjoint times its own error in f32.
// OPS-LABEL: func.func @split
// OPS-SAME:    tensor<f64> {poseidon.core = "split/c0.s", poseidon.precision = "SumSqBound%0"},
// OPS-SAME:    tensor<f64> {poseidon.core = "split/c0.s", poseidon.precision = "SignedErr%0"},
// OPS-SAME:    tensor<f64> {poseidon.core = "split/c0.s", poseidon.precision = "SumSqBound%1"},
// OPS-SAME:    tensor<f64> {poseidon.core = "split/c0.s", poseidon.precision = "SignedErr%1"})
func.func @split(%x: tensor<4xf64>, %y: tensor<4xf64>) -> tensor<4xf64> {
  %a = arith.mulf %x, %y : tensor<4xf64>
  %b = arith.addf %a, %x : tensor<4xf64>
  %c = arith.mulf %b, %y : tensor<4xf64>
  return %c : tensor<4xf64>
}
