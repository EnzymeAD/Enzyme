// REQUIRES: poseidon-mlir
// RUN: %poseidon_mlir_opt -split-input-file \
// RUN:   --poseidon-rewrite="choice=measured precision-units=true choices=%S/Inputs/precision-errors.json" \
// RUN:   %s --verify-diagnostics -o /dev/null

// A precision unit has the candidate f32, and f32x2 where pairs of f32 can
// compute its ops.

// expected-error-re@below {{poseidon-rewrite: choices {{.*}}precision-errors.json: half/c0: the candidates here are f32{{$}}}}
func.func @half(%x: tensor<4xf64>) -> tensor<4xf64> {
  %0 = math.exp %x : tensor<4xf64>
  return %0 : tensor<4xf64>
}

// -----

// expected-error-re@below {{poseidon-rewrite: choices {{.*}}precision-errors.json: pair/c0: the candidates here are f32 and f32x2}}
func.func @pair(%x: tensor<4xf64>) -> tensor<4xf64> {
  %0 = arith.divf %x, %x : tensor<4xf64>
  return %0 : tensor<4xf64>
}

// -----

// Precision units are not built together with other rewrites.

// expected-error-re@below {{poseidon-rewrite: choices {{.*}}precision-errors.json: precision units are not chosen together with other rewrites}}
func.func @mixed(%x: tensor<4xf64>, %y: tensor<4xf64>) -> (tensor<4xf64>, tensor<4xf64>) {
  %0 = arith.addf %x, %x : tensor<4xf64>
  %1 = arith.mulf %0, %0 : tensor<4xf64>
  %2 = math.exp %y : tensor<4xf64>
  return %1, %2 : tensor<4xf64>, tensor<4xf64>
}
