// REQUIRES: poseidon-mlir
// RUN: %poseidon_mlir_opt -split-input-file \
// RUN:   --poseidon-rewrite="choice=measured choices=%S/Inputs/measured-unbuildable.json" \
// RUN:   %s --verify-diagnostics -o /dev/null

// A choice that no ops can build, or that names no core, is an error.

// expected-error-re@below {{poseidon-rewrite: choices {{.*}}measured-unbuildable.json: fdim/0: cannot build (fdim.f64 {{.*}}): no MLIR op computes 'fdim' of 2 operand(s)}}
func.func @fdim(%x: tensor<4xf64>) -> tensor<4xf64> {
  %one = arith.constant dense<1.0> : tensor<4xf64>
  %0 = arith.addf %x, %one : tensor<4xf64>
  %1 = math.sqrt %0 : tensor<4xf64>
  %2 = math.sqrt %x : tensor<4xf64>
  %3 = arith.subf %1, %2 : tensor<4xf64>
  return %3 : tensor<4xf64>
}

// -----

// expected-error-re@below {{poseidon-rewrite: choices {{.*}}measured-unbuildable.json: @absent has no core absent/1}}
func.func @absent(%x: tensor<4xf64>) -> tensor<4xf64> {
  %0 = math.exp %x : tensor<4xf64>
  %1 = math.log %0 : tensor<4xf64>
  return %1 : tensor<4xf64>
}
