// REQUIRES: poseidon-mlir
// RUN: %poseidon_mlir_opt -split-input-file \
// RUN:   --poseidon-rewrite="choice=solve precision-units=true profile=%S/Inputs/precision-profile.json tolerance=1e-6 cost-model=%S/Inputs/precision-cost.csv" \
// RUN:   %s --verify-diagnostics -o /dev/null

// A unit the profile does not name, or an op the cost table has no row for,
// is an error.

// expected-error@below {{poseidon-rewrite: profile has no precision profile of unprofiled/c0}}
func.func @unprofiled(%x: tensor<8xf64>) -> tensor<8xf64> {
  %0 = arith.addf %x, %x : tensor<8xf64>
  return %0 : tensor<8xf64>
}

// -----

// expected-error-re@below {{poseidon-rewrite: cost model {{.*}}precision-cost.csv has no row exp,double}}
func.func @carried(%x: tensor<8xf64>) -> tensor<8xf64> {
  %0 = math.exp %x : tensor<8xf64>
  return %0 : tensor<8xf64>
}
