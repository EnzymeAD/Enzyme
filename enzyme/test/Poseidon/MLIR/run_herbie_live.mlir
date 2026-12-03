// REQUIRES: poseidon-mlir, herbie
// RUN: rm -rf %t && mkdir -p %t
// RUN: %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="remark-fpcore run-herbie herbie-cache=%t/c" \
// RUN:   %s 2>&1 | FileCheck %s
// RUN: ls %t/c/herbie_default_*.json

// The Herbie configured at build time, run for real. Which candidate is
// chosen depends on what this Herbie returns, so only this is checked: the
// core it was asked about, that a function comes back without a warning, and
// that the answer is in the cache.

// CHECK-NOT: warning:
// CHECK:     remark: (FPCore (x0) :name "sqrt_expm1/0" :precision binary64 (sqrt (- (exp x0) 1)))
// CHECK:     func.func @sqrt_expm1
// CHECK:     return
func.func @sqrt_expm1(%x: tensor<16xf64>) -> tensor<16xf64> {
  %one = arith.constant dense<1.0> : tensor<16xf64>
  %0 = math.exp %x : tensor<16xf64>
  %1 = arith.subf %0, %one : tensor<16xf64>
  %2 = math.sqrt %1 : tensor<16xf64>
  return %2 : tensor<16xf64>
}
