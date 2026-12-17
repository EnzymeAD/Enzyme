// REQUIRES: poseidon-mlir
// RUN: %poseidon_mlir_opt -split-input-file \
// RUN:   --poseidon-rewrite="remark-fpcore profile=%S/Inputs/rewrite-profile.json" \
// RUN:   %s --verify-diagnostics -o /dev/null
// RUN: not %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="profile=%S/Inputs/rewrite-profile-unread.json" \
// RUN:   %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNREAD

// UNREAD: poseidon-rewrite: profile {{.*}}rewrite-profile-unread.json: ranges_only/0 is not an object of "ranges" and "sensitivity"

// With a profile, each core states the range of each input as its :pre, and
// its sensitivity is remarked on next to it. A core whose input takes one
// value, or a value that is not finite, or that no result depends on, is left
// as is; a core or an input the profile does not cover is an error.

func.func @sqrt_difference(%x: tensor<4xf64>) -> tensor<4xf64> {
  %one = arith.constant dense<1.0> : tensor<4xf64>
  %0 = arith.addf %x, %one : tensor<4xf64>
  %1 = math.sqrt %0 : tensor<4xf64>
  %2 = math.sqrt %x : tensor<4xf64>
  // expected-remark@below {{(FPCore (x0) :name "sqrt_difference/0" :precision binary64 :pre (<= 1.0e+8 x0 1.0e+15) (- (sqrt (+ x0 1)) (sqrt x0)))}}
  // expected-remark@below {{poseidon-rewrite: sqrt_difference/0: SumSens 0.00025, SumGrad -4, SumAbsGrad 4, NonFinite 0}}
  %3 = arith.subf %1, %2 : tensor<4xf64>
  return %3 : tensor<4xf64>
}

// Several inputs: a conjunction, each bound in the inputs' precision.
func.func @two_inputs(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
  %0 = arith.mulf %x, %y : tensor<4xf32>
  // expected-remark@below {{(FPCore (x0 x1) :name "two_inputs/0" :precision binary32 :pre (and (<= -1.5 x0 2.5) (<= 0.100000001 x1 4)) (+ (* x0 x1) x0))}}
  // expected-remark@below {{poseidon-rewrite: two_inputs/0: SumSens 1, SumGrad 1, SumAbsGrad 1, NonFinite 0}}
  %1 = arith.addf %0, %x : tensor<4xf32>
  return %1 : tensor<4xf32>
}

func.func @one_value(%x: tensor<4xf64>) -> tensor<4xf64> {
  %0 = math.exp %x : tensor<4xf64>
  // expected-warning@below {{poseidon-rewrite: one_value/0: x0 ranges over [2, 2]; left as is}}
  %1 = math.log %0 : tensor<4xf64>
  return %1 : tensor<4xf64>
}

func.func @unbounded(%x: tensor<4xf64>) -> tensor<4xf64> {
  %0 = math.exp %x : tensor<4xf64>
  // expected-warning@below {{poseidon-rewrite: unbounded/0: x0 ranges over [(- INFINITY), 1]; left as is}}
  %1 = math.log %0 : tensor<4xf64>
  return %1 : tensor<4xf64>
}

func.func @unmeasured(%x: tensor<4xf64>) -> tensor<4xf64> {
  %0 = math.exp %x : tensor<4xf64>
  // expected-warning@below {{poseidon-rewrite: unmeasured/0: x0 ranges over [NAN, NAN]; left as is}}
  %1 = math.log %0 : tensor<4xf64>
  return %1 : tensor<4xf64>
}

func.func @unobserved(%x: tensor<4xf64>) -> tensor<4xf64> {
  %0 = math.exp %x : tensor<4xf64>
  // expected-remark@below {{poseidon-rewrite: unobserved/0: no result depends on it; left as is}}
  %1 = math.log %0 : tensor<4xf64>
  return %1 : tensor<4xf64>
}

// An output that is not finite at any element sums to no sensitivity, but the
// results depend on it.
func.func @nonfinite_output(%x: tensor<4xf64>) -> tensor<4xf64> {
  %0 = arith.mulf %x, %x : tensor<4xf64>
  // expected-remark@below {{(FPCore (x0) :name "nonfinite_output/0" :precision binary64 :pre (<= 9.9999999999999996e+199 x0 1.0000000000000001e+300) (/ (* x0 x0) x0))}}
  // expected-remark@below {{poseidon-rewrite: nonfinite_output/0: SumSens 0, SumGrad 0, SumAbsGrad 0, NonFinite 4}}
  %1 = arith.divf %0, %x : tensor<4xf64>
  return %1 : tensor<4xf64>
}

// -----

// expected-error-re@below {{poseidon-rewrite: profile {{.*}}rewrite-profile.json: no range for x1 of missing/0}}
func.func @missing(%x: tensor<4xf64>, %y: tensor<4xf64>) -> tensor<4xf64> {
  %0 = arith.mulf %x, %y : tensor<4xf64>
  %1 = math.sqrt %0 : tensor<4xf64>
  return %1 : tensor<4xf64>
}

// -----

// expected-error-re@below {{poseidon-rewrite: profile {{.*}}rewrite-profile.json: no profile of absent/0}}
func.func @absent(%x: tensor<4xf64>) -> tensor<4xf64> {
  %0 = math.exp %x : tensor<4xf64>
  %1 = math.log %0 : tensor<4xf64>
  return %1 : tensor<4xf64>
}
