// REQUIRES: poseidon-mlir
// RUN: rm -rf %t && %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choice=measured herbie-results=%S/Inputs/choice_results.json candidates=%t" \
// RUN:   %s | FileCheck %s --check-prefix=REPORT
// RUN: FileCheck %s --check-prefix=CANDIDATES < %t/sqrt_difference.json
// RUN: FileCheck %s --check-prefix=QUARTER < %t/quarter.json
// RUN: %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choice=measured choices=%S/Inputs/measured-choices.json" \
// RUN:   %s | FileCheck %s
// RUN: not %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choices=%S/Inputs/measured-choices.json" \
// RUN:   %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MOSTACCURATE

// With choice=measured the pass chooses nothing. With candidates it lists,
// for each function, the candidates of each core that can be built, with
// Herbie's error and cost; Herbie's output, which uses fdim, is not one.
// REPORT-LABEL: func.func @sqrt_difference
// REPORT:         arith.subf
// REPORT-LABEL: func.func @quarter
// REPORT:         math.exp
// CANDIDATES: {"sqrt_difference/0":{"candidates":[{"cost":0.80000000000000004,"error":9,"expr":"(*.f64 #s(literal 1/2 binary64) (pow.f64 x0 #s(literal -1/2 binary64)))"},{"cost":2.5,"error":0.25,"expr":"(/.f64 #s(literal 1 binary64) (+.f64 (sqrt.f64 (+.f64 x0 #s(literal 1 binary64))) (sqrt.f64 x0)))"},{"cost":2,"error":0.25,"expr":"(/.f64 #s(literal 1 binary64) (+.f64 (sqrt.f64 x0) (sqrt.f64 (+.f64 #s(literal 1 binary64) x0))))"}],"start":30}}
// QUARTER: {"quarter/0":{"candidates":[{"cost":1,"error":0.5,"expr":"(*.f64 (*.f64 x0 #s(literal 1/4 binary64)) (+.f64 x0 #s(literal 1/4 binary64)))"}],"start":2}}

// With choices, it builds the candidate choices names for a core, here the
// one most-accurate would not pick, and leaves the other cores as they are.
// CHECK-LABEL: func.func @sqrt_difference
// CHECK-NEXT:    %[[ONE:.*]] = arith.constant dense<1.000000e+00> : tensor<4xf64>
// CHECK-NEXT:    %[[P:.*]] = arith.addf %arg0, %[[ONE]]
// CHECK-NEXT:    %[[Q:.*]] = math.sqrt %[[P]]
// CHECK-NEXT:    %[[S:.*]] = math.sqrt %arg0
// CHECK-NEXT:    %[[D:.*]] = arith.addf %[[Q]], %[[S]]
// CHECK-NEXT:    %[[R:.*]] = arith.divf %[[ONE]], %[[D]]
// CHECK-NEXT:    return %[[R]]
// CHECK-LABEL: func.func @quarter
// CHECK:         math.exp
func.func @sqrt_difference(%x: tensor<4xf64>) -> tensor<4xf64> {
  %one = arith.constant dense<1.0> : tensor<4xf64>
  %0 = arith.addf %x, %one : tensor<4xf64>
  %1 = math.sqrt %0 : tensor<4xf64>
  %2 = math.sqrt %x : tensor<4xf64>
  %3 = arith.subf %1, %2 : tensor<4xf64>
  return %3 : tensor<4xf64>
}

func.func @quarter(%x: tensor<4xf64>) -> (tensor<4xf64>, tensor<4xf64>) {
  %half = arith.constant dense<0.5> : tensor<4xf64>
  %0 = arith.mulf %x, %half : tensor<4xf64>
  %1 = arith.mulf %0, %half : tensor<4xf64>
  %2 = math.exp %1 : tensor<4xf64>
  %3 = arith.mulf %x, %half : tensor<4xf64>
  return %2, %3 : tensor<4xf64>, tensor<4xf64>
}

// MOSTACCURATE: poseidon-rewrite: choices is read with choice=measured only
